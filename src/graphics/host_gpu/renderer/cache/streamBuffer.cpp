#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "kernel/memory.h"

#include <algorithm>
#include <cinttypes>
#include <atomic>
#include <cstdlib>
#include <unordered_map>
#include <mutex>
#include <cstring>
#include <numeric>
#include <vk_mem_alloc.h>

namespace Libs::Graphics {

namespace {

constexpr size_t WATCHES_INITIAL_RESERVE = 0x4000;
constexpr size_t WATCHES_RESERVE_CHUNK   = 0x1000;

constexpr vk::AccessFlags MEMORY_ACCESS =
    vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;

[[nodiscard]] VmaAllocationCreateFlags AllocationFlags(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::Upload:
		case MemoryUsage::Stream:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT |
			       VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
		case MemoryUsage::Download:
			return VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		case MemoryUsage::DeviceLocal: return {};
	}
	return {};
}

[[nodiscard]] VmaMemoryUsage AllocationUsage(MemoryUsage usage) {
	switch (usage) {
		case MemoryUsage::DeviceLocal:
		case MemoryUsage::Stream: return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		case MemoryUsage::Upload:
		case MemoryUsage::Download: return VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
	}
	return VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
}

[[nodiscard]] bool AlignUp(uint64_t value, uint64_t alignment, uint64_t& result) {
	if (alignment == 0) {
		result = value;
		return true;
	}
	const auto aligned = Common::AlignUp(value, alignment);
	if (aligned < value) {
		return false;
	}
	result = aligned;
	return true;
}

} // namespace

bool BarReadbackEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BAR_READBACK");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

int DirectReadLevel() {
	static const int level = [] {
		const char* text = std::getenv("KYTY_DIRECT_READ");
		return text == nullptr || ZeroCopyRequested() ? 0 : std::clamp(std::atoi(text), 0, 2);
	}();
	return level;
}

int BdaReadsLevel() {
	static const int level = [] {
		const char* text = std::getenv("KYTY_BDA_READS");
		return text == nullptr || ZeroCopyRequested() ? 0 : std::clamp(std::atoi(text), 0, 2);
	}();
	return level;
}

bool MappedGuestBuffers() {
	return BarReadbackEnabled() || DirectReadLevel() != 0;
}

bool HotSysmemEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_HOT_SYSMEM");
		return BarReadbackEnabled() && text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

bool ZeroCopyRequested() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_ZERO_COPY");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

bool BdaFallbackRequested() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BDA_FALLBACK");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

namespace {

// Guest memory imported in fixed chunks of the backing store, each once, so buffers bind inside
// them without pinning pages again. Chunks live as long as the device.
constexpr uint64_t ImportChunkSize = 64ull * 1024 * 1024;

// System memory the fallback's imports leave to the driver. They filled the heap to its budget when
// Windows granted less than usual (12.4 instead of 15.9 GB); the driver then refused a texture in
// video memory that was two thirds free (Uncharted: Legacy of Thieves, ull_20).
constexpr uint64_t ImportHeapReserve = 1024ull * 1024 * 1024;

// Asks the driver each time: VMA only estimates between refreshes and does not see imports.
bool HeapHasRoom(const GraphicContext& graphics, uint32_t type_index, uint64_t size) {
	if (!graphics.CanReportMemoryUsage()) {
		return true;
	}
	vk::PhysicalDeviceMemoryBudgetPropertiesEXT budget {};
	vk::PhysicalDeviceMemoryProperties2         properties {};
	properties.pNext = &budget;
	graphics.physical_device.getMemoryProperties2(&properties);
	const auto heap = properties.memoryProperties.memoryTypes[type_index].heapIndex;
	return budget.heapBudget[heap] == 0 || budget.heapUsage[heap] + size <= budget.heapBudget[heap];
}

// One-off copies of large textures wait in system memory until the GPU has read them. Several in one
// frame filled the heap, and with it full the driver refused video memory too (Uncharted: Legacy of
// Thieves, ull_22).
constexpr uint64_t LargeUploadSize = 64ull * 1024 * 1024;

// True when the heap VMA would pick for `allocation` keeps the reserve free after `size` more bytes.
bool KeepsHeapReserve(const GraphicContext& graphics, const VkBufferCreateInfo& buffer,
                      const VmaAllocationCreateInfo& allocation, uint64_t size) {
	uint32_t type_index = 0;
	return vmaFindMemoryTypeIndexForBufferInfo(graphics.allocator, &buffer, &allocation,
	                                           &type_index) == VK_SUCCESS &&
	       HeapHasRoom(graphics, type_index, size + ImportHeapReserve);
}

struct ImportedChunk {
	vk::DeviceMemory memory      = nullptr;
	uint32_t         type_bits   = 0;
	vk::ExternalMemoryHandleTypeFlagBits handle_type {};
};

std::mutex                                   g_import_mutex;
std::unordered_map<uint64_t, ImportedChunk>  g_import_chunks;

uint32_t PickMemoryType(GraphicContext& graphics, uint32_t types) {
	const auto memory_props = graphics.physical_device.getMemoryProperties();
	uint32_t   type_index   = UINT32_MAX;
	for (uint32_t i = 0; i < memory_props.memoryTypeCount; i++) {
		if ((types & (1u << i)) == 0) {
			continue;
		}
		if (type_index == UINT32_MAX ||
		    (memory_props.memoryTypes[i].propertyFlags & vk::MemoryPropertyFlagBits::eHostCoherent)) {
			type_index = i;
		}
	}
	return type_index;
}

// Imports [base, end) of the host alias; null when the driver refuses it, or when a nonzero
// `reserve` would not stay free in the heap.
vk::DeviceMemory ImportRange(GraphicContext& graphics, uint64_t base, uint64_t end,
                             uint32_t buffer_types, vk::ExternalMemoryHandleTypeFlagBits& used,
                             uint32_t& type_bits, uint64_t reserve = 0) {
	for (const auto handle_type: {vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
	                              vk::ExternalMemoryHandleTypeFlagBits::eHostMappedForeignMemoryEXT}) {
		vk::MemoryHostPointerPropertiesEXT pointer_properties {};
		if (graphics.device.getMemoryHostPointerPropertiesEXT(
		        handle_type, reinterpret_cast<const void*>(base), &pointer_properties) !=
		        vk::Result::eSuccess ||
		    (pointer_properties.memoryTypeBits & buffer_types) == 0) {
			continue;
		}
		const auto type_index = PickMemoryType(graphics, pointer_properties.memoryTypeBits & buffer_types);
		if (reserve != 0 && !HeapHasRoom(graphics, type_index, end - base + reserve)) {
			continue;
		}
		vk::ImportMemoryHostPointerInfoEXT import {};
		import.handleType   = handle_type;
		import.pHostPointer = reinterpret_cast<void*>(base);
		vk::MemoryAllocateFlagsInfo flags_info {};
		flags_info.flags = vk::MemoryAllocateFlagBits::eDeviceAddress;
		flags_info.pNext = &import;
		vk::MemoryAllocateInfo allocate {};
		allocate.allocationSize  = end - base;
		allocate.memoryTypeIndex = type_index;
		allocate.pNext           = &flags_info;
		vk::DeviceMemory memory  = nullptr;
		if (graphics.device.allocateMemory(&allocate, nullptr, &memory) == vk::Result::eSuccess) {
			used      = handle_type;
			type_bits = pointer_properties.memoryTypeBits;
			return memory;
		}
	}
	return nullptr;
}

} // namespace

// Binds the buffer to the guest bytes under `alias`: inside an imported chunk when it fits in
// one, else to its own import with guest memory around it.
bool Buffer::ImportGuestMemory(const vk::BufferCreateInfo& buffer_info, uint64_t alias) {
	auto& graphics = *m_graphics;
	const auto store_base = LibKernel::Memory::BackingAliasBase();
	const auto store_end  = store_base + LibKernel::Memory::BackingAliasSize();
	const auto chunk      = (alias - store_base) / ImportChunkSize;
	const auto chunk_base = store_base + chunk * ImportChunkSize;
	const auto chunk_end  = std::min(store_end, chunk_base + ImportChunkSize);
	const bool in_chunk   = alias + m_size <= chunk_end;

	for (const auto handle_type: {vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
	                              vk::ExternalMemoryHandleTypeFlagBits::eHostMappedForeignMemoryEXT}) {
		vk::ExternalMemoryBufferCreateInfo external {};
		external.handleTypes = handle_type;
		auto info            = buffer_info;
		info.pNext           = &external;
		vk::Buffer buffer    = nullptr;
		if (graphics.device.createBuffer(&info, nullptr, &buffer) != vk::Result::eSuccess) {
			continue;
		}
		const auto requirements = graphics.device.getBufferMemoryRequirements(buffer);
		vk::DeviceMemory memory = nullptr;
		uint64_t         base   = 0;
		bool             owned  = false;
		if (in_chunk) {
			std::scoped_lock lock(g_import_mutex);
			auto& entry = g_import_chunks[chunk];
			if (entry.memory == nullptr) {
				vk::ExternalMemoryHandleTypeFlagBits used {};
				uint32_t                             type_bits = 0;
				entry.memory = ImportRange(graphics, chunk_base, chunk_end,
				                           requirements.memoryTypeBits, used, type_bits);
				entry.handle_type = used;
				entry.type_bits   = type_bits;
			}
			if (entry.memory != nullptr && entry.handle_type == handle_type &&
			    (entry.type_bits & requirements.memoryTypeBits) != 0) {
				memory = entry.memory;
				base   = chunk_base;
			}
		} else {
			constexpr uint64_t Padding = 2ull * 1024 * 1024;
			const auto         first   = std::max(store_base, chunk_base - std::min(Padding, chunk_base - store_base));
			const auto         rel_end = alias + m_size - store_base;
			const auto         last    = std::min(
                store_end,
                store_base + (rel_end + ImportChunkSize - 1) / ImportChunkSize * ImportChunkSize + Padding);
			vk::ExternalMemoryHandleTypeFlagBits used {};
			uint32_t                             type_bits = 0;
			memory = ImportRange(graphics, first, last, requirements.memoryTypeBits, used, type_bits);
			if (memory != nullptr && used != handle_type) {
				graphics.device.freeMemory(memory);
				memory = nullptr;
			}
			base  = first;
			owned = memory != nullptr;
		}
		if (memory == nullptr || (alias - base) % requirements.alignment != 0 ||
		    graphics.device.bindBufferMemory(buffer, memory, alias - base) != vk::Result::eSuccess) {
			graphics.device.destroyBuffer(buffer);
			if (owned) {
				graphics.device.freeMemory(memory);
			}
			continue;
		}
		m_buffer        = buffer;
		m_import_memory = memory;
		m_import_owned  = owned;
		m_coherent      = true;
		m_mapped        = {reinterpret_cast<uint8_t*>(alias), static_cast<size_t>(m_size)};
		return true;
	}
	return false;
}

namespace {
// KYTY_BDA_FALLBACK: one buffer over each imported backing-store chunk, for its device address.
struct BackingView {
	bool              tried   = false;
	vk::Buffer        buffer  = nullptr;
	vk::DeviceAddress address = 0;
};
std::unordered_map<uint64_t, BackingView> g_backing_views;
uint32_t                                  g_backing_views_ok     = 0;
uint32_t                                  g_backing_views_failed = 0;
} // namespace

vk::DeviceAddress BackingDeviceAddress(GraphicContext& graphics, uint64_t alias) {
	if (!graphics.external_memory_host_enabled) {
		return 0;
	}
	const auto store_base = LibKernel::Memory::BackingAliasBase();
	const auto store_end  = store_base + LibKernel::Memory::BackingAliasSize();
	if (alias < store_base || alias >= store_end) {
		return 0;
	}
	const auto chunk      = (alias - store_base) / ImportChunkSize;
	const auto chunk_base = store_base + chunk * ImportChunkSize;
	const auto chunk_end  = std::min(store_end, chunk_base + ImportChunkSize);
	std::scoped_lock lock(g_import_mutex);
	auto& view = g_backing_views[chunk];
	if (!view.tried) {
		view.tried = true;
		for (const auto handle_type: {vk::ExternalMemoryHandleTypeFlagBits::eHostAllocationEXT,
		                              vk::ExternalMemoryHandleTypeFlagBits::eHostMappedForeignMemoryEXT}) {
			vk::ExternalMemoryBufferCreateInfo external {};
			external.handleTypes = handle_type;
			vk::BufferCreateInfo info {};
			info.size  = chunk_end - chunk_base;
			info.usage = vk::BufferUsageFlagBits::eStorageBuffer |
			             vk::BufferUsageFlagBits::eShaderDeviceAddress;
			info.pNext = &external;
			vk::Buffer buffer = nullptr;
			if (graphics.device.createBuffer(&info, nullptr, &buffer) != vk::Result::eSuccess) {
				continue;
			}
			const auto requirements = graphics.device.getBufferMemoryRequirements(buffer);
			auto&      entry        = g_import_chunks[chunk];
			if (entry.memory == nullptr) {
				vk::ExternalMemoryHandleTypeFlagBits used {};
				uint32_t                             type_bits = 0;
				entry.memory      = ImportRange(graphics, chunk_base, chunk_end,
				                                requirements.memoryTypeBits, used, type_bits,
				                                ImportHeapReserve);
				entry.handle_type = used;
				entry.type_bits   = type_bits;
			}
			if (entry.memory != nullptr && entry.handle_type == handle_type &&
			    (entry.type_bits & requirements.memoryTypeBits) != 0 &&
			    requirements.size <= chunk_end - chunk_base &&
			    graphics.device.bindBufferMemory(buffer, entry.memory, 0) == vk::Result::eSuccess) {
				vk::BufferDeviceAddressInfo address_info {};
				address_info.buffer = buffer;
				view.buffer         = buffer;
				view.address        = graphics.device.getBufferAddress(address_info);
				break;
			}
			graphics.device.destroyBuffer(buffer);
		}
		const bool ok    = view.address != 0;
		const auto count = ++(ok ? g_backing_views_ok : g_backing_views_failed);
		if (count <= 4 || (count & (count - 1)) == 0) {
			LOGF("BdaFallback: backing chunk %" PRIu64 " (0x%016" PRIx64 " size=0x%" PRIx64
			     ") %s (#%u)\n",
			     chunk, chunk_base, chunk_end - chunk_base, ok ? "imported" : "import failed", count);
			if (!ok && count == 1) {
				graphics.LogMemoryBudget();
			}
		}
	}
	return view.address == 0 ? 0 : view.address + (alias - chunk_base);
}

bool GuestBufferFits(GraphicContext& graphics, uint64_t size) {
	if (!graphics.CanReportMemoryUsage() ||
	    graphics.GetDeviceMemoryUsage() + size <= graphics.GetTotalMemoryBudget()) {
		return true;
	}
	vk::BufferCreateInfo buffer_info {};
	buffer_info.size  = size;
	buffer_info.usage = AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress;
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.usage         = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

	const auto fits = [&] {
		VkBuffer      buffer     = VK_NULL_HANDLE;
		VmaAllocation allocation = nullptr;
		if (vmaCreateBuffer(graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
		                    &allocation_info, &buffer, &allocation, nullptr) != VK_SUCCESS) {
			return false;
		}
		vmaDestroyBuffer(graphics.allocator, buffer, allocation);
		return true;
	};
	return fits() || (graphics.FreePooledImages() && fits());
}

Buffer::Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
               uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size, bool host_cached,
               uint64_t zero_copy_alias)
    : m_graphics(&graphics), m_scheduler(&scheduler), m_usage(usage), m_cpu_address(cpu_address),
      m_size(size) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(graphics.allocator == nullptr || size == 0);

	vk::BufferCreateInfo buffer_info {};
	buffer_info.size        = size;
	buffer_info.usage       = flags;

	if (zero_copy_alias != 0 && graphics.external_memory_host_enabled &&
	    ImportGuestMemory(buffer_info, zero_copy_alias)) {
		if (flags & vk::BufferUsageFlagBits::eShaderDeviceAddress) {
			vk::BufferDeviceAddressInfo address_info {};
			address_info.buffer = m_buffer;
			m_device_address    = graphics.device.getBufferAddress(address_info);
		}
		static std::atomic<uint32_t> imported {0};
		if (const auto count = imported.fetch_add(1, std::memory_order_relaxed);
		    count < 4 || (count & (count - 1)) == 0) {
			LOGF("ZeroCopy: guest buffer 0x%016" PRIx64 " size=0x%" PRIx64 " imports guest memory (#%u)\n",
			     cpu_address, size, count + 1);
		}
		return;
	}
	if (zero_copy_alias != 0) {
		static std::atomic<uint32_t> failed {0};
		if (failed.fetch_add(1, std::memory_order_relaxed) < 8) {
			LOGF("ZeroCopy: guest buffer 0x%016" PRIx64 " size=0x%" PRIx64 " could not import\n",
			     cpu_address, size);
		}
	}

	const bool with_bda = bool(flags & vk::BufferUsageFlagBits::eShaderDeviceAddress);
	VmaAllocationCreateInfo allocation_info {};
	allocation_info.flags =
	    VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT | AllocationFlags(usage);
	allocation_info.usage = AllocationUsage(usage);
	allocation_info.preferredFlags = usage == MemoryUsage::DeviceLocal
	                                     ? VkMemoryPropertyFlags {}
	                                     : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

	VmaAllocationInfo allocation_result {};
	VkBuffer          native_buffer = VK_NULL_HANDLE;
	auto              result        = vk::Result::eErrorOutOfDeviceMemory;
	if (host_cached && usage == MemoryUsage::DeviceLocal && cpu_address != 0) {
		auto host_info = allocation_info;
		host_info.flags |=
		    VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		host_info.usage         = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
		host_info.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
		                          VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
		host_info.preferredFlags = 0;
		result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &host_info,
		    &native_buffer, &m_allocation, &allocation_result));
		m_host_cached = result == vk::Result::eSuccess;
		LOGF("HotSysmem: guest buffer 0x%016" PRIx64 " size=0x%" PRIx64 " %s\n", cpu_address, size,
		     m_host_cached ? "in cached system memory" : "could not use system memory");
	}
	if (result != vk::Result::eSuccess && usage == MemoryUsage::DeviceLocal && cpu_address != 0 &&
	    MappedGuestBuffers()) {
		// Guest buffers try mappable VRAM first and fall back to plain VRAM.
		auto mapped_info = allocation_info;
		mapped_info.flags |=
		    VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
		mapped_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
		                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
		                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
		mapped_info.preferredFlags = 0;
		result = static_cast<vk::Result>(vmaCreateBuffer(
		    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info), &mapped_info,
		    &native_buffer, &m_allocation, &allocation_result));
		static std::atomic<uint32_t> mapped_count {0};
		static std::atomic<uint32_t> failed_count {0};
		const auto count = (result == vk::Result::eSuccess ? mapped_count : failed_count)
		                       .fetch_add(1, std::memory_order_relaxed);
		if (count < 4 || (count & (count - 1)) == 0) {
			LOGF("BarReadback: guest buffer 0x%016" PRIx64 " size=0x%" PRIx64 " %s (#%u)\n",
			     cpu_address, size, result == vk::Result::eSuccess ? "in mapped VRAM" : "not mappable",
			     count + 1);
		}
	}
	if (size >= (uint64_t {256} << 20u)) {
		GraphicContext::NoteLargeRequest(size);
	}
	if (usage == MemoryUsage::Upload && size >= LargeUploadSize &&
	    !KeepsHeapReserve(graphics, static_cast<const VkBufferCreateInfo&>(buffer_info),
	                      allocation_info, size)) {
		// System memory is nearly full: mappable video memory, where the device has it to spare.
		auto device_info          = allocation_info;
		device_info.usage         = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
		device_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
		                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
		if (KeepsHeapReserve(graphics, static_cast<const VkBufferCreateInfo&>(buffer_info),
		                     device_info, size)) {
			result = static_cast<vk::Result>(vmaCreateBuffer(
			    graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
			    &device_info, &native_buffer, &m_allocation, &allocation_result));
		}
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("Large upload: size=0x%" PRIx64 " with system memory nearly full, %s\n", size,
			     result == vk::Result::eSuccess ? "placed in video memory"
			                                    : "no video memory to spare");
		}
	}
	if (result != vk::Result::eSuccess) {
		if (usage == MemoryUsage::DeviceLocal && graphics.RequiresVideoMemory()) {
			allocation_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
		}
		native_buffer = VK_NULL_HANDLE;
		result        = static_cast<vk::Result>(vmaCreateBuffer(
            graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
            &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	}
	const auto retry = [&] {
		native_buffer = VK_NULL_HANDLE;
		result        = static_cast<vk::Result>(vmaCreateBuffer(
            graphics.allocator, static_cast<const VkBufferCreateInfo*>(buffer_info),
            &allocation_info, &native_buffer, &m_allocation, &allocation_result));
	};
	// Joining guest buffers needs the old and the new copy at once, which may pass the budget for a
	// moment (The Last of Us Part II: a 2 GiB buffer, tlou2_31).
	if (result != vk::Result::eSuccess && graphics.FreePooledImages()) {
		retry();
	}
	if (result != vk::Result::eSuccess && allocation_info.requiredFlags != 0) {
		// KYTY_REQUIRE_VRAM: any memory within the budget, as without the switch.
		allocation_info.requiredFlags = 0;
		retry();
	}
	if (result != vk::Result::eSuccess) {
		static std::atomic<uint32_t> logged {0};
		const bool                   log = logged.fetch_add(1, std::memory_order_relaxed) < 8;
		if (log) {
			LOGF("Buffer allocation past the memory budget: guest 0x%016" PRIx64 " size=0x%" PRIx64
			     " usage=%d result=%d\n",
			     cpu_address, size, static_cast<int>(usage), static_cast<int>(result));
			graphics.LogMemoryBudget();
		}
		allocation_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		retry();
		if (result != vk::Result::eSuccess && usage == MemoryUsage::DeviceLocal) {
			allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
			retry();
			if (log) {
				LOGF("Buffer allocation in system memory: %s\n",
				     result == vk::Result::eSuccess ? "done" : "failed");
			}
		}
	}
	if (result != vk::Result::eSuccess) {
		graphics.LogMemoryBudget();
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	if (usage == MemoryUsage::DeviceLocal && !m_host_cached) {
		graphics.NoteDeviceBuffer(m_allocation, size);
	}

	m_buffer = native_buffer;
	if (with_bda) {
		vk::BufferDeviceAddressInfo address_info {};
		address_info.buffer = m_buffer;
		m_device_address    = graphics.device.getBufferAddress(address_info);
		EXIT_IF(m_device_address == 0);
	}

	VkMemoryPropertyFlags properties = 0;
	vmaGetAllocationMemoryProperties(graphics.allocator, m_allocation, &properties);
	m_coherent = (properties & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
	if (allocation_result.pMappedData != nullptr) {
		m_mapped = {static_cast<uint8_t*>(allocation_result.pMappedData),
		            static_cast<size_t>(size)};
	}
}

Buffer::~Buffer() {
	if (KeepsFreed(Freed::Buffers)) return;
	if (m_import_memory != nullptr) {
		m_graphics->device.destroyBuffer(m_buffer);
		if (m_import_owned) {
			m_graphics->device.freeMemory(m_import_memory);
		}
		return;
	}
	if (m_buffer != nullptr) {
		vmaDestroyBuffer(m_graphics->allocator, m_buffer, m_allocation);
	}
}

void Buffer::ReleaseMemory() {
	EXIT_IF(IsZeroCopy());
	if (m_buffer != nullptr && !KeepsFreed(Freed::Buffers)) {
		vmaDestroyBuffer(m_graphics->allocator, m_buffer, m_allocation);
	}
	m_buffer         = nullptr;
	m_allocation     = nullptr;
	m_device_address = 0;
	m_mapped         = {};
}

void Buffer::Flush(uint64_t offset, uint64_t size) {
	EXIT_IF(m_mapped.empty() || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaFlushAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

void Buffer::Invalidate(uint64_t offset, uint64_t size) {
	EXIT_IF(m_usage != MemoryUsage::Download || offset > Size() || size > Size() - offset);
	if (!IsCoherent() && size != 0) {
		const auto result =
		    vmaInvalidateAllocation(m_graphics->allocator, m_allocation, offset, size);
		EXIT_NOT_IMPLEMENTED(static_cast<vk::Result>(result) != vk::Result::eSuccess);
	}
}

vk::BufferMemoryBarrier Buffer::Barrier(uint64_t offset, uint64_t size, vk::AccessFlags source,
                                        vk::AccessFlags destination) const {
	if (Handle() == nullptr || size == 0 || offset > Size() || size > Size() - offset) {
		EXIT("Buffer: invalid DMA barrier, handle=%p offset=0x%016" PRIx64 " size=0x%016" PRIx64
		     " capacity=0x%016" PRIx64 "\n",
		     static_cast<const void*>(Handle()), offset, size, Size());
	}
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = source;
	barrier.dstAccessMask       = destination;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = Handle();
	barrier.offset              = offset;
	barrier.size                = size;
	return barrier;
}

void Buffer::CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
                      uint64_t destination_offset, uint64_t size) {
	if (size == 0 || source_offset > source.Size() || size > source.Size() - source_offset ||
	    destination_offset > Size() || size > Size() - destination_offset) {
		EXIT("Buffer: invalid copy range\n");
	}
	if (source.Handle() == Handle() && source_offset < destination_offset + size &&
	    destination_offset < source_offset + size) {
		EXIT("Buffer: overlapping self-copy\n");
	}
	command.EndRendering();
	const vk::BufferMemoryBarrier before[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eMemoryWrite,
	                   vk::AccessFlagBits::eTransferRead),
	    Barrier(destination_offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite),
	};
	const auto native = command.Handle();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 2, before, 0, nullptr);
	const vk::BufferCopy copy {source_offset, destination_offset, size};
	Scheduler().MarkGpuWork("host-copy", CpuAddress(), size, source_offset, destination_offset);
	native.copyBuffer(source.Handle(), Handle(), 1, &copy);
	const vk::BufferMemoryBarrier after[] = {
	    source.Barrier(source_offset, size, vk::AccessFlagBits::eTransferRead, MEMORY_ACCESS),
	    Barrier(destination_offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS),
	};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 2, after, 0, nullptr);
}

void Buffer::Fill(uint64_t offset, uint64_t size, uint32_t value) {
	if (((offset | size) & 3u) != 0) {
		EXIT("Buffer: fill range must be dword aligned\n");
	}
	auto& command = Scheduler().Current();
	command.EndRendering();
	const auto before = Barrier(offset, size, MEMORY_ACCESS, vk::AccessFlagBits::eTransferWrite);
	const auto native = command.WorkStream();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       0, nullptr, 1, &before, 0, nullptr);
	Scheduler().MarkGpuWork("host-fill", CpuAddress(), size, offset, value);
	native.fillBuffer(Handle(), offset, size, value);
	const auto after = Barrier(offset, size, vk::AccessFlagBits::eTransferWrite, MEMORY_ACCESS);
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 0, nullptr, 1, &after, 0, nullptr);
}

StreamBuffer::StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
                           uint64_t size)
    : Buffer(graphics, scheduler, usage, 0,
             AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, size),
      m_current_watches(WATCHES_INITIAL_RESERVE), m_previous_watches(WATCHES_INITIAL_RESERVE) {}

bool StreamBuffer::NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
                                        uint64_t& alignment) {
	if (coherent) {
		return true;
	}
	if (!AlignUp(size, atom, size)) {
		return false;
	}
	const auto divisor = std::gcd(alignment, atom);
	if (alignment != 0 && alignment / divisor > UINT64_MAX / atom) {
		return false;
	}
	alignment = alignment == 0 ? atom : alignment / divisor * atom;
	return true;
}

std::pair<uint8_t*, uint64_t> StreamBuffer::Map(uint64_t size, uint64_t alignment,
                                                bool allow_wait) {
	if (Mapped().empty()) {
		return {nullptr, 0};
	}
	uint64_t   mapped_size = size;
	const auto atom        = Graphics().physical_device_properties.limits.nonCoherentAtomSize;
	if (!NormalizeReservation(IsCoherent(), atom, mapped_size, alignment)) {
		return {nullptr, 0};
	}
	if (mapped_size > Size()) {
		return {nullptr, 0};
	}

	uint64_t aligned_offset = 0;
	if (!AlignUp(m_offset, alignment, aligned_offset)) {
		return {nullptr, 0};
	}

	const bool wrap = aligned_offset > Size() - mapped_size;
	if (wrap) {
		aligned_offset = 0;
	}

	auto wait_cursor = wrap ? size_t {0} : m_wait_cursor;
	auto wait_bound  = wrap ? uint64_t {0} : m_wait_bound;
	auto invalidation_mark =
	    wrap ? std::optional<size_t> {m_current_watch_cursor} : m_invalidation_mark;
	auto& pending_watches = wrap ? m_current_watches : m_previous_watches;
	if (!WaitPendingOperations(pending_watches, invalidation_mark, aligned_offset + mapped_size,
	                           allow_wait, wait_cursor, wait_bound)) {
		return {nullptr, 0};
	}

	if (wrap) {
		m_invalidation_mark    = invalidation_mark;
		m_current_watch_cursor = 0;
		std::swap(m_previous_watches, m_current_watches);
		m_lap_start += Size();
	}
	m_wait_cursor = wait_cursor;
	m_wait_bound  = wait_bound;
	m_offset      = aligned_offset;
	m_mapped_size = mapped_size;
	return {Mapped().data() + m_offset, m_offset};
}

void StreamBuffer::Commit() {
	if (Usage() != MemoryUsage::Download && m_mapped_size != 0) {
		Flush(m_offset, m_mapped_size);
	}

	m_offset += m_mapped_size;
	const auto tick = Scheduler().CurrentTick();
	if (m_current_watch_cursor != 0 && m_current_watches[m_current_watch_cursor - 1].tick == tick) {
		m_current_watches[m_current_watch_cursor - 1].upper_bound = m_offset;
		return;
	}
	if (m_current_watch_cursor + 1 >= m_current_watches.size()) {
		m_current_watches.resize(m_current_watches.size() + WATCHES_RESERVE_CHUNK);
	}
	auto& watch       = m_current_watches[m_current_watch_cursor++];
	watch.upper_bound = m_offset;
	watch.tick        = tick;
}

StreamBuffer::Download StreamBuffer::MapDownload(uint64_t size, uint64_t alignment) {
	if (const auto [mapped, offset] = Map(size, alignment); mapped != nullptr) {
		Commit();
		return {this, mapped, offset, nullptr};
	}
	auto owner = std::make_unique<Buffer>(Graphics(), Scheduler(), Usage(), 0, AllFlags, size);
	return {owner.get(), owner->Mapped().data(), 0, std::move(owner)};
}

uint64_t StreamBuffer::Copy(const void* source, uint64_t size, uint64_t alignment) {
	EXIT_IF(source == nullptr);
	const auto [data, offset] = Map(size, alignment);
	EXIT_IF(data == nullptr);
	std::memcpy(data, source, static_cast<size_t>(size));
	Commit();
	return offset;
}

bool StreamBuffer::WaitPendingOperations(const std::vector<Watch>& watches,
                                         std::optional<size_t>     invalidation_mark,
                                         uint64_t requested_upper_bound, bool allow_wait,
                                         size_t& wait_cursor, uint64_t& wait_bound) {
	if (!invalidation_mark.has_value()) {
		return true;
	}
	while (requested_upper_bound > wait_bound && wait_cursor < *invalidation_mark) {
		const auto& watch = watches[wait_cursor];
		if (!Scheduler().IsFree(watch.tick) && !allow_wait) {
			return false;
		}
		Scheduler().Wait(watch.tick);
		if (Usage() == MemoryUsage::Download) {
			Scheduler().WaitPriorityOperations(watch.tick);
		}
		wait_bound = watch.upper_bound;
		++wait_cursor;
	}
	return true;
}

} // namespace Libs::Graphics
