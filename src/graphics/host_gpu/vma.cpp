#include "graphics/host_gpu/vulkanCommon.h"

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wnullability-completeness"
#pragma clang diagnostic ignored "-Wunused-private-field"
#pragma clang diagnostic ignored "-Wunused-variable"
#endif

#define VMA_IMPLEMENTATION
#include <vk_mem_alloc.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#endif

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/freezeTrace.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/spareMemory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

bool GraphicContext::CreateAllocator() {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(instance == nullptr || physical_device == nullptr || device == nullptr ||
	        allocator != nullptr);

	VmaVulkanFunctions functions {};
	functions.vkGetInstanceProcAddr = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetInstanceProcAddr;
	functions.vkGetDeviceProcAddr   = VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr;

	VmaAllocatorCreateInfo info {};
	info.instance         = instance;
	info.physicalDevice   = physical_device;
	info.device           = device;
	info.pVulkanFunctions = &functions;
	info.vulkanApiVersion = VULKAN_TARGET_API_VERSION;
	info.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
	if (memory_budget_ext_enabled) {
		info.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT;
	}

	// KYTY_VMA_BLOCK_MB: size of the shared memory blocks (256 MiB by default). Smaller ones are
	// given back sooner as textures come and go.
	if (const char* text = std::getenv("KYTY_VMA_BLOCK_MB"); text != nullptr) {
		if (const auto mib = std::strtoull(text, nullptr, 10); mib >= 16 && mib <= 1024) {
			info.preferredLargeHeapBlockSize = VkDeviceSize {mib} << 20u;
			LOGF("Video memory blocks of %llu MiB\n", static_cast<unsigned long long>(mib));
		}
	}

	// On a card of its own: the memory types only the GPU sees, and those the CPU writes directly in
	// the same memory (all of it, with a resizable BAR; a small window has a heap of its own).
	uint32_t card_types   = 0;
	uint32_t mapped_types = 0;
	if (physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu) {
		const auto& memory = physical_device_memory_properties;
		for (uint32_t i = 0; i < memory.memoryTypeCount; i++) {
			const auto flags = memory.memoryTypes[i].propertyFlags;
			if ((flags & vk::MemoryPropertyFlagBits::eDeviceLocal) &&
			    !(flags & vk::MemoryPropertyFlagBits::eHostVisible)) {
				card_types |= 1u << i;
				for (uint32_t j = 0; j < memory.memoryTypeCount; j++) {
					if (memory.memoryTypes[j].heapIndex == memory.memoryTypes[i].heapIndex &&
					    (memory.memoryTypes[j].propertyFlags &
					     vk::MemoryPropertyFlagBits::eHostVisible)) {
						mapped_types |= 1u << j;
					}
				}
			}
		}
	}
	// 256 MiB is the allocator's own choice for heaps over 1 GiB.
	const auto spares = SpareMemory::Start(info.preferredLargeHeapBlockSize != 0
	                                           ? info.preferredLargeHeapBlockSize
	                                           : VkDeviceSize {256} << 20u,
	                                       card_types, mapped_types);
	functions.vkAllocateMemory = spares.allocate;
	functions.vkFreeMemory     = spares.free;
	functions.vkMapMemory      = spares.map;

	const auto result = static_cast<vk::Result>(vmaCreateAllocator(&info, &allocator));
	if (result != vk::Result::eSuccess) {
		LOGF("vmaCreateAllocator failed: %s\n", vk::to_string(result).c_str());
		SpareMemory::Stop();
		return false;
	}
	return true;
}

void GraphicContext::DestroyAllocator() {
	if (allocator == nullptr) {
		return;
	}
	SpareMemory::Stop();
	vmaDestroyAllocator(allocator);
	allocator = nullptr;
}

void GraphicContext::LogMemoryBudget() const {
	if (allocator == nullptr || physical_device == nullptr) {
		return;
	}

	const auto& properties = physical_device_memory_properties;
	VmaBudget   budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t i = 0; i < properties.memoryHeapCount; i++) {
		LOGF("VMA heap %u: usage=%" PRIu64 ", budget=%" PRIu64 ", allocation=%" PRIu64
		     ", blocks=%" PRIu64 "\n",
		     i, static_cast<uint64_t>(budgets[i].usage), static_cast<uint64_t>(budgets[i].budget),
		     static_cast<uint64_t>(budgets[i].statistics.allocationBytes),
		     static_cast<uint64_t>(budgets[i].statistics.blockBytes));
	}
}

uint64_t GraphicContext::GetDeviceMemoryUsage() const {
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t usage = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const bool device_local =
		    static_cast<bool>(physical_device_memory_properties.memoryHeaps[heap].flags &
		                      vk::MemoryHeapFlagBits::eDeviceLocal);
		if (!discrete || device_local) {
			usage += budgets[heap].usage;
		}
	}
	return usage;
}

uint32_t GraphicContext::GetHeapUsage(std::span<HeapUsage, VK_MAX_MEMORY_HEAPS> heaps) const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const auto count = physical_device_memory_properties.memoryHeapCount;
	for (uint32_t heap = 0; heap < count; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		heaps[heap] = {.usage        = budgets[heap].usage,
		               .budget       = budgets[heap].budget,
		               .allocations  = budgets[heap].statistics.allocationCount,
		               .device_local = static_cast<bool>(properties.flags &
		                                                 vk::MemoryHeapFlagBits::eDeviceLocal)};
	}
	return count;
}

uint64_t GraphicContext::GetTotalMemoryBudget() const {
	if (allocator == nullptr) {
		return 0;
	}
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	const bool discrete =
	    physical_device_properties.deviceType == vk::PhysicalDeviceType::eDiscreteGpu;
	uint64_t budget = 0;
	uint64_t local  = 0;
	uint64_t usage  = 0;
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		const auto& properties = physical_device_memory_properties.memoryHeaps[heap];
		const bool  device_local =
		    static_cast<bool>(properties.flags & vk::MemoryHeapFlagBits::eDeviceLocal);
		if (device_local) {
			local += properties.size;
		}
		if (!discrete || device_local) {
			budget += CanReportMemoryUsage() ? budgets[heap].budget : properties.size;
			usage += CanReportMemoryUsage() ? budgets[heap].usage : 0;
		}
	}
	if (discrete) {
		return budget - std::min<uint64_t>(budget / 8, 1024ull * 1024 * 1024);
	}
	constexpr uint64_t system_reserve = 8ull * 1024 * 1024 * 1024;
	const auto         available      = budget > usage ? budget - usage : uint64_t {0};
	return std::max(local, available > system_reserve ? available - system_reserve : uint64_t {0});
}

namespace {

// KYTY_IMAGE_POOL=1: deleted images wait a while for a new image with the same creation
// parameters, which takes them over instead of allocating device memory again. Streamed textures
// come and go with the same shapes, and each fresh allocation can cost a driver call.
bool ImagePoolEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_IMAGE_POOL");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// KYTY_TARGET_POOL (default on): the same for large render targets, depth and storage images. A game that
// moves its targets through new memory every frame otherwise allocates and frees device memory for
// each of them, each a driver call of hundreds of microseconds. The caller clears a recycled one,
// so it starts from zeros like a new allocation. On by default for every title since the speed
// project rechecked all fixed games with it (2026-12-22; Requiem +17%); KYTY_TARGET_POOL=0 turns
// it off.
bool TargetPoolEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_TARGET_POOL");
		return text == nullptr || *text == '\0' || *text != '0';
	}();
	return enabled;
}

// KYTY_IMAGE_POOL_KEEP=1: an image taken from the pool goes back to it when it is deleted. Without
// it a recycled image was destroyed the second time, so at most half of the requests could be
// served. A failed allocation then frees the oldest pooled images until it fits, not all of them.
bool PoolKeepEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_IMAGE_POOL_KEEP");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// KYTY_REQUIRE_VRAM=1: images and device-local buffers must get video memory. VMA only prefers it:
// near the memory budget it takes system memory and reports success, and the GPU then reads or
// renders over the bus. With this, a full budget frees pooled images first; system memory is the
// last resort, is counted, and images in it do not go back to the pool.
bool RequireVideoMemoryEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_REQUIRE_VRAM");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// Images and device-local buffers that ended up in system memory, counted with the switch off too.
struct SystemMemoryUse {
	std::mutex                                  mutex;
	std::unordered_map<VmaAllocation, uint64_t> images;
	uint64_t                                    image_bytes  = 0;
	uint64_t                                    placed       = 0;
	uint64_t                                    placed_bytes = 0;
	std::atomic<uint64_t>                       buffers {0};
	std::atomic<uint64_t>                       buffer_bytes {0};
	std::atomic<uint64_t>                       refused {0}; // Video memory asked for and full.
	std::atomic<uint64_t>                       saved {0};   // Of these: fit after freeing pooled images.
};

SystemMemoryUse& GetSystemMemoryUse() {
	static SystemMemoryUse use;
	return use;
}

// Call before an image's allocation is freed.
void ForgetSystemMemoryImage(VmaAllocation allocation) {
	auto&            use = GetSystemMemoryUse();
	std::scoped_lock lock(use.mutex);
	if (const auto it = use.images.find(allocation); it != use.images.end()) {
		use.image_bytes -= it->second;
		use.images.erase(it);
	}
}

// Smaller images come out of shared blocks, which costs no driver call.
bool IsLargeImage(const vk::ImageCreateInfo& info) {
	return uint64_t {info.extent.width} * info.extent.height * info.extent.depth *
	           info.arrayLayers >=
	       uint64_t {512} * 512;
}

struct PooledImage {
	vk::Image                             image;
	VmaAllocation                         allocation = nullptr;
	uint64_t                              size       = 0;
	std::chrono::steady_clock::time_point freed;
};

struct ImagePool {
	std::mutex                                          mutex;
	std::unordered_map<std::string, std::vector<PooledImage>> images;
	uint64_t                                            bytes = 0;
	// KYTY_IMAGE_POOL_KEEP: lower when card memory runs short, set by UpdateMemoryRoom.
	uint64_t                                            limit = UINT64_MAX;
	uint64_t                                            hits  = 0;
	uint64_t                                            misses = 0;
	// Why images are missing: destroyed after waiting too long, for room in the pool, or because an
	// allocation failed.
	uint64_t                                            expired   = 0;
	uint64_t                                            crowded   = 0;
	uint64_t                                            flushed   = 0;
	uint64_t                                            destroyed = 0; // Reused once, so not pooled again.
	// Misses of a shape that was pooled before, and the shapes.
	uint64_t                                            known_misses = 0;
	std::unordered_set<std::string>                     shapes;
	std::chrono::steady_clock::time_point               reported = std::chrono::steady_clock::now();
};

ImagePool& GetImagePool() {
	static ImagePool pool;
	return pool;
}

// 1 GiB, or with the target pool 2 GiB but at most an eighth of the device's budget.
uint64_t ImagePoolLimit(const GraphicContext& graphics) {
	static const uint64_t limit = [&] {
		constexpr uint64_t gib = uint64_t {1024} * 1024 * 1024;
		return TargetPoolEnabled() ? std::min(2 * gib, graphics.GetTotalMemoryBudget() / 8u) : gib;
	}();
	return limit;
}

// The creation parameters an image can be reused for, or empty when they can't be compared.
std::string ImagePoolKey(const vk::ImageCreateInfo& info) {
	std::vector<vk::Format> view_formats;
	if (info.pNext != nullptr) {
		const auto* list = static_cast<const vk::ImageFormatListCreateInfo*>(info.pNext);
		if (list->sType != vk::StructureType::eImageFormatListCreateInfo || list->pNext != nullptr) {
			return {};
		}
		view_formats.assign(list->pViewFormats, list->pViewFormats + list->viewFormatCount);
	}
	if (info.sharingMode != vk::SharingMode::eExclusive) {
		return {};
	}
	const uint64_t fields[] = {static_cast<uint64_t>(static_cast<VkImageCreateFlags>(info.flags)),
	                           static_cast<uint64_t>(info.imageType),
	                           static_cast<uint64_t>(info.format),
	                           info.extent.width,
	                           info.extent.height,
	                           info.extent.depth,
	                           info.mipLevels,
	                           info.arrayLayers,
	                           static_cast<uint64_t>(info.samples),
	                           static_cast<uint64_t>(info.tiling),
	                           static_cast<uint64_t>(static_cast<VkImageUsageFlags>(info.usage))};
	std::string key(reinterpret_cast<const char*>(fields), sizeof(fields));
	key.append(reinterpret_cast<const char*>(view_formats.data()),
	           view_formats.size() * sizeof(vk::Format));
	return key;
}

// Frees pooled images older than `age`, or all of them. Call with the pool locked.
void TrimImagePool(VmaAllocator allocator, ImagePool& pool, std::chrono::seconds age, bool all) {
	const auto now = std::chrono::steady_clock::now();
	for (auto it = pool.images.begin(); it != pool.images.end();) {
		auto& list = it->second;
		std::erase_if(list, [&](const PooledImage& entry) {
			if (!all && now - entry.freed < age) {
				return false;
			}
			ForgetSystemMemoryImage(entry.allocation);
			vmaDestroyImage(allocator, entry.image, entry.allocation);
			pool.bytes -= entry.size;
			(all ? pool.flushed : pool.expired)++;
			return true;
		});
		it = list.empty() ? pool.images.erase(it) : std::next(it);
	}
}

// Frees the image pooled longest ago. Call with the pool locked and not empty.
void FreeOldestPooled(VmaAllocator allocator, ImagePool& pool) {
	auto oldest = pool.images.begin();
	for (auto it = pool.images.begin(); it != pool.images.end(); ++it) {
		if (it->second.front().freed < oldest->second.front().freed) {
			oldest = it;
		}
	}
	const auto entry = oldest->second.front();
	oldest->second.erase(oldest->second.begin());
	if (oldest->second.empty()) {
		pool.images.erase(oldest);
	}
	ForgetSystemMemoryImage(entry.allocation);
	vmaDestroyImage(allocator, entry.image, entry.allocation);
	pool.bytes -= entry.size;
}

} // namespace

bool GraphicContext::RequiresVideoMemory() const {
	return RequireVideoMemoryEnabled() && physical_device_properties.deviceType ==
	                                          vk::PhysicalDeviceType::eDiscreteGpu;
}

bool GraphicContext::IsInSystemMemory(VmaAllocation allocation) const {
	if (physical_device_properties.deviceType != vk::PhysicalDeviceType::eDiscreteGpu) {
		return false;
	}
	VkMemoryPropertyFlags flags = 0;
	vmaGetAllocationMemoryProperties(allocator, allocation, &flags);
	return (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) == 0;
}

void GraphicContext::NoteDeviceBuffer(VmaAllocation allocation, uint64_t size) const {
	if (IsInSystemMemory(allocation)) {
		auto& use = GetSystemMemoryUse();
		use.buffers.fetch_add(1, std::memory_order_relaxed);
		use.buffer_bytes.fetch_add(size, std::memory_order_relaxed);
	}
}

bool GraphicContext::CreateImage(const vk::ImageCreateInfo& image_info, VulkanImage& image,
                                 bool reusable, bool clears_recycled) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image != nullptr || image.allocation != nullptr);

	const auto fill = [&] {
		image.format     = image_info.format;
		image.image_type = image_info.imageType;
		image.extent     = image_info.extent;
		image.layers     = image_info.arrayLayers;
		image.mip_levels = image_info.mipLevels;
		image.samples    = static_cast<uint32_t>(image_info.samples);
		image.usage      = image_info.usage;
		image.flags      = image_info.flags;
		// A reused image keeps its old texels: UNDEFINED drops only the layout, not the bytes.
		image.state      = {.layout = image_info.initialLayout};
		image.subresource_states.clear();
		image.recycled = false;
	};

	// Only images whose every texel is written first are pooled (both ways): a new allocation
	// reads as zeros, a reused one as another image's leftovers. Render targets and depth that
	// started from that memory showed the old image's pixels, and the culling built on them made
	// objects vanish for a frame.
	// The exception is a caller that clears what it recycles (KYTY_TARGET_POOL).
	const bool poolable = (ImagePoolEnabled() && reusable) ||
	                      (TargetPoolEnabled() && clears_recycled && IsLargeImage(image_info));
	const auto key = poolable ? ImagePoolKey(image_info) : std::string {};
	if (!key.empty()) {
		auto&            pool = GetImagePool();
		std::scoped_lock lock(pool.mutex);
		if (const auto it = pool.images.find(key); it != pool.images.end()) {
			auto entry = it->second.back();
			it->second.pop_back();
			if (it->second.empty()) {
				pool.images.erase(it);
			}
			pool.bytes -= entry.size;
			pool.hits++;
			image.image      = entry.image;
			image.allocation = entry.allocation;
			if (PoolKeepEnabled()) {
				m_pool_keys[image.allocation] = key;
			} else {
				pool.destroyed++;
			}
			fill();
			image.recycled = !reusable;
			return true;
		}
		pool.misses++;
		pool.known_misses += pool.shapes.contains(key) ? 1u : 0u;
	}

	VmaAllocationCreateInfo alloc_info {};
	alloc_info.flags = VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
	alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	// Per title: large images get their own device memory, so freeing one returns it at once.
	// Sub-allocated, the freed render targets of The Last of Us Part I left 256 MiB blocks
	// partly used (12.3 GiB of blocks for 5 GiB of allocations) until no new image fit. Stays
	// within three quarters of the device's allocation-count limit.
	if (const auto texels = Config::DedicatedImageTexels(); texels != 0u) {
		const uint64_t size = uint64_t {image_info.extent.width} * image_info.extent.height *
		                      image_info.extent.depth * image_info.arrayLayers;
		if (size >= texels) {
			VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
			vmaGetHeapBudgets(allocator, budgets);
			uint64_t count = 0;
			for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
				count += budgets[heap].statistics.blockCount;
			}
			const uint64_t limit = physical_device_properties.limits.maxMemoryAllocationCount;
			if (count < limit / 4u * 3u) {
				alloc_info.flags |= VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
			}
		}
	}

	const bool require_video_memory = RequiresVideoMemory();
	if (require_video_memory) {
		alloc_info.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	}

	KYTY_HOST_SCOPE("img.allocate");
	const bool trace       = ::Common::FreezeTrace::Enabled();
	const auto trace_start = trace ? std::chrono::steady_clock::now()
	                               : std::chrono::steady_clock::time_point {};
	vk::Image::CType native_image = VK_NULL_HANDLE;
	auto              result       = static_cast<vk::Result>(
	    vmaCreateImage(allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
	                   &alloc_info, &native_image, &image.allocation, nullptr));
	if (trace) {
		const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                    std::chrono::steady_clock::now() - trace_start)
		                    .count();
		if (ns >= 1000000) {
			// Width, height and format, 16 bits each.
			::Common::FreezeTrace::NoteEvent(
			    "new-image", static_cast<uint64_t>(ns), 0,
			    (uint64_t {image_info.extent.width} << 32u) | (uint64_t {image_info.extent.height} << 16u) |
			        (static_cast<uint64_t>(image_info.format) & 0xffffu));
		}
	}
	const bool refused = require_video_memory && result != vk::Result::eSuccess;
	// Oldest first instead of emptying the pool.
	const bool frees_gradually = PoolKeepEnabled() || require_video_memory;
	// Not when the device has no video memory type for the image: freeing cannot help then.
	if (result != vk::Result::eSuccess && result != vk::Result::eErrorFeatureNotPresent &&
	    (ImagePoolEnabled() || TargetPoolEnabled())) {
		// Pooled images hold memory the budget may need.
		auto&            pool = GetImagePool();
		std::scoped_lock lock(pool.mutex);
		KYTY_HOST_SCOPE("img.pool-flush");
		// The oldest first, 64 MiB at a time; freeing part of a shared block may not help.
		while (frees_gradually && result != vk::Result::eSuccess && !pool.images.empty()) {
			constexpr uint64_t step   = uint64_t {64} << 20u;
			const auto         before = pool.bytes;
			while (!pool.images.empty() && before - pool.bytes < step) {
				FreeOldestPooled(allocator, pool);
				pool.flushed++;
			}
			native_image = VK_NULL_HANDLE;
			result       = static_cast<vk::Result>(vmaCreateImage(
                allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
                &alloc_info, &native_image, &image.allocation, nullptr));
		}
		if (!frees_gradually && pool.bytes != 0) {
			TrimImagePool(allocator, pool, std::chrono::seconds(0), true);
			native_image = VK_NULL_HANDLE;
			result       = static_cast<vk::Result>(vmaCreateImage(
                allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
                &alloc_info, &native_image, &image.allocation, nullptr));
		}
	}
	if (refused) {
		auto& use = GetSystemMemoryUse();
		use.refused.fetch_add(1, std::memory_order_relaxed);
		if (result == vk::Result::eSuccess) {
			use.saved.fetch_add(1, std::memory_order_relaxed);
		} else {
			// Any memory within the budget, as without the switch.
			alloc_info.requiredFlags = 0;
			native_image             = VK_NULL_HANDLE;
			result                   = static_cast<vk::Result>(vmaCreateImage(
                allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
                &alloc_info, &native_image, &image.allocation, nullptr));
		}
	}
	if (result != vk::Result::eSuccess && Config::ImageOverBudgetFallback()) {
		// Per title: past the budget the OS may still place the image (WDDM pages video memory
		// to system memory), which is slower than a full frame but does not end the game.
		static bool logged = false;
		if (!logged) {
			logged = true;
			LOGF("Image allocation past the memory budget (%ux%u format=%d): %s\n",
			     image_info.extent.width, image_info.extent.height,
			     static_cast<int>(image_info.format), vk::to_string(result).c_str());
			LogMemoryBudget();
		}
		alloc_info.flags &= ~VMA_ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
		native_image = VK_NULL_HANDLE;
		result       = static_cast<vk::Result>(vmaCreateImage(
            allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
            &alloc_info, &native_image, &image.allocation, nullptr));
		if (result != vk::Result::eSuccess) {
			// Video memory is full: system memory, where the device allows images there.
			static bool host_logged = false;
			if (!host_logged) {
				host_logged = true;
				LOGF("Image allocation in system memory (%ux%u format=%d): %s\n",
				     image_info.extent.width, image_info.extent.height,
				     static_cast<int>(image_info.format), vk::to_string(result).c_str());
			}
			alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
			native_image     = VK_NULL_HANDLE;
			result           = static_cast<vk::Result>(vmaCreateImage(
                allocator, static_cast<const vk::ImageCreateInfo::NativeType*>(image_info),
                &alloc_info, &native_image, &image.allocation, nullptr));
		}
	}
	image.image = native_image;
	if (result != vk::Result::eSuccess) {
		LogMemoryBudget();
		return false;
	}
	const bool in_system_memory = IsInSystemMemory(image.allocation);
	if (in_system_memory) {
		VmaAllocationInfo placed {};
		vmaGetAllocationInfo(allocator, image.allocation, &placed);
		auto&            use = GetSystemMemoryUse();
		std::scoped_lock lock(use.mutex);
		use.images[image.allocation] = placed.size;
		use.image_bytes += placed.size;
		use.placed++;
		use.placed_bytes += placed.size;
	}
	if (!key.empty() && !(require_video_memory && in_system_memory)) {
		std::scoped_lock lock(GetImagePool().mutex);
		m_pool_keys[image.allocation] = key;
	}

	fill();
	return true;
}

uint64_t GraphicContext::GetPooledImageBytes() const {
	if (!ImagePoolEnabled() && !TargetPoolEnabled()) {
		return 0;
	}
	auto&            pool = GetImagePool();
	std::scoped_lock lock(pool.mutex);
	return pool.bytes;
}

namespace {
std::atomic<uint64_t> g_largest_request {0};
} // namespace

void GraphicContext::NoteLargeRequest(uint64_t bytes) {
	auto seen = g_largest_request.load(std::memory_order_relaxed);
	while (bytes > seen && !g_largest_request.compare_exchange_weak(seen, bytes, std::memory_order_relaxed)) {
	}
}

uint64_t GraphicContext::LargestRequest() {
	return g_largest_request.load(std::memory_order_relaxed);
}

GcLevels GraphicContext::GetGcLevels() const {
	GcLevels levels;
	if (!CanReportMemoryUsage() || allocator == nullptr) {
		return levels;
	}
	const auto usage = GetDeviceMemoryUsage();
	levels.budget    = GetTotalMemoryBudget();
	levels.used      = usage - std::min(usage, GetPooledImageBytes() + SpareMemory::Bytes());
	VmaBudget budgets[VK_MAX_MEMORY_HEAPS] {};
	vmaGetHeapBudgets(allocator, budgets);
	for (uint32_t heap = 0; heap < physical_device_memory_properties.memoryHeapCount; heap++) {
		if (physical_device_memory_properties.memoryHeaps[heap].flags &
		    vk::MemoryHeapFlagBits::eDeviceLocal) {
			const auto& statistics = budgets[heap].statistics;
			levels.slack += statistics.blockBytes -
			                std::min(statistics.blockBytes, statistics.allocationBytes);
		}
	}
	// Room for the largest single request seen (TLOU Part II: 0.4-5 GB).
	constexpr int64_t GiB    = 1024ll * 1024 * 1024;
	constexpr int64_t MiB    = 1024ll * 1024;
	const auto        budget = static_cast<int64_t>(std::min<uint64_t>(levels.budget, INT64_MAX));
	const auto        reserve =
	    std::max<int64_t>(static_cast<int64_t>(std::min<uint64_t>(LargestRequest(), 4ull << 30u)) * 5 / 4,
	                      GiB + GiB / 2);
	const auto critical = std::max<int64_t>(
	    std::min(budget - 2 * std::min<int64_t>(budget, 8 * GiB) / 10, budget - reserve), 3 * GiB);
	// New images fill the blocks' free space first; count on half of it.
	const auto reusable = static_cast<int64_t>(std::min<uint64_t>(levels.slack / 2, 1ull << 30u));
	levels.critical     = static_cast<uint64_t>(critical);
	levels.pressure = static_cast<uint64_t>(std::min(critical - GiB + reusable, critical - 256 * MiB));
	return levels;
}

void GraphicContext::UpdateMemoryRoom() const {
	const bool guards = PoolKeepEnabled() && (ImagePoolEnabled() || TargetPoolEnabled());
	if ((!guards && !SpareMemory::Enabled()) || !CanReportMemoryUsage() || allocator == nullptr) {
		return;
	}
	const auto levels = GetGcLevels();
	const auto room   = levels.pressure - std::min(levels.pressure, levels.used);
	uint64_t   pooled = 0;
	if (guards) {
		// Pooled images are not in levels.used, so the pool may only take what the caches leave.
		// A little always stays: targets that are swapped many times a frame need few images.
		constexpr uint64_t Least = uint64_t {128} << 20u;
		const auto         most  = ImagePoolLimit(*this);
		auto&              pool  = GetImagePool();
		std::scoped_lock   lock(pool.mutex);
		const auto         spares = SpareMemory::Bytes(); // They come out of the same room.
		pool.limit = std::min(most, std::max(room - std::min(room, spares), Least));
		for (uint32_t i = 0; i < 4u && pool.bytes > pool.limit && !pool.images.empty(); i++) {
			FreeOldestPooled(allocator, pool);
			pool.crowded++;
		}
		pooled = pool.bytes;
	}
	SpareMemory::Update(room, room - std::min(room, pooled));
}

bool GraphicContext::FreePooledImages() const {
	const bool released = SpareMemory::Release();
	if (!ImagePoolEnabled() && !TargetPoolEnabled()) {
		return released;
	}
	auto&            pool = GetImagePool();
	std::scoped_lock lock(pool.mutex);
	if (pool.bytes == 0) {
		return released;
	}
	KYTY_HOST_SCOPE("img.pool-flush");
	TrimImagePool(allocator, pool, std::chrono::seconds(0), true);
	return true;
}

bool KeepsFreed(Freed kind) {
	static const uint32_t kinds = [] {
		const char* text = std::getenv("KYTY_KEEP_FREED");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 0u;
	}();
	return (kinds & static_cast<uint32_t>(kind)) != 0;
}

void GraphicContext::DeleteImage(VulkanImage& image) {
	KYTY_PROFILER_FUNCTION();
	EXIT_IF(allocator == nullptr || image.image == nullptr || image.allocation == nullptr);
	if (KeepsFreed(Freed::Images)) {
		image.image      = nullptr;
		image.allocation = nullptr;
		return;
	}

	if (ImagePoolEnabled() || TargetPoolEnabled()) {
		auto&            pool = GetImagePool();
		const auto       limit = ImagePoolLimit(*this);
		std::scoped_lock lock(pool.mutex);
		const auto       key_it = m_pool_keys.find(image.allocation);
		if (key_it != m_pool_keys.end()) {
			VmaAllocationInfo info {};
			vmaGetAllocationInfo(allocator, image.allocation, &info);
			if (pool.shapes.size() < 100000u) {
				pool.shapes.insert(key_it->second);
			}
			pool.images[key_it->second].push_back(
			    {image.image, image.allocation, info.size, std::chrono::steady_clock::now()});
			pool.bytes += info.size;
			m_pool_keys.erase(key_it);
			TrimImagePool(allocator, pool, std::chrono::seconds(10), false);
			const auto most = PoolKeepEnabled() ? std::min(limit, pool.limit) : limit;
			while (pool.bytes > most && !pool.images.empty()) {
				FreeOldestPooled(allocator, pool); // Over the limit.
				pool.crowded++;
			}
			const auto now = std::chrono::steady_clock::now();
			if (now - pool.reported > std::chrono::seconds(10)) {
				pool.reported = now;
				LOGF("ImagePool: %" PRIu64 " reused, %" PRIu64 " allocated, %" PRIu64
				     " MiB pooled of at most %" PRIu64
				     "; allocated though the shape was pooled before %" PRIu64
				     "; destroyed: waited too long %" PRIu64 ", pool full %" PRIu64
				     ", memory needed %" PRIu64 ", not pooled again %" PRIu64 "\n",
				     pool.hits, pool.misses, pool.bytes >> 20u, most >> 20u, pool.known_misses,
				     pool.expired,
				     pool.crowded, pool.flushed, pool.destroyed);
				auto&            use = GetSystemMemoryUse();
				std::scoped_lock use_lock(use.mutex);
				LOGF("ImageMemory: in system memory now %zu images %" PRIu64
				     " MiB (pooled ones included), put there since the start %" PRIu64 " images %" PRIu64
				     " MiB, %" PRIu64 " device buffers %" PRIu64
				     " MiB | video memory full %" PRIu64 " times, enough after freeing pooled images %" PRIu64
				     "\n",
				     use.images.size(), use.image_bytes >> 20u, use.placed, use.placed_bytes >> 20u,
				     use.buffers.load(std::memory_order_relaxed),
				     use.buffer_bytes.load(std::memory_order_relaxed) >> 20u,
				     use.refused.load(std::memory_order_relaxed),
				     use.saved.load(std::memory_order_relaxed));
			}
			image.image      = nullptr;
			image.allocation = nullptr;
			return;
		}
	}
	ForgetSystemMemoryImage(image.allocation);
	vmaDestroyImage(allocator, image.image, image.allocation);
	image.image      = nullptr;
	image.allocation = nullptr;
}

} // namespace Libs::Graphics
