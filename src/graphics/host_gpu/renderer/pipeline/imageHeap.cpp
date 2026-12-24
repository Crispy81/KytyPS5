#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"

#include "common/hostProfile.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "common/profiler.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/render.h"

#include <cstdlib>
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "kernel/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <cinttypes>
#include <iterator>
#include <xxhash.h>
#include <fmt/format.h>

namespace Libs::Graphics {
namespace {

namespace IR = ShaderRecompiler::IR;

// Smaller tables leave after one idle frame, larger ones after LargeTableIdleFrames.
constexpr uint64_t MinTableBytes        = 64ull * 1024ull;
constexpr uint32_t LargeTableIdleFrames = 32;
constexpr uint32_t ElementMask          = (1u << IR::ImageHeapKindShift) - 1u;

template <typename Pred, typename Fn>
void ForEachRun(size_t begin, size_t end, Pred&& pred, Fn&& fn) {
	while (begin < end) {
		if (!pred(begin)) {
			++begin;
			continue;
		}
		auto run = begin + 1u;
		while (run < end && pred(run)) ++run;
		fn(begin, run);
		begin = run;
	}
}

// Grows [begin, end) to cover [first, last).
void Widen(size_t& begin, size_t& end, size_t first, size_t last) {
	const bool empty = begin == end;
	begin            = empty ? first : std::min(begin, first);
	end              = empty ? last : std::max(end, last);
}

// Probes at first + k * step whose first dword lies within a table of size bytes.
uint64_t Probes(uint64_t size, uint64_t first, uint64_t step) {
	return size >= first + 4u ? (size - first - 4u) / step + 1u : 0u;
}

uint64_t Hash(const IR::DescriptorValue& value) {
	return XXH3_64bits(value.dwords.data(), sizeof(value.dwords));
}

// Tables grow a little on most frames, so their slot words get room to double.
std::unique_ptr<Buffer> SlotBuffer(RenderContext& context, uint64_t size) {
	return std::make_unique<Buffer>(
	    context.GetGraphics(), context.GetCommandScheduler(), MemoryUsage::DeviceLocal, 0,
	    vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer |
	        vk::BufferUsageFlagBits::eShaderDeviceAddress,
	    std::bit_ceil(size + 4u));
}

// Guest bytes of a table that its tracker pages [begin, end) cover.
std::pair<uint64_t, uint64_t> PageRange(uint64_t base, uint64_t size, size_t begin, size_t end) {
	const auto origin = Common::AlignDown(base, TRACKER_PAGE_SIZE);
	return {std::max(base, origin + begin * TRACKER_PAGE_SIZE),
	        std::min(base + size, origin + end * TRACKER_PAGE_SIZE)};
}

} // namespace

size_t ImageHeap::KeyHash::operator()(const Key& key) const noexcept {
	const auto binding = (static_cast<uint32_t>(key.dimension) << 2u) | (uint32_t(key.r128) << 1u) | uint32_t(key.depth_view);
	return XXH3_64bits_withSeed(key.value.dwords.data(), sizeof(key.value.dwords), binding);
}

ImageHeap::ImageHeap(RenderContext& context, PageManager& page_manager)
    : m_context(context), m_page_manager(page_manager) {
	if (const char* text = std::getenv("KYTY_HELD_FILTER");
	    text != nullptr && *text != '\0' && *text != '0') {
		m_held_filter          = true;
		Image::heap_extent_log = true;
	}
	auto& graphics = context.GetGraphics();
	vk::PhysicalDeviceVulkan12Properties limits {};
	vk::PhysicalDeviceProperties2        properties {};
	properties.pNext = &limits;
	graphics.physical_device.getProperties2(&properties);
	EXIT_NOT_IMPLEMENTED(std::min({limits.maxDescriptorSetUpdateAfterBindSampledImages,
	                               limits.maxPerStageDescriptorUpdateAfterBindSampledImages,
	                               limits.maxPerStageUpdateAfterBindResources}) <
	                     IR::ImageHeapCapacity);

	const vk::DescriptorBindingFlags binding_flags =
	    vk::DescriptorBindingFlagBits::ePartiallyBound |
	    vk::DescriptorBindingFlagBits::eUpdateAfterBind |
	    vk::DescriptorBindingFlagBits::eUpdateUnusedWhilePending;
	vk::DescriptorSetLayoutBindingFlagsCreateInfo flags_info {};
	flags_info.bindingCount  = 1;
	flags_info.pBindingFlags = &binding_flags;
	const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eSampledImage,
	                                              IR::ImageHeapCapacity,
	                                              vk::ShaderStageFlagBits::eAll, nullptr};
	vk::DescriptorSetLayoutCreateInfo layout_info {};
	layout_info.pNext        = &flags_info;
	layout_info.flags        = vk::DescriptorSetLayoutCreateFlagBits::eUpdateAfterBindPool;
	layout_info.bindingCount = 1;
	layout_info.pBindings    = &binding;
	EXIT_IF(graphics.device.createDescriptorSetLayout(&layout_info, nullptr, &m_layout) !=
	        vk::Result::eSuccess);
	const vk::DescriptorPoolSize pool_size {vk::DescriptorType::eSampledImage,
	                                        IR::ImageHeapCapacity};
	vk::DescriptorPoolCreateInfo pool_info {};
	pool_info.flags         = vk::DescriptorPoolCreateFlagBits::eUpdateAfterBind;
	pool_info.maxSets       = 1;
	pool_info.poolSizeCount = 1;
	pool_info.pPoolSizes    = &pool_size;
	EXIT_IF(graphics.device.createDescriptorPool(&pool_info, nullptr, &m_pool) !=
	        vk::Result::eSuccess);
	vk::DescriptorSetAllocateInfo allocate {};
	allocate.descriptorPool     = m_pool;
	allocate.descriptorSetCount = 1;
	allocate.pSetLayouts        = &m_layout;
	EXIT_IF(graphics.device.allocateDescriptorSets(&allocate, &m_set) != vk::Result::eSuccess);
	graphics.image_heap_layout = m_layout;
	// Slot word 0 selects element 0, which stays a null image.
	m_elements.emplace_back();
	m_writes.push_back({0u, {nullptr, nullptr, vk::ImageLayout::eShaderReadOnlyOptimal}});
	WriteDescriptors();
}

ImageHeap::~ImageHeap() {
	for (const auto& memory: m_memories) Unwatch(*memory);
	auto& graphics             = m_context.GetGraphics();
	graphics.image_heap_layout = nullptr;
	graphics.device.destroyDescriptorPool(m_pool, nullptr);
	graphics.device.destroyDescriptorSetLayout(m_layout, nullptr);
}

bool ImageHeap::Acquire(const IR::ImageHeapRequest& request, IR::ImageHeapView& result) {
	KYTY_HOST_SCOPE("heap.acquire");
	KYTY_PROFILER_FUNCTION();
	const auto size = request.size & ~uint64_t {3};
	if (request.count == 0u || request.step == 0u ||
	    ((request.base | request.first | request.step) & 3u) != 0u) {
		return false;
	}
	if (m_revive.load(std::memory_order_acquire)) Revive();
	auto memory = std::ranges::find_if(
	    m_memories, [&](const auto& candidate) { return candidate->base == request.base; });
	// A table follows its descriptor's size, as the first program of a draw acquires it.
	if (memory == m_memories.end() || ((*memory)->size != size && (*memory)->draw != m_draw)) {
		if (!m_context.IsMapped(request.base, size)) {
			if (TextureCacheTraceActive()) {
				LOGF("TraceHeap acquire base=0x%" PRIx64 " size=0x%" PRIx64 " unmapped\n", request.base, size);
			}
			return false;
		}
		const bool known = memory != m_memories.end();
		if (memory == m_memories.end()) {
			// The guest republishes tables at new bases; a copy that idled a frame moves there,
			// unless it buried words, which a new table resolves.
			memory = std::ranges::find_if(m_memories, [&](const auto& candidate) {
				return candidate->size == size && candidate->idle != 0u &&
				       candidate->draw <= m_suspend_draw && candidate->dead.empty();
			});
		}
		if (memory == m_memories.end()) {
			std::scoped_lock lock {m_mutex};
			memory = m_memories.insert(m_memories.end(), std::make_unique<Memory>());
		}
		if (TextureCacheTraceActive()) {
			LOGF("TraceHeap acquire base=0x%" PRIx64 " size=0x%" PRIx64 " %s tables=%zu\n",
			     request.base, size,
			     known ? "resized"
			     : (*memory)->words.empty() ? "new"
			                                : "moved",
			     m_memories.size());
		}
		Resize(**memory, request.base, size);
	}
	// A draw refreshes a table and a view takes its changes once, so all programs of the draw see
	// one snapshot and one set of kinds.
	if ((*memory)->draw != m_draw) {
		if (!Refresh(**memory)) {
			if (TextureCacheTraceActive()) {
				LOGF("TraceHeap acquire base=0x%" PRIx64 " refresh failed\n", request.base);
			}
			return false;
		}
		(*memory)->draw = m_draw;
	}
	const auto root   = IR::ImageHeapResource(*request.root, 0u);
	auto&      views  = (*memory)->views;
	const auto bytes  = (*memory)->size;
	const auto probes = Probes(size, request.first, request.step);
	const auto limit  = request.count < probes ? request.count : UINT64_MAX;
	// Slots are indexed by table dword, so unbounded requests share the view of their lattice.
	const auto first = limit == UINT64_MAX ? request.first % request.step : request.first;
	auto       view  = std::ranges::find_if(views, [&](const auto& candidate) {
		return candidate->step == request.step && candidate->first == first &&
		       candidate->limit == limit && candidate->root == root;
	});
	if (view == views.end()) {
		const auto count   = std::min(limit, Probes(bytes, first, request.step));
		auto       created = std::make_unique<View>(View {.memory  = **memory,
		                                                  .step    = request.step,
		                                                  .first   = first,
		                                                  .count   = count,
		                                                  .limit   = limit,
		                                                  .root    = root});
		created->slots.resize(bytes / 4u + 1u);
		created->buffer = SlotBuffer(m_context, bytes);
		UpdateProbes(*created, 0u, bytes);
		// Unbounded tables (KYTY_IMAGE_TABLE_ROWS) take a fixed row count: log how many rows hold
		// a texture and the last one, which is where the guest's table really ends.
		static std::atomic<uint32_t> view_lines {0};
		if (Config::UnboundedImageTableRows() != 0u &&
		    created->count == Config::UnboundedImageTableRows() &&
		    view_lines.fetch_add(1u, std::memory_order_relaxed) < 64u) {
			uint64_t valid = 0, last = 0;
			for (uint64_t probe = 0; probe < created->count; ++probe) {
				const auto slot = (first + probe * request.step) / 4u;
				if (slot < created->slots.size() && created->slots[slot] != 0u) {
					++valid;
					last = probe;
				}
			}
			LOGF("ImageHeap: view base=0x%" PRIx64 " bytes=0x%" PRIx64 " step=%" PRIu64
			     " rows=%" PRIu64 " textures=%" PRIu64 " last=%" PRIu64 " tables=%zu\n",
			     request.base, bytes, request.step, created->count, valid, last, m_memories.size());
		}
		// The first upload also clears the slots no probe selects.
		created->dirty_begin = 0;
		created->dirty_end   = created->slots.size();
		view = views.insert(views.end(), std::move(created));
	} else {
		// Empty after the first acquire in a draw, since the table refreshes once per draw.
		UpdateProbes(**view, (*view)->changed_begin, (*view)->changed_end);
		(*view)->changed_begin = (*view)->changed_end = 0;
	}
	if (std::ranges::find(m_active, view->get()) == m_active.end()) m_active.push_back(view->get());
	const auto& selected = **view;
	result = {.slots      = selected.buffer->BufferDeviceAddress(),
	          .slot_count = static_cast<uint32_t>(selected.slots.size() - 1u),
	          .kinds      = selected.kinds};
	return true;
}

bool ImageHeap::Refresh(Memory& memory) {
	// GPU writes leave no fault; reading the table downloads them.
	const bool gpu_dirty = m_context.GetBufferCache().HasGpuDirtyBytes(memory.base, memory.size);
	const auto pages     = memory.dirty_pages.size();
	m_runs.clear();
	{
		std::scoped_lock lock {m_mutex};
		// Watch before reading, so a write during the read faults the page again.
		ForEachRun(
		    0, pages, [&](size_t page) { return memory.dirty_pages[page] != 0u; },
		    [&](size_t begin, size_t end) {
			    std::fill(memory.dirty_pages.begin() + begin, memory.dirty_pages.begin() + end,
			              uint8_t {0});
			    Watch<true>(memory, begin, end);
			    m_runs.emplace_back(begin, end);
		    });
	}
	if (gpu_dirty) m_runs.assign(1u, {0u, pages});
	for (size_t run = 0; run < m_runs.size(); ++run) {
		const auto [address, end] = PageRange(memory.base, memory.size, m_runs[run].first,
		                                      m_runs[run].second);
		m_scratch.resize((end - address) / 4u);
		if (!LibKernel::Memory::TryReadBufferBacking(address, m_scratch.data(), end - address,
		                                             "image-heap")) {
			std::scoped_lock lock {m_mutex};
			for (; run < m_runs.size(); ++run) {
				MarkDirty(memory, m_runs[run].first, m_runs[run].second);
			}
			return false;
		}
		const auto words = std::span(memory.words).subspan((address - memory.base) / 4u,
		                                                   m_scratch.size());
		size_t     first = 0;
		size_t     last  = words.size();
		while (first < last && words[first] == m_scratch[first]) ++first;
		while (first < last && words[last - 1u] == m_scratch[last - 1u]) --last;
		if (first == last) continue;
		if (TextureCacheTraceActive()) {
			LOGF("TraceHeap refresh base=0x%" PRIx64 " words %zu..%zu changed%s\n", memory.base,
			     static_cast<size_t>((address - memory.base) / 4u + first),
			     static_cast<size_t>((address - memory.base) / 4u + last), gpu_dirty ? " (gpu)" : "");
		}
		// KYTY_HEAP_CHANGES=1 logs each descriptor the guest rewrites (32-byte aligned).
		static const bool log_changes = [] {
			const char* text = std::getenv("KYTY_HEAP_CHANGES");
			return text != nullptr && *text != '0';
		}();
		static std::atomic<uint32_t> change_lines {0};
		if (log_changes && change_lines.load(std::memory_order_relaxed) < 200000u) {
			const auto origin = (address - memory.base) / 4u;
			for (size_t word = (origin + first) & ~size_t {7}; word < origin + last; word += 8u) {
				if (word < origin || word + 8u > origin + words.size()) continue;
				const auto at = word - origin;
				if (std::equal(m_scratch.begin() + at, m_scratch.begin() + at + 8u, words.begin() + at)) {
					continue;
				}
				ShaderTextureResource before {};
				ShaderTextureResource after {};
				std::copy_n(words.begin() + at, 8u, before.fields);
				std::copy_n(m_scratch.begin() + at, 8u, after.fields);
				change_lines.fetch_add(1u, std::memory_order_relaxed);
				LOGF("HeapChange draw=%" PRIu64 " base=0x%" PRIx64 " slot=%zu 0x%" PRIx64 " %ux%u f%u -> 0x%" PRIx64
				     " %ux%u f%u w5=%08x\n",
				     m_draw, memory.base, static_cast<size_t>(word), before.Base40(), before.Width5() + 1u,
				     before.Height5() + 1u, static_cast<uint32_t>(before.Format()), after.Base40(),
				     after.Width5() + 1u, after.Height5() + 1u, static_cast<uint32_t>(after.Format()),
				     after.fields[5]);
			}
		}
		std::copy(m_scratch.begin() + first, m_scratch.begin() + last, words.begin() + first);
		const auto offset = address - memory.base;
		for (auto& view: memory.views) {
			Widen(view->changed_begin, view->changed_end, offset + first * 4u, offset + last * 4u);
		}
	}
	return true;
}

void ImageHeap::MarkDirty(Memory& memory, size_t begin, size_t end) {
	ForEachRun(
	    begin, end, [&](size_t page) { return memory.dirty_pages[page] == 0u; },
	    [&](size_t first, size_t last) {
		    std::fill(memory.dirty_pages.begin() + first, memory.dirty_pages.begin() + last,
		              uint8_t {1});
		    Watch<false>(memory, first, last);
	    });
}

template <bool track>
void ImageHeap::Watch(const Memory& memory, size_t begin, size_t end) {
	const auto [address, limit] = PageRange(memory.base, memory.size, begin, end);
	m_page_manager.UpdatePageWatchers<track>(address, limit - address);
}

void ImageHeap::Unwatch(const Memory& memory) {
	ForEachRun(
	    0, memory.dirty_pages.size(), [&](size_t page) { return memory.dirty_pages[page] == 0u; },
	    [&](size_t begin, size_t end) { Watch<false>(memory, begin, end); });
}

void ImageHeap::InvalidateMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_mutex};
	for (auto& memory: m_memories) {
		// Watches cover whole pages, so a write next to the table must unwatch its page too.
		const auto origin = Common::AlignDown(memory->base, TRACKER_PAGE_SIZE);
		const auto begin  = std::max(address, origin);
		const auto end    = std::min(address + size,
		                             origin + memory->dirty_pages.size() * TRACKER_PAGE_SIZE);
		if (begin >= end) continue;
		MarkDirty(*memory, (begin - origin) / TRACKER_PAGE_SIZE,
		          (end - 1u - origin) / TRACKER_PAGE_SIZE + 1u);
	}
}

void ImageHeap::UpdateProbes(View& view, uint64_t begin, uint64_t end) {
	// A probe reads its descriptor from first + probe * step.
	const uint64_t bytes = view.root.r128 ? 16u : 32u;
	auto probe = begin < view.first + bytes ? 0u : (begin - view.first - bytes) / view.step + 1u;
	for (; probe < view.count && view.first + probe * view.step < end; ++probe) {
		UpdateProbe(view, probe);
	}
}

void ImageHeap::UpdateProbe(View& view, uint64_t probe) {
	const auto& words   = view.memory.words;
	const auto  offset  = static_cast<uint32_t>((view.first + probe * view.step) / 4u);
	Key         key {.value = {.dword_count = 8u}, .dimension = view.root.dimension, .r128 = view.root.r128};
	std::copy_n(words.begin() + offset,
	            std::min<size_t>(key.r128 ? 4u : 8u, words.size() - offset),
	            key.value.dwords.begin());
	// A buried word stays null in every view until its descriptor changes.
	auto& dead = view.memory.dead;
	if (const auto found = dead.find(offset); found != dead.end()) {
		if (found->second.hash == Hash(key.value)) {
			if (TextureCacheTraceActive()) {
				LOGF("TraceHeap probe base=0x%" PRIx64 " slot=%u buried\n", view.memory.base, offset);
			}
			Assign(view, offset, 0u);
			return;
		}
		dead.erase(found);
	}
	const auto kind = IR::ImageHeapKind(view.root, key.value);
	if (!key.r128) {
		const auto texture = DecodeNativeDescriptor<ShaderTextureResource>(key.value);
		static std::atomic<uint32_t> logged {0};
		if (texture.MipStatsCntEn() && logged.fetch_add(1u, std::memory_order_relaxed) < 64u) {
			LOGF("ImageHeap: mip stats texture slot=%u id=%u image=0x%" PRIx64 " %ux%u fmt=%u\n",
			     offset, static_cast<uint32_t>(texture.MipStatsCntId()), texture.Base40(),
			     texture.Width5() + 1u, texture.Height5() + 1u,
			     static_cast<uint32_t>(texture.Format()));
		}
	}
	if (TextureCacheTraceActive()) {
		const auto texture = DecodeNativeDescriptor<ShaderTextureResource>(key.value);
		LOGF("TraceHeap probe base=0x%" PRIx64 " slot=%u kind=%u image=0x%" PRIx64 " %ux%u fmt=%u\n",
		     view.memory.base, offset, kind, texture.Base40(), texture.Width5() + 1u,
		     texture.Height5() + 1u, static_cast<uint32_t>(texture.Format()));
	}
	if (kind == 0u) {
		Assign(view, offset, 0u);
		return;
	}
	const auto format = DecodeNativeDescriptor<ShaderTextureResource>(key.value).Format();
	key.depth_view = SampledDepthCompareFormat(format, view.root.depth_compare).has_value();
	Assign(view, offset, Intern(view, kind, key));
}

void ImageHeap::Assign(View& view, size_t slot, uint32_t entry) {
	const auto previous = std::exchange(view.slots[slot], entry);
	Release(previous);
	if (previous != entry) Widen(view.dirty_begin, view.dirty_end, slot, slot + 1u);
}

uint32_t ImageHeap::Intern(View& view, uint32_t kind, const Key& key) {
	const auto arm = static_cast<uint32_t>(std::ranges::find(view.kind_keys, kind) -
	                                       view.kind_keys.begin());
	if (arm == view.kind_keys.size()) {
		view.kind_keys.push_back(kind);
		view.kinds.push_back(key.value);
	}
	auto [found, inserted] = m_index.try_emplace(key, 0u);
	if (inserted) {
		found->second = Allocate();
		auto& element = m_elements[found->second];
		element.key   = key;
		element.kind  = kind;
		m_pending.push_back(found->second);
	}
	++m_elements[found->second].refs;
	return arm << IR::ImageHeapKindShift | found->second;
}

void ImageHeap::Release(uint32_t entry) {
	const auto index = entry & ElementMask;
	if (index == 0u || --m_elements[index].refs != 0u) return;
	auto& element = m_elements[index];
	Mark(index, State::Stale);
	auto& textures = m_context.GetTextureCache();
	if (auto* image = textures.m_slot_images.try_get(element.image);
	    image != nullptr && image->serial == element.serial) {
		image->heap_refs.fetch_sub(1u, std::memory_order_relaxed);
		image->tick_accessed_last = textures.m_gc_tick;
		// An image that heaps stop selecting may stop holding its address for another extent.
		if (m_held_filter) m_held_extents.push_back(image->info.data);
	}
	m_released.push_back(index);
}

// A released element leaves once the tick of the upload that unselects it ends, so no list may
// keep its index.
void ImageHeap::Retire() {
	if (m_released.empty()) return;
	const auto released = [&](uint32_t index) { return m_elements[index].refs == 0u; };
	std::erase_if(m_held, [&](const Held& held) { return released(held.index); });
	std::erase_if(m_dcc, released);
	const auto tick = m_context.GetCommandScheduler().CurrentTick();
	for (const auto index: m_released) m_retired.emplace_back(tick, index);
	m_released.clear();
}

// Unlists the element, so its descriptor interns a new one.
void ImageHeap::Mark(uint32_t index, State state) {
	auto& element = m_elements[index];
	element.state = state;
	if (const auto found = m_index.find(element.key);
	    found != m_index.end() && found->second == index) {
		m_index.erase(found);
	}
}

// Calls fn with each selected element of an image in m_changes, sorted by serial; true if any.
template <typename Fn>
bool ImageHeap::ForEachChanged(Fn&& fn) {
	bool found = false;
	for (uint32_t index = 1; !m_changes.empty() && index < m_elements.size(); ++index) {
		const auto& element = m_elements[index];
		if (element.refs != 0u && element.image &&
		    std::ranges::binary_search(m_changes, element.serial, {}, &Image::HeapChange::serial)) {
			fn(index);
			found = true;
		}
	}
	return found;
}

// Moves the slots of every view off marked elements; pending draws keep reading those.
void ImageHeap::Repoint() {
	for (const auto& memory: m_memories) {
		for (const auto& view: memory->views) {
			for (uint64_t probe = 0; probe < view->count; ++probe) {
				const auto  slot    = (view->first + probe * view->step) / 4u;
				const auto& element = m_elements[view->slots[slot] & ElementMask];
				if (element.state != State::Live && TextureCacheTraceActive()) {
					LOGF("TraceHeap repoint base=0x%" PRIx64 " slot=%" PRIu64 " element=%u %s\n",
					     memory->base, static_cast<uint64_t>(slot), view->slots[slot] & ElementMask,
					     element.state == State::Buried ? "buried" : "stale");
				}
				if (element.state == State::Buried) {
					const auto freed = m_burying.find(view->slots[slot] & ElementMask);
					const auto data  = freed != m_burying.end() ? freed->second : GuestRange {};
					static std::atomic<uint32_t> logged {0};
					if (logged.fetch_add(1u, std::memory_order_relaxed) < 64u) {
						LOGF("ImageHeap: bury base=0x%" PRIx64 " slot=%" PRIu64 " texture=0x%" PRIx64
						     " size=0x%" PRIx64 "\n",
						     memory->base, static_cast<uint64_t>(slot), data.address, data.size);
					}
					memory->dead[slot] = {Hash(element.key.value), data};
					Assign(*view, slot, 0u);
				} else if (element.state == State::Stale) {
					const auto key = element.key; // Intern may grow m_elements.
					Assign(*view, slot, Intern(*view, element.kind, key));
				}
			}
		}
	}
}

void ImageHeap::TakeChanges() {
	m_changes.clear();
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::swap(m_changes, Image::heap_changes);
	}
	std::ranges::sort(m_changes, {}, &Image::HeapChange::serial);
	const auto [first, last] = std::ranges::unique(m_changes, {}, &Image::HeapChange::serial);
	m_changes.erase(first, last);
}

// The registered, unassociated image a change came from, if it still is one.
ImageId ImageHeap::CurrentImage(const Image::HeapChange& change) {
	auto&            textures = m_context.GetTextureCache();
	std::scoped_lock lock {textures.m_lock};
	ImageId          current;
	textures.ForEachImageWithAddress(change.data.address, [&](ImageId id, const Image& image) {
		if (image.serial == change.serial && !image.depth_id) current = id;
	});
	return current;
}

uint32_t ImageHeap::Allocate() {
	auto& scheduler = m_context.GetCommandScheduler();
	while (!m_retired.empty() && scheduler.IsFree(m_retired.front().first)) {
		m_free.push_back(m_retired.front().second);
		m_retired.pop_front();
	}
	if (m_free.empty()) {
		if (m_elements.size() == IR::ImageHeapCapacity) {
			EXIT("image heaps exceed %u resident images\n", IR::ImageHeapCapacity);
		}
		m_elements.emplace_back();
		return static_cast<uint32_t>(m_elements.size() - 1u);
	}
	const auto index = m_free.back();
	m_free.pop_back();
	m_elements[index] = {};
	return index;
}

void ImageHeap::Resize(Memory& memory, uint64_t base, uint64_t size) {
	{
		std::scoped_lock lock {m_mutex};
		Unwatch(memory);
		memory.base = base;
		memory.size = size;
		// The next refresh rereads the whole table.
		memory.dirty_pages.assign((Common::AlignUp(base + size, TRACKER_PAGE_SIZE) -
		                           Common::AlignDown(base, TRACKER_PAGE_SIZE)) /
		                              TRACKER_PAGE_SIZE,
		                          uint8_t {1});
	}
	memory.words.resize(size / 4u);
	std::erase_if(memory.dead, [&](const auto& word) { return word.first >= size / 4u; });
	auto& scheduler = m_context.GetCommandScheduler();
	for (auto& view: memory.views) {
		const auto count = std::min(view->limit, Probes(size, view->first, view->step));
		for (auto probe = count; probe < view->count; ++probe) {
			Assign(*view, (view->first + probe * view->step) / 4u, 0u);
		}
		view->count       = count;
		const auto slots  = view->slots.size();
		view->slots.resize(size / 4u + 1u);
		view->dirty_end   = std::min(view->dirty_end, view->slots.size());
		view->dirty_begin = std::min(view->dirty_begin, view->dirty_end);
		if (view->slots.size() * sizeof(uint32_t) > view->buffer->Size()) {
			if (scheduler.Active()) {
				scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
			}
			view->buffer = SlotBuffer(m_context, size);
			Widen(view->dirty_begin, view->dirty_end, 0u, view->slots.size());
		} else if (slots < view->slots.size()) {
			// Device words past the old end may hold stale slots.
			Widen(view->dirty_begin, view->dirty_end, slots, view->slots.size());
		}
	}
}

void ImageHeap::Rebind(RenderExecutor& executor) {
	KYTY_HOST_SCOPE("heap.rebind");
	KYTY_PROFILER_FUNCTION();
	auto& textures = m_context.GetTextureCache();
	// A changed image refreshes; one that changed identity needs new elements.
	TakeChanges();
	std::erase_if(m_changes, [&](const Image::HeapChange& change) {
		const auto id = CurrentImage(change);
		if (id) {
			textures.UpdateImage(id);
			const auto& image = textures.m_slot_images[id];
			if (const auto stencil = textures.FindStencilPlane(image, image.info.stencil)) {
				textures.UpdateImage(stencil);
			}
			m_away.emplace_back(change.serial, id);
		}
		return static_cast<bool>(id);
	});
	bool stale = ForEachChanged([&](uint32_t index) {
		if (TextureCacheTraceActive()) {
			LOGF("TraceHeap element=%u image changed\n", index);
		}
		Mark(index, State::Stale);
	});
	const auto resolve = [&](const Element& element) {
		const auto& key = element.key;
		const auto resource = IR::ImageHeapResource(
		    {.dimension = key.dimension, .depth_compare = key.depth_view, .r128 = key.r128}, element.kind);
		return executor.ResolveTexture(resource, element.key.value);
	};
	// A listed element whose descriptor resolves to another image is stale; true once it leaves
	// the list. A held element whose texture is unmapped stays null.
	const auto retry = [&](uint32_t index) {
		const auto& element = m_elements[index];
		if (element.state != State::Live) return true;
		const auto binding = resolve(element);
		if (binding.image_id == element.image &&
		    (!element.image || textures.m_slot_images[element.image].serial == element.serial)) {
			return !element.image && binding.desc.info.data.Empty();
		}
		Mark(index, State::Stale);
		stale = true;
		return true;
	};
	// Discovery applies the color metadata clears written since the last draw. Unless their
	// metadata may have changed or an image was created since the last pass, a pass finds the
	// same images and no clears (KYTY_DCC_GATE=0 retries on every draw).
	static const bool dcc_gate = [] {
		const char* text = std::getenv("KYTY_DCC_GATE");
		return text == nullptr || *text != '0';
	}();
	const std::pair<uint64_t, uint64_t> dcc_state {
	    m_context.GetBufferCache().WatchedColorMetadataGeneration(),
	    Image::serials.load(std::memory_order_relaxed)};
	if (!dcc_gate || stale || dcc_state != m_dcc_gate) {
		m_dcc_gate = dcc_state;
		std::erase_if(m_dcc, retry);
	}
	// Held elements retry once an image is created, such as a render target of their extent.
	// With KYTY_HELD_FILTER, only those whose data an image registration, unregistration or heap
	// release overlapped retry, and all of them once per suspend point.
	if (m_held_filter) {
		{
			std::scoped_lock lock {Image::heap_mutex};
			m_held_extents.insert(m_held_extents.end(), Image::heap_extents.begin(),
			                      Image::heap_extents.end());
			Image::heap_extents.clear();
		}
		if (!m_held.empty() && (m_held_full || !m_held_extents.empty())) {
			const auto overlaps = [&](const GuestRange& data) {
				return std::ranges::any_of(m_held_extents, [&](const GuestRange& extent) {
					return extent.address < data.End() && data.address < extent.End();
				});
			};
			std::erase_if(m_held, [&](const Held& held) {
				return (m_held_full || overlaps(held.data)) && retry(held.index);
			});
		}
		m_held_full = false;
		m_held_extents.clear();
	} else if (const auto serial = Image::serials.load(std::memory_order_relaxed);
	           m_held_serial != serial) {
		m_held_serial = serial;
		std::erase_if(m_held, [&](const Held& held) { return retry(held.index); });
	}
	if (stale) Repoint();
	for (const auto index: m_pending) {
		if (m_elements[index].refs == 0u) continue;
		auto binding = resolve(m_elements[index]);
		if (binding.image_id) {
			auto& image   = textures.GetImage(binding.image_id);
			auto& element = m_elements[index];
			// Pinned before the refresh, so a CPU write after it reports a change.
			image.heap_refs.fetch_add(1u, std::memory_order_relaxed);
			element.image      = binding.image_id;
			element.serial     = image.serial;
			binding.layout     = image.ReadLayout();
			binding.image_view = textures.FindTexture(binding.image_id, binding.desc);
			if (binding.desc.info.metadata.kind == ImageMetadataKind::Dcc) {
				m_dcc.push_back(index);
				m_context.GetBufferCache().WatchColorMetadata(
				    binding.desc.info.metadata.range.address, binding.desc.info.metadata.range.size);
			}
			m_away.emplace_back(image.serial, binding.image_id);
		} else if (!binding.desc.info.data.Empty()) {
			m_held.push_back({index, binding.desc.info.data});
		}
		if (TextureCacheTraceActive()) {
			LOGF("TraceHeap element=%u image=0x%" PRIx64 " id=%u %s\n", index,
			     binding.desc.info.data.address, binding.image_id.index,
			     binding.image_id                     ? "bound"
			     : binding.desc.info.data.Empty() ? "null"
			                                      : "held");
		}
		m_writes.push_back({index, {nullptr, binding.image_view, binding.layout}});
	}
	m_pending.clear();
	WriteDescriptors();
}

void ImageHeap::WriteDescriptors() {
	if (m_writes.empty()) return;
	std::vector<vk::WriteDescriptorSet> writes(m_writes.size());
	for (size_t write = 0; write < m_writes.size(); ++write) {
		writes[write].dstSet          = m_set;
		writes[write].dstArrayElement = m_writes[write].first;
		writes[write].descriptorCount = 1;
		writes[write].descriptorType  = vk::DescriptorType::eSampledImage;
		writes[write].pImageInfo      = &m_writes[write].second;
	}
	m_context.GetGraphics().device.updateDescriptorSets(static_cast<uint32_t>(writes.size()),
	                                                    writes.data(), 0, nullptr);
	m_writes.clear();
}

void ImageHeap::Commit(CommandBuffer& buffer, vk::PipelineBindPoint bind_point,
                       vk::PipelineLayout layout, uint32_t set) {
	KYTY_HOST_SCOPE("heap.commit");
	KYTY_PROFILER_FUNCTION();
	for (auto* view: m_active) {
		if (view->dirty_begin == view->dirty_end) continue;
		const auto slots  = std::span(view->slots).subspan(view->dirty_begin,
		                                                   view->dirty_end - view->dirty_begin);
		auto&      stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		const auto offset = stream.Copy(slots.data(), slots.size_bytes(), sizeof(uint32_t));
		view->buffer->CopyFrom(buffer, stream, offset, view->dirty_begin * sizeof(uint32_t),
		                       slots.size_bytes());
		view->dirty_begin = view->dirty_end = 0;
	}
	m_active.clear();
	Retire();
	// Images that left the read layout since discovery, such as by its own uploads, return to it
	// now, freed ones too; the next discovery still takes their changes.
	{
		std::scoped_lock lock {Image::heap_mutex};
		m_changes.assign(Image::heap_changes.begin(), Image::heap_changes.end());
	}
	std::ranges::sort(m_changes, {}, &Image::HeapChange::serial);
	std::erase_if(m_changes, [&](const Image::HeapChange& change) {
		const auto id = CurrentImage(change);
		if (id) m_away.emplace_back(change.serial, id);
		return static_cast<bool>(id);
	});
	ForEachChanged([&](uint32_t index) {
		m_away.emplace_back(m_elements[index].serial, m_elements[index].image);
	});
	std::ranges::sort(m_away);
	m_away.erase(std::ranges::unique(m_away).begin(), m_away.end());
	// This draw's own bindings own the layouts of its attachments and storage images. An image
	// this draw's discovery freed lives until the tick ends, and its slots still select it.
	auto& textures = m_context.GetTextureCache();
	std::erase_if(m_away, [&](const std::pair<uint64_t, ImageId>& away) {
		auto* image = textures.m_slot_images.try_get(away.second);
		if (image == nullptr || image->serial != away.first ||
		    image->heap_refs.load(std::memory_order_relaxed) == 0u) {
			return true;
		}
		if (image->binding.is_target || image->binding.shader_write ||
		    image->binding.force_general) {
			return false;
		}
		image->Transit(image->ReadLayout(), vk::AccessFlagBits2::eShaderRead, std::nullopt,
		               buffer.Handle());
		return true;
	});
	buffer.Handle().bindDescriptorSets(bind_point, layout, set, 1, &m_set, 0,
	                                   nullptr);
}

void ImageHeap::UnmapMemory(uint64_t address, uint64_t size) {
	// The range's images are freed. Their words stay null, even once it is mapped again, until
	// their descriptors change; other changes wait for discovery.
	TakeChanges();
	const auto other = [&](const Image::HeapChange& change) {
		return !ImageRangeOverlaps(change.data, {address, size});
	};
	{
		std::scoped_lock lock {Image::heap_mutex};
		std::ranges::copy_if(m_changes, std::back_inserter(Image::heap_changes), other);
	}
	std::erase_if(m_changes, other);
	std::scoped_lock lock {m_mutex};
	std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		if (address >= memory->base + memory->size || memory->base >= address + size) {
			return false;
		}
		Drop(*memory);
		return true;
	});
	if (ForEachChanged([&](uint32_t index) {
		    const auto serial = m_elements[index].serial;
		    const auto change =
		        std::ranges::lower_bound(m_changes, serial, {}, &Image::HeapChange::serial);
		    if (change != m_changes.end() && change->serial == serial) {
			    m_burying[index] = change->data;
		    }
		    Mark(index, State::Buried);
	    })) {
		Repoint();
	}
	m_burying.clear();
}

std::string ImageHeap::DescribeSlot(uint32_t slot) {
	std::string text;
	auto&       textures = m_context.GetTextureCache();
	static std::vector<uint8_t> bytes(0x10000u);
	for (const auto& memory: m_memories) {
		if (static_cast<size_t>(slot) + 8u > memory->words.size()) continue;
		ShaderTextureResource texture {};
		std::copy_n(memory->words.begin() + slot, 8u, texture.fields);
		const auto address = texture.Base40();
		uint64_t   hash    = 0;
		uint64_t   hashed  = 0;
		for (uint64_t size = bytes.size(); address != 0 && size >= 0x1000u; size /= 4u) {
			if (LibKernel::Memory::TryReadBufferBacking(address, bytes.data(), size, "probe")) {
				hash   = XXH3_64bits(bytes.data(), size);
				hashed = size;
				break;
			}
		}
		text += fmt::format(" [table=0x{:x} desc=0x{:x} {}x{} f{} lv{}-{} w={:08x},{:08x},{:08x},{:08x}"
		                    " hash{:x}={:016x}",
		                    memory->base, address, texture.Width5() + 1u, texture.Height5() + 1u,
		                    static_cast<uint32_t>(texture.Format()), texture.BaseLevel(),
		                    texture.LastLevel(), texture.fields[1], texture.fields[3],
		                    texture.fields[4], texture.fields[5], hashed, hash);
		if (!memory->views.empty() && slot < memory->views.front()->slots.size()) {
			const auto  entry   = memory->views.front()->slots[slot] & ElementMask;
			const auto& element = m_elements[entry];
			text += fmt::format(" elem={} st={} img={}", entry, static_cast<uint32_t>(element.state),
			                    element.image.index);
			if (const auto* image = element.image ? textures.m_slot_images.try_get(element.image)
			                                      : nullptr) {
				text += fmt::format(" @0x{:x}+0x{:x} gpu={} buf={} cpu={} reg={}",
				                    image->info.data.address, image->info.data.size,
				                    image->IsGpuModified() ? 1 : 0, image->IsBufferModified() ? 1 : 0,
				                    image->IsCpuDirty() ? 1 : 0, image->registered ? 1 : 0);
			}
		}
		text += "]";
	}
	return text;
}

ImageId ImageHeap::SlotImage(uint32_t slot, uint64_t& guest_hash) {
	guest_hash = 0;
	static std::vector<uint8_t> bytes(0x10000u);
	for (const auto& memory: m_memories) {
		if (static_cast<size_t>(slot) + 8u > memory->words.size()) continue;
		ShaderTextureResource texture {};
		std::copy_n(memory->words.begin() + slot, 8u, texture.fields);
		const auto address = texture.Base40();
		if (address != 0 &&
		    LibKernel::Memory::TryReadBufferBacking(address, bytes.data(), bytes.size(), "probe")) {
			guest_hash = XXH3_64bits(bytes.data(), bytes.size());
		}
		if (!memory->views.empty() && slot < memory->views.front()->slots.size()) {
			return m_elements[memory->views.front()->slots[slot] & ElementMask].image;
		}
	}
	return {};
}

void ImageHeap::MapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_mutex};
	if (m_mapped.size() < 4096u) {
		m_mapped.push_back({address, size});
	} else {
		m_mapped_all = true;
	}
	m_revive.store(true, std::memory_order_release);
}

// PPSA31246: a streamed texture's pages are unmapped and mapped again under the same
// descriptor. The words buried by the unmap are probed again once memory is mapped over the
// texture they bound.
void ImageHeap::Revive() {
	std::vector<GuestRange> mapped;
	bool                    all = false;
	{
		std::scoped_lock lock {m_mutex};
		mapped.swap(m_mapped);
		all = std::exchange(m_mapped_all, false);
		m_revive.store(false, std::memory_order_relaxed);
	}
	for (const auto& memory: m_memories) {
		for (auto it = memory->dead.begin(); it != memory->dead.end();) {
			const auto& data = it->second.data;
			const bool  hit  = !data.Empty() &&
			                 (all || std::ranges::any_of(mapped, [&](const GuestRange& range) {
				                  return ImageRangeOverlaps(data, range);
			                  }));
			if (!hit) {
				++it;
				continue;
			}
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1u, std::memory_order_relaxed) < 64u) {
				LOGF("ImageHeap: revive base=0x%" PRIx64 " slot=%u texture=0x%" PRIx64 " size=0x%" PRIx64
				     "\n", memory->base, it->first, data.address, data.size);
			}
			const auto bytes = static_cast<size_t>(it->first) * 4u;
			for (auto& view: memory->views) {
				Widen(view->changed_begin, view->changed_end, bytes, bytes + 32u);
			}
			it = memory->dead.erase(it);
		}
	}
}

void ImageHeap::RunGarbageCollector() {
	std::scoped_lock lock {m_mutex};
	// KYTY_CAPTURE_MIPS=1, in an F9 trace: each cube element shaders select, and whether its image
	// is still the registered, current one, to tell a stale element from a stale texture.
	static const bool mips_mode = [] {
		const char* text = std::getenv("KYTY_CAPTURE_MIPS");
		return text != nullptr && text[0] == '1';
	}();
	static uint32_t cube_logs = 0;
	if (mips_mode && TextureCacheTraceActive() && cube_logs < 3) {
		cube_logs++;
		auto& textures = m_context.GetTextureCache();
		for (uint32_t index = 0; index < m_elements.size(); ++index) {
			const auto& element = m_elements[index];
			if (!element.image || element.refs == 0) {
				continue;
			}
			const auto* image = textures.m_slot_images.try_get(element.image);
			if (image == nullptr) {
				LOGF("HeapCube elem=%u img=%u freed state=%u refs=%u\n", index, element.image.index,
				     static_cast<uint32_t>(element.state), element.refs);
				continue;
			}
			if (image->backing.layers < 6 || image->backing.layers % 6 != 0) {
				continue;
			}
			LOGF("HeapCube elem=%u img=%u reg=%d serial=%" PRIu64 "/%" PRIu64 " state=%u refs=%u "
			     "addr=0x%" PRIx64 "+0x%" PRIx64 " %s %ux%u layers=%u levels=%u cpu_dirty=%d gpu=%d\n",
			     index, element.image.index, image->registered ? 1 : 0, element.serial, image->serial,
			     static_cast<uint32_t>(element.state), element.refs, image->info.data.address,
			     image->info.data.size, vk::to_string(image->backing.format).c_str(),
			     image->backing.extent.width, image->backing.extent.height, image->backing.layers,
			     image->backing.mip_levels, image->IsCpuDirty() ? 1 : 0,
			     image->IsGpuModified() ? 1 : 0);
		}
	}
	std::erase_if(m_memories, [&](const std::unique_ptr<Memory>& memory) {
		memory->idle = memory->draw > m_suspend_draw ? 0u : memory->idle + 1u;
		if (memory->idle < (memory->size < MinTableBytes ? 1u : LargeTableIdleFrames)) {
			return false;
		}
		Drop(*memory);
		return true;
	});
	m_suspend_draw = m_draw;
	m_held_full    = true;
}

void ImageHeap::Drop(Memory& memory) {
	auto& scheduler = m_context.GetCommandScheduler();
	Unwatch(memory);
	for (auto& view: memory.views) {
		std::erase(m_active, view.get());
		for (uint64_t probe = 0; probe < view->count; ++probe) {
			Release(view->slots[(view->first + probe * view->step) / 4u]);
		}
		if (scheduler.Active()) {
			scheduler.DeferOperation([buffer = std::move(view->buffer)] {});
		}
	}
}

} // namespace Libs::Graphics
