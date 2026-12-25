#include "graphics/host_gpu/renderer/resolveCache.h"

#include "common/liveSwitches.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

namespace Libs::Graphics {

// Registers are compared and copied as bytes: a struct copy need not keep padding, and padding
// can only make unchanged registers miss.
template <typename T>
static bool SameRegisters(const T& a, const T& b) {
	static_assert(std::is_trivially_copyable_v<T>);
	return std::memcmp(&a, &b, sizeof(T)) == 0;
}

ResolveStamp ResolveCache::Stamp(const ImageInfo& info, size_t candidates, ImageId found) const {
	// Only the sole image at the range is found again. Textures bind a stencil plane record's
	// depth owner, so a reuse would not access the record.
	if (candidates != 1 || !found || m_context.GetTextureCache().m_slot_images[found].depth_id) {
		return {};
	}
	const auto kind = info.metadata.kind;
	return {m_epoch,
	        m_context.GetBufferCache().DrawWindow(),
	        m_context.GetCommandScheduler().CurrentTick(),
	        kind == ImageMetadataKind::Dcc || kind == ImageMetadataKind::Cmask,
	        info.data.address,
	        info.data.size,
	        RangeGen(info.data.address, info.data.size)};
}

namespace {
constexpr uint64_t RangeBlockBits = 20; // 1 MiB
} // namespace

uint32_t ResolveCache::RangeGen(uint64_t address, uint64_t size) const noexcept {
	if (size == 0) {
		return 0;
	}
	const auto first  = address >> RangeBlockBits;
	const auto blocks = std::min<uint64_t>(((address + size - 1) >> RangeBlockBits) - first + 1,
	                                       RangeSlots); // Consecutive blocks take distinct slots.
	uint32_t   sum    = 0;
	for (uint64_t i = 0; i < blocks; i++) {
		sum += m_range_gens.at((first + i) % RangeSlots);
	}
	return sum;
}

void ResolveCache::InvalidateBlocks(uint64_t address, uint64_t size) noexcept {
	if (size == 0) {
		m_epoch++;
		return;
	}
	const auto first  = address >> RangeBlockBits;
	const auto blocks = std::min<uint64_t>(((address + size - 1) >> RangeBlockBits) - first + 1,
	                                       RangeSlots);
	for (uint64_t i = 0; i < blocks; i++) {
		m_range_gens.at((first + i) % RangeSlots)++;
	}
}

bool ResolveCache::Reuse(ImageId id, const ResolveStamp& stamp) {
	if (stamp.epoch != m_epoch || RangeGen(stamp.range_address, stamp.range_size) != stamp.range_gen ||
	    (stamp.clear_keys && (stamp.window != m_context.GetBufferCache().DrawWindow() ||
	                          stamp.tick != m_context.GetCommandScheduler().CurrentTick()))) {
		return false;
	}
	auto& cache                                = m_context.GetTextureCache();
	cache.m_slot_images[id].tick_accessed_last = cache.m_gc_tick;
	return true;
}

// KYTY_TARGET_MEMO=1 (live): each color slot remembers its last targets instead of one, and a
// target whose image is still the same only has its color metadata looked at again.
static bool TargetMemoEnabled() {
	static thread_local LiveSwitches::Flag enabled("KYTY_TARGET_MEMO");
	return enabled.Value();
}

bool ResolveCache::FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                             RenderColorInfo& r) {
	auto&      colors = m_colors[slot];
	const bool memo   = TargetMemoEnabled();
	const auto same   = [&](const Color& color) {
        return color.registers.base.addr == rt.base.addr && color.exact_format == exact_format &&
               SameRegisters(color.registers, rt);
	};
	auto index = memo ? colors.last : 0u;
	if (!same(colors.targets[index])) {
		index = TargetsPerSlot;
		for (uint32_t i = 0; memo && i < TargetsPerSlot; i++) {
			if (same(colors.targets[i])) {
				index = i;
				break;
			}
		}
		if (index == TargetsPerSlot) {
			color_stats.fresh++;
			return false;
		}
	}
	auto&      stamp   = colors.targets[index].target.desc.stamp;
	const auto image   = colors.targets[index].target.image_id;
	const bool current = !memo || index == colors.last;
	// Another target may have given the image its own metadata since an earlier one was used.
	if ((current || !stamp.clear_keys) && Reuse(image, stamp)) {
		(current ? color_stats.last : color_stats.earlier)++;
		colors.last = index;
		r           = colors.targets[index].target;
		return true;
	}
	if (!RangeUnchanged(stamp)) {
		color_stats.range++;
		return false;
	}
	if (!memo) {
		color_stats.window++;
		return false;
	}
	// FindImage would find this image again: what is left of it is the look at the clear keys.
	stamp.window = m_context.GetBufferCache().DrawWindow();
	stamp.tick   = m_context.GetCommandScheduler().CurrentTick();
	if (!Reuse(image, stamp)) {
		color_stats.range++;
		return false;
	}
	color_stats.clears++;
	colors.last = index;
	r           = colors.targets[index].target;
	m_context.GetTextureCache().MaterializeColorClear(r.image_id, r.desc, r.guest_array_layer);
	return true;
}

void ResolveCache::SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
                            const RenderColorInfo& r) {
	auto&    colors = m_colors[slot];
	uint32_t index  = 0;
	if (TargetMemoEnabled()) {
		index = TargetsPerSlot;
		for (uint32_t i = 0; i < TargetsPerSlot; i++) {
			if (colors.targets[i].exact_format == exact_format &&
			    SameRegisters(colors.targets[i].registers, rt)) {
				index = i;
				break;
			}
		}
		if (index == TargetsPerSlot) {
			index       = colors.next;
			colors.next = (colors.next + 1) % TargetsPerSlot;
		}
	}
	auto& entry = colors.targets[index];
	std::memcpy(&entry.registers, &rt, sizeof(rt));
	entry.exact_format = exact_format;
	entry.target       = r;
	colors.last        = index;
}

bool ResolveCache::FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
                             ImageId& id) {
	if (!SameRegisters(m_depth.registers, z) || !Reuse(m_depth.image_id, m_depth.desc.stamp)) {
		return false;
	}
	desc = m_depth.desc;
	id   = m_depth.image_id;
	return true;
}

void ResolveCache::SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc,
                            ImageId id) {
	std::memcpy(&m_depth.registers, &z, sizeof(z));
	m_depth.desc     = desc;
	m_depth.image_id = id;
}

} // namespace Libs::Graphics
