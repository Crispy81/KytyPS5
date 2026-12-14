#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

class RenderContext;

// KYTY_RESOLVE_MEMO=1: texture resolves are remembered across draws by descriptor, and image
// registration ends only the remembered results whose searched range it overlaps.
[[nodiscard]] inline bool ResolveMemoEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_RESOLVE_MEMO");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// PS5: checks kept FindImage results and keeps each render target's last resolve.
class ResolveCache {
public:
	explicit ResolveCache(RenderContext& context) noexcept: m_context(context) {}

	// A stencil plane record or the surface metadata changed.
	void Invalidate() noexcept { m_epoch++; }
	// An image was registered or unregistered over the range: only results that searched it end.
	void InvalidateRange(uint64_t address, uint64_t size) noexcept {
		if (ResolveMemoEnabled()) {
			InvalidateBlocks(address, size);
		} else {
			Invalidate();
		}
	}
	// The stamp of a FindImage whose first loop matched `found` among `candidates` images.
	[[nodiscard]] ResolveStamp Stamp(const ImageInfo& info, size_t candidates, ImageId found) const;
	// Whether FindImage, given the same inputs, would find `id` again; if so, accesses it as
	// FindImage does.
	[[nodiscard]] bool Reuse(ImageId id, const ResolveStamp& stamp);

	// The last target resolved from the same arguments, while Reuse holds.
	[[nodiscard]] bool FindColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                             RenderColorInfo& r);
	void               SetColor(uint32_t slot, const HW::RenderTarget& rt, bool exact_format,
	                            const RenderColorInfo& r);
	[[nodiscard]] bool FindDepth(const HW::DepthRenderTarget& z, TextureCache::ImageDesc& desc,
	                             ImageId& id);
	void SetDepth(const HW::DepthRenderTarget& z, const TextureCache::ImageDesc& desc, ImageId id);

private:
	struct Color {
		HW::RenderTarget registers {};
		bool             exact_format = false;
		RenderColorInfo  target;
	};
	struct Depth {
		HW::DepthRenderTarget   registers {};
		TextureCache::ImageDesc desc;
		ImageId                 image_id;
	};

	// Sum of the generations of the 1 MiB blocks over a range (hashed into RangeSlots).
	[[nodiscard]] uint32_t RangeGen(uint64_t address, uint64_t size) const noexcept;
	void                   InvalidateBlocks(uint64_t address, uint64_t size) noexcept;

	static constexpr size_t RangeSlots = 4096;

	RenderContext&                                  m_context;
	uint64_t                                        m_epoch = 1;
	std::array<uint32_t, RangeSlots>                m_range_gens {};
	std::array<Color, RENDER_COLOR_ATTACHMENTS_MAX> m_colors;
	Depth                                           m_depth;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RESOLVECACHE_H_
