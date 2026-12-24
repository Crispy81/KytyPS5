#ifndef EMULATOR_SRC_COMMON_DRAWBREAKDOWN_H_
#define EMULATOR_SRC_COMMON_DRAWBREAKDOWN_H_

#include <cstdint>

// KYTY_FREEZE_TRACE=1: what the draws of a frame rendered. The GPU thread notes each draw; a frame
// longer than FreezeTrace::LongFrameNs, and for comparison a normal one every ten seconds, is
// logged by render target.
namespace Common::DrawBreakdown {

struct Draw {
	uint64_t color         = 0; // Guest address of the first color target, 0 for none.
	uint64_t depth         = 0;
	uint32_t width         = 0;
	uint32_t height        = 0;
	uint32_t format        = 0; // VkFormat of the first color target, else of the depth target.
	uint32_t layer         = 0;
	uint32_t colors        = 0;
	uint32_t indices       = 0; // Vertices of a draw without indices.
	uint32_t instances     = 0;
	uint32_t indirect      = 0; // Records of an indirect draw, 0 for a direct one.
	uint64_t mesh          = 0; // Identifies the index range.
	uint64_t vertex_shader = 0;
	uint64_t pixel_shader  = 0;
	uint64_t viewport      = 0; // Hash.
	uint64_t uploaded      = 0; // Texture bytes uploaded since the previous draw; Note() sets it.
};

// GPU thread.
void Note(Draw draw);
// After each flip, with the time since the previous one.
void OnFlip(uint64_t frame_ns, bool long_frame);

[[nodiscard]] constexpr uint64_t Mix(uint64_t hash, uint64_t value) {
	hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
	return hash * 0xff51afd7ed558ccdull;
}

} // namespace Common::DrawBreakdown

#endif // EMULATOR_SRC_COMMON_DRAWBREAKDOWN_H_
