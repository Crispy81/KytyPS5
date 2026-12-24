#ifndef EMULATOR_SRC_COMMON_TEXTURELOADS_H_
#define EMULATOR_SRC_COMMON_TEXTURELOADS_H_

#include <cstdint>

// KYTY_FREEZE_TRACE=1: how much of each uploaded texture the game's descriptor can select. Logged
// every five seconds and for each long frame, with KYTY_RESIDENT_MIPS on or off.
namespace Common::TextureLoads {

// What was done about the levels before a descriptor's BASE_LEVEL.
enum class Levels : uint8_t {
	AllUsed,    // BASE_LEVEL 0.
	Dropped,    // The image holds the used levels only.
	Off,        // Could be dropped, the switch is off.
	SmallTail,  // Only levels that share the tail block come before it.
	NotBlock,   // Not block-compressed.
	Shape,      // Storage, linear, depth, volume, array or multisampled.
	Compressed, // Has compression metadata.
	Layout,     // The remaining levels are not laid out as a texture of their own.
	GpuWritten, // Another image over the range was written by the GPU.
	LargerKept, // A cached image with more levels serves the descriptor.
	Count,
};

struct Load {
	uint64_t address    = 0;
	uint64_t loaded     = 0; // Guest bytes.
	uint64_t full       = 0; // With every level.
	uint64_t used       = 0; // From BASE_LEVEL on.
	uint32_t base_level = 0;
	bool     min_lod    = false; // The descriptor's MIN_LOD hides a further whole level.
	Levels   levels     = Levels::AllUsed;
};

[[nodiscard]] bool Enabled();
void               Note(const Load& load);
// After each flip, with the time since the previous one.
void OnFlip(uint64_t frame_ns, bool long_frame);

} // namespace Common::TextureLoads

#endif // EMULATOR_SRC_COMMON_TEXTURELOADS_H_
