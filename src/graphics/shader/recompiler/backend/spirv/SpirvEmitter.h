#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_

#include "common/common.h"
#include "common/stringUtils.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <array>
#include <vector>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

// Host device capabilities and user options that change the emitted SPIR-V. Built once per device.
struct Profile {
	bool maintenance8         = false; // Dynamic texel offsets on image samples.
	bool native_float_min_max = false; // NMin/NMax give the guest's NaN and signed-zero results.
	// OpReadClockKHR Device tick in picoseconds; 0 without shaderDeviceClock.
	uint32_t device_clock_period_ps = 0;
	// Storage buffer elements past the descriptor range, to the byte, read zero and drop writes.
	bool robust_buffer_access = false;
	// 8 and 8_8 sRGB textures sample through sRGB views; without one the shader decodes them.
	bool r8_srgb_views   = false;
	bool r8g8_srgb_views = false;
	// Native float ops: NaN, signed-zero and denormal results may differ from the guest.
	bool relaxed_float = false;
	// Vertex shader positions are Invariant: the same math gives the same depth in every pass.
	bool invariant_position = false;
	// Compute: a memory barrier between groupshared writes and reads, which a guest wave orders
	// by running in lockstep.
	bool shared_memory_fences = false;
	// Ray queries: recognized traversal loops trace the dispatch's host TLAS.
	bool ray_query = false;
};

inline constexpr Profile DefaultProfile {};

// Diagnostics: instruments selected mesh and pixel shaders to record, through a device address,
// the IR instruction that first turns non-NaN float inputs into a NaN. Each target has its own
// region of the buffer. Set before shaders compile.
inline constexpr uint32_t NanTraceMaxTargets  = 8;
// Header words 24..43: four samples of arithmetic that made a NaN from non-NaN inputs, 44..63:
// four of arithmetic that made an infinity from finite inputs. Each sample is five words:
// origin index + 1 (0 = free), three float operands, result. The host frees them after logging.
inline constexpr uint32_t NanTraceHeaderWords      = 72;
inline constexpr uint32_t NanTraceArithSampleWord  = 24;
inline constexpr uint32_t NanTraceArithSampleSlots = 4;
struct NanTraceTarget {
	std::array<uint64_t, NanTraceMaxTargets> shader_hashes {};
	uint64_t                                 buffer_address = 0;
	uint32_t                                 capacity       = 0; // Instructions with a histogram slot.
};
// Region words: the header, then four histograms of capacity + 1 slots (the last slot counts
// overflow): NaN origins, the latest NaN origin of each NaN colour export, its first NaN
// origin, the latest infinity origin of each infinite colour export, and the latest origin of
// a finite value above 64512 for each such colour export.
// Write probe (KYTY_NAN_TRACE_WRITES, on unless =0): every VGPR write of a traced shader is
// checked in the lanes EXEC keeps, so values that switched-off lanes compute and throw away
// (all lanes run every instruction here) never count. The translator emits, per write, a run
// of ReferenceU32: marker | pc/4, EXEC bit, the written value, three source words.
inline constexpr uint32_t NanWriteMarker      = 0x4e570000u;
inline constexpr uint32_t NanWriteValues      = 5; // References after the marker.
inline constexpr uint32_t NanWritePcSlots     = 16384; // pc/4; the last slot counts overflow.
inline constexpr uint32_t NanWriteSampleSlots = 128;
inline constexpr uint32_t NanWriteSampleWords = 10;
inline constexpr uint32_t NanWriteHeaderWords = 8;
// Area: header [0] probed writes in active lanes, [1] NaN writes, [2] infinite writes; then four
// pc tables: NaN writes, NaN made from non-NaN sources, infinity made from finite sources, and
// each lane's first made NaN; then samples of made NaN/infinity: [0] pc/4 + 1 (0 = free),
// [1] kind (1 NaN, 2 infinity), [2..4] source words, [5] value, [6] workgroup x | y << 16,
// [7] local invocation index, [8] lane half, [9] EXEC bit.
[[nodiscard]] constexpr uint32_t NanWriteAreaWord(uint32_t capacity) {
	return NanTraceHeaderWords + 5u * (capacity + 1u);
}
[[nodiscard]] constexpr uint32_t NanWriteAreaWords() {
	return NanWriteHeaderWords + 4u * NanWritePcSlots + NanWriteSampleSlots * NanWriteSampleWords;
}
[[nodiscard]] constexpr uint32_t NanTraceRegionWords(uint32_t capacity) {
	return NanWriteAreaWord(capacity) + NanWriteAreaWords();
}
void SetNanTraceTarget(const NanTraceTarget& target);
// Whether the translator should emit write probes for this shader.
[[nodiscard]] bool NanTraceWritesSelected(uint64_t shader_hash);

// KYTY_PIXEL_PROBE=<x>,<y> (with KYTY_NAN_TRACE_SHADER): every traced pixel shader records the
// F32, U32 and U1 results of its instructions at that render-target pixel. Words: [0] hits, then
// PixelProbeHeaderWords on, two words per instruction: the hit number that wrote it, its bits.
inline constexpr uint32_t PixelProbeHeaderWords = 8;
inline constexpr uint32_t PixelProbeCapacity    = 16384;
struct PixelProbeTarget {
	uint64_t buffer_address = 0;
	uint32_t x              = 0;
	uint32_t y              = 0;
};
[[nodiscard]] constexpr uint32_t PixelProbeWords() {
	return PixelProbeHeaderWords + 2u * PixelProbeCapacity;
}
void SetPixelProbeTarget(const PixelProbeTarget& target);

// KYTY_EXPORT_WATCH: every pixel shader exporting to an unsigned float target counts its
// exports, infinite exports, NaN exports and finite exports above 64512 in its own slot of
// ExportWatchWords words, before the export clamp.
inline constexpr uint32_t ExportWatchWords    = 5;
inline constexpr uint32_t ExportWatchMaxSlots = 1024;
void                      SetExportWatchAddress(uint64_t address);
[[nodiscard]] uint64_t    ExportWatchShader(uint32_t slot);

// Resets and writes backend IDs and descriptor indices; do not emit the same program concurrently.
std::vector<uint32_t> EmitProgram(IR::Program& program, ShaderStageInputInfo input_info,
                                  IR::PushData::Window push_data       = {},
                                  const Profile&       profile         = DefaultProfile,
                                  bool                 emit_debug_info = false);

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SPIRVEMITTER_H_ */
