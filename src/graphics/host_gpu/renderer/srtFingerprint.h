#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SRTFINGERPRINT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SRTFINGERPRINT_H_

#include <cstdint>

// Beside srtAhead.h, not in it: the headers of pipeline/ are part of the shader store's key.
namespace Libs::Graphics::SrtAhead {

struct ProgramInfo;

// GPU thread, right after Adopt gave the program its tables: a hash of their specialization, or 0
// without KYTY_MATCH_MEMO. Equal specializations have equal hashes.
[[nodiscard]] uint64_t AttachedFingerprint(const ProgramInfo& info);

} // namespace Libs::Graphics::SrtAhead

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SRTFINGERPRINT_H_
