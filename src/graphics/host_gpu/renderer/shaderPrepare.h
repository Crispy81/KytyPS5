#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>

// KYTY_PREPARE_SHADERS (experiment): instead of starting the game, finds every shader in its files,
// translates and builds each with guessed draw state, compares the guesses with the versions the
// shader store holds, writes a report beside the store and quits. 1 takes every shader, N > 1 every
// Nth. KYTY_PREPARE_THREADS sets the thread count (default: half the hardware threads).
namespace Libs::Graphics::ShaderPrepare {

using UsedVisitor =
    std::function<void(ShaderType stage, uint64_t hash, uint32_t user_data_count,
                       std::span<const uint32_t> static_state, const ShaderModule& module)>;

[[nodiscard]] bool Enabled();
// The card, and what lists the modules the shader store loaded.
void SetSource(GraphicContext& graphics, std::function<void(const UsedVisitor&)> used);
void Run(const std::filesystem::path& game, const std::string& title_id);

} // namespace Libs::Graphics::ShaderPrepare

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_
