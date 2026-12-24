#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>

// KYTY_PREPARE_SHADERS=1: before the game starts, finds every shader in its files, translates it and
// has the driver build it, so the game finds it ready (pipelineParts.h). What only a draw decides is
// guessed from the versions games have used so far; a wrong guess costs its build time and nothing
// else. Done once per game, build and driver. N > 1 takes every Nth shader, writes the report and
// quits. KYTY_PREPARE_THREADS sets the thread count (default: half the hardware threads).
// KYTY_PREPARE_HOLDOUT=1 leaves a fifth of the used shaders out of the learning, to test it.
namespace Libs::Graphics::ShaderPrepare {

using UsedVisitor =
    std::function<void(ShaderType stage, uint64_t hash, uint32_t user_data_count,
                       std::span<const uint32_t> static_state, const ShaderModule& module)>;

struct Source {
	std::function<void(const UsedVisitor&)> used;     // Lists the modules the shader store loaded.
	std::function<void()>                   finished; // The prepared file can be used.
	uint64_t                                build_key = 0; // Changes when translation does.
};

// The switch, and whether there is something left to do for this game.
[[nodiscard]] bool Enabled();
[[nodiscard]] bool Needed();
void SetSource(GraphicContext& graphics, const std::string& title_id, Source source);
// False when the game should not start in this process.
[[nodiscard]] bool Run(const std::filesystem::path& game, const std::string& title_id);

} // namespace Libs::Graphics::ShaderPrepare

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_
