#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SHADERPREPARE_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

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

// Lists every module of the run with what its program was compiled for.
using ModuleVisitor = std::function<void(uint64_t module_id, uint32_t user_data_count,
                                         std::span<const uint32_t> static_state)>;
using ListModules   = std::function<void(const ModuleVisitor&)>;

// The shaders a draw or dispatch needed that were not among the prepared ones, and why: with what
// the preparation built (<title>.prepared.txt) beside what the game asked for. Goes to the log and
// to <title>.missed.txt.
class MissLog {
public:
	void Load(const std::string& title_id); // Any thread, before Add.
	// Any thread. `state` describes what else the driver was given; `found` if an earlier run had it.
	void Add(const ShaderModule& module, const std::string& state, bool found);
	void Write(const ListModules& modules); // GPU thread.

private:
	struct Miss {
		uint64_t                                     module_id = 0;
		uint64_t                                     hash      = 0;
		ShaderType                                   stage     = ShaderType::Unknown;
		ShaderRecompiler::IR::ResourceSpecialization specialization;
		std::string                                  state;
		bool                                         found = false;
	};
	[[nodiscard]] std::string Reason(const Miss& miss, uint32_t user_data_count,
	                                 std::span<const uint32_t> static_state) const;

	std::mutex                                                   m_mutex;
	std::vector<Miss>                                            m_new;
	std::string                                                  m_title_id;
	std::string                                                  m_problem; // With all of the file.
	std::string                                                  m_text;    // <title>.prepared.txt
	std::unordered_map<uint64_t, std::vector<std::string_view>> m_lines;   // By shader.
	std::map<std::string, uint32_t>                              m_reasons; // GPU thread.
	bool                                                         m_started = false;
};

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
