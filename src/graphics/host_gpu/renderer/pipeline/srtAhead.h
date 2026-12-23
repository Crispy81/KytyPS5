#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SRTAHEAD_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SRTAHEAD_H_

#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"

#include <atomic>
#include <cstdint>
#include <span>

// KYTY_SRT_AHEAD=1 (speed plan step 1, default off): shader resource tables are prepared on other
// cores while their submission waits for the GPU thread.
//
// A scanner thread follows every enqueued command list, tracking only the shader registers, and
// makes a job for each draw and dispatch whose program the GPU thread published. Workers
// materialize the jobs from guest memory as it is at that moment and record every word they read.
// The GPU thread never waits for a job and never trusts one: it uses a finished job only after all
// recorded words, loaded the way it would load them itself, are still the same. The result then
// follows from equal inputs; in every other case it materializes as before.
namespace Libs::Graphics::SrtAhead {

struct Job;

// One per program of the pipeline cache, which owns it. The program must stay in place until Stop.
struct ProgramInfo {
	const ShaderRecompiler::IR::ResourcePlan* plan            = nullptr;
	ShaderType                                stage           = ShaderType::Unknown;
	uint32_t                                  user_data_count = 0;
	bool                                      address_prefix  = false; // s0:s1 = user-data address.
	bool                                      heap_present    = false;
	std::atomic<bool>                         needs_heap {false}; // Reads the GPU thread's image heap.
	std::atomic<bool>                         paused {false};     // Its jobs keep going to waste.
	// GPU thread.
	Job*     attached = nullptr; // The job the program's current resources came from.
	uint32_t good = 0, bad = 0, pause_left = 0;
	// Scanner.
	uint64_t last_key = 0, last_sequence = 0;
};

[[nodiscard]] bool Enabled();

// Under the queue lock, in submission order. commands is empty for a flip preparation.
void Enqueued(uint64_t sequence, uint32_t queue, std::span<const uint32_t> commands, bool reset);
// GPU thread: a submission finished, so jobs made for it are stale.
void Completed(uint64_t sequence, uint32_t queue);

// GPU thread: true when snapshot and specialization now hold what materializing would give.
bool Adopt(ProgramInfo& info, const ShaderRecompiler::IR::SrtRuntime& runtime,
           ShaderRecompiler::IR::ResourceSnapshot&       snapshot,
           ShaderRecompiler::IR::ResourceSpecialization& specialization);
// GPU thread: the program is about to materialize into its resources itself.
void Detach(ProgramInfo& info);
// GPU thread: the program materialized with these inputs, so jobs can be made for it.
void Publish(ProgramInfo& info, const ShaderRecompiler::IR::ResourcePlan& plan,
             const ShaderRecompiler::IR::SrtRuntime& runtime);

void Report(double seconds);
// Joins the threads; nothing is adopted afterwards.
void Stop();

} // namespace Libs::Graphics::SrtAhead

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_SRTAHEAD_H_ */
