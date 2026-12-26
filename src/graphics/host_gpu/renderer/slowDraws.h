#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLOWDRAWS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLOWDRAWS_H_

#include "common/debugCounters.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"

#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <string>

#if defined(_MSC_VER) && defined(_M_X64)
#include <intrin.h>
#define KYTY_SLOW_DRAWS_TSC 1
#elif defined(__x86_64__)
#include <x86intrin.h>
#define KYTY_SLOW_DRAWS_TSC 1
#endif

// With KYTY_HOST_PROFILE: a draw that takes SlowNs or more is logged with the time of each of its
// steps, the shaders it used and what it waited for. A few clock reads per draw. GPU thread.
namespace Libs::Graphics::SlowDraws {

inline constexpr double   SlowNs     = 5e6;
inline constexpr uint32_t MostLogged = 12; // Between two reports.

enum Step : uint32_t { Start, Programs, Targets, Bindings, Vertex, Pipeline, Attach, Commit, Rest, StepCount };
inline constexpr std::array<const char*, StepCount> StepNames {
    "start", "programs", "targets", "bindings", "vertex", "pipeline", "attach", "commit", "rest"};

[[nodiscard]] inline uint64_t Ticks() {
#ifdef KYTY_SLOW_DRAWS_TSC
	return __rdtsc();
#else
	return static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}

struct Current {
	uint64_t                        begin = 0;
	uint64_t                        last  = 0;
	bool                            timed = false; // Its steps too.
	std::array<uint64_t, StepCount> steps {};
	uint64_t                        wait_ns     = 0; // The counters at the start.
	uint64_t                        compile_ns  = 0;
	uint64_t                        pipeline_ns = 0;
	uint64_t                        vertex_hash = 0;
	uint64_t                        pixel_hash  = 0;
	uint32_t                        elements    = 0;
};
inline Current  g_current;
inline uint32_t g_logged = 0;

// Nanoseconds per tick, 0 until a second has passed since the first draw.
struct Rate {
	uint64_t                              ticks = 0;
	std::chrono::steady_clock::time_point time {};
	uint32_t                              draws = 0;
	double                                ns    = 0.0;
};
inline Rate g_rate;

inline void Measure(uint64_t ticks) {
	if (g_rate.ticks == 0) {
		g_rate.ticks = ticks;
		g_rate.time  = std::chrono::steady_clock::now();
	} else if (++g_rate.draws % 1024u == 0 && ticks > g_rate.ticks) {
		const auto ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() -
		                                                         g_rate.time)
		                    .count();
		if (ns >= 1e9) {
			g_rate.ns = ns / static_cast<double>(ticks - g_rate.ticks);
		}
	}
}

// The step ends here.
inline void Mark(Step step) {
	if (g_current.timed) {
		const auto now = Ticks();
		g_current.steps[step] += now - g_current.last;
		g_current.last = now;
	}
}

inline void NoteShaders(uint64_t vertex, uint64_t pixel, uint32_t elements) {
	g_current.vertex_hash = vertex;
	g_current.pixel_hash  = pixel;
	g_current.elements    = elements;
}

// One draw.
class Draw {
public:
	Draw() {
		if (!::Common::HostProfile::Enabled()) {
			return;
		}
		using ::Common::DebugCounters::Counter;
		const auto now = Ticks();
		if (g_rate.ns == 0.0) {
			Measure(now);
		}
		if (::Common::HostProfile::g_lean.load(std::memory_order_relaxed)) {
			// Only how long it takes as a whole.
			g_current.begin                            = now;
			g_current.timed                            = false;
			::Common::HostProfile::g_long_scopes.count = 0;
			return;
		}
		g_current             = {};
		g_current.begin       = now;
		g_current.timed       = true;
		::Common::HostProfile::g_long_scopes.count = 0;
		g_current.last        = now;
		g_current.wait_ns     = ::Common::DebugCounters::Get(Counter::GpuWaitNs);
		g_current.compile_ns  = ::Common::DebugCounters::Get(Counter::ShaderCompileNs);
		g_current.pipeline_ns = ::Common::DebugCounters::Get(Counter::PipelineCreateNs);
	}
	~Draw() {
		if (g_current.begin == 0) {
			return;
		}
		if (g_current.timed) {
			Mark(Rest);
		} else {
			g_current.last = Ticks();
		}
		const auto total = static_cast<double>(g_current.last - g_current.begin) * g_rate.ns;
		if (total >= SlowNs && g_logged < MostLogged) {
			g_logged++;
			Write(total);
		}
		g_current.begin = 0;
		g_current.timed = false;
	}
	Draw(const Draw&)            = delete;
	Draw& operator=(const Draw&) = delete;

private:
	static void Write(double total) {
		using ::Common::DebugCounters::Counter;
		std::array<double, StepCount> ms {};
		for (uint32_t i = 0; i < StepCount; i++) {
			ms[i] = g_current.timed ? static_cast<double>(g_current.steps[i]) * g_rate.ns / 1e6 : 0.0;
		}
		const auto since = [](Counter counter, uint64_t before) {
			return g_current.timed
			           ? static_cast<double>(::Common::DebugCounters::Get(counter) - before) / 1e6
			           : 0.0;
		};
		std::string inside;
		const auto& scopes = ::Common::HostProfile::g_long_scopes;
		for (uint32_t i = 0; i < scopes.count && i < scopes.entries.size(); i++) {
			char text[96];
			std::snprintf(text, sizeof(text), " %s=%.1f", scopes.entries[i].name,
			              static_cast<double>(scopes.entries[i].ns) / 1e6);
			inside += text;
		}
		LOGF("SlowDraw: %.1f ms: %s %.1f, %s %.1f, %s %.1f, %s %.1f, %s %.1f, %s %.1f, %s %.1f, "
		     "%s %.1f, %s %.1f | all threads meanwhile: card waits %.1f, shaders %.1f, pipelines "
		     "%.1f | vs=%016" PRIx64 " ps=%016" PRIx64 " count=%u | "
		     "timed parts of 1 ms or more, %u:%s\n",
		     total / 1e6, StepNames[0], ms[0], StepNames[1], ms[1], StepNames[2], ms[2], StepNames[3],
		     ms[3], StepNames[4], ms[4], StepNames[5], ms[5], StepNames[6], ms[6], StepNames[7], ms[7],
		     StepNames[8], ms[8], since(Counter::GpuWaitNs, g_current.wait_ns),
		     since(Counter::ShaderCompileNs, g_current.compile_ns),
		     since(Counter::PipelineCreateNs, g_current.pipeline_ns), g_current.vertex_hash,
		     g_current.pixel_hash, g_current.elements, scopes.count, inside.c_str());
	}
};

} // namespace Libs::Graphics::SlowDraws

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLOWDRAWS_H_
