#include "graphics/host_gpu/renderer/drawFeatures.h"

#include "common/busyThreadSampler.h"
#include "common/hostProfile.h"
#include "common/liveSwitches.h"
#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <optional>
#include <vector>

namespace Libs::Graphics::DrawFeatures {
namespace {

using Clock = std::chrono::steady_clock;

struct Entry {
	Feature     feature;
	const char* name; // The switch.
};
constexpr std::array<Entry, Count> Entries {{
    {LeanMeasure, "KYTY_LEAN_MEASURE"},
    {BigTable, "KYTY_BIG_TABLE"},
    {ShaderMemos, "KYTY_SHADER_MEMOS"},
    {SrtPrefetch, "KYTY_SRT_PREFETCH"},
    {KeepDrawState, "KYTY_KEEP_DRAW_STATE"},
    {SubmitThread, "KYTY_SUBMIT_THREAD"},
}};

constexpr uint32_t Rounds         = 3;
constexpr double   SettleSeconds  = 0.4; // Frames under way still ran with the features before.
constexpr double   MeasureSeconds = 2.0;
constexpr double   LongestMs      = 250.0; // Longer frames are loading or a menu.
constexpr uint32_t SampleSeconds  = 20;
constexpr uint32_t AllOff         = Count; // As Phase::without.
constexpr uint32_t Nothing        = Count + 1;

struct Phase {
	uint32_t            without = Nothing;
	std::vector<double> frames; // Milliseconds.
	uint64_t            draws = 0;
};

struct Test {
	uint32_t           all = 0; // The features whose switches were on at the start.
	std::vector<Phase> phases;
	size_t             index = 0;
	Clock::time_point  phase_start;
	uint64_t           draws_start = 0;
	bool               sampling    = false;
};

std::atomic<bool> g_toggled {false};
std::atomic<int>  g_percent {-1};

uint32_t Switches() {
	static thread_local LiveSwitches::Cached<uint32_t> mask([] {
		uint32_t result = 0;
		for (const auto& entry: Entries) {
			result |= LiveSwitches::Enabled(entry.name) ? uint32_t {entry.feature} : 0u;
		}
		return result;
	});
	return mask.Value();
}

void Apply(uint32_t mask) {
	g_mask.store(mask, std::memory_order_relaxed);
	::Common::HostProfile::g_lean.store((mask & LeanMeasure) != 0, std::memory_order_relaxed);
}

uint32_t MaskOf(uint32_t all, uint32_t without) {
	return without == AllOff ? 0u : without == Nothing ? all : all & ~uint32_t {Entries[without].feature};
}

uint64_t Draws() {
	return ::Common::DebugCounters::Get(::Common::DebugCounters::Counter::Draws);
}

// Without the slowest twentieth, so that a single stutter does not decide a stretch. 0: no frames.
double MeanMs(std::vector<double> frames) {
	if (frames.empty()) {
		return 0.0;
	}
	std::ranges::sort(frames);
	frames.resize(std::max<size_t>(frames.size() - frames.size() / 20u, 1u));
	double sum = 0.0;
	for (const auto ms: frames) {
		sum += ms;
	}
	return sum / static_cast<double>(frames.size());
}

void Report(const std::vector<Phase>& phases) {
	std::vector<double> means;
	double              all_on = 0.0;
	uint32_t            on     = 0;
	for (const auto& phase: phases) {
		means.push_back(MeanMs(phase.frames));
		if (phase.without == Nothing && means.back() != 0.0) {
			all_on += means.back();
			on++;
		}
		LOGF("SpeedTest: stretch %zu, %s: %.2f ms a frame, %zu frames, %.0f draws a frame\n",
		     means.size(),
		     phase.without == Nothing  ? "all on"
		     : phase.without == AllOff ? "all off"
		                               : Entries[phase.without].name,
		     means.back(), phase.frames.size(),
		     phase.frames.empty()
		         ? 0.0
		         : static_cast<double>(phase.draws) / static_cast<double>(phase.frames.size()));
	}
	if (on == 0) {
		LOGF("SpeedTest: no frames measured\n");
		return;
	}
	all_on /= on;
	LOGF("SpeedTest: all on %.2f ms a frame, %.1f fps%s\n", all_on, 1000.0 / all_on,
	     all_on < 17.0 ? "; at the 60 fps limit the savings do not show" : "");
	for (uint32_t without = 0; without <= AllOff; without++) {
		std::string each;
		double      sum   = 0.0;
		uint32_t    count = 0;
		// Every such stretch lies between two with all on.
		for (size_t i = 1; i + 1 < phases.size(); i++) {
			if (phases[i].without != without || means[i - 1] == 0.0 || means[i] == 0.0 ||
			    means[i + 1] == 0.0) {
				continue;
			}
			const auto saved = means[i] - (means[i - 1] + means[i + 1]) / 2.0;
			char       text[32];
			std::snprintf(text, sizeof(text), " %+.2f", saved);
			each += text;
			sum += saved;
			count++;
		}
		if (count == 0) {
			continue; // Its switch is off, or no frames were measured.
		}
		LOGF("SpeedTest: %s saves %.2f ms a frame (each time:%s)\n",
		     without == AllOff ? "everything together" : Entries[without].name,
		     sum / count, each.c_str());
	}
}

std::optional<Test>& Current() {
	static std::optional<Test> test; // GPU thread.
	return test;
}

void Begin(Clock::time_point now) {
	auto& test = Current().emplace();
	test.all   = Switches();
	for (uint32_t round = 0; round < Rounds; round++) {
		for (uint32_t without = 0; without <= AllOff; without++) {
			if (without != AllOff && (test.all & Entries[without].feature) == 0) {
				continue;
			}
			test.phases.push_back({.without = Nothing});
			test.phases.push_back({.without = without});
		}
	}
	test.phases.push_back({.without = Nothing});
	test.phase_start = now;
	Apply(MaskOf(test.all, test.phases.front().without));
	g_percent.store(0, std::memory_order_relaxed);
	::Log::WriteToConsoleAndLog("SpeedTest: started, stand still until the title no longer shows it\n");
}

void End(const char* how) {
	Current().reset();
	g_percent.store(-1, std::memory_order_relaxed);
	Apply(Switches());
	::Log::WriteToConsoleAndLog(std::string("SpeedTest: ") + how + "\n");
}

// frame_ms: the frame that just ended.
void Step(Test& test, Clock::time_point now, double frame_ms) {
	const auto elapsed = std::chrono::duration<double>(now - test.phase_start).count();
	if (test.sampling) {
		if (elapsed >= SampleSeconds + 1.0) {
			End("finished");
		}
		return;
	}
	auto& phase = test.phases[test.index];
	// Counts from the first frame boundary past the settling time.
	if (elapsed - frame_ms / 1e3 < SettleSeconds) {
		test.draws_start = Draws();
		return;
	}
	if (frame_ms < LongestMs) {
		phase.frames.push_back(frame_ms);
	}
	if (elapsed < SettleSeconds + MeasureSeconds) {
		return;
	}
	phase.draws = Draws() - test.draws_start;
	test.index++;
	test.phase_start = now;
	g_percent.store(static_cast<int>(test.index * 85u / test.phases.size()), std::memory_order_relaxed);
	if (test.index < test.phases.size()) {
		Apply(MaskOf(test.all, test.phases[test.index].without));
		return;
	}
	Report(test.phases);
	// Last, what this thread executes with everything on.
	Apply(test.all);
	test.sampling = true;
	::Common::BusyThreadSampler::SampleCurrentThread(SampleSeconds);
}

} // namespace

void OnFrame() {
	static auto last = Clock::now();
	const auto  now  = Clock::now();
	const auto  ms   = std::chrono::duration<double, std::milli>(now - last).count();
	last             = now;
	auto& test       = Current();
	if (g_toggled.exchange(false, std::memory_order_relaxed)) {
		if (test) {
			End("stopped");
		} else {
			Begin(now);
		}
		return;
	}
	if (test) {
		Step(*test, now, ms);
	} else {
		Apply(Switches());
	}
}

void ToggleTest() {
	g_toggled.store(true, std::memory_order_relaxed);
}

std::string TestStatus() {
	const auto percent = g_percent.load(std::memory_order_relaxed);
	return percent < 0 ? std::string {} : "[SPEED TEST " + std::to_string(percent) + "%, stand still] ";
}

} // namespace Libs::Graphics::DrawFeatures
