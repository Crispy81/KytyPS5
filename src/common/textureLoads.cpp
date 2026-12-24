#include "common/textureLoads.h"

#include "common/freezeTrace.h"
#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <string>
#include <unordered_set>

namespace Common::TextureLoads {

namespace {

constexpr size_t LevelsCount = static_cast<size_t>(Levels::Count);

constexpr std::array<const char*, LevelsCount> LevelsNames {
    "all-used", "dropped",    "off",    "small-tail",  "not-block",
    "shape",    "compressed", "layout", "gpu-written", "larger-kept"};

struct Sum {
	uint64_t count  = 0;
	uint64_t loaded = 0;
	uint64_t full   = 0;
	uint64_t used   = 0;

	void Add(const Load& load) {
		count++;
		loaded += load.loaded;
		full += load.full;
		used += load.used;
	}
};

struct Totals {
	Sum                             all;
	std::array<Sum, LevelsCount>    by_levels {};
	std::array<uint64_t, 8>         base_levels {}; // The last one holds 7 and up.
	uint64_t                        min_lod        = 0;
	uint64_t                        repeats        = 0; // Loaded before in the same frame.
	uint64_t                        repeated_bytes = 0;

	void Add(const Load& load, bool repeat) {
		all.Add(load);
		by_levels[static_cast<size_t>(load.levels)].Add(load);
		base_levels[std::min<size_t>(load.base_level, base_levels.size() - 1)]++;
		min_lod += load.min_lod ? 1u : 0u;
		if (repeat) {
			repeats++;
			repeated_bytes += load.loaded;
		}
	}
};

std::mutex                   g_mutex;
Totals                       g_frame;
Totals                       g_window;
std::unordered_set<uint64_t> g_loaded; // Addresses of the current frame.

double MiB(uint64_t bytes) {
	return static_cast<double>(bytes) / 1048576.0;
}

void Report(const Totals& totals, const char* what, double ms) {
	std::string line;
	char        text[128];
	for (size_t i = 0; i < LevelsCount; i++) {
		const auto& sum = totals.by_levels[i];
		if (sum.count == 0) {
			continue;
		}
		std::snprintf(text, sizeof(text), " %s=%" PRIu64 "/%.0f/%.0f/%.0f", LevelsNames[i], sum.count,
		              MiB(sum.loaded), MiB(sum.full), MiB(sum.used));
		line += text;
	}
	line += " | base levels";
	for (const auto count: totals.base_levels) {
		std::snprintf(text, sizeof(text), " %" PRIu64, count);
		line += text;
	}
	LOGF("TextureLoads: %s of %.0f ms: %" PRIu64 " textures, loaded %.0f MiB, full size %.0f MiB, used "
	     "%.0f MiB, again in one frame %" PRIu64 " (%.0f MiB), min LOD %" PRIu64
	     " | count/loaded/full/used:%s\n",
	     what, ms, totals.all.count, MiB(totals.all.loaded), MiB(totals.all.full),
	     MiB(totals.all.used), totals.repeats, MiB(totals.repeated_bytes), totals.min_lod,
	     line.c_str());
}

} // namespace

bool Enabled() {
	return FreezeTrace::Enabled();
}

void Note(const Load& load) {
	if (!Enabled()) {
		return;
	}
	std::scoped_lock lock(g_mutex);
	const bool       repeat = !g_loaded.insert(load.address).second;
	g_frame.Add(load, repeat);
	g_window.Add(load, repeat);
}

void OnFlip(uint64_t frame_ns, bool long_frame) {
	// Called with FreezeTrace's lock held.
	static auto last = std::chrono::steady_clock::now();
	Totals      frame;
	Totals      window;
	const auto  now     = std::chrono::steady_clock::now();
	const auto  elapsed = std::chrono::duration<double, std::milli>(now - last).count();
	const bool  report  = elapsed >= 5000.0;
	{
		std::scoped_lock lock(g_mutex);
		frame   = g_frame;
		g_frame = {};
		g_loaded.clear();
		if (report) {
			window   = g_window;
			g_window = {};
		}
	}
	if (long_frame) {
		Report(frame, "long frame", static_cast<double>(frame_ns) / 1e6);
	}
	if (report) {
		last = now;
		Report(window, "window", elapsed);
	}
}

} // namespace Common::TextureLoads
