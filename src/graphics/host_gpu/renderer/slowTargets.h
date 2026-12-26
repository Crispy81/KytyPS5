#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLOWTARGETS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLOWTARGETS_H_

#include "common/logging/log.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// With KYTY_HOST_PROFILE: which color targets take long to look up, and in which way. GPU thread.
namespace Libs::Graphics::SlowTargets {

inline constexpr uint64_t SlowNs = 100'000;

// Left by the last FindImage: how it found its image, and what its color metadata needed.
inline thread_local const char* g_find  = "";
inline thread_local const char* g_clear = "";

struct Entry {
	std::string what;
	uint64_t    count  = 0;
	uint64_t    ns     = 0;
	uint64_t    max_ns = 0;
};
using Entries = std::map<std::tuple<uint64_t, const char*, const char*>, Entry>;
inline Entries g_entries;

template <typename Describe>
void Note(uint64_t address, uint64_t ns, Describe&& describe) {
	if (ns < SlowNs || (g_entries.size() >= 512 && !g_entries.contains({address, g_find, g_clear}))) {
		return;
	}
	auto& entry = g_entries[{address, g_find, g_clear}];
	if (entry.count == 0) {
		entry.what = describe();
	}
	entry.count++;
	entry.ns += ns;
	entry.max_ns = std::max(entry.max_ns, ns);
}

// The entries since the last call. GPU thread.
[[nodiscard]] inline Entries Take() {
	return std::exchange(g_entries, {});
}

// Any thread.
inline void Report(const Entries& entries, double seconds) {
	std::vector<std::pair<std::tuple<uint64_t, const char*, const char*>, Entry>> list(
	    entries.begin(), entries.end());
	std::ranges::sort(list, [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	for (size_t i = 0; i < std::min<size_t>(list.size(), 6); i++) {
		const auto& [key, entry] = list[i];
		LOGF("SlowTargets: 0x%010" PRIx64 " %s found=%s clear=%s %.1f/s %.2f ms/s longest %.2f ms\n",
		     std::get<0>(key), entry.what.c_str(), std::get<1>(key), std::get<2>(key),
		     static_cast<double>(entry.count) / seconds,
		     static_cast<double>(entry.ns) / 1e6 / seconds, static_cast<double>(entry.max_ns) / 1e6);
	}
}

} // namespace Libs::Graphics::SlowTargets

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_SLOWTARGETS_H_
