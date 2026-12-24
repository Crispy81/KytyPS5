#include "common/drawBreakdown.h"

#include "common/debugCounters.h"
#include "common/logging/log.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace Common::DrawBreakdown {

namespace {

constexpr size_t MaxDraws   = 200'000;
constexpr size_t MaxTargets = 14;

std::mutex        g_mutex;
std::vector<Draw> g_draws;       // Of the current frame.
uint64_t          g_dropped = 0; // Draws past MaxDraws.

using Counts = std::unordered_map<uint64_t, uint64_t>;

struct Target {
	const Draw*                  first       = nullptr;
	size_t                       first_index = 0;
	size_t                       last_index  = 0;
	uint64_t                     draws       = 0;
	uint64_t                     indirect    = 0;
	uint64_t                     indices     = 0;
	uint64_t                     uploaded    = 0;
	std::unordered_set<uint64_t> meshes;
	std::unordered_set<uint64_t> viewports;
	std::unordered_set<uint64_t> distinct; // Mesh, shaders, viewport and instance count.
	Counts                       vertex_shaders;
	Counts                       pixel_shaders;
};

std::string Top(const Counts& counts) {
	std::vector<std::pair<uint64_t, uint64_t>> sorted(counts.begin(), counts.end());
	const auto shown = std::min<size_t>(sorted.size(), 3);
	std::partial_sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(shown),
	                  sorted.end(),
	                  [](const auto& a, const auto& b) { return a.second > b.second; });
	std::string text = std::to_string(counts.size());
	for (size_t i = 0; i < shown; i++) {
		char item[64];
		std::snprintf(item, sizeof(item), " %016" PRIx64 "x%" PRIu64, sorted[i].first,
		              sorted[i].second);
		text += item;
	}
	return text;
}

void Report(const std::vector<Draw>& draws, uint64_t dropped, uint64_t frame_ns, bool long_frame) {
	using Key = std::tuple<uint64_t, uint64_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>;
	std::map<Key, Target> targets;
	for (size_t i = 0; i < draws.size(); i++) {
		const auto& draw   = draws[i];
		auto&       target = targets[Key {draw.color, draw.depth, draw.width, draw.height,
		                                  draw.format, draw.layer, draw.colors}];
		if (target.draws == 0) {
			target.first       = &draw;
			target.first_index = i;
		}
		target.last_index = i;
		target.draws++;
		target.indirect += draw.indirect != 0 ? 1u : 0u;
		target.indices += uint64_t {draw.indices} * draw.instances;
		target.uploaded += draw.uploaded;
		target.meshes.insert(draw.mesh);
		target.viewports.insert(draw.viewport);
		target.distinct.insert(Mix(
		    Mix(Mix(Mix(draw.mesh, draw.vertex_shader), draw.pixel_shader), draw.viewport),
		    draw.instances));
		target.vertex_shaders[draw.vertex_shader]++;
		target.pixel_shaders[draw.pixel_shader]++;
	}
	std::vector<const Target*> sorted;
	sorted.reserve(targets.size());
	for (const auto& [key, target]: targets) {
		sorted.push_back(&target);
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const Target* a, const Target* b) { return a->draws > b->draws; });
	LOGF("DrawBreakdown: %s frame of %.0f ms, %zu draws (%" PRIu64 " more not noted), %zu targets\n",
	     long_frame ? "long" : "normal", static_cast<double>(frame_ns) / 1e6, draws.size(), dropped,
	     sorted.size());
	for (size_t i = 0; i < std::min(sorted.size(), MaxTargets); i++) {
		const auto& target = *sorted[i];
		const auto& first  = *target.first;
		LOGF("DrawBreakdown:   draws=%" PRIu64 " color=0x%010" PRIx64 " depth=0x%010" PRIx64
		     " %ux%u format=%u layer=%u colors=%u span=%zu-%zu indirect=%" PRIu64
		     " indices=%" PRIu64 " meshes=%zu viewports=%zu distinct=%zu upload=%" PRIu64
		     "KiB vs=%s ps=%s\n",
		     target.draws, first.color, first.depth, first.width, first.height, first.format,
		     first.layer, first.colors, target.first_index, target.last_index, target.indirect,
		     target.indices, target.meshes.size(), target.viewports.size(), target.distinct.size(),
		     target.uploaded >> 10u, Top(target.vertex_shaders).c_str(),
		     Top(target.pixel_shaders).c_str());
	}
}

} // namespace

void Note(Draw draw) {
	static uint64_t uploaded_before = 0;
	const auto      uploaded = DebugCounters::Get(DebugCounters::Counter::TextureUploadBytes);
	draw.uploaded            = uploaded - uploaded_before;
	uploaded_before          = uploaded;
	std::scoped_lock lock(g_mutex);
	if (g_draws.size() < MaxDraws) {
		g_draws.push_back(draw);
	} else {
		g_dropped++;
	}
}

void OnFlip(uint64_t frame_ns, bool long_frame) {
	// Called with FreezeTrace's lock held.
	static std::vector<Draw>                     draws;
	static std::chrono::steady_clock::time_point last_normal {};
	draws.clear();
	uint64_t dropped = 0;
	{
		std::scoped_lock lock(g_mutex);
		draws.swap(g_draws);
		dropped = std::exchange(g_dropped, 0);
	}
	const auto now = std::chrono::steady_clock::now();
	if (!long_frame) {
		if (draws.empty() || now - last_normal < std::chrono::seconds(10)) {
			return;
		}
		last_normal = now;
	}
	Report(draws, dropped, frame_ns, long_frame);
}

} // namespace Common::DrawBreakdown
