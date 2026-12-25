#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <utility>

// KYTY_HOST_PROFILE=1: wall time spent inside named scopes, summed per name and logged by
// Common::HostProfile::Report. Scopes nest; each reports its inclusive time.
// KYTY_HOST_PROFILE=2: only the scopes of IsLight, a few per draw or dispatch, and in one draw of
// SampleEvery those of IsSampled, scaled up. All of them cost about 5 ms per frame where a game
// draws thousands of times, which hides what a change saves.
namespace Common::HostProfile {

struct Slot {
	const char*           name = nullptr;
	std::atomic<uint64_t> ns {0};
	std::atomic<uint64_t> count {0};
	bool                  light   = false; // Also timed at level 2.
	bool                  sampled = false; // Timed at level 2 in one draw of SampleEvery.
	// Of the sums, the calls of SlowNs or more: few dear calls or many cheap ones.
	std::atomic<uint64_t> slow_ns {0};
	std::atomic<uint64_t> slow_count {0};
	// The part of the sums already reported.
	uint64_t reported_ns         = 0;
	uint64_t reported_count      = 0;
	uint64_t reported_slow_ns    = 0;
	uint64_t reported_slow_count = 0;
};

// A prime, so a repeating pattern of draws does not always give the same ones.
inline constexpr uint32_t SampleEvery = 17;

inline constexpr size_t MaxSlots = 128;
inline constexpr uint64_t SlowNs = 20000;

namespace Detail {
inline std::array<Slot, MaxSlots> g_slots {};
inline std::atomic<size_t>        g_slot_count {0};
inline std::mutex                 g_mutex;
} // namespace Detail

// 0 off, 1 every scope, 2 the light ones.
[[nodiscard]] inline int Level() {
	static const int level = [] {
		const char* text = std::getenv("KYTY_HOST_PROFILE");
		if (text == nullptr || *text == '\0' || *text == '0') {
			return 0;
		}
		return *text == '2' ? 2 : 1;
	}();
	return level;
}

// Reports are wanted.
[[nodiscard]] inline bool Enabled() {
	return Level() != 0;
}

// Measurements taken per page or per binding are wanted too.
[[nodiscard]] inline bool Detailed() {
	return Level() == 1;
}

[[nodiscard]] constexpr bool IsLight(std::string_view name) {
	constexpr std::array<std::string_view, 26> names {
	    "targets.color-miss", "targets.depth-miss",
	    "gpu.process",      "draw",          "draw.execute", "draw.programs", "draw.targets",
	    "dispatch",         "dispatch.bind", "bda.sync",     "sched.submit",  "sched.wait",
	    "tex.create-image", "tex.delete-image", "copy.buffer", "readback.on-gpu-thread",
	    "img.allocate",     "img.format-check", "img.pool-flush",
	    "dispatch.program", "dispatch.bind.pipeline", "dispatch.bind.prepare",
	    "dispatch.bind.find-buffers", "dispatch.bind.images", "dispatch.bind.buffers",
	    "dispatch.bind.commit"};
	for (const auto light: names) {
		if (light == name) {
			return true;
		}
	}
	return false;
}

// The parts of a draw: too many to time each one of all draws.
[[nodiscard]] constexpr bool IsSampled(std::string_view name) {
	constexpr std::array<std::string_view, 23> names {
	    "targets.colors",        "targets.depth",        "targets.tile-clears",
	    "draw.execute.bindings", "draw.execute.vertex",  "draw.execute.pipeline",
	    "draw.execute.rest",     "draw.rest.targets",    "draw.rest.commit",
	    "draw.rest.state",       "draw.rest.emit",       "commit.transit",
	    "commit.push",           "desc.resolve-texture", "desc.resolve-texture-hit",
	    "desc.rebind-buffers",   "desc.upload",          "buf.obtain",
	    "buf.synchronize",       "tex.find-texture",     "prog.materialize",
	    "prog.find",             "prog.match"};
	for (const auto sampled: names) {
		if (sampled == name) {
			return true;
		}
	}
	return false;
}

[[nodiscard]] inline Slot* Register(const char* name) {
	std::scoped_lock lock(Detail::g_mutex);
	const auto       index = Detail::g_slot_count.load(std::memory_order_relaxed);
	if (index >= MaxSlots) {
		return nullptr;
	}
	Detail::g_slots[index].name    = name;
	Detail::g_slots[index].light   = IsLight(name);
	Detail::g_slots[index].sampled = IsSampled(name);
	Detail::g_slot_count.store(index + 1, std::memory_order_release);
	return &Detail::g_slots[index];
}

// Set on helper threads, whose time must not be added to the scopes the GPU thread reports.
inline thread_local bool g_muted = false;

// Set during the draws whose parts are timed at level 2.
inline thread_local bool g_sampling = false;

// One draw: picks every SampleEvery-th.
class SampledDraw {
public:
	SampledDraw() {
		if (Level() == 2) {
			static thread_local uint32_t draws = 0;
			g_sampling                         = ++draws % SampleEvery == 0;
		}
	}
	~SampledDraw() { g_sampling = false; }
	SampledDraw(const SampledDraw&)            = delete;
	SampledDraw& operator=(const SampledDraw&) = delete;
};

class Scope {
public:
	explicit Scope(Slot* slot): m_slot(Wanted(slot) && !g_muted ? slot : nullptr) {
		if (m_slot != nullptr) {
			m_start = std::chrono::steady_clock::now();
		}
	}
	~Scope() {
		if (m_slot != nullptr) {
			// A sampled time stands for the draws left out.
			const uint64_t weight = Level() == 2 && !m_slot->light ? SampleEvery : 1u;
			const auto ns = static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(
			        std::chrono::steady_clock::now() - m_start)
			        .count());
			m_slot->ns.fetch_add(ns * weight, std::memory_order_relaxed);
			m_slot->count.fetch_add(weight, std::memory_order_relaxed);
			if (ns >= SlowNs) {
				m_slot->slow_ns.fetch_add(ns * weight, std::memory_order_relaxed);
				m_slot->slow_count.fetch_add(weight, std::memory_order_relaxed);
			}
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	[[nodiscard]] static bool Wanted(const Slot* slot) {
		const auto level = Level();
		return level == 1 || (level == 2 && slot != nullptr &&
		                      (slot->light || (slot->sampled && g_sampling)));
	}

	Slot*                                 m_slot;
	std::chrono::steady_clock::time_point m_start {};
};

// Calls log(name, ms_per_s, count_per_s, slow_ms_per_s, slow_count_per_s) for each slot, for the
// time since the last call; slow: the calls of SlowNs or more. The sums
// themselves only grow. One thread.
template <typename Log>
void Report(double seconds, Log&& log) {
	const auto count = Detail::g_slot_count.load(std::memory_order_acquire);
	for (size_t i = 0; i < count; i++) {
		auto&      slot = Detail::g_slots[i];
		if (!Detailed() && !slot.light && !slot.sampled) {
			continue;
		}
		const auto total_ns    = slot.ns.load(std::memory_order_relaxed);
		const auto total_count = slot.count.load(std::memory_order_relaxed);
		const auto ns          = total_ns - std::exchange(slot.reported_ns, total_ns);
		const auto n           = total_count - std::exchange(slot.reported_count, total_count);
		const auto total_slow_ns    = slot.slow_ns.load(std::memory_order_relaxed);
		const auto total_slow_count = slot.slow_count.load(std::memory_order_relaxed);
		const auto slow_ns = total_slow_ns - std::exchange(slot.reported_slow_ns, total_slow_ns);
		const auto slow_n =
		    total_slow_count - std::exchange(slot.reported_slow_count, total_slow_count);
		log(slot.name, static_cast<double>(ns) / 1e6 / seconds, static_cast<double>(n) / seconds,
		    static_cast<double>(slow_ns) / 1e6 / seconds, static_cast<double>(slow_n) / seconds);
	}
}

} // namespace Common::HostProfile

#define KYTY_HOST_SCOPE_CAT2(a, b) a##b
#define KYTY_HOST_SCOPE_CAT(a, b)  KYTY_HOST_SCOPE_CAT2(a, b)
#define KYTY_HOST_SCOPE(name)                                                                      \
	static ::Common::HostProfile::Slot* const KYTY_HOST_SCOPE_CAT(kyty_host_slot_, __LINE__) =    \
	    ::Common::HostProfile::Register(name);                                                     \
	const ::Common::HostProfile::Scope KYTY_HOST_SCOPE_CAT(kyty_host_scope_, __LINE__)(           \
	    KYTY_HOST_SCOPE_CAT(kyty_host_slot_, __LINE__))
