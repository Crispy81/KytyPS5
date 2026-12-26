#ifndef EMULATOR_SRC_COMMON_FRAMETIMING_H_
#define EMULATOR_SRC_COMMON_FRAMETIMING_H_

#include <atomic>
#include <chrono>
#include <cstdint>

// Flip-to-flip intervals: the worst one and the hitches (long frames) since the last Take().
namespace Common::FrameTiming {

namespace Detail {
inline std::atomic<int64_t>  g_last_ns {0};
inline std::atomic<uint64_t> g_worst_ns {0};
inline std::atomic<uint64_t> g_over_50ms {0};
inline std::atomic<uint64_t> g_over_100ms {0};
inline std::atomic<uint64_t> g_over_17ms {0}; // 17.5: a 60 fps picture came late.
inline std::atomic<uint64_t> g_over_25ms {0};
inline std::atomic<uint64_t> g_over_33ms {0}; // 33.4
} // namespace Detail

[[nodiscard]] inline int64_t NowNs() {
	return std::chrono::duration_cast<std::chrono::nanoseconds>(
	           std::chrono::steady_clock::now().time_since_epoch())
	    .count();
}

// The time since the last flip, 0 before the first.
[[nodiscard]] inline uint64_t SinceFlipNs() {
	const auto last = Detail::g_last_ns.load(std::memory_order_relaxed);
	const auto now  = NowNs();
	return last == 0 || now <= last ? 0 : static_cast<uint64_t>(now - last);
}

// Returns the time since the previous flip, 0 at the first.
inline uint64_t OnFlip() {
	using namespace Detail;
	const int64_t now  = NowNs();
	const int64_t last = g_last_ns.exchange(now, std::memory_order_relaxed);
	if (last == 0 || now <= last) {
		return 0;
	}
	const auto interval = static_cast<uint64_t>(now - last);
	auto       worst    = g_worst_ns.load(std::memory_order_relaxed);
	while (interval > worst &&
	       !g_worst_ns.compare_exchange_weak(worst, interval, std::memory_order_relaxed)) {
	}
	if (interval > 17'500'000u) {
		g_over_17ms.fetch_add(1, std::memory_order_relaxed);
		if (interval > 25'000'000u) {
			g_over_25ms.fetch_add(1, std::memory_order_relaxed);
		}
		if (interval > 33'400'000u) {
			g_over_33ms.fetch_add(1, std::memory_order_relaxed);
		}
	}
	if (interval > 50'000'000u) {
		g_over_50ms.fetch_add(1, std::memory_order_relaxed);
	}
	if (interval > 100'000'000u) {
		g_over_100ms.fetch_add(1, std::memory_order_relaxed);
	}
	return interval;
}

struct Window {
	uint64_t worst_ns    = 0;
	uint64_t over_50ms   = 0;
	uint64_t over_100ms  = 0;
	uint64_t over_17ms   = 0;
	uint64_t over_25ms   = 0;
	uint64_t over_33ms   = 0;
};

inline Window Take() {
	using namespace Detail;
	return {g_worst_ns.exchange(0, std::memory_order_relaxed),
	        g_over_50ms.exchange(0, std::memory_order_relaxed),
	        g_over_100ms.exchange(0, std::memory_order_relaxed),
	        g_over_17ms.exchange(0, std::memory_order_relaxed),
	        g_over_25ms.exchange(0, std::memory_order_relaxed),
	        g_over_33ms.exchange(0, std::memory_order_relaxed)};
}

} // namespace Common::FrameTiming

#endif // EMULATOR_SRC_COMMON_FRAMETIMING_H_
