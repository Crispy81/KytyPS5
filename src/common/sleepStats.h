#pragma once

#include "common/hostProfile.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

// With KYTY_HOST_PROFILE=1: how long the game asks its threads to sleep, how long they really do,
// and which guest code asks for the shortest sleeps. Logged and reset with the PerfLog lines.
namespace Common::SleepStats {

inline constexpr std::array<uint64_t, 6> UpToNs {0, 50'000, 200'000, 1'000'000, 5'000'000,
                                                 UINT64_MAX};
inline constexpr std::array<const char*, 6> Names {"zero",    "to 50 us", "to 200 us",
                                                   "to 1 ms", "to 5 ms",  "longer"};

struct Bucket {
	std::atomic<uint64_t> count {0};
	std::atomic<uint64_t> asked_ns {0};
	std::atomic<uint64_t> slept_ns {0};
};
struct Caller {
	std::atomic<uint64_t> address {0};
	std::atomic<uint64_t> count {0};
	std::atomic<uint64_t> zero {0};
};

inline std::array<Bucket, UpToNs.size()> g_buckets;
// Callers of sleeps up to 200 us; a caller that finds its probes taken goes uncounted.
inline std::array<Caller, 64> g_callers;
inline std::atomic<uint64_t>  g_yields {0};
inline std::atomic<uint64_t>  g_rests {0}; // Zero sleeps that rested (KYTY_SLEEP_YIELD=2).

inline void Add(uint64_t asked_ns, uint64_t slept_ns, uint64_t caller) noexcept {
	size_t index = 0;
	while (asked_ns > UpToNs[index]) {
		index++;
	}
	auto& bucket = g_buckets[index];
	bucket.count.fetch_add(1, std::memory_order_relaxed);
	bucket.asked_ns.fetch_add(asked_ns, std::memory_order_relaxed);
	bucket.slept_ns.fetch_add(slept_ns, std::memory_order_relaxed);
	if (index > 2) {
		return;
	}
	const auto first = static_cast<size_t>((caller * 0x9e3779b97f4a7c15ull) >> 58u);
	for (size_t probe = 0; probe < 4; probe++) {
		auto&    entry = g_callers[(first + probe) % g_callers.size()];
		uint64_t owner = entry.address.load(std::memory_order_relaxed);
		if (owner == 0 && entry.address.compare_exchange_strong(owner, caller)) {
			owner = caller;
		}
		if (owner == caller) {
			entry.count.fetch_add(1, std::memory_order_relaxed);
			entry.zero.fetch_add(asked_ns == 0 ? 1 : 0, std::memory_order_relaxed);
			return;
		}
	}
}

// Calls bucket_log(name, count_per_s, asked_ms_per_s, slept_ms_per_s) for each length and
// caller_log(address, count_per_s, zero_per_s) for callers above 1000 sleeps/s.
template <typename BucketLog, typename CallerLog>
void Report(double seconds, BucketLog&& bucket_log, CallerLog&& caller_log) {
	const auto take = [seconds](std::atomic<uint64_t>& value) {
		return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / seconds;
	};
	for (size_t i = 0; i < g_buckets.size(); i++) {
		auto&      bucket = g_buckets[i];
		const auto count  = take(bucket.count);
		const auto asked  = take(bucket.asked_ns) / 1e6;
		const auto slept  = take(bucket.slept_ns) / 1e6;
		if (count > 0) {
			bucket_log(Names[i], count, asked, slept);
		}
	}
	for (auto& entry: g_callers) {
		const auto count = take(entry.count);
		const auto zero  = take(entry.zero);
		if (count > 1000) {
			caller_log(entry.address.load(std::memory_order_relaxed), count, zero);
		}
	}
}

} // namespace Common::SleepStats
