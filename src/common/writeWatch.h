#ifndef EMULATOR_SRC_COMMON_WRITEWATCH_H_
#define EMULATOR_SRC_COMMON_WRITEWATCH_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <vector>

// Guest ranges whose holder must learn of writes the emulator makes through the backing alias,
// which page protection never sees (KYTY_COPY_IMAGE_RESTORE).
namespace Common::WriteWatch {

struct Range;

inline std::mutex            g_mutex;
inline std::vector<Range*>   g_ranges;
inline std::atomic<uint32_t> g_count {0};

struct Range {
	std::atomic<bool> written {false};

	Range() = default;
	~Range() { Clear(); }
	Range(const Range&)            = delete;
	Range& operator=(const Range&) = delete;

	void Set(uint64_t address, uint64_t size) {
		std::scoped_lock lock {g_mutex};
		begin = address;
		end   = address + size;
		written.store(false, std::memory_order_release);
		if (std::ranges::find(g_ranges, this) == g_ranges.end()) {
			g_ranges.push_back(this);
			g_count.store(static_cast<uint32_t>(g_ranges.size()), std::memory_order_release);
		}
	}
	void Clear() {
		std::scoped_lock lock {g_mutex};
		std::erase(g_ranges, this);
		g_count.store(static_cast<uint32_t>(g_ranges.size()), std::memory_order_release);
	}

	uint64_t begin = 0;
	uint64_t end   = 0;
};

// Called before and after each write, so a holder that checks in between is told as well.
inline void Note(uint64_t address, uint64_t size) {
	if (g_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	std::scoped_lock lock {g_mutex};
	for (auto* range: g_ranges) {
		if (range->begin < address + size && address < range->end) {
			range->written.store(true, std::memory_order_release);
		}
	}
}

} // namespace Common::WriteWatch

#endif // EMULATOR_SRC_COMMON_WRITEWATCH_H_
