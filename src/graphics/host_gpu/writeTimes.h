#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_WRITETIMES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_WRITETIMES_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

namespace Libs::Graphics {

// The submission tick of the newest GPU write to each guest address. Not synchronized: the GPU
// thread owns it.
class WriteTimes final {
public:
	static constexpr uint64_t Unknown = 0;          // No write recorded, or only over a part.
	static constexpr uint64_t Pending = UINT64_MAX; // Bound for writing; its work is not recorded.

	// The range is bound for writing by work that records later.
	void Bind(uint64_t address, uint64_t size) {
		if (size == 0 || size > UINT64_MAX - address) {
			return;
		}
		const std::pair range {address, address + size};
		if (m_bound.empty() || m_bound.back() != range) {
			m_bound.push_back(range);
		}
	}

	// The work of every bound range is in the commands of `tick`. Ticks never go back.
	void Record(uint64_t tick) {
		for (const auto& [begin, end]: m_bound) {
			Assign(begin, end, tick);
		}
		m_bound.clear();
	}

	// The tick after which every recorded write to the range is done.
	[[nodiscard]] uint64_t Newest(uint64_t address, uint64_t size) const {
		const auto end = address + size;
		for (const auto& [first, last]: m_bound) {
			if (first < end && address < last) {
				return Pending;
			}
		}
		auto it = m_times.upper_bound(address);
		if (it == m_times.begin()) {
			return Unknown;
		}
		--it;
		uint64_t newest = Unknown;
		uint64_t next   = address;
		for (; it != m_times.end() && it->first <= next; ++it) {
			if (it->second.end <= next) {
				return Unknown;
			}
			newest = std::max(newest, it->second.tick);
			next   = it->second.end;
			if (next >= end) {
				return newest;
			}
		}
		return Unknown;
	}

	// Joins neighbours the GPU has finished with, whose exact ticks no longer matter.
	void Merge(uint64_t finished) {
		for (auto it = m_times.begin(); it != m_times.end();) {
			auto next = std::next(it);
			while (it->second.tick <= finished && next != m_times.end() &&
			       next->first == it->second.end && next->second.tick <= finished) {
				it->second.tick = std::max(it->second.tick, next->second.tick);
				it->second.end  = next->second.end;
				next            = m_times.erase(next);
			}
			it = next;
		}
	}

	[[nodiscard]] size_t Count() const noexcept { return m_times.size(); }

private:
	struct Time {
		uint64_t end;
		uint64_t tick;
	};

	void Assign(uint64_t begin, uint64_t end, uint64_t tick) {
		auto it = m_times.lower_bound(begin);
		if (it != m_times.end() && it->first == begin && it->second.end == end) {
			it->second.tick = tick;
			return;
		}
		if (it != m_times.begin()) {
			auto previous = std::prev(it);
			if (const auto old = previous->second; old.end > begin) {
				previous->second.end = begin;
				if (old.end > end) {
					m_times.emplace_hint(it, end, old);
				}
			}
		}
		while (it != m_times.end() && it->first < end) {
			const auto old = it->second;
			it             = m_times.erase(it);
			if (old.end > end) {
				m_times.emplace_hint(it, end, old);
				break;
			}
		}
		m_times.insert_or_assign(begin, Time {end, tick});
	}

	std::map<uint64_t, Time>                   m_times; // By first address; never overlapping.
	std::vector<std::pair<uint64_t, uint64_t>> m_bound;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_WRITETIMES_H_
