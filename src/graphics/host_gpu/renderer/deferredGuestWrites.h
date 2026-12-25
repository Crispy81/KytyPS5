#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DEFERREDGUESTWRITES_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DEFERREDGUESTWRITES_H_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <span>

namespace Libs::Graphics {

// Buffer reads over counters still queued, for the KYTY_LABEL_PASS log: they get the old bytes.
inline uint64_t g_queued_counter_reads = 0; // GPU thread.

// The guest-memory writes that wait for the host GPU: occlusion counters and the labels after them
// (KYTY_OCCLUSION_DEFER). The GPU thread issues them in batches, the priority thread stores each
// batch in order and completes it, and the GPU thread then applies it, telling the caches of the
// stores. Everything but Complete belongs to the GPU thread.
class DeferredGuestWrites {
public:
	struct Write {
		uint64_t address = 0;
		uint64_t size    = 0;
		uint64_t value   = 0; // Of a label.
		bool     label   = false;
	};
	static constexpr uint64_t MaxWriteSize = 256;

	// The batch's number, for Complete. The tick is the one its operation waits for.
	uint64_t Issue(std::span<const Write> writes, uint64_t tick) {
		m_issued++;
		m_tick = tick;
		for (const auto& write: writes) {
			m_writes.push_back({m_issued, write});
			auto& range = m_ranges[write.address];
			range       = {std::max(range.end, write.address + write.size), m_issued};
			if (!write.label) {
				m_counters_begin = std::min(m_counters_begin, write.address);
				m_counters_end   = std::max(m_counters_end, write.address + write.size);
			}
		}
		return m_issued;
	}
	void Complete(uint64_t batch) {
		m_completed.store(batch, std::memory_order_release);
		m_completed.notify_all();
	}

	// Nothing left to store or to apply.
	[[nodiscard]] bool     Empty() const { return m_writes.empty(); }
	[[nodiscard]] bool     Outstanding() const { return Completed() != m_issued; }
	[[nodiscard]] uint64_t Tick() const { return m_tick; }
	[[nodiscard]] uint64_t BatchesLeft() const { return m_issued - Completed(); }

	// Whether an unapplied write covers a byte of the range.
	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const {
		const auto first = address < MaxWriteSize ? 0 : address - MaxWriteSize;
		for (auto it = m_ranges.lower_bound(first);
		     it != m_ranges.end() && (it->first < address || it->first - address < size); ++it) {
			if (it->second.end > address) {
				return true;
			}
		}
		return false;
	}

	// The value the bytes get from the newest unapplied write over them, when that is a label over
	// all of them.
	[[nodiscard]] bool NewestLabel(uint64_t address, uint64_t size, uint64_t* value) const {
		for (auto it = m_writes.rbegin(); it != m_writes.rend(); ++it) {
			const auto& write = it->write;
			if (write.address >= address + size || address >= write.address + write.size) {
				continue;
			}
			if (!write.label || write.address > address ||
			    write.address + write.size < address + size || write.size > sizeof(uint64_t)) {
				return false;
			}
			const auto shifted = write.value >> ((address - write.address) * 8u);
			*value = size >= sizeof(uint64_t) ? shifted : shifted & ((1ull << (size * 8u)) - 1u);
			return true;
		}
		return false;
	}

	// Whether unapplied counters may cover a byte of the range; cheap when they are elsewhere.
	[[nodiscard]] bool MayOverlapCounters(uint64_t address, uint64_t size) const {
		return address < m_counters_end && m_counters_begin < address + size &&
		       std::ranges::any_of(m_writes, [&](const Entry& entry) {
			       return !entry.write.label && entry.write.address < address + size &&
			              address < entry.write.address + entry.write.size;
		       });
	}

	// Blocks until every issued batch is stored. The work it waits for must be submitted.
	void Wait() const {
		for (auto completed = Completed(); completed != m_issued; completed = Completed()) {
			m_completed.wait(completed, std::memory_order_acquire);
		}
	}

	// Hands over each stored write once, in order.
	template <typename Func>
	void Apply(Func&& func) {
		const auto completed = Completed();
		while (!m_writes.empty() && m_writes.front().batch <= completed) {
			const auto entry = m_writes.front();
			m_writes.pop_front();
			// A later write to the same address keeps the range.
			if (const auto range = m_ranges.find(entry.write.address);
			    range != m_ranges.end() && range->second.batch == entry.batch) {
				m_ranges.erase(range);
			}
			func(entry.write);
		}
		if (m_writes.empty()) {
			m_counters_begin = UINT64_MAX;
			m_counters_end   = 0;
		}
	}

private:
	struct Entry {
		uint64_t batch = 0;
		Write    write;
	};
	struct Range {
		uint64_t end   = 0;
		uint64_t batch = 0;
	};

	[[nodiscard]] uint64_t Completed() const { return m_completed.load(std::memory_order_acquire); }

	std::deque<Entry>         m_writes;
	std::map<uint64_t, Range> m_ranges;
	uint64_t                  m_counters_begin = UINT64_MAX; // Around all unapplied counters.
	uint64_t                  m_counters_end   = 0;
	uint64_t                  m_issued = 0;
	uint64_t                  m_tick   = 0;
	std::atomic<uint64_t>     m_completed {0};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_DEFERREDGUESTWRITES_H_
