#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_

#include "common/assert.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionDefinitions.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h>
#undef MemoryBarrier
#elif defined(__APPLE__)
#include <pthread.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::Graphics {

class TrackingSpinLock final {
public:
	void lock() noexcept {
		const auto thread = CurrentThread();
		while (m_lock.test_and_set(std::memory_order_acquire)) {
			EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) == thread);
			// Wait on reads, so the holder's cache line is not written until the lock is free.
			while (m_lock.test(std::memory_order_relaxed)) {
#if defined(__x86_64__) || defined(_M_X64)
				_mm_pause();
#elif defined(_M_ARM64)
				__yield();
#elif defined(__aarch64__)
				asm volatile("yield");
#endif
			}
		}
		m_owner.store(thread, std::memory_order_relaxed);
	}
	// True when the calling thread holds the lock.
	[[nodiscard]] bool HeldByCurrentThread() const noexcept {
		return m_owner.load(std::memory_order_relaxed) == CurrentThread();
	}
	void unlock() noexcept {
		EXIT_NOT_IMPLEMENTED(m_owner.load(std::memory_order_relaxed) != CurrentThread());
		m_owner.store(0, std::memory_order_relaxed);
		m_lock.clear(std::memory_order_release);
	}

private:
	static uint32_t CurrentThread() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		return GetCurrentThreadId();
#elif defined(__APPLE__)
		// mach thread port is a nonzero per-thread id (0 is the "no owner" sentinel).
		static thread_local const uint32_t tid =
		    static_cast<uint32_t>(pthread_mach_thread_np(pthread_self()));
		return tid;
#elif defined(__linux__)
		static thread_local const uint32_t tid = static_cast<uint32_t>(::syscall(SYS_gettid));
		return tid;
#else
		EXIT("region tracking thread identity is unsupported on this platform\n");
#endif
	}

	std::atomic_flag     m_lock = ATOMIC_FLAG_INIT;
	std::atomic_uint32_t m_owner {0};
};

static_assert(std::atomic_uint32_t::is_always_lock_free);

// Pages opened together with the one a write faulted on.
struct OpenedPages {
	uint32_t repeated   = 0; // Were written together with it before.
	uint32_t sequential = 0; // Follow it in a run of ascending writes.
	uint32_t early      = 0; // Faulting pages an earlier batch had opened too soon.
};

class RegionManager final {
public:
	RegionManager(PageManager& page_manager, uint64_t cpu_addr)
	    : m_page_manager(page_manager), m_cpu_addr(cpu_addr) {
		m_cpu_dirty.Fill();
	}

	KYTY_CLASS_NO_COPY(RegionManager);

	template <DirtySource source>
	[[nodiscard]] bool IsModified(uint64_t offset, uint64_t size) const {
		const auto [start, end] = GetPageRange(offset, size);
		return GetBits<source>().Any(start, end);
	}

	template <DirtySource source, bool enable>
	void ChangeState(uint64_t offset, uint64_t size) {
		const auto [start, end] = GetPageRange(offset, size);
		if constexpr (source == DirtySource::Cpu && enable) {
			if (m_gpu_dirty.Any(start, end)) {
				EXIT("CPU dirty state conflicts with GPU dirty state\n");
			}
		}
		auto&      bits = GetBits<source>();
		RegionBits changed = enable ? RegionBits(~bits, start, end) : RegionBits(bits, start, end);
		if constexpr (enable) {
			bits.SetRange(start, end);
		} else {
			bits.UnsetRange(start, end);
		}
		if constexpr (source == DirtySource::Cpu) {
			UpdateProtection<!enable, false>(changed);
		} else {
			UpdateProtection<enable, true>(changed);
		}
	}

	template <DirtySource source, bool clear, typename Func>
	void ForEachModifiedRange(uint64_t offset, uint64_t size, Func&& func) {
		const auto [start, end] = GetPageRange(offset, size);
		auto&      bits         = GetBits<source>();
		if (!bits.Any(start, end)) {
			return;
		}
		RegionBits mask(bits, start, end);
		if constexpr (clear) {
			bits.UnsetRange(start, end);
			if constexpr (source == DirtySource::Cpu) {
				UpdateProtection<true, false>(mask);
			} else {
				UpdateProtection<false, true>(mask);
			}
		}
		for (const auto [first, last]: mask) {
			func(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		}
	}

	// Opens a page for a CPU write, and with it pages likely to be written next: pages of its
	// 64-page block that faulted before, and the `sequential` pages after it. An opened page counts
	// as CPU-written, so a wrong guess costs an upload and never a missed write. `queue` gets the
	// span before any page opens, so no thread can write a page whose upload is not queued yet.
	// Under the lock; the page is not GPU-dirty.
	template <typename Queue>
	void OpenForWrite(uint64_t offset, bool repeat, uint64_t sequential, OpenedPages& result,
	                  Queue&& queue) {
		constexpr size_t  BlockPages = 64;
		constexpr uint8_t MaxLevel   = 8;
		const auto        page       = static_cast<size_t>(offset / TRACKER_PAGE_SIZE);
		const auto        closed     = [this](size_t index) {
            return !m_cpu_dirty.Get(index) && !m_gpu_dirty.Get(index);
		};
		RegionBits opened;
		if (repeat && closed(page)) {
			// A page may be opened for its neighbours' faults as often as its level says before it
			// has to fault itself again. Faulting earlier means it was opened too soon.
			auto& level  = m_repeat_level[page];
			auto& credit = m_repeat_credit[page];
			if (credit == 0) {
				level = level == 0 ? uint8_t {1} : std::min<uint8_t>(level * 2, MaxLevel);
			} else if (credit < level) {
				level /= 2;
				result.early++;
			}
			credit           = level;
			const auto first = page - page % BlockPages;
			for (auto index = first; index < first + BlockPages; index++) {
				if (index != page && m_repeat_credit[index] != 0 && closed(index)) {
					m_repeat_credit[index]--;
					opened.Set(index);
					result.repeated++;
				}
			}
		}
		if (closed(page)) {
			opened.Set(page);
		}
		const auto end = std::min<uint64_t>(page + 1 + sequential, TRACKER_REGION_PAGES);
		for (auto index = page + 1; index < end; index++) {
			if (closed(index) && !opened.Get(index)) {
				opened.Set(index);
				result.sequential++;
			}
		}
		if (opened.None()) {
			return;
		}
		for (const auto [first, last]: opened) {
			m_cpu_dirty.SetRange(first, last);
		}
		const auto first = opened.FirstRange().first;
		const auto last  = opened.LastRange().second;
		queue(m_cpu_addr + first * TRACKER_PAGE_SIZE, (last - first) * TRACKER_PAGE_SIZE);
		UpdateProtection<false, false>(opened);
	}

	TrackingSpinLock lock;

private:
	// CPU-dirty pages are not write-watched; GPU-dirty pages are read-watched.
	template <bool track, bool is_read>
	void UpdateProtection(RegionBits& changed) {
		if (!changed.None()) {
			m_page_manager.UpdatePageWatchersForRegion<track, is_read>(m_cpu_addr, changed);
		}
	}

	template <DirtySource source>
	RegionBits& GetBits() {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	template <DirtySource source>
	const RegionBits& GetBits() const {
		if constexpr (source == DirtySource::Cpu) {
			return m_cpu_dirty;
		} else {
			return m_gpu_dirty;
		}
	}

	[[nodiscard]] static std::pair<size_t, size_t> GetPageRange(uint64_t offset, uint64_t size) {
		return {static_cast<size_t>(offset / TRACKER_PAGE_SIZE),
		        static_cast<size_t>((offset + size + TRACKER_PAGE_SIZE - 1) / TRACKER_PAGE_SIZE)};
	}

	PageManager& m_page_manager;
	uint64_t     m_cpu_addr = 0;
	RegionBits   m_cpu_dirty;
	RegionBits   m_gpu_dirty;

	std::array<uint8_t, TRACKER_REGION_PAGES> m_repeat_level {};
	std::array<uint8_t, TRACKER_REGION_PAGES> m_repeat_credit {};
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_REGIONMANAGER_H_
