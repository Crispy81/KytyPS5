#include "graphics/host_gpu/renderer/commandRecorder.h"

#include "common/assert.h"
#include "common/logging/log.h"
#include "common/threadUsage.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <string_view>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace Libs::Graphics {

namespace {

using Clock = std::chrono::steady_clock;

// How long the thread looks for more work before it sleeps. Waking it takes longer than the pauses
// between two draws.
constexpr auto SPIN_TIME = std::chrono::microseconds(100);

void Pause() {
#if defined(__x86_64__) || defined(_M_X64)
	_mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
	asm volatile("yield");
#else
	std::this_thread::yield();
#endif
}

uint64_t NsSince(Clock::time_point start) {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count());
}

} // namespace

bool CommandRecorder::Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_RECORD_THREAD");
		// A second thread only helps where a core is left for it.
		return text != nullptr && *text != '\0' && *text != '0' &&
		       std::thread::hardware_concurrency() >= 6;
	}();
	return enabled;
}

CommandRecorder::CommandRecorder(uint64_t capacity)
    : m_capacity(capacity), m_storage(new std::byte[capacity + Alignment]) {
	EXIT_IF(!std::has_single_bit(capacity) || capacity < 4096);
	const auto address = reinterpret_cast<uintptr_t>(m_storage.get());
	m_ring             = m_storage.get() + ((Alignment - address % Alignment) % Alignment);
	m_thread           = std::thread([this] { ThreadRun(); });
}

CommandRecorder::~CommandRecorder() {
	Drain();
	m_stop.store(true);
	m_wake.fetch_add(1);
	m_wake.notify_one();
	m_thread.join();
}

void CommandRecorder::SetTarget(vk::CommandBuffer target) {
	EXIT_IF(Recording());
	m_target = target;
}

std::byte* CommandRecorder::Reserve(size_t bytes, Run run) {
	const uint64_t size = sizeof(Header) + ((bytes + Alignment - 1) & ~uint64_t {Alignment - 1});
	// A command and its copies must fit together, with the unused end of the ring between them.
	EXIT_IF(size > m_capacity / 8);
	auto offset = m_write_local & (m_capacity - 1);
	if (offset + size > m_capacity) {
		const auto rest = m_capacity - offset;
		WaitForSpace(rest);
		::new (static_cast<void*>(m_ring + offset)) Header {nullptr, rest};
		m_write_local += rest;
		offset = 0;
	}
	WaitForSpace(size);
	::new (static_cast<void*>(m_ring + offset)) Header {run, size};
	m_write_local += size;
	return m_ring + offset + sizeof(Header);
}

void CommandRecorder::WaitForSpace(uint64_t bytes) {
	if (m_write_local + bytes - m_read_seen <= m_capacity) {
		return;
	}
	m_read_seen = m_read.load(std::memory_order_acquire);
	if (m_write_local + bytes - m_read_seen <= m_capacity) {
		return;
	}
	m_full++;
	Publish();
	do {
		std::this_thread::yield();
		m_read_seen = m_read.load(std::memory_order_acquire);
	} while (m_write_local + bytes - m_read_seen > m_capacity);
}

void CommandRecorder::Publish() {
	if (m_published == m_write_local) {
		return;
	}
	m_published = m_write_local;
	// Sequentially consistent with the thread's check before it sleeps: one of the two sees the
	// other's store.
	m_write.store(m_write_local);
	if (m_sleeping.load()) {
		m_wake.fetch_add(1);
		m_wake.notify_one();
	}
}

void CommandRecorder::DrainQueued(const std::source_location& where) {
	Publish();
	if (m_read.load(std::memory_order_acquire) != m_write_local) {
		const auto start = Clock::now();
		for (uint32_t spins = 0; m_read.load(std::memory_order_acquire) != m_write_local; spins++) {
			if (spins < 4096) {
				Pause();
			} else {
				std::this_thread::yield();
			}
		}
		auto& waits = m_waits[{where.file_name(), where.line()}];
		waits.count++;
		waits.ns += NsSince(start);
	}
	m_read_seen = m_write_local;
	m_drained   = m_write_local;
}

void CommandRecorder::ThreadRun() {
	Common::ThreadUsage::NameCurrentThread("kyty-record");
	uint64_t read = 0;
	for (;;) {
		auto write = m_write.load(std::memory_order_acquire);
		if (read == write) {
			const auto start = Clock::now();
			while (read == write && Clock::now() - start < SPIN_TIME) {
				for (uint32_t i = 0; i < 32 && read == write; i++) {
					Pause();
					write = m_write.load(std::memory_order_acquire);
				}
			}
		}
		if (read == write) {
			const auto wake = m_wake.load();
			m_sleeping.store(true);
			if (m_write.load() == read) {
				if (m_stop.load()) {
					return;
				}
				m_sleeps.fetch_add(1, std::memory_order_relaxed);
				m_wake.wait(wake);
			}
			m_sleeping.store(false);
			continue;
		}
		const auto start = Clock::now();
		while (read != write) {
			const auto* const place  = m_ring + (read & (m_capacity - 1));
			const auto        header = *std::launder(reinterpret_cast<const Header*>(place));
			read += header.size;
			if (header.run != nullptr) {
				header.run(m_target, place + sizeof(Header));
				m_read.store(read, std::memory_order_release);
			}
		}
		m_busy_ns.fetch_add(NsSince(start), std::memory_order_relaxed);
	}
}

std::function<void()> CommandRecorder::TakeReport(double seconds) {
	std::vector<std::pair<std::pair<const char*, uint32_t>, Waits>> waits(m_waits.begin(),
	                                                                      m_waits.end());
	m_waits.clear();
	const auto commands = std::exchange(m_commands, 0);
	const auto full     = std::exchange(m_full, 0);
	const auto busy_ns  = m_busy_ns.exchange(0);
	const auto sleeps   = m_sleeps.exchange(0);
	const auto submits  = m_submissions.exchange(0);
	const auto submit_ns = m_submit_ns.exchange(0);
	return [seconds, commands, full, busy_ns, sleeps, submits, submit_ns,
	        waits = std::move(waits)]() mutable {
		Waits total;
		for (const auto& [where, wait]: waits) {
			total.count += wait.count;
			total.ns += wait.ns;
		}
		LOGF("RecordThread: %.0f commands/s, thread busy %.1f ms/s, slept %.0f/s | waited for it %.0f/s "
		     "%.1f ms/s, ring full %.1f/s\n",
		     static_cast<double>(commands) / seconds,
		     static_cast<double>(busy_ns) / 1e6 / seconds,
		     static_cast<double>(sleeps) / seconds,
		     static_cast<double>(total.count) / seconds, static_cast<double>(total.ns) / 1e6 / seconds,
		     static_cast<double>(full) / seconds);
		if (submits != 0) {
			LOGF("RecordThread: submitted %.0f/s, %.1f ms/s of its time\n",
			     static_cast<double>(submits) / seconds,
			     static_cast<double>(submit_ns) / 1e6 / seconds);
		}
		std::ranges::sort(waits, [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
		for (size_t i = 0; i < std::min<size_t>(waits.size(), 6); i++) {
			const auto& [where, wait] = waits[i];
			std::string_view file     = where.first;
			if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
				file.remove_prefix(slash + 1);
			}
			LOGF("RecordThread: waited %.0f/s %.1f ms/s at %.*s:%u\n",
			     static_cast<double>(wait.count) / seconds, static_cast<double>(wait.ns) / 1e6 / seconds,
			     static_cast<int>(file.size()), file.data(), where.second);
		}
	};
}

} // namespace Libs::Graphics
