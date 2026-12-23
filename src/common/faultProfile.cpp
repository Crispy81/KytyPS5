#include "common/faultProfile.h"

#include "common/common.h"
#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cinttypes>
#include <functional>
#include <thread>
#include <utility>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#endif

namespace Common::FaultProfile {
namespace {

uint64_t NowNs() noexcept {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}

uint64_t ThreadId() noexcept {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	return GetCurrentThreadId();
#else
	return std::hash<std::thread::id> {}(std::this_thread::get_id()) | 1u;
#endif
}

struct Entry {
	std::atomic<uint64_t> key {0};
	std::atomic<uint64_t> count {0};
	std::atomic<uint64_t> ns {0};
	std::atomic<uint64_t> writes {0};
	std::atomic<uint64_t> images {0};
	std::atomic<uint64_t> readbacks {0};
	std::atomic<uint64_t> last {0}; // The latest instruction (blocks) or address (instructions).
};

struct Row {
	uint64_t key = 0, count = 0, ns = 0, writes = 0, images = 0, readbacks = 0, last = 0;
};

// Fixed and lock-free: a fault can arrive while its thread holds any lock, the heap's included.
template <size_t Size>
struct Table {
	static_assert((Size & (Size - 1)) == 0);
	std::array<Entry, Size> entries {};
	std::atomic<uint64_t>   dropped {0};

	Entry* Find(uint64_t key) noexcept {
		const auto hash = static_cast<size_t>((key * 0x9E3779B97F4A7C15ull) >> 40u);
		for (size_t probe = 0; probe < 16; probe++) {
			auto&    entry = entries[(hash + probe) & (Size - 1)];
			uint64_t found = entry.key.load(std::memory_order_relaxed);
			if (found == key ||
			    (found == 0 && (entry.key.compare_exchange_strong(found, key) || found == key))) {
				return &entry;
			}
		}
		dropped.fetch_add(1, std::memory_order_relaxed);
		return nullptr;
	}

	void Add(uint64_t key, uint64_t ns, bool write, uint32_t tags, uint64_t last) noexcept {
		if (auto* entry = Find(key); entry != nullptr) {
			entry->count.fetch_add(1, std::memory_order_relaxed);
			entry->ns.fetch_add(ns, std::memory_order_relaxed);
			if (write) entry->writes.fetch_add(1, std::memory_order_relaxed);
			if ((tags & TagImage) != 0) entry->images.fetch_add(1, std::memory_order_relaxed);
			if ((tags & TagReadback) != 0) entry->readbacks.fetch_add(1, std::memory_order_relaxed);
			entry->last.store(last, std::memory_order_relaxed);
		}
	}

	// Faults landing meanwhile can lose a count; the rates do not need better.
	std::vector<Row> Take() {
		std::vector<Row> rows;
		for (auto& entry: entries) {
			if (entry.key.load(std::memory_order_relaxed) == 0) continue;
			Row row;
			row.key       = entry.key.load(std::memory_order_relaxed);
			row.count     = entry.count.exchange(0, std::memory_order_relaxed);
			row.ns        = entry.ns.exchange(0, std::memory_order_relaxed);
			row.writes    = entry.writes.exchange(0, std::memory_order_relaxed);
			row.images    = entry.images.exchange(0, std::memory_order_relaxed);
			row.readbacks = entry.readbacks.exchange(0, std::memory_order_relaxed);
			row.last      = entry.last.load(std::memory_order_relaxed);
			entry.key.store(0, std::memory_order_relaxed);
			if (row.count != 0) rows.push_back(row);
		}
		return rows;
	}
};

Table<16384> g_blocks;       // vaddr >> 16
Table<65536> g_pages;        // vaddr >> 12
Table<8192>  g_instructions; // faulting instruction
Table<512>   g_threads;

struct KindSum {
	std::atomic<uint64_t> count {0};
	std::atomic<uint64_t> ns {0};
	std::atomic<uint64_t> max_ns {0};
	std::atomic<uint64_t> images {0};
	std::atomic<uint64_t> readbacks {0};
	std::atomic<uint64_t> over_100us {0};
	std::atomic<uint64_t> over_100us_ns {0};
};
std::array<KindSum, static_cast<size_t>(Kind::Count)> g_kinds;

constexpr std::array<const char*, static_cast<size_t>(Kind::Count)> KindNames {
    "walker-load", "gpu-thread-read", "gpu-thread-write", "game-read", "game-write"};

std::atomic<uint64_t> g_probe_page {0};

// An instruction as an offset in the emulator where it is one, else as an address.
struct CodeName {
	const char* where;
	uint64_t    offset;
};
CodeName NameCode(uint64_t address) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static const auto [base, end] = [] {
		const auto  start = reinterpret_cast<uint64_t>(GetModuleHandleA(nullptr));
		const auto* dos   = reinterpret_cast<const IMAGE_DOS_HEADER*>(start);
		const auto* nt    = reinterpret_cast<const IMAGE_NT_HEADERS*>(start + dos->e_lfanew);
		return std::pair {start, start + nt->OptionalHeader.SizeOfImage};
	}();
	if (address >= base && address < end) return {"exe+", address - base};
#endif
	return {"", address};
}

void LogRows(const char* what, std::vector<Row>& rows, double seconds, uint32_t shift,
             bool key_is_code) {
	const auto log = [&](const char* order, size_t limit) {
		for (size_t i = 0; i < (std::min)(limit, rows.size()); i++) {
			const auto& row  = rows[i];
			const auto  code = NameCode(key_is_code ? row.key : row.last);
			const auto  addr = key_is_code ? row.last : row.key << shift;
			LOGF("FaultProfile:   %s by %s: addr=0x%" PRIx64 " code=%s0x%" PRIx64
			     " %.0f/s %.1f ms/s writes=%.0f/s images=%.0f/s readbacks=%.0f/s\n",
			     what, order, addr, code.where, code.offset, static_cast<double>(row.count) / seconds,
			     static_cast<double>(row.ns) / 1e6 / seconds,
			     static_cast<double>(row.writes) / seconds, static_cast<double>(row.images) / seconds,
			     static_cast<double>(row.readbacks) / seconds);
		}
	};
	std::ranges::sort(rows, [](const Row& a, const Row& b) { return a.count > b.count; });
	log("count", 12);
	std::ranges::sort(rows, [](const Row& a, const Row& b) { return a.ns > b.ns; });
	log("time", 8);
}

// The cost of a whole fault: the kernel's dispatch, this handler and one page protection change.
// Measured while the game runs, so it includes the contention the game's own faults meet.
void Probe() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static auto* const page = static_cast<uint8_t*>(
	    VirtualAlloc(nullptr, 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
	if (page == nullptr) return;
	constexpr size_t            Count = 32;
	std::array<uint64_t, Count> fault {};
	std::array<uint64_t, Count> protect {};
	page[0] = 1;
	for (size_t i = 0; i < Count; i++) {
		DWORD      old   = 0;
		const auto begin = NowNs();
		if (VirtualProtect(page, 0x1000, PAGE_READONLY, &old) == 0) return;
		const auto closed = NowNs();
		g_probe_page.store(reinterpret_cast<uint64_t>(page), std::memory_order_release);
		*static_cast<volatile uint8_t*>(page) = static_cast<uint8_t>(i);
		const auto done = NowNs();
		g_probe_page.store(0, std::memory_order_release);
		protect[i] = closed - begin;
		fault[i]   = done - closed;
	}
	std::ranges::sort(fault);
	std::ranges::sort(protect);
	LOGF("FaultProfile: probe: one fault with one protection change %.1f us median, %.1f best, "
	     "%.1f worst; a protection change alone %.1f us median, %.1f best, %.1f worst\n",
	     static_cast<double>(fault[Count / 2]) / 1e3, static_cast<double>(fault.front()) / 1e3,
	     static_cast<double>(fault.back()) / 1e3, static_cast<double>(protect[Count / 2]) / 1e3,
	     static_cast<double>(protect.front()) / 1e3, static_cast<double>(protect.back()) / 1e3);
#endif
}

} // namespace

Scope::Scope(uint64_t vaddr, uint64_t instruction) noexcept
    : m_enabled(Enabled()), m_vaddr(vaddr), m_instruction(instruction) {
	if (m_enabled) {
		m_tags  = t_tags;
		t_tags  = 0;
		m_start = NowNs();
	}
}

Scope::~Scope() {
	if (!m_enabled) return;
	const auto ns    = NowNs() - m_start;
	const auto tags  = t_tags;
	const bool write = m_kind == Kind::GameWrite || m_kind == Kind::GpuThreadWrite;
	t_tags           = m_tags;
	auto& kind       = g_kinds[static_cast<size_t>(m_kind)];
	kind.count.fetch_add(1, std::memory_order_relaxed);
	kind.ns.fetch_add(ns, std::memory_order_relaxed);
	if ((tags & TagImage) != 0) kind.images.fetch_add(1, std::memory_order_relaxed);
	if ((tags & TagReadback) != 0) kind.readbacks.fetch_add(1, std::memory_order_relaxed);
	if (ns >= 100000) {
		kind.over_100us.fetch_add(1, std::memory_order_relaxed);
		kind.over_100us_ns.fetch_add(ns, std::memory_order_relaxed);
	}
	for (auto most = kind.max_ns.load(std::memory_order_relaxed);
	     ns > most && !kind.max_ns.compare_exchange_weak(most, ns, std::memory_order_relaxed);) {
	}
	g_blocks.Add(m_vaddr >> 16u, ns, write, tags, m_instruction);
	g_pages.Add(m_vaddr >> 12u, ns, write, tags, m_instruction);
	g_instructions.Add(m_instruction, ns, write, tags, m_vaddr);
	g_threads.Add(ThreadId(), ns, write, tags, m_instruction);
}

bool HandleProbe(uint64_t vaddr) noexcept {
	const auto page = g_probe_page.load(std::memory_order_acquire);
	if (page == 0 || (vaddr & ~uint64_t {0xfff}) != page) return false;
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	DWORD old = 0;
	return VirtualProtect(reinterpret_cast<void*>(page), 0x1000, PAGE_READWRITE, &old) != 0;
#else
	return false;
#endif
}

void Report(double seconds) {
	if (!Enabled()) return;
	Probe();
	for (size_t i = 0; i < g_kinds.size(); i++) {
		auto&      kind   = g_kinds[i];
		const auto count  = kind.count.exchange(0, std::memory_order_relaxed);
		const auto ns     = kind.ns.exchange(0, std::memory_order_relaxed);
		const auto max    = kind.max_ns.exchange(0, std::memory_order_relaxed);
		const auto images = kind.images.exchange(0, std::memory_order_relaxed);
		const auto reads  = kind.readbacks.exchange(0, std::memory_order_relaxed);
		const auto slow   = kind.over_100us.exchange(0, std::memory_order_relaxed);
		const auto slowns = kind.over_100us_ns.exchange(0, std::memory_order_relaxed);
		if (count == 0) continue;
		LOGF("FaultProfile: %-16s %.0f/s, handler %.1f ms/s (%.2f us each, worst %.1f ms), "
		     "images %.0f/s, readbacks %.0f/s, over 100 us: %.0f/s taking %.1f ms/s\n",
		     KindNames[i], static_cast<double>(count) / seconds,
		     static_cast<double>(ns) / 1e6 / seconds,
		     static_cast<double>(ns) / 1e3 / static_cast<double>(count),
		     static_cast<double>(max) / 1e6, static_cast<double>(images) / seconds,
		     static_cast<double>(reads) / seconds, static_cast<double>(slow) / seconds,
		     static_cast<double>(slowns) / 1e6 / seconds);
	}
	auto       pages   = g_pages.Take();
	auto       blocks  = g_blocks.Take();
	auto       code    = g_instructions.Take();
	auto       threads = g_threads.Take();
	const auto dropped = g_pages.dropped.exchange(0) + g_blocks.dropped.exchange(0) +
	                     g_instructions.dropped.exchange(0) + g_threads.dropped.exchange(0);
	// How often the same page faults again: many repeats mean pages closed and opened in turn.
	std::array<uint64_t, 5> repeats {};
	for (const auto& page: pages) {
		repeats[page.count == 1 ? 0 : page.count < 8 ? 1 : page.count < 32 ? 2 : page.count < 128 ? 3 : 4] +=
		    page.count;
	}
	LOGF("FaultProfile: %zu pages in %zu blocks from %zu instructions, %" PRIu64
	     " not counted; faults/s by how often their page faulted in this period: once %.0f, "
	     "2-7 %.0f, 8-31 %.0f, 32-127 %.0f, more %.0f\n",
	     pages.size(), blocks.size(), code.size(), dropped, static_cast<double>(repeats[0]) / seconds,
	     static_cast<double>(repeats[1]) / seconds, static_cast<double>(repeats[2]) / seconds,
	     static_cast<double>(repeats[3]) / seconds, static_cast<double>(repeats[4]) / seconds);
	LogRows("block", blocks, seconds, 16, false);
	LogRows("instruction", code, seconds, 0, true);
	std::ranges::sort(threads, [](const Row& a, const Row& b) { return a.ns > b.ns; });
	for (size_t i = 0; i < std::min<size_t>(threads.size(), 16); i++) {
		LOGF("FaultProfile:   thread tid=%" PRIu64 " %.0f/s %.1f ms/s writes=%.0f/s\n",
		     threads[i].key, static_cast<double>(threads[i].count) / seconds,
		     static_cast<double>(threads[i].ns) / 1e6 / seconds,
		     static_cast<double>(threads[i].writes) / seconds);
	}
}

} // namespace Common::FaultProfile
