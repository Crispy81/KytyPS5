#include "kernel/memory.h"
#include "graphics/host_gpu/renderer/cache/specGuard.h"

#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/flightRecorder.h"
#include "common/hostException.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "common/virtualMemory.h"
#include "common/writeWatch.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "libs/errno.h"
#include "libs/libs.h"
#include "loader/systemContent.h"

#include <string_view>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <magic_enum.hpp>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep
#ifndef MEM_RESERVE_PLACEHOLDER
#define MEM_RESERVE_PLACEHOLDER 0x00040000
#endif
#ifndef MEM_REPLACE_PLACEHOLDER
#define MEM_REPLACE_PLACEHOLDER 0x00004000
#endif
#ifndef MEM_PRESERVE_PLACEHOLDER
#define MEM_PRESERVE_PLACEHOLDER 0x00000002
#endif
#ifndef MEM_COALESCE_PLACEHOLDERS
#define MEM_COALESCE_PLACEHOLDERS 0x00000001
#endif
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace Libs::LibKernel::Memory {

namespace VirtualMemory = Common::VirtualMemory;

LIB_NAME("libkernel", "libkernel");

constexpr int PROT_CPU_READ  = 0x01;
constexpr int PROT_CPU_WRITE = 0x02;
constexpr int PROT_CPU_EXEC  = 0x04;
constexpr int PROT_GPU_READ  = 0x10;
constexpr int PROT_GPU_WRITE = 0x20;

constexpr uint64_t PAGE_TABLE_GRANULARITY       = 2ull * 1024ull * 1024ull;
constexpr uint64_t DEFAULT_FLEXIBLE_MEMORY_SIZE = 448ull * 1024ull * 1024ull;
// A game gets 12.5 GiB. A fixed 64 MiB cache and mapping table memory past the 64 MiB included
// for each of the CPU, GPU and AMM tables come off the top; flexible and direct memory share what
// is left. One 4 KiB table maps 2 MiB.
constexpr uint64_t GUEST_MEMORY_BUDGET   = 12800ull * 1024ull * 1024ull;
constexpr uint64_t RESERVED_CACHE_SIZE   = 64ull * 1024ull * 1024ull;
constexpr uint64_t INCLUDED_TABLE_MEMORY = 64ull * 1024ull * 1024ull;
constexpr uint64_t MAPPING_TABLE_SIZE    = 4ull * 1024ull;

static uint64_t                 g_guest_memory_size    = GUEST_MEMORY_BUDGET - RESERVED_CACHE_SIZE;
static uint64_t                 g_flexible_memory_size = DEFAULT_FLEXIBLE_MEMORY_SIZE;
static uint64_t                 g_cpu_table_memory     = INCLUDED_TABLE_MEMORY;
static uint64_t                 g_gpu_table_memory     = INCLUDED_TABLE_MEMORY;
static Graphics::RenderContext* g_gpu_resources        = nullptr;
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static void (*g_test_gpu_range)(bool, uint64_t, size_t) = nullptr;
#endif

static void NotePhysicalHistory(const char* what, uint64_t physical, uint64_t size) noexcept;

static Graphics::RenderContext& GetGpuResources() {
	EXIT_IF(g_gpu_resources == nullptr);
	return *g_gpu_resources;
}

static bool IsGpuAddressRange(uint64_t vaddr, uint64_t size) {
	return Graphics::GuestRange {vaddr, size}.Valid();
}

static void MapGpuRange(uint64_t vaddr, uint64_t size) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(true, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestMapNs);
	GetGpuResources().MapMemory(vaddr, size);
}

static void UnmapGpuRange(uint64_t vaddr, uint64_t size) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(false, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestUnmaps,
	                                               Common::DebugCounters::Counter::GuestUnmapNs);
	GetGpuResources().UnmapMemory(vaddr, size);
}

// Before mapping where nothing was mapped.
static void PrepareGpuRange(uint64_t vaddr, uint64_t size) {
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	if (g_test_gpu_range != nullptr) g_test_gpu_range(false, vaddr, size);
#endif
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size)) {
		return;
	}
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestUnmaps,
	                                               Common::DebugCounters::Counter::GuestUnmapNs);
	GetGpuResources().PrepareMap(vaddr, size);
}

// KYTY_MAP_LOG=0: no text for each mapping, protection and unmapping that succeeds. Games that
// stream textures make thousands of them in one frame.
static bool MapLogEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_MAP_LOG");
		return text == nullptr || *text != '0';
	}();
	return enabled;
}

static void RewatchGpuRange(uint64_t vaddr, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size) ||
	    !Config::RewatchAfterMprotectEnabled()) {
		return;
	}
	GetGpuResources().RewatchMemory(vaddr, size);
}

static bool DecodeMemoryProtection(int prot, VirtualMemory::Mode* mode) {
	EXIT_IF(mode == nullptr);

	constexpr int read_bits  = PROT_CPU_READ | PROT_GPU_READ | 0x40 | 0x100;
	constexpr int write_bits = PROT_CPU_WRITE | PROT_GPU_WRITE | 0x80 | 0x200;
	if ((prot & (read_bits | write_bits | PROT_CPU_EXEC)) == 0 && prot != 0) {
		return false;
	}

	// The host CPU also performs guest GPU, AMPR and ACP memory accesses.
	const bool host_write = (prot & write_bits) != 0;
	const bool host_read  = (prot & read_bits) != 0 || host_write;
	const bool cpu_exec   = (prot & PROT_CPU_EXEC) != 0;

	*mode = VirtualMemory::Mode::NoAccess;
	if (cpu_exec) {
		*mode = (host_write ? VirtualMemory::Mode::ExecuteReadWrite
		                    : (host_read ? VirtualMemory::Mode::ExecuteRead
		                                 : VirtualMemory::Mode::Execute));
	} else if (host_write) {
		*mode = VirtualMemory::Mode::ReadWrite;
	} else if (host_read) {
		*mode = VirtualMemory::Mode::Read;
	}

	return true;
}

static void CopyVirtualRangeName(char* dst, const char* name) {
	EXIT_IF(dst == nullptr);

	std::memset(dst, 0, KERNEL_MAXIMUM_NAME_LENGTH);

	if (name != nullptr) {
		std::strncpy(dst, name, KERNEL_MAXIMUM_NAME_LENGTH - 1);
	}
}

static bool VirtualRangesOverlap(uint64_t left_start, uint64_t left_size, uint64_t right_start,
                                 uint64_t right_size) {
	if (left_size == 0 || right_size == 0) {
		return false;
	}

	auto left_end = (UINT64_MAX - left_start < left_size ? UINT64_MAX : left_start + left_size);
	auto right_end =
	    (UINT64_MAX - right_start < right_size ? UINT64_MAX : right_start + right_size);

	return left_start < right_end && right_start < left_end;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
static callback_func_t       g_test_before_backing_map   = nullptr;
static callback_func_t       g_test_backing_read         = nullptr;
static uint64_t              g_test_backing_bytes_zeroed = 0;
static std::atomic<uint64_t> g_test_free_range_visits {0};
#endif

// A memory operation holds g_memory_operation_mutex throughout and reads state under it; it takes
// g_memory_state_mutex exclusively only while it changes state, never across a graphics call, a
// callback or a guest memory access. Readers outside an operation take the state lock shared.
static std::recursive_mutex g_memory_operation_mutex;
static std::shared_mutex    g_memory_state_mutex;

#include "memoryAddressSpace.inc"

enum class VirtualRangeType {
	Reserved,
	Prt,
	PoolReserved,
	Direct,
	Flexible,
	Pooled,
	Stack,
	Code,
	Runtime,
};

static bool IsReservedRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Reserved || type == VirtualRangeType::Prt ||
	       type == VirtualRangeType::PoolReserved;
}

static bool IsPooledRangeType(VirtualRangeType type) {
	return type == VirtualRangeType::Pooled || type == VirtualRangeType::PoolReserved;
}

static bool IsCommittedRangeType(VirtualRangeType type) {
	return !IsReservedRangeType(type);
}

class VirtualRanges {
public:
	struct Range {
		uint64_t         start          = 0;
		uint64_t         size           = 0;
		uint64_t         offset         = 0;
		int              protection     = 0;
		int              memory_type    = 0;
		VirtualRangeType type           = VirtualRangeType::Reserved;
		bool             disallow_merge = false;
		char             name[KERNEL_MAXIMUM_NAME_LENGTH];
	};

	bool Add(uint64_t start, uint64_t size, uint64_t offset, int protection, int memory_type,
	         VirtualRangeType type, const char* name, bool disallow_merge = false) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}
		auto position = LowerBound(start);
		if ((position != m_ranges.end() &&
		     VirtualRangesOverlap(start, size, position->second.start, position->second.size)) ||
		    (position != m_ranges.begin() &&
		     VirtualRangesOverlap(start, size, std::prev(position)->second.start,
		                          std::prev(position)->second.size))) {
			return false;
		}

		Range r {};
		r.start          = start;
		r.size           = size;
		r.offset         = offset;
		r.protection     = protection;
		r.memory_type    = memory_type;
		r.type           = type;
		r.disallow_merge = disallow_merge;
		CopyVirtualRangeName(r.name, name);
		auto inserted = m_ranges.emplace_hint(position, start, r);
		UpdatePageTableEntries(inserted->second, true);
		MergeAroundUnlocked(inserted);
		return true;
	}

	bool Remove(uint64_t start, uint64_t size) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size) {
			EraseUnlocked(position);
			return true;
		}
		return RemoveUnlocked(start, size);
	}

	bool HasOverlap(uint64_t start, uint64_t size) {
		return FindOverlap(start, size) != nullptr;
	}

	bool QueryOverlap(uint64_t start, uint64_t size, Range* out) {
		EXIT_IF(out == nullptr);
		const auto* overlap = FindOverlap(start, size);
		if (overlap == nullptr) {
			return false;
		}
		*out = *overlap;
		return true;
	}

	bool ReleaseReserved(uint64_t start, uint64_t size) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size &&
		    IsReservedRangeType(position->second.type)) {
			EraseUnlocked(position);
		}
		return true;
	}

	bool ReplaceSpan(uint64_t start, uint64_t size, VirtualRangeType expected_type, uint64_t offset,
	                 int protection, int memory_type, VirtualRangeType type, const char* name,
	                 bool disallow_merge = false) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start) {
			return false;
		}

		auto       current = start;
		const auto end     = start + size;
		for (auto candidate = FindContaining(start); current < end; ++candidate) {
			if (candidate == m_ranges.end() || candidate->second.start > current ||
			    candidate->second.type != expected_type) {
				return false;
			}
			current = std::min(end, End(candidate->second.start, candidate->second.size));
		}

		Range replacement {};
		replacement.start          = start;
		replacement.size           = size;
		replacement.offset         = offset;
		replacement.protection     = protection;
		replacement.memory_type    = memory_type;
		replacement.type           = type;
		replacement.disallow_merge = disallow_merge;
		CopyVirtualRangeName(replacement.name, name);
		// Validation precedes all mutations. Keep the first node for the replacement so
		// replacing an existing arena does not allocate another tree node.
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(end);
		for (auto it = std::next(first); it != last;) {
			it = EraseUnlocked(it);
		}
		UpdatePageTableEntries(first->second, false);
		first->second = replacement;
		UpdatePageTableEntries(first->second, true);
		MergeAroundUnlocked(first);
		return true;
	}

	void Rename(uint64_t start, uint64_t size, const char* name) {
		auto position = m_ranges.find(start);
		if (position != m_ranges.end() && position->second.size == size) {
			CopyVirtualRangeName(position->second.name, name);
			MergeAroundUnlocked(position);
			return;
		}
		EditUnlocked(start, size, [name](Range* r) { CopyVirtualRangeName(r->name, name); });
	}

	void Protect(uint64_t start, uint64_t size, int protection) {
		EditUnlocked(start, size, [protection](Range* r) { r->protection = protection; });
	}

	bool Query(uint64_t addr, int flags, Range* out) {
		EXIT_IF(out == nullptr);

		auto next = m_ranges.upper_bound(addr);
		if (next != m_ranges.begin()) {
			auto current = std::prev(next);
			if (addr < End(current->second.start, current->second.size)) {
				*out = current->second;
				return true;
			}
		}
		if (flags != 1 || next == m_ranges.end()) {
			return false;
		}

		*out = next->second;
		return true;
	}

	// Ranges overlapping the span, clipped to it; holes are skipped. Returns the bytes covered.
	uint64_t QueryFragments(uint64_t start, uint64_t size, std::vector<Range>* out) {
		EXIT_IF(out == nullptr);

		out->clear();
		const auto end     = End(start, size);
		uint64_t   covered = 0;
		auto       it      = FindContaining(start);
		if (it == m_ranges.end()) {
			it = m_ranges.upper_bound(start);
		}
		for (; it != m_ranges.end() && it->second.start < end; ++it) {
			const auto& range = it->second;
			Range       part  = range;
			part.start        = std::max(start, range.start);
			part.size         = std::min(end, End(range.start, range.size)) - part.start;
			if (part.type == VirtualRangeType::Direct) {
				part.offset += part.start - range.start;
			}
			covered += part.size;
			out->push_back(part);
		}
		return covered;
	}

	// Fragments of a span with no holes.
	bool QuerySpan(uint64_t start, uint64_t size, std::vector<Range>* out) {
		if (start == 0 || size == 0 || size > UINT64_MAX - start ||
		    QueryFragments(start, size, out) != size) {
			out->clear();
			return false;
		}
		return true;
	}

	uint64_t ClampRangeSize(uint64_t virtual_addr, uint64_t size, bool span_holes) {
		if (virtual_addr == 0 || size == 0 || size > UINT64_MAX - virtual_addr) {
			return 0;
		}

		auto vma = FindContaining(virtual_addr);
		if (vma == m_ranges.end() || !IsCommittedRangeType(vma->second.type)) {
			return 0;
		}
		if (span_holes) {
			// The last committed range starting inside the span; vma stops the walk.
			auto last = m_ranges.lower_bound(virtual_addr + size);
			do {
				--last;
			} while (!IsCommittedRangeType(last->second.type));
			return std::min(End(last->second.start, last->second.size) - virtual_addr, size);
		}
		const auto vma_end = End(vma->second.start, vma->second.size);

		uint64_t clamped_size = std::min(size, vma_end - virtual_addr);
		uint64_t expected     = virtual_addr + clamped_size;
		++vma;

		while (vma != m_ranges.end() && vma->second.start == expected &&
		       IsCommittedRangeType(vma->second.type) && clamped_size < size) {
			const auto chunk = std::min(size - clamped_size, vma->second.size);
			clamped_size += chunk;
			expected += chunk;
			++vma;
		}

		return clamped_size;
	}

	// Bytes from virtual_addr to the end of its mapping. A direct mapping continues through
	// neighbours that map the following physical pages.
	uint64_t MappingExtent(uint64_t virtual_addr) {
		auto vma = FindContaining(virtual_addr);
		if (vma == m_ranges.end() || !IsCommittedRangeType(vma->second.type)) {
			return 0;
		}
		auto end = End(vma->second.start, vma->second.size);
		if (vma->second.type == VirtualRangeType::Direct) {
			auto next_offset = vma->second.offset + vma->second.size;
			for (auto next = std::next(vma);
			     next != m_ranges.end() && next->second.start == end &&
			     next->second.type == VirtualRangeType::Direct && next->second.offset == next_offset;
			     ++next) {
				end += next->second.size;
				next_offset += next->second.size;
			}
		}
		return end - virtual_addr;
	}

	uint64_t CountPageTableEntries(bool gpu) {
		return gpu ? m_gpu_page_table_entries : m_cpu_page_table_entries;
	}

private:
	static uint64_t End(uint64_t start, uint64_t size) {
		return (UINT64_MAX - start < size ? UINT64_MAX : start + size);
	}

	static bool SameMergeKey(const Range& left, const Range& right) {
		if (left.disallow_merge || right.disallow_merge || left.type == VirtualRangeType::Direct ||
		    right.type == VirtualRangeType::Direct) {
			return false;
		}

		return left.type == right.type && left.protection == right.protection &&
		       left.memory_type == right.memory_type &&
		       std::strncmp(left.name, right.name, KERNEL_MAXIMUM_NAME_LENGTH) == 0;
	}

	// Keys are range starts; ranges are nonempty, non-overlapping and locally coalesced.
	// A tree avoids shifting unrelated ranges when streaming edits split or remove an arena.
	using RangeMap = std::map<uint64_t, Range>;
	using Iterator = RangeMap::iterator;

	Iterator LowerBound(uint64_t start) { return m_ranges.lower_bound(start); }

	Iterator FindContaining(uint64_t address) {
		auto next = m_ranges.upper_bound(address);
		if (next == m_ranges.begin()) {
			return m_ranges.end();
		}
		auto current = std::prev(next);
		return address < End(current->second.start, current->second.size) ? current
		                                                                  : m_ranges.end();
	}

	static bool CanMerge(const Range& left, const Range& right) {
		return End(left.start, left.size) == right.start && SameMergeKey(left, right);
	}

	void UpdatePageTableEntries(const Range& range, bool add) {
		if (!IsCommittedRangeType(range.type)) {
			return;
		}
		// Preserve the statistics API's per-range accounting: splitting within a page-table
		// entry counts it for each fragment, and merging removes that duplicate contribution.
		const auto entries = (End(range.start, range.size) - 1) / PAGE_TABLE_GRANULARITY -
		                     range.start / PAGE_TABLE_GRANULARITY + 1;
		if ((range.protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
			m_cpu_page_table_entries =
			    add ? m_cpu_page_table_entries + entries : m_cpu_page_table_entries - entries;
		}
		if ((range.protection & (PROT_GPU_READ | PROT_GPU_WRITE)) != 0) {
			m_gpu_page_table_entries =
			    add ? m_gpu_page_table_entries + entries : m_gpu_page_table_entries - entries;
		}
	}

	Iterator EraseUnlocked(Iterator position) {
		UpdatePageTableEntries(position->second, false);
		return m_ranges.erase(position);
	}

	Iterator MergeNextUnlocked(Iterator left, Iterator right) {
		UpdatePageTableEntries(left->second, false);
		left->second.size += right->second.size;
		auto next = EraseUnlocked(right);
		UpdatePageTableEntries(left->second, true);
		return next;
	}

	void MergeAroundUnlocked(Iterator current) {
		if (current != m_ranges.begin()) {
			auto previous = std::prev(current);
			if (CanMerge(previous->second, current->second)) {
				MergeNextUnlocked(previous, current);
				current = previous;
			}
		}
		for (auto next = std::next(current); next != m_ranges.end();) {
			if (!CanMerge(current->second, next->second)) {
				break;
			}
			next = MergeNextUnlocked(current, next);
		}
	}

	Iterator SplitAtUnlocked(uint64_t address) {
		auto position = LowerBound(address);
		if (position != m_ranges.begin()) {
			auto&      previous     = std::prev(position)->second;
			const auto previous_end = End(previous.start, previous.size);
			if (previous.start < address && address < previous_end) {
				Range right = previous;
				right.start = address;
				right.size  = previous_end - address;
				if (right.type == VirtualRangeType::Direct) {
					right.offset += address - previous.start;
				}
				position = m_ranges.emplace_hint(position, address, right);
				UpdatePageTableEntries(previous, false);
				previous.size = address - previous.start;
				UpdatePageTableEntries(previous, true);
				UpdatePageTableEntries(right, true);
			}
		}
		return position;
	}

	void MergeSpanUnlocked(Iterator first, Iterator last) {
		if (first == last) {
			return;
		}
		// Include both neighbors. The right neighbor itself can be erased by a merge,
		// so the sentinel must be the node after it, which this loop never touches.
		const auto stop = last == m_ranges.end() ? last : std::next(last);
		if (first != m_ranges.begin()) {
			--first;
		}
		for (auto next = std::next(first); next != stop;) {
			if (CanMerge(first->second, next->second)) {
				next = MergeNextUnlocked(first, next);
			} else {
				first = next++;
			}
		}
	}

	template <typename EditFunc>
	void EditUnlocked(uint64_t start, uint64_t size, EditFunc edit) {
		if (size == 0) {
			return;
		}
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(End(start, size));
		for (auto it = first; it != last; ++it) {
			UpdatePageTableEntries(it->second, false);
			edit(&it->second);
			UpdatePageTableEntries(it->second, true);
		}
		MergeSpanUnlocked(first, last);
	}

	bool RemoveUnlocked(uint64_t start, uint64_t size) {
		if (size == 0) {
			return false;
		}
		auto first = SplitAtUnlocked(start);
		auto last  = SplitAtUnlocked(End(start, size));
		if (first == last) {
			return false;
		}
		while (first != last) {
			first = EraseUnlocked(first);
		}
		// Removal leaves an address gap, so it cannot make surviving ranges mergeable.
		return true;
	}

	Range* FindOverlap(uint64_t start, uint64_t size) {
		auto position = LowerBound(start);
		if (position != m_ranges.end() &&
		    VirtualRangesOverlap(start, size, position->second.start, position->second.size)) {
			return &position->second;
		}
		if (position != m_ranges.begin()) {
			auto previous = std::prev(position);
			if (VirtualRangesOverlap(start, size, previous->second.start, previous->second.size)) {
				return &previous->second;
			}
		}
		return nullptr;
	}

	RangeMap m_ranges;
	uint64_t m_cpu_page_table_entries = 0;
	uint64_t m_gpu_page_table_entries = 0;
};

static void RemoveFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       range = ranges.upper_bound(start);
	if (range != ranges.begin()) {
		--range;
	}
	while (range != ranges.end() && range->first < end) {
		const auto range_start = range->first;
		const auto range_end   = range_start + range->second;
		if (range_end <= start) {
			++range;
			continue;
		}
		range = ranges.erase(range);
		if (range_start < start) {
			ranges.emplace(range_start, start - range_start);
		}
		if (end < range_end) {
			ranges.emplace(end, range_end - end);
		}
	}
}

static void AddFreeRange(std::map<uint64_t, uint64_t>& ranges, uint64_t start, uint64_t size) {
	auto end  = start + size;
	auto next = ranges.lower_bound(start);
	if (next != ranges.begin()) {
		auto previous = std::prev(next);
		if (previous->first + previous->second >= start) {
			start = previous->first;
			end   = std::max(end, previous->first + previous->second);
			next  = ranges.erase(previous);
		}
	}
	while (next != ranges.end() && next->first <= end) {
		end  = std::max(end, next->first + next->second);
		next = ranges.erase(next);
	}
	ranges.emplace(start, end - start);
}

class PhysicalMemory {
public:
	enum class AllocationKind { Direct, Pooled, Automatic };
	using PhysicalRanges = std::vector<std::pair<uint64_t, uint64_t>>;

	struct AllocatedBlock {
		uint64_t       start_addr;
		uint64_t       size;
		int            memory_type;
		AllocationKind kind;
	};

	struct Mapping {
		uint64_t start_addr;
		uint64_t size;
	};

	PhysicalMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(0, Size());
	}

	KYTY_CLASS_NO_COPY(PhysicalMemory);

	static uint64_t TotalSize() { return g_guest_memory_size; }
	static uint64_t Size() { return TotalSize() - g_flexible_memory_size; }

	bool Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
	           uint64_t* phys_addr_out, int memory_type,
	           AllocationKind kind = AllocationKind::Direct);
	bool ReserveAutomatic(uint64_t size, PhysicalRanges* ranges);
	void RestoreAutomatic(const PhysicalRanges& ranges);
	bool Available(uint64_t search_start, uint64_t search_end, size_t alignment,
	               uint64_t* phys_addr_out, uint64_t* size_out);
	bool Release(uint64_t start, size_t len);
	bool Map(uint64_t vaddr, uint64_t phys_addr, size_t len);
	bool Unmap(uint64_t vaddr, uint64_t size);
	bool Find(uint64_t phys_addr, PhysicalMemory::AllocatedBlock* out);
	bool CanMapDirect(uint64_t phys_addr, size_t len);
	bool ReleasePoolExpansion(uint64_t phys_addr, size_t len);
	bool GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
	                      std::vector<AllocatedBlock>* blocks);
	std::vector<VirtualRanges::Range> FindMappings(uint64_t phys_addr, size_t len);

	[[nodiscard]] const std::map<uint64_t, AllocatedBlock>& GetPhysicalBlocks() const {
		return m_physical;
	}
	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }

private:
	void                                  ReclaimAutomatic(uint64_t start, uint64_t size);
	void                                  ZeroReused(uint64_t start, uint64_t size);
	std::map<uint64_t, Mapping>::iterator SplitMapping(uint64_t vaddr);

	std::map<uint64_t, AllocatedBlock> m_physical;
	std::map<uint64_t, uint64_t>       m_free;
	std::map<uint64_t, uint64_t>       m_automatic_free;
	// Ranges handed out before: their backing keeps what the last owner wrote.
	std::map<uint64_t, uint64_t> m_issued;
	// Track backing ownership while a transaction changes views before publishing VirtualRanges.
	// Names, protections and memory types live only in VirtualRanges. Physical offsets may alias.
	std::map<uint64_t, Mapping> m_mappings;
};

class FlexibleMemory {
public:
	struct Mapping {
		uint64_t vaddr;
		uint64_t size;
		uint64_t backing_offset;
	};

	FlexibleMemory() {
		EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
		m_free.emplace(PhysicalMemory::Size(), Size());
	}

	KYTY_CLASS_NO_COPY(FlexibleMemory);

	static uint64_t Size() { return g_flexible_memory_size; }
	uint64_t        Available();
	void            Charge(uint64_t size);
	void            Release(uint64_t size);

	// Picks the backing and zeroes its reused part, which no view maps, so only the operation lock
	// is needed; Map then commits the blocks.
	std::vector<Mapping> PrepareMap(uint64_t vaddr, size_t len);
	void                 Map(const std::vector<Mapping>& blocks, VirtualMemory::Mode mode);
	bool Unmap(uint64_t vaddr, uint64_t size);

	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }
#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
	uint64_t TestBackingHighWater() const { return m_backing_high_water; }
#endif

private:
	std::map<uint64_t, Mapping>  m_mappings;
	std::map<uint64_t, uint64_t> m_free;
	uint64_t                     m_allocated_total = 0;
	// Only never-issued backing is guaranteed to retain its initial zero contents.
	uint64_t m_backing_high_water = PhysicalMemory::Size();
};

class PooledMemory {
public:
	struct Mapping {
		uint64_t vaddr;
		uint64_t size;
		uint64_t phys_addr;
	};

	void                   Expand(uint64_t phys_addr, uint64_t size);
	bool                   ReleaseExpansion(uint64_t phys_addr, uint64_t size);
	bool                   Allocate(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings);
	bool                   Release(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t Available();
	[[nodiscard]] const std::map<uint64_t, Mapping>& GetMappings() const { return m_mappings; }

private:
	std::map<uint64_t, uint64_t> m_free;
	std::map<uint64_t, Mapping>  m_mappings;
};

static std::unique_ptr<PhysicalMemory>    g_physical_memory;
static std::unique_ptr<FlexibleMemory>    g_flexible_memory;
static std::unique_ptr<PooledMemory>      g_pooled_memory;
static std::unique_ptr<VirtualRanges>     g_virtual_ranges;
static std::unique_ptr<GuestAddressSpace> g_guest_address_space;
static callback_func_t                    g_alloc_callback        = nullptr;
static callback_func_t                    g_free_callback         = nullptr;
static std::atomic<uint64_t>              g_memory_pool_committed = 0;
static void                               MemoryPoolSubtractCommitted(uint64_t len);

// The base address the PS5 kernel hands out for hint-less user mappings. Guest code can
// assume mappings it did not place explicitly are at or above this (Sony's libc rejects a
// heap below it), so hint-less searches must not fall back to the low system-managed range.
static constexpr uint64_t GUEST_DEFAULT_MAP_BASE = 0x200000000ull;

static uint64_t FindGuestFreeRange(uint64_t search_addr, uint64_t size, uint64_t alignment) {
	auto find_in = [&](uint64_t begin, uint64_t end) {
		auto current = begin;
		while (current < end && size <= end - current) {
			const auto candidate =
			    g_guest_address_space->FindFreeAligned(current, end, size, alignment);
			if (candidate == 0) {
				return uint64_t {0};
			}
			VirtualRanges::Range overlap {};
			if (!g_virtual_ranges->QueryOverlap(candidate, size, &overlap)) {
				return candidate;
			}
			current = overlap.start + overlap.size;
		}
		return uint64_t {0};
	};

	if (search_addr != 0) {
		return find_in(search_addr, HOST_USER_MAX + 1u);
	}
	auto addr = find_in(GUEST_DEFAULT_MAP_BASE, HOST_SYSTEM_MANAGED_MAX + 1u);
	if (addr == 0) {
		addr = find_in(HOST_USER_MIN, HOST_USER_MAX + 1u);
	}
	return addr;
}

bool TryWriteBacking(uint64_t vaddr, const void* data, uint64_t size) {
	NotePageHistory("write-back", vaddr, size, data);
	if (Common::FlightRecorder::Enabled()) {
		Common::FlightRecorder::Note("memory-write", vaddr, size, 0,
		                             Common::FlightRecorder::HashBytes(data, size));
	}
	Common::WriteWatch::Note(vaddr, size);
	const bool written = g_guest_address_space->TryWriteBacking(vaddr, data, size);
	Common::WriteWatch::Note(vaddr, size);
	return written;
}

bool TryReadBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->TryReadBacking(vaddr, data, size);
}

bool TryCopyBacking(uint64_t dst, uint64_t src, uint64_t size) {
	Common::FlightRecorder::Note("memory-copy", dst, size, src);
	Common::WriteWatch::Note(dst, size);
	const bool copied = g_guest_address_space->TryCopyBacking(dst, src, size);
	Common::WriteWatch::Note(dst, size);
	return copied;
}

bool TryFillBacking(uint64_t vaddr, uint32_t value, uint64_t size) {
	Common::FlightRecorder::Note("memory-fill", vaddr, size, value);
	Common::WriteWatch::Note(vaddr, size);
	const bool filled = g_guest_address_space->TryFillBacking(vaddr, value, size);
	Common::WriteWatch::Note(vaddr, size);
	return filled;
}

uint64_t EqualBackingBytes(uint64_t first, uint64_t second, uint64_t size) {
	return g_guest_address_space->EqualBackingBytes(first, second, size);
}

bool FindBackingDifferences(uint64_t first, uint64_t second, uint64_t size,
                            std::vector<BackingPart>& parts) {
	return g_guest_address_space->FindBackingDifferences(first, second, size, parts);
}

uint64_t ContiguousBackingAlias(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->ContiguousAlias(vaddr, size);
}

uint64_t BackingAliasBase() {
	return g_guest_address_space->GetBackingBase();
}

uint64_t BackingAliasSize() {
	return g_guest_address_space->GetBackingSize();
}

namespace {
void NoteSpeculatedWalkerWord(Graphics::BufferCache& buffers, uint64_t vaddr);
} // namespace

namespace {
// GPU-thread clean-page memo; generated walker code reads it too (KYTY_WALKER_INLINE).
Graphics::ShaderRecompiler::IR::SrtWalkerFastMemo g_walker_fast_memo;
} // namespace

namespace {
// KYTY_PERF_LOG: how SRT walker loads are served, logged every 5 s from the GPU thread.
struct WalkerLoadStats {
	enum Path : uint32_t {
		CleanHit, CleanRefresh, StickyHit, StickyStale, Unhandled, Guess, Sync, Plain, Direct, Zero, Count
	};
	static constexpr const char* kNames[Count] = {"clean", "clean-refresh", "sticky",
	                                              "sticky-stale", "not-memo", "guess", "sync",
	                                              "plain", "direct", "zero"};
	// Why a page the memo looked at was not clean (counted per page visit, not per load).
	enum Unclean : uint32_t { NotGpu, Inflight, GpuWritten, NoAlias, UncleanCount };
	static constexpr const char* kUncleanNames[UncleanCount] = {"not-gpu-range", "readback-inflight",
	                                                            "gpu-written", "no-alias"};
	uint64_t counts[Count] {};
	uint64_t unclean[UncleanCount] {};
	uint64_t calls      = 0;
	uint64_t generation = 0;
	uint64_t inline_hits = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
};
thread_local WalkerLoadStats t_walker_stats;
bool WalkerStatsEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_PERF_LOG");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
void NoteWalkerPath(WalkerLoadStats::Path path, uint64_t generation) {
	if (!WalkerStatsEnabled()) return;
	auto& stats = t_walker_stats;
	stats.counts[path]++;
	if ((++stats.calls & 4095u) != 0u) return;
	const auto now     = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - stats.last).count();
	if (seconds < 5.0) return;
	std::string text;
	// sticky-stale and not-memo loads go on to guess, sync or plain, so they are not added again.
	uint64_t total = 0;
	for (uint32_t i = 0; i < WalkerLoadStats::Count; i++) {
		if (i != WalkerLoadStats::StickyStale && i != WalkerLoadStats::Unhandled) total += stats.counts[i];
	}
	const auto inline_hits = g_walker_fast_memo.hits - stats.inline_hits;
	total += inline_hits;
	if (inline_hits != 0) {
		text += fmt::format(" inline={:.0f}/s", static_cast<double>(inline_hits) / seconds);
	}
	for (uint32_t i = 0; i < WalkerLoadStats::Count; i++) {
		if (stats.counts[i] != 0) {
			text += fmt::format(" {}={:.0f}/s", WalkerLoadStats::kNames[i],
			                    static_cast<double>(stats.counts[i]) / seconds);
		}
	}
	std::string pages;
	for (uint32_t i = 0; i < WalkerLoadStats::UncleanCount; i++) {
		if (stats.unclean[i] != 0) {
			pages += fmt::format(" {}={:.0f}/s", WalkerLoadStats::kUncleanNames[i],
			                     static_cast<double>(stats.unclean[i]) / seconds);
		}
	}
	if (!pages.empty()) text += ", pages not clean:" + pages;
	LOGF("WalkerLoads: %.0f/s%s, dirty generation +%.0f/s\n", static_cast<double>(total) / seconds,
	     text.c_str(), static_cast<double>(generation - stats.generation) / seconds);
	stats       = {};
	stats.last  = now;
	stats.generation = generation;
	stats.inline_hits = g_walker_fast_memo.hits;
}

thread_local bool t_trace_walker = false;
void TraceWalk(uint64_t vaddr, const char* path, const void* data, uint64_t size) {
	if (!t_trace_walker || size != sizeof(uint32_t)) return;
	uint32_t value = 0;
	std::memcpy(&value, data, sizeof(value));
	LOGF("TraceWalk addr=0x%" PRIx64 " path=%s value=%08x\n", vaddr, path, value);
}
} // namespace

void SetWalkerTrace(bool enabled) noexcept {
	t_trace_walker = enabled;
}

bool TryReadBufferBacking(uint64_t vaddr, void* data, uint64_t size, const char* reason) {
	if (g_gpu_resources != nullptr && IsGpuAddressRange(vaddr, size)) {
		if (!Graphics::GuestGpu::IsGpuThread()) {
			return false;
		}
		auto& buffers = GetGpuResources().GetBufferCache();
		// A game thread may still be copying these bytes in (KYTY_OFFTHREAD_READBACK).
		// A copy under way (KYTY_OFFTHREAD_COPY) is only waited for if the word cannot be guessed.
		const bool under_way = buffers.GetSpecGuard() != nullptr && buffers.CopyUnderWay(vaddr, size);
		if (!under_way) buffers.WaitReadbacksPublished(vaddr, size);
		if (buffers.NeedsGpuSync(vaddr, size)) {
			// KYTY_SPEC_SRT: an SRT walker word that held its value may be read now, guarded.
			const bool walker = std::string_view {reason} == "gpu-thread-backing-read" &&
			                    size == sizeof(uint32_t) && buffers.GetSpecGuard() != nullptr;
			uint32_t guess = 0;
			const bool dry = walker && Graphics::SpecGuard::DryRun();
			const bool guessed = walker && buffers.TrySpeculateRead(vaddr, dry ? &guess : static_cast<uint32_t*>(data));
			if (guessed && !dry) {
				if (walker) NoteWalkerPath(WalkerLoadStats::Guess, buffers.DirtyGeneration());
				TraceWalk(vaddr, "guess", data, size);
				if (Graphics::SpecGuard::Unguarded()) {
					buffers.QueueSpeculatedCheck(vaddr);
					if (Graphics::BufferCache::WalkerMemoLevel() >= 2) {
						NoteSpeculatedWalkerWord(buffers, vaddr);
					}
				}
				return true;
			}
			if (under_way) {
				buffers.WaitReadbacksPublished(vaddr, size);
				if (!buffers.NeedsGpuSync(vaddr, size)) {
					return TryReadBacking(vaddr, data, size);
				}
			}
			struct DryCheck {
				Graphics::BufferCache& buffers;
				uint64_t               vaddr;
				uint32_t               guess;
				bool                   active;
				~DryCheck() {
					uint32_t actual = 0;
					if (active && TryReadBacking(vaddr, &actual, sizeof(actual))) {
						buffers.GetSpecGuard()->RecordDry(actual == guess);
					}
				}
			} dry_check {buffers, vaddr, guess, guessed && dry};
			uint32_t before = 0;
			const bool learn = walker && TryReadBacking(vaddr, &before, sizeof(before));
			struct Learn {
				Graphics::BufferCache& buffers;
				uint64_t               vaddr;
				uint32_t               before;
				bool                   active;
				~Learn() {
					uint32_t after = 0;
					if (active && TryReadBacking(vaddr, &after, sizeof(after))) {
						buffers.GetSpecGuard()->Learn(vaddr, after == before);
					}
				}
			} learn_after {buffers, vaddr, before, learn};
			// KYTY_RELAXED_SYNC=1: SRT walker loads take the bytes already in memory and start
			// the download, rather than waiting for the GPU to go idle.
			static const bool relaxed = [] {
				const char* text = std::getenv("KYTY_RELAXED_SYNC");
				return text != nullptr && *text != '\0' && *text != '0';
			}();
			buffers.NoteGpuThreadWait(vaddr, size);
			if (walker) NoteWalkerPath(WalkerLoadStats::Sync, buffers.DirtyGeneration());
			if (relaxed && std::string_view {reason} == "gpu-thread-backing-read") {
				buffers.ReadMemoryAsync(vaddr, size);
			} else {
				buffers.ReadMemory(vaddr, size, false, reason);
			}
			const bool read = TryReadBacking(vaddr, data, size);
			if (read) TraceWalk(vaddr, "sync", data, size);
			return read;
		}
	}
	const bool read = TryReadBacking(vaddr, data, size);
	if (read) TraceWalk(vaddr, "plain", data, size);
	if (g_gpu_resources != nullptr && size == sizeof(uint32_t) &&
	    std::string_view {reason} == "gpu-thread-backing-read" && Graphics::GuestGpu::IsGpuThread()) {
		NoteWalkerPath(WalkerLoadStats::Plain, GetGpuResources().GetBufferCache().DirtyGeneration());
	}
	return read;
}

namespace {
// KYTY_SPEC_SRT=3: a walker word once speculated keeps speculating (nothing bans it), so later
// loads read its backing directly while the dirty and map generations hold.
struct SpeculatedWord {
	uint64_t address        = UINT64_MAX;
	uint64_t generation     = 0;
	uint64_t map_generation = 0;
	uint64_t host           = 0;
	uint64_t checked_epoch  = 0;
};
thread_local std::array<SpeculatedWord, 8192> g_speculated_words {};

SpeculatedWord& SpeculatedSlot(uint64_t vaddr) {
	return g_speculated_words[((vaddr >> 2u) * 0x9E3779B97F4A7C15ull) >> (64u - 13u)];
}

void NoteSpeculatedWalkerWord(Graphics::BufferCache& buffers, uint64_t vaddr) {
	const auto host = g_guest_address_space->ContiguousAlias(vaddr, sizeof(uint32_t));
	if (host != 0) {
		SpeculatedSlot(vaddr) = {vaddr, buffers.DirtyGeneration(),
		                         g_guest_address_space->MapGeneration(), host,
		                         buffers.SpeculatedCheckEpoch()};
	}
}
} // namespace

// KYTY_WALKER_STICKY (speed item 3c, default on; 0 for the old way): a speculated word stays in the table when the dirty
// generation moves. Such a word is only taken out when its check finds it changed
// (ForgetSpeculatedWalkerWord) or the mapping moves; the full path would speculate it again and
// read the same backing, at about a microsecond a word.
bool WalkerStickyKeep() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_WALKER_STICKY");
		return text == nullptr || *text == '\0' || *text != '0';
	}();
	return enabled;
}

void ForgetSpeculatedWalkerWord(uint64_t vaddr) {
	if (auto& word = SpeculatedSlot(vaddr); word.address == vaddr) {
		word = {};
	}
}

bool TryReadWalkerWord(uint64_t vaddr, uint32_t* value, bool clean_only) {
	// SRT walkers load a few hundred thousand words a second, mostly from pages without GPU
	// writes. A page seen clean is read straight from the backing until the buffer cache's dirty
	// generation moves (KYTY_WALKER_MEMO=0 turns this off).
	static const bool enabled = Graphics::BufferCache::WalkerMemoLevel() >= 1;
	constexpr uint64_t PageBits = 12;
	if (!enabled || g_gpu_resources == nullptr || (vaddr & 3u) != 0u) {
		return false;
	}
	auto& buffers = GetGpuResources().GetBufferCache();
	if (buffers.ZeroCopyEnabled() || !Graphics::GuestGpu::IsGpuThread()) {
		return false;
	}
	// The memo is the GPU thread's (only it gets here); generated walker code reads the same
	// entries (KYTY_WALKER_INLINE).
	auto&      memo           = g_walker_fast_memo.entries;
	const auto page           = vaddr >> PageBits;
	auto&      entry          = memo[page % std::size(memo)];
	const auto generation     = buffers.DirtyGeneration();
	const auto map_generation = g_guest_address_space->MapGeneration();
	bool refreshed = false;
	if (entry.page != page || entry.generation != generation ||
	    entry.map_generation != map_generation) {
		refreshed = true;
		const auto base = page << PageBits;
		constexpr uint64_t PageBytes = uint64_t {1} << PageBits;
		// A page that needs the buffer path is remembered too (host zero), so its next words
		// skip these checks.
		auto reason = WalkerLoadStats::UncleanCount;
		if (!IsGpuAddressRange(base, PageBytes)) {
			reason = WalkerLoadStats::NotGpu;
		} else if (buffers.HasReadbackInflight(base, PageBytes)) {
			reason = WalkerLoadStats::Inflight;
		} else if (buffers.NeedsGpuSync(base, PageBytes)) {
			reason = WalkerLoadStats::GpuWritten;
		}
		const auto host = reason == WalkerLoadStats::UncleanCount
		                      ? g_guest_address_space->ContiguousAlias(base, PageBytes)
		                      : uint64_t {0};
		if (host == 0 && reason == WalkerLoadStats::UncleanCount) reason = WalkerLoadStats::NoAlias;
		if (reason != WalkerLoadStats::UncleanCount && WalkerStatsEnabled()) t_walker_stats.unclean[reason]++;
		entry = {page, generation, map_generation, host};
	}
	if (entry.host == 0 && clean_only) {
		NoteWalkerPath(WalkerLoadStats::Unhandled, generation);
		return false;
	}
	if (entry.host == 0) {
		// The speculated-word table is large; look there only off the clean-page fast path.
		auto& word = SpeculatedSlot(vaddr);
		if (word.address == vaddr && word.map_generation == map_generation &&
		    word.generation != generation) {
			if (!WalkerStickyKeep()) {
				NoteWalkerPath(WalkerLoadStats::StickyStale, generation);
				return false;
			}
		}
		if (word.address == vaddr && word.map_generation == map_generation) {
			NoteWalkerPath(WalkerLoadStats::StickyHit, generation);
			if (const auto epoch = buffers.SpeculatedCheckEpoch(); word.checked_epoch != epoch) {
				word.checked_epoch = epoch;
				buffers.QueueSpeculatedCheck(vaddr);
			}
			*value = *reinterpret_cast<const volatile uint32_t*>(word.host);
			TraceWalk(vaddr, "sticky", value, sizeof(*value));
			return true;
		}
		NoteWalkerPath(WalkerLoadStats::Unhandled, generation);
		return false;
	}
	NoteWalkerPath(refreshed ? WalkerLoadStats::CleanRefresh : WalkerLoadStats::CleanHit, generation);
	*value = *reinterpret_cast<const volatile uint32_t*>(entry.host + (vaddr & ((uint64_t {1} << PageBits) - 1u)));
	TraceWalk(vaddr, "clean", value, sizeof(*value));
	return true;
}

bool WalkerInlineEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_WALKER_INLINE");
		return (text == nullptr || *text == '\0' || *text != '0') &&
		       Graphics::BufferCache::WalkerMemoLevel() >= 1;
	}();
	return enabled;
}

namespace {
static_assert(sizeof(std::atomic<uint64_t>) == sizeof(uint64_t) && std::atomic<uint64_t>::is_always_lock_free);

Graphics::ShaderRecompiler::IR::SrtWalkerFastMemo* ProvideWalkerFastMemo() {
	if (!WalkerInlineEnabled() || g_gpu_resources == nullptr || !Graphics::GuestGpu::IsGpuThread()) {
		return nullptr;
	}
	auto& buffers = GetGpuResources().GetBufferCache();
	if (buffers.ZeroCopyEnabled()) {
		return nullptr;
	}
	g_walker_fast_memo.dirty_generation =
	    reinterpret_cast<const uint64_t*>(&buffers.DirtyGenerationCounter());
	g_walker_fast_memo.map_generation =
	    reinterpret_cast<const uint64_t*>(&g_guest_address_space->MapGenerationCounter());
	return &g_walker_fast_memo;
}

[[maybe_unused]] const bool g_walker_fast_memo_registered = [] {
	Graphics::ShaderRecompiler::IR::SetSrtWalkerFastMemoProvider(&ProvideWalkerFastMemo);
	return true;
}();

// KYTY_WALKER_HOOK (speed item 3c, default on; 0 for the old way): in games without KYTY_SPEC_SRT, walker
// loads call this instead of a plain load that faults on protected pages (TLOU1: ~100k faults/s,
// each a host exception). It serves them as the fault handler does, without speculation: the
// clean-page memo (KYTY_WALKER_INLINE), the buffer path, then guest memory itself; an address
// with nothing mapped reads zero, like an unhandled walker fault.
uint32_t PlainWalkerLoad(uint64_t address) {
	if (const auto* context = Graphics::ShaderRecompiler::IR::CurrentSrtWalkContext();
	    context != nullptr) {
		return context->load(context->userdata, address);
	}
	uint32_t value = 0;
	if (WalkerInlineEnabled() && TryReadWalkerWord(address, &value, true)) {
		return value;
	}
	if (TryReadBufferBacking(address, &value, sizeof(value))) {
		return value;
	}
	const bool gpu_thread = g_gpu_resources != nullptr && Graphics::GuestGpu::IsGpuThread();
	const auto generation =
	    gpu_thread ? GetGpuResources().GetBufferCache().DirtyGeneration() : uint64_t {0};
	if ((address & 3u) != 0u || ClampRangeSize(address, sizeof(value), false) < sizeof(value)) {
		if (gpu_thread) NoteWalkerPath(WalkerLoadStats::Zero, generation);
		return 0;
	}
	if (gpu_thread) NoteWalkerPath(WalkerLoadStats::Direct, generation);
	// A protected page faults here and is handled as any guest-memory read.
	return *reinterpret_cast<const volatile uint32_t*>(address);
}

Graphics::ShaderRecompiler::IR::SrtWalkerLoadHook ResolveWalkerHook() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_WALKER_HOOK");
		return text == nullptr || *text == '\0' || *text != '0';
	}();
	return enabled ? &PlainWalkerLoad : nullptr;
}

[[maybe_unused]] const bool g_walker_hook_resolver_registered = [] {
	Graphics::ShaderRecompiler::IR::SetSrtWalkerLoadHookResolver(&ResolveWalkerHook);
	return true;
}();
} // namespace

bool CompareWalkerWords(uint64_t vaddr, std::span<const uint32_t> expected, bool table) {
	constexpr uint64_t PageBytes = 4096; // As in TryReadWalkerWord's memo.
	static const auto  hook      = Graphics::ShaderRecompiler::IR::GetSrtWalkerLoadHook();
	if ((vaddr & 3u) != 0u || hook == nullptr) {
		return false;
	}
	thread_local std::vector<uint32_t> words;
	while (!expected.empty()) {
		const auto count =
		    std::min<uint64_t>((PageBytes - (vaddr & (PageBytes - 1u))) / sizeof(uint32_t), expected.size());
		const auto part = expected.first(count);
		uint32_t   first = 0;
		if (TryReadWalkerWord(vaddr, &first, true)) {
			// The page's entry is current now and holds its alias.
			const auto page = vaddr / PageBytes;
			const auto host =
			    g_walker_fast_memo.entries[page % std::size(g_walker_fast_memo.entries)].host +
			    (vaddr & (PageBytes - 1u));
			if (first != part[0] ||
			    std::memcmp(reinterpret_cast<const void*>(host), part.data(), part.size_bytes()) != 0) {
				return false;
			}
		} else if (table) {
			words.resize(count);
			if (!TryReadBufferBacking(vaddr, words.data(), part.size_bytes(), "shader-scalar-read") ||
			    !std::ranges::equal(words, part)) {
				return false;
			}
		} else {
			for (uint64_t i = 0; i < count; i++) {
				if (hook(vaddr + i * sizeof(uint32_t)) != part[i]) {
					return false;
				}
			}
		}
		vaddr += part.size_bytes();
		expected = expected.subspan(count);
	}
	return true;
}

void ReadGuestMemory(uint64_t vaddr, void* data, uint64_t size) {
	if (g_gpu_resources == nullptr || !IsGpuAddressRange(vaddr, size) ||
	    !Graphics::GuestGpu::IsGpuThread() ||
	    !GetGpuResources().GetBufferCache().IsRegionGpuModified(vaddr, size) ||
	    GetGpuResources().GetTextureCache().WriteBackTick(vaddr, size) != 0 ||
	    !TryReadBufferBacking(vaddr, data, size, "guest-memory-read")) {
		std::memcpy(data, reinterpret_cast<const void*>(vaddr), size);
	}
}

uint64_t ClampRangeSize(uint64_t vaddr, uint64_t size, bool span_holes) {
	// Backed pages lie in committed ranges, so a fully backed buffer needs no range walk. Up to
	// 16 MiB (1024 pages) the page walk costs about as much as the locked range walk.
	if (size <= (uint64_t {1} << 24u)) {
		// KYTY_BUFFER_ONCE: a larger range found backed stays so until the page table changes. The
		// generation moves after a change, so one read before the walk never vouches for old pages.
		static const bool remember = [] {
			const char* text = std::getenv("KYTY_BUFFER_ONCE");
			return text != nullptr && *text != '\0' && *text != '0';
		}();
		if (!remember || size < (uint64_t {1} << 18u)) {
			if (g_guest_address_space->IsBacked(vaddr, size)) {
				return size;
			}
		} else {
			struct Backed {
				uint64_t vaddr      = 0;
				uint64_t size       = 0;
				uint64_t generation = 0;
			};
			static thread_local std::array<Backed, 256> backed {};
			auto& last = backed[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull) >> 56u];
			const auto generation = g_guest_address_space->MapGeneration();
			if (last.vaddr == vaddr && last.size == size && last.generation == generation) {
				return size;
			}
			if (g_guest_address_space->IsBacked(vaddr, size)) {
				last = {vaddr, size, generation};
				return size;
			}
		}
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       clamped_size = g_virtual_ranges->ClampRangeSize(vaddr, size, span_holes);
	state.unlock();
	// Zero when nothing is mapped at the address; the caller decides what that means.
	return clamped_size;
}

uint64_t MappingExtent(uint64_t vaddr) {
	std::shared_lock state(g_memory_state_mutex, std::try_to_lock);
	if (!state.owns_lock() || g_virtual_ranges == nullptr) {
		return 0;
	}
	return g_virtual_ranges->MappingExtent(vaddr);
}

void WriteBacking(uint64_t vaddr, const void* data, uint64_t size) noexcept {
	if (!TryWriteBacking(vaddr, data, size)) {
		EXIT("Memory: required direct-backing write failed, addr=0x%016" PRIx64
		     " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
}

namespace {
struct PageHistoryRange {
	uint64_t begin = 0;
	uint64_t end   = 0;
	PageHistoryRange() {
		if (const char* text = std::getenv("KYTY_PAGE_HISTORY"); text != nullptr) {
			char* next = nullptr;
			begin      = std::strtoull(text, &next, 16);
			end        = begin + (next != nullptr && *next == ','
			                          ? std::strtoull(next + 1, nullptr, 16)
			                          : uint64_t {0x1000});
		}
	}
};

struct PageHistoryEvent {
	const char* what      = nullptr;
	uint64_t    vaddr     = 0;
	uint64_t    physical  = UINT64_MAX; // Backing offset of the first byte.
	uint64_t    size      = 0;
	uint32_t    time_ms   = 0;
	uint32_t    thread    = 0;
	uint32_t    nonzero   = UINT32_MAX; // Nonzero words before the event.
	uint32_t    cleared   = 0;          // Words a write turned from nonzero to zero.
	uint32_t    value     = 0;          // First word after a watched write.
	HistoryCallers callers {};          // Guest code, for CPU events.
};

struct PageHistory {
	static constexpr size_t       Capacity = size_t {1} << 20u;
	std::mutex                    mutex;
	std::vector<PageHistoryEvent> events = std::vector<PageHistoryEvent>(Capacity);
	uint64_t                      count  = 0;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};

const PageHistoryRange& HistoryRange() {
	static const PageHistoryRange range;
	return range;
}

PageHistory& History() {
	static PageHistory history;
	return history;
}

uint64_t PhysicalOffset(uint64_t vaddr) {
	const auto alias = g_guest_address_space->ContiguousAlias(vaddr, 1);
	return alias == 0 ? UINT64_MAX : alias - g_guest_address_space->GetBackingBase();
}

// The watched range's first physical byte: the range is one direct-memory mapping when it is
// first seen mapped, and games may then hand its pages to other addresses.
uint64_t HistoryPhysicalBase() {
	static std::atomic<uint64_t> base {UINT64_MAX};
	auto                         value = base.load(std::memory_order_relaxed);
	if (value == UINT64_MAX) {
		value = PhysicalOffset(HistoryRange().begin);
		if (value != UINT64_MAX) base.store(value, std::memory_order_relaxed);
	}
	return value;
}

void AddPageHistory(const char* what, uint64_t vaddr, uint64_t physical, uint64_t size,
                    const void* new_data, const HistoryCallers* callers = nullptr,
                    uint32_t value = 0) noexcept {
	const auto& range = HistoryRange();
	const bool  by_address = vaddr < range.end && range.begin < vaddr + size;
	const auto  base       = HistoryPhysicalBase();
	const bool  by_physical = physical != UINT64_MAX && base != UINT64_MAX &&
	                         physical < base + (range.end - range.begin) && base < physical + size;
	if (!by_address && !by_physical) {
		return;
	}
	PageHistoryEvent event {.what = what, .vaddr = vaddr, .physical = physical, .size = size};
	event.thread = static_cast<uint32_t>(Common::Thread::GetThreadIdUnique());
	event.value  = value;
	if (callers != nullptr) event.callers = *callers;
	if (size <= 0x10000u && vaddr != 0) {
		// A page fault and a page watch describe whole pages.
		const bool pages = new_data == nullptr;
		const auto first = pages ? vaddr & ~uint64_t {0xfffu} : vaddr & ~uint64_t {3u};
		const auto last  = pages ? (vaddr + size + 0xfffu) & ~uint64_t {0xfffu} : vaddr + size;
		const auto* bytes = static_cast<const uint8_t*>(new_data);
		event.nonzero = 0;
		std::array<uint32_t, 256> words {};
		for (auto at = first; at + 4u <= last; at += sizeof(words)) {
			const auto part = std::min<uint64_t>(sizeof(words), last - at) & ~uint64_t {3u};
			if (!g_guest_address_space->TryReadBacking(at, words.data(), part)) {
				event.nonzero = UINT32_MAX;
				break;
			}
			for (uint64_t i = 0; i < part / 4u; i++) {
				if (words[i] == 0) continue;
				event.nonzero++;
				if (bytes != nullptr && at + i * 4u >= vaddr) {
					uint32_t now = 0;
					std::memcpy(&now, bytes + (at + i * 4u - vaddr),
					            std::min<uint64_t>(4u, vaddr + size - (at + i * 4u)));
					event.cleared += now == 0 ? 1u : 0u;
				}
			}
		}
	}
	auto&            history = History();
	std::scoped_lock lock(history.mutex);
	event.time_ms = static_cast<uint32_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                          std::chrono::steady_clock::now() - history.start)
	                                          .count());
	history.events[history.count++ % PageHistory::Capacity] = event;
}
} // namespace

namespace {
constexpr uint64_t WatchedBlockBytes = 0x110;

const std::vector<uint64_t>& WatchedBlocks() {
	static const std::vector<uint64_t> blocks = [] {
		std::vector<uint64_t> list;
		const char*           text = std::getenv("KYTY_PAGE_HISTORY_BLOCKS");
		while (text != nullptr && *text != '\0') {
			char*      next  = nullptr;
			const auto value = std::strtoull(text, &next, 16);
			if (next == text) break;
			list.push_back(value & ~uint64_t {7u});
			text = *next == ',' ? next + 1 : next;
		}
		return list;
	}();
	return blocks;
}

// Never destroyed: the process can exit while it runs.
std::thread&      g_block_poller = *new std::thread();
std::atomic<bool> g_block_poller_stop {false};

// Debug registers see only the thread that armed them, so a poller catches every other writer.
void PollWatchedBlocks() {
	const auto&           blocks = WatchedBlocks();
	std::vector<uint32_t> filled(blocks.size(), UINT32_MAX);
	while (!g_block_poller_stop.load(std::memory_order_relaxed)) {
		for (size_t i = 0; i < blocks.size(); i++) {
			std::array<uint32_t, WatchedBlockBytes / 4u> words {};
			uint32_t                                     nonzero = UINT32_MAX;
			if (g_guest_address_space->TryReadBacking(blocks[i], words.data(), sizeof(words))) {
				nonzero = static_cast<uint32_t>(
				    std::ranges::count_if(words, [](uint32_t word) { return word != 0; }));
			}
			if (nonzero == filled[i]) continue;
			const char* what = nonzero == UINT32_MAX ? "block-unmapped"
			                   : nonzero == 0       ? "block-empty"
			                                        : "block-changed";
			AddPageHistory(what, blocks[i], PhysicalOffset(blocks[i]), WatchedBlockBytes, nullptr,
			               nullptr, nonzero);
			filled[i] = nonzero;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
}

void StopBlockPoller() {
	if (g_block_poller.joinable()) {
		g_block_poller_stop = true;
		g_block_poller.join();
	}
}
} // namespace

bool PageHistoryEnabled() noexcept {
	return HistoryRange().end != 0;
}

void NoteGuestFault(bool write, uint64_t vaddr, const HistoryCallers& callers,
                    void* native_context) noexcept {
	if (g_guest_address_space == nullptr) return;
	AddPageHistory(write ? "cpu-write-fault" : "cpu-read-fault", vaddr, PhysicalOffset(vaddr), 1,
	               nullptr, &callers);
	if (!write) return;
	for (const auto block: WatchedBlocks()) {
		if ((block & ~uint64_t {0xfffu}) == (vaddr & ~uint64_t {0xfffu})) {
			// First words, the base colour scale and the word the black skin multiplies by.
			const uint64_t words[4] = {block, block + 0x10u, block + 0x78u, block + 0x108u};
			(void)Common::HostException::ArmWriteWatch(native_context, words);
			break;
		}
	}
}

bool NoteGuestBlockWrite(void* native_context, const HistoryCallers& callers) noexcept {
	uint64_t   words[4] {};
	const auto hits = Common::HostException::TakeWriteWatch(native_context, words);
	if (hits == 0) return false;
	for (uint32_t i = 0; i < 4u; i++) {
		if ((hits & (1u << i)) == 0) continue;
		uint32_t value = 0;
		(void)g_guest_address_space->TryReadBacking(words[i], &value, sizeof(value));
		AddPageHistory("block-write", words[i], PhysicalOffset(words[i]), 8, nullptr, &callers, value);
	}
	return true;
}

bool PageHistoryCovers(uint64_t vaddr, uint64_t size) noexcept {
	const auto& range = HistoryRange();
	return range.end != 0 && vaddr < range.end && range.begin < vaddr + size;
}

void NotePageHistory(const char* what, uint64_t vaddr, uint64_t size, const void* new_data) noexcept {
	if (HistoryRange().end == 0 || size == 0 || g_guest_address_space == nullptr) {
		return;
	}
	AddPageHistory(what, vaddr, PhysicalOffset(vaddr), size, new_data);
}

static void NotePhysicalHistory(const char* what, uint64_t physical, uint64_t size) noexcept {
	if (HistoryRange().end == 0 || size == 0 || g_guest_address_space == nullptr) {
		return;
	}
	AddPageHistory(what, 0, physical, size, nullptr);
}

void DumpPageHistory(uint64_t vaddr, uint64_t size) {
	const auto physical = PhysicalOffset(vaddr);
	const bool gpu      = g_gpu_resources != nullptr;
	LOGF("PageHistory: block=0x%" PRIx64 "+0x%" PRIx64 " physical=0x%" PRIx64 " gpu_modified=%d "
	     "needs_sync=%d registered=%d\n",
	     vaddr, size, physical,
	     gpu && GetGpuResources().GetBufferCache().IsRegionGpuModified(vaddr, size) ? 1 : 0,
	     gpu && GetGpuResources().GetBufferCache().NeedsGpuSync(vaddr, size) ? 1 : 0,
	     gpu && GetGpuResources().GetBufferCache().IsRegionRegistered(vaddr, size) ? 1 : 0);
	// One character per 64 bytes, one line per page: '.' all zero, '#' holds data.
	const auto page = vaddr & ~uint64_t {0xfffu};
	for (auto at = page - 0x8000u; at < page + 0x9000u; at += 0x1000u) {
		std::array<uint64_t, 512> words {};
		char                      map[65] {};
		const bool mapped = g_guest_address_space->TryReadBacking(at, words.data(), sizeof(words));
		for (size_t line = 0; line < 64u; line++) {
			const auto first = words.begin() + static_cast<ptrdiff_t>(line * 8u);
			map[line]        = !mapped ? '?' : std::all_of(first, first + 8, [](uint64_t w) { return w == 0; }) ? '.' : '#';
		}
		LOGF("PageHistory:   0x%" PRIx64 " phys=0x%" PRIx64 " %s\n", at, PhysicalOffset(at), map);
	}
	// The bytes before and after the block: its header and what follows.
	for (auto at = (vaddr & ~uint64_t {31u}) - 0x80u; at < vaddr + size + 0x80u; at += 32u) {
		std::array<uint32_t, 8> words {};
		if (g_guest_address_space->TryReadBacking(at, words.data(), sizeof(words))) {
			LOGF("PageHistory:   raw 0x%" PRIx64 " %08x %08x %08x %08x %08x %08x %08x %08x\n", at,
			     words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]);
		}
	}
	std::vector<PageHistoryEvent> found;
	{
		auto&            history = History();
		std::scoped_lock lock(history.mutex);
		const auto       kept = std::min<uint64_t>(history.count, PageHistory::Capacity);
		// Whole pages: faults report one byte.
		const auto first = page;
		const auto last  = (vaddr + size + 0xfffu) & ~uint64_t {0xfffu};
		const auto phys  = physical == UINT64_MAX ? UINT64_MAX : physical - (vaddr - page);
		for (uint64_t i = 0; i < kept; i++) {
			const auto& event = history.events[(history.count - 1u - i) % PageHistory::Capacity];
			const bool  at_address = event.vaddr != 0 && event.vaddr < last && first < event.vaddr + event.size;
			const bool  at_physical = event.physical != UINT64_MAX && phys != UINT64_MAX &&
			                         event.physical < phys + (last - first) &&
			                         phys < event.physical + event.size;
			if (at_address || at_physical) found.push_back(event);
		}
		LOGF("PageHistory:   %" PRIu64 " events recorded, %zu on this page, oldest first\n",
		     history.count, found.size());
	}
	std::ranges::reverse(found);
	const auto log_event = [](const PageHistoryEvent& event) {
		std::string callers;
		for (const auto caller: event.callers) {
			if (caller != 0) callers += fmt::format(" {:x}", caller);
		}
		LOGF("PageHistory:   t=%u.%03u thread=%u %s addr=0x%" PRIx64 "+0x%" PRIx64 " phys=0x%" PRIx64
		     " nonzero=%d cleared=%u value=%08x code:%s\n",
		     event.time_ms / 1000u, event.time_ms % 1000u, event.thread, event.what, event.vaddr,
		     event.size, event.physical, static_cast<int>(event.nonzero), event.cleared, event.value,
		     callers.c_str());
	};
	// Every kind of event with its first case and count, then the first and last events.
	struct Kind {
		PageHistoryEvent first;
		uint32_t         count   = 0;
		uint32_t         last_ms = 0;
	};
	std::vector<Kind> kinds;
	for (const auto& event: found) {
		auto kind = std::ranges::find_if(kinds, [&](const Kind& known) {
			return std::strcmp(known.first.what, event.what) == 0 &&
			       known.first.callers == event.callers && known.first.nonzero == event.nonzero;
		});
		if (kind == kinds.end()) {
			if (kinds.size() >= 200u) continue;
			kind = kinds.insert(kinds.end(), Kind {.first = event});
		}
		kind->count++;
		kind->last_ms = event.time_ms;
	}
	for (const auto& kind: kinds) {
		LOGF("PageHistory:   kind x%u until t=%u.%03u, first:\n", kind.count, kind.last_ms / 1000u,
		     kind.last_ms % 1000u);
		log_event(kind.first);
	}
	LOGF("PageHistory:   timeline\n");
	for (size_t i = 0; i < found.size(); i++) {
		if (i < 80u || i + 20u >= found.size()) log_event(found[i]);
	}
}

void InvalidateMemory(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	(void)GetGpuResources().InvalidateMemory(vaddr, size);
}

void InstallGpuResources(Graphics::RenderContext* resources) noexcept {
	EXIT_IF(resources != nullptr && g_gpu_resources != nullptr);
	g_gpu_resources = resources;
	if (resources != nullptr) {
		Common::FlightRecorder::Start({.read = &TryReadBacking, .physical = &PhysicalOffset});
	} else {
		Common::FlightRecorder::Stop();
	}
	if (HistoryRange().end != 0) {
		Graphics::g_page_watch_note = [](const char* what, uint64_t vaddr, uint64_t size) noexcept {
			NotePageHistory(what, vaddr, size);
		};
		LOGF("PageHistory: recording 0x%" PRIx64 "-0x%" PRIx64 "\n", HistoryRange().begin,
		     HistoryRange().end);
		if (resources == nullptr) {
			StopBlockPoller();
		} else if (!WatchedBlocks().empty() && !g_block_poller.joinable()) {
			(void)History();
			g_block_poller_stop = false;
			g_block_poller      = std::thread(PollWatchedBlocks);
		}
	}
}

bool HandleGpuFault(Graphics::PageFaultAccess access, uint64_t fault_vaddr,
                    void* native_context) noexcept {
	return g_gpu_resources != nullptr &&
	       g_gpu_resources->HandleFault(access, fault_vaddr, native_context);
}

bool HandleGpuStep(void* native_context) noexcept {
	return g_gpu_resources != nullptr && g_gpu_resources->HandleStep(native_context);
}

struct PrtAperture {
	uint64_t address = 0;
	uint64_t size    = 0;
};

constexpr int      PRT_APERTURE_MAX_INDEX = 2;
constexpr uint64_t PRT_PAGE_SIZE          = 0x4000;
constexpr uint64_t PRT_APERTURE_START     = 0x0f00000000ull;
constexpr uint64_t PRT_APERTURE_END       = 0xfc00000000ull;

static std::array<PrtAperture, PRT_APERTURE_MAX_INDEX + 1> g_prt_apertures {};

bool TryReadSparseBacking(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->CopySparseMemory<false>(vaddr, data, size);
}

bool CopySparseMemory(uint64_t vaddr, void* data, uint64_t size) {
	return g_guest_address_space->CopySparseMemory<true>(vaddr, data, size);
}

static bool SelfTestSub64SharedPlaceholderAlias() {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	constexpr uint64_t PageSize    = 0x4000;
	const auto         granularity = g_guest_address_space->GetGranularity();
	if (granularity < PageSize * 2u) {
		LOGF_COLOR(
		    Log::Color::Yellow,
		    "\t direct-memory sub-64K placeholder self-test skipped: granularity too small\n");
		return true;
	}

	const auto base = FindGuestFreeRange(0, granularity, granularity);
	if (base == 0) {
		LOGF_COLOR(Log::Color::Red,
		           "\t direct-memory sub-64K placeholder self-test: reserve unavailable\n");
		return false;
	}

	const auto alias          = base + PageSize;
	bool       ok             = false;
	auto       failure_reason = GuestBackingStore::FailureReason::None;
	if (g_guest_address_space->MapBacking(alias, PageSize, PageSize, VirtualMemory::Mode::ReadWrite,
	                                      &failure_reason)) {
		auto* ptr = reinterpret_cast<uint64_t*>(alias);
		*ptr      = 0x4b59545953553634ull; // "KYTYSU64"
		ok        = (*ptr == 0x4b59545953553634ull);
		std::memset(ptr, 0, PageSize);

		ok = g_guest_address_space->UnmapBacking(alias, PageSize) && ok;
	}

	LOGF_COLOR(
	    ok ? Log::Color::Green : Log::Color::Red,
	    "\t direct-memory sub-64K placeholder self-test: %s%s%s\n", ok ? "ok" : "failed",
	    ok ? "" : ", reason = ", ok ? "" : GuestBackingStore::GetFailureReasonName(failure_reason));
	return ok;
#else
	return true;
#endif
}

static int ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size,
                                        VirtualRangeType type = VirtualRangeType::Reserved);

void Initialize() {
	const auto params = Loader::SystemContentGetMemoryParams();
	if (params.flexible_size != 0) {
		g_flexible_memory_size = params.flexible_size;
	}
	g_cpu_table_memory = std::max(params.cpu_table_memory, INCLUDED_TABLE_MEMORY);
	g_gpu_table_memory = std::max(params.gpu_table_memory, INCLUDED_TABLE_MEMORY);

	const auto table_overhead = g_cpu_table_memory + g_gpu_table_memory +
	                            std::max(params.amm_table_memory, INCLUDED_TABLE_MEMORY) -
	                            3 * INCLUDED_TABLE_MEMORY;
	const auto memory_budget = GUEST_MEMORY_BUDGET +
	                           (Loader::SystemContentIsTrinityMode() ? 1216ull * 1024ull * 1024ull : 0);
	EXIT_IF(g_flexible_memory_size + table_overhead >= memory_budget - RESERVED_CACHE_SIZE);
	g_guest_memory_size = memory_budget - RESERVED_CACHE_SIZE - table_overhead;
	LOGF("\t flexible memory size = %" PRIu64 " MiB, direct memory size = %" PRIu64 " MiB\n",
	     g_flexible_memory_size / (1024ull * 1024ull),
	     (g_guest_memory_size - g_flexible_memory_size) / (1024ull * 1024ull));

	g_guest_address_space = std::make_unique<GuestAddressSpace>(PhysicalMemory::TotalSize());
	g_physical_memory     = std::make_unique<PhysicalMemory>();
	g_flexible_memory     = std::make_unique<FlexibleMemory>();
	g_pooled_memory       = std::make_unique<PooledMemory>();
	g_virtual_ranges      = std::make_unique<VirtualRanges>();
	EXIT_IF(!g_guest_address_space->SelfTest());
	EXIT_IF(!SelfTestSub64SharedPlaceholderAlias());
}

void Shutdown() {
	g_pooled_memory.reset();
	g_flexible_memory.reset();
	g_physical_memory.reset();
	g_virtual_ranges.reset();
	g_guest_address_space.reset();
}

struct AlignedPos {
	uint64_t value = 0;
	bool     valid = false;
};

static constexpr AlignedPos GetAlignedPos(uint64_t pos, size_t alignment) {
	if (alignment == 0) {
		return {pos, true};
	}

	const auto remainder = pos % alignment;
	const auto increment = (remainder != 0 ? alignment - remainder : 0);
	if (increment > UINT64_MAX - pos) {
		return {};
	}

	return {pos + increment, true};
}

static_assert(!GetAlignedPos(UINT64_MAX - 1, 4).valid);

void RegisterCallbacks(callback_func_t alloc_func, callback_func_t free_func) {
	EXIT_IF(g_alloc_callback != nullptr || g_free_callback != nullptr);
	EXIT_IF(alloc_func == nullptr || free_func == nullptr);

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	g_alloc_callback = alloc_func;
	g_free_callback  = free_func;

	for (const auto& [vaddr, mapping]: g_physical_memory->GetMappings()) {
		g_alloc_callback(vaddr, mapping.size);
	}
	for (const auto& [_, block]: g_flexible_memory->GetMappings()) {
		g_alloc_callback(block.vaddr, block.size);
	}

	for (const auto& [_, mapping]: g_pooled_memory->GetMappings()) {
		g_alloc_callback(mapping.vaddr, mapping.size);
	}
}

bool PhysicalMemory::Alloc(uint64_t search_start, uint64_t search_end, size_t len, size_t alignment,
                           uint64_t* phys_addr_out, int memory_type, AllocationKind kind) {
	if (phys_addr_out == nullptr) {
		return false;
	}

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) {
		range--;
	}
	for (; range != m_free.end() && range->first < search_end; ++range) {
		const auto range_end   = std::min<uint64_t>(range->first + range->second, search_end);
		const auto lower_bound = std::max(range->first, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (!aligned.valid || free_pos < lower_bound || free_pos > range_end ||
		    len > range_end - free_pos) {
			continue;
		}

		AllocatedBlock b {};
		b.size           = len;
		b.start_addr     = free_pos;
		b.memory_type    = memory_type;
		b.kind           = kind;

		RemoveFreeRange(m_free, free_pos, len);
		ZeroReused(free_pos, len);
		EXIT_IF(!m_physical.emplace(b.start_addr, b).second);
		if (kind == AllocationKind::Automatic) {
			AddFreeRange(m_automatic_free, free_pos, len);
		}

		*phys_addr_out = free_pos;
		return true;
	}

	return false;
}

bool PhysicalMemory::Available(uint64_t search_start, uint64_t search_end, size_t alignment,
                               uint64_t* phys_addr_out, uint64_t* size_out) {
	if (phys_addr_out == nullptr || size_out == nullptr) {
		return false;
	}

	search_end = std::min<uint64_t>(search_end, Size());
	if (search_start >= search_end) {
		return false;
	}

	uint64_t best_addr = 0;
	uint64_t best_size = 0;

	auto range = m_free.upper_bound(search_start);
	if (range != m_free.begin()) --range;
	for (; range != m_free.end(); ++range) {
		const auto [range_start, range_size] = *range;
		if (range_start >= search_end) {
			break;
		}
		const auto range_end   = std::min<uint64_t>(range_start + range_size, search_end);
		const auto lower_bound = std::max(range_start, search_start);
		const auto aligned     = GetAlignedPos(lower_bound, alignment);
		const auto free_pos    = aligned.value;
		if (aligned.valid && free_pos >= lower_bound && free_pos < range_end &&
		    range_end - free_pos > best_size) {
			best_addr = free_pos;
			best_size = range_end - free_pos;
		}
	}

	if (best_size == 0) {
		return false;
	}

	*phys_addr_out = best_addr;
	*size_out      = best_size;
	return true;
}

bool PhysicalMemory::ReserveAutomatic(uint64_t size, PhysicalRanges* ranges) {
	for (const auto& [start, available]: m_automatic_free) {
		const auto length = std::min(size, available);
		ranges->emplace_back(start, length);
		size -= length;
		if (size == 0) {
			for (const auto& [offset, length]: *ranges) {
				RemoveFreeRange(m_automatic_free, offset, length);
			}
			return true;
		}
	}
	ranges->clear();
	return false;
}

void PhysicalMemory::RestoreAutomatic(const PhysicalRanges& ranges) {
	for (const auto& [start, size]: ranges) {
		AddFreeRange(m_automatic_free, start, size);
	}
}

void PhysicalMemory::ReclaimAutomatic(uint64_t start, uint64_t size) {
	const auto end   = start + size;
	auto       owner = m_physical.upper_bound(start);
	if (owner != m_physical.begin()) {
		--owner;
	}
	bool automatic = false;
	for (; owner != m_physical.end() && owner->first < end; ++owner) {
		const auto& block = owner->second;
		if (block.kind != AllocationKind::Automatic || block.start_addr + block.size <= start) {
			continue;
		}
		const auto first = std::max(start, block.start_addr);
		const auto last  = std::min(end, block.start_addr + block.size);
		AddFreeRange(m_automatic_free, first, last - first);
		automatic = true;
	}
	if (automatic) {
		for (const auto& [vaddr, mapping]: m_mappings) {
			const auto first = std::max(start, mapping.start_addr);
			const auto last  = std::min(end, mapping.start_addr + mapping.size);
			if (first < last) {
				RemoveFreeRange(m_automatic_free, first, last - first);
			}
		}
	}
}

// A new allocation reads as zero, like flexible memory. The backing of a range released and
// allocated again still holds its last owner's data, and games read cells they never wrote:
// Dead Space's light-probe volumes filled with that data turn its cutscenes green or red.
// Never-issued backing is already zero, so only reused parts are cleared.
// KYTY_ZERO_DIRECT=0 keeps the old contents.
void PhysicalMemory::ZeroReused(uint64_t start, uint64_t size) {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_ZERO_DIRECT");
		return text == nullptr || *text != '0';
	}();
	const auto end = start + size;
	if (enabled && g_guest_address_space != nullptr) {
		auto range = m_issued.upper_bound(start);
		if (range != m_issued.begin()) {
			--range;
		}
		for (; range != m_issued.end() && range->first < end; ++range) {
			const auto first = std::max(start, range->first);
			const auto last  = std::min(end, range->first + range->second);
			if (first < last) {
				NotePhysicalHistory("zero-direct", first, last - first);
				// The address is a place in physical memory.
				Common::FlightRecorder::NoteOne("physical-zero", first, last - first);
				g_guest_address_space->ZeroBacking(first, last - first);
			}
		}
	}
	AddFreeRange(m_issued, start, size);
}

bool PhysicalMemory::Release(uint64_t start, size_t len) {
	auto next = m_physical.upper_bound(start);
	if (next == m_physical.begin()) {
		return false;
	}
	auto       it    = std::prev(next);
	const auto block = it->second;
	if (len == 0 || block.kind == AllocationKind::Pooled || start < block.start_addr ||
	    start >= block.start_addr + block.size || len > block.start_addr + block.size - start) {
		return false;
	}

	if (block.kind == AllocationKind::Automatic) {
		RemoveFreeRange(m_automatic_free, start, len);
	}
	if (block.start_addr < start) {
		it->second.size = start - block.start_addr;
	} else {
		m_physical.erase(it);
	}
	if (start + len < block.start_addr + block.size) {
		auto right       = block;
		right.start_addr = start + len;
		right.size       = block.start_addr + block.size - right.start_addr;
		m_physical.emplace(right.start_addr, right);
	}
	AddFreeRange(m_free, start, len);
	return true;
}

bool PhysicalMemory::Map(uint64_t vaddr, uint64_t phys_addr, size_t len) {
	if (vaddr == 0 || len == 0 || UINT64_MAX - vaddr < len || !CanMapDirect(phys_addr, len)) {
		return false;
	}
	auto next = m_mappings.lower_bound(vaddr);
	if ((next != m_mappings.end() && next->first < vaddr + len) ||
	    (next != m_mappings.begin() &&
	     std::prev(next)->first + std::prev(next)->second.size > vaddr)) {
		return false;
	}

	m_mappings.emplace_hint(next, vaddr, Mapping {phys_addr, len});
	RemoveFreeRange(m_automatic_free, phys_addr, len);
	return true;
}

bool PhysicalMemory::CanMapDirect(uint64_t phys_addr, size_t len) {
	return GetAllocatedSpan(phys_addr, len, false, nullptr);
}

bool PhysicalMemory::ReleasePoolExpansion(uint64_t phys_addr, size_t len) {
	const auto        it = m_physical.find(phys_addr);
	if (it == m_physical.end() || it->second.kind != AllocationKind::Pooled ||
	    it->second.size != len) {
		return false;
	}
	m_physical.erase(it);
	AddFreeRange(m_free, phys_addr, len);
	return true;
}

bool PhysicalMemory::GetAllocatedSpan(uint64_t phys_addr, size_t len, bool skip_gaps,
                                      std::vector<AllocatedBlock>* blocks) {
	if (blocks != nullptr) {
		blocks->clear();
	}
	if (len == 0 || UINT64_MAX - phys_addr < len) {
		return false;
	}

	const auto        end     = phys_addr + len;
	auto              current = phys_addr;
	auto              block   = m_physical.upper_bound(phys_addr);
	if (block != m_physical.begin()) {
		--block;
	}
	for (; block != m_physical.end() && block->second.start_addr < end; ++block) {
		const auto block_end = block->second.start_addr + block->second.size;
		if (block_end <= current) {
			continue;
		}
		if (block->second.kind == AllocationKind::Pooled ||
		    (!skip_gaps && current < block->second.start_addr)) {
			return false;
		}
		auto part       = block->second;
		part.start_addr = std::max(current, part.start_addr);
		current         = std::min(end, block_end);
		part.size       = current - part.start_addr;
		if (blocks != nullptr) {
			blocks->push_back(part);
		}
	}
	return skip_gaps || current == end;
}

// Return the first mapping beginning at or after vaddr, splitting a containing interval.
std::map<uint64_t, PhysicalMemory::Mapping>::iterator PhysicalMemory::SplitMapping(uint64_t vaddr) {
	auto next = m_mappings.lower_bound(vaddr);
	if (next != m_mappings.end() && next->first == vaddr) {
		return next;
	}
	if (next != m_mappings.begin()) {
		auto       previous = std::prev(next);
		const auto offset   = vaddr - previous->first;
		if (offset < previous->second.size) {
			const Mapping right {previous->second.start_addr + offset,
			                     previous->second.size - offset};
			next                  = m_mappings.emplace_hint(next, vaddr, right);
			previous->second.size = offset;
		}
	}
	return next;
}

bool PhysicalMemory::Unmap(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) {
		return false;
	}
	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first != m_mappings.begin()) {
		--first;
	}
	// Validate the complete span before changing any ownership records.
	auto current = vaddr;
	for (auto it = first; current < end; ++it) {
		if (it == m_mappings.end() || it->first > current ||
		    current >= it->first + it->second.size) {
			return false;
		}
		current = std::min(end, it->first + it->second.size);
	}
	const auto last = SplitMapping(end);
	first           = SplitMapping(vaddr);
	while (first != last) {
		const auto removed = first->second;
		first              = m_mappings.erase(first);
		ReclaimAutomatic(removed.start_addr, removed.size);
	}
	return true;
}

bool PhysicalMemory::Find(uint64_t phys_addr, AllocatedBlock* out) {
	EXIT_IF(out == nullptr);

	auto following = m_physical.upper_bound(phys_addr);
	if (following != m_physical.begin()) {
		const auto& block = std::prev(following)->second;
		if (phys_addr < block.start_addr + block.size) {
			*out = block;
			return true;
		}
	}

	return false;
}

std::vector<VirtualRanges::Range> PhysicalMemory::FindMappings(uint64_t phys_addr, size_t len) {
	std::vector<VirtualRanges::Range> mappings;
	std::vector<VirtualRanges::Range> parts;
	for (const auto& [vaddr, mapping]: m_mappings) {
		if (!VirtualRangesOverlap(phys_addr, len, mapping.start_addr, mapping.size)) {
			continue;
		}
		const auto overlap_start = std::max(phys_addr, mapping.start_addr);
		const auto overlap_end   = std::min(phys_addr + len, mapping.start_addr + mapping.size);
		EXIT_IF(!g_virtual_ranges->QuerySpan(vaddr + overlap_start - mapping.start_addr,
		                                     overlap_end - overlap_start, &parts));
		for (const auto& part: parts) {
			EXIT_IF(part.type != VirtualRangeType::Direct);
			mappings.push_back(part);
		}
	}
	return mappings;
}

std::vector<FlexibleMemory::Mapping> FlexibleMemory::PrepareMap(uint64_t vaddr, size_t len) {
	std::vector<Mapping> blocks;
	auto                 current   = vaddr;
	auto                 remaining = static_cast<uint64_t>(len);
	for (const auto& [backing_offset, free_size]: m_free) {
		if (remaining == 0) break;
		const auto chunk  = std::min(remaining, free_size);
		const auto reused = backing_offset < m_backing_high_water
		                        ? std::min(chunk, m_backing_high_water - backing_offset)
		                        : 0;
		if (reused != 0) {
			NotePhysicalHistory("zero-flexible", backing_offset, reused);
			Common::FlightRecorder::NoteOne("physical-zero", backing_offset, reused);
			g_guest_address_space->ZeroBacking(backing_offset, reused);
		}
		m_backing_high_water = std::max(m_backing_high_water, backing_offset + chunk);
		blocks.push_back({current, chunk, backing_offset});
		current += chunk;
		remaining -= chunk;
	}
	// The caller checked the budget, and free backing always covers it.
	EXIT_IF(remaining != 0);
	return blocks;
}

void FlexibleMemory::Map(const std::vector<Mapping>& blocks, VirtualMemory::Mode mode) {
	for (const auto& block: blocks) {
		// The caller validated the target; failing here is an emulator fault.
		EXIT_IF(!g_guest_address_space->MapBacking(block.vaddr, block.size, block.backing_offset,
		                                           mode));
		RemoveFreeRange(m_free, block.backing_offset, block.size);
		EXIT_IF(!m_mappings.emplace(block.vaddr, block).second);
		m_allocated_total += block.size;
	}
}

bool FlexibleMemory::Unmap(uint64_t vaddr, uint64_t size) {
	if (size == 0 || UINT64_MAX - vaddr < size) return false;

	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first == m_mappings.begin()) return false;
	--first;
	auto current = vaddr;
	for (auto it = first; it != m_mappings.end() && current < end; ++it) {
		const auto& block = it->second;
		if (block.vaddr > current || current >= block.vaddr + block.size) return false;
		current = std::min(end, block.vaddr + block.size);
	}
	if (current != end || !g_guest_address_space->UnmapBacking(vaddr, size)) return false;

	for (auto it = first; it != m_mappings.end() && it->first < end;) {
		const auto block     = it->second;
		const auto block_end = block.vaddr + block.size;
		const auto cut_start = std::max(vaddr, block.vaddr);
		const auto cut_end   = std::min(end, block_end);
		it                   = m_mappings.erase(it);
		AddFreeRange(m_free, block.backing_offset + cut_start - block.vaddr, cut_end - cut_start);
		if (block.vaddr < cut_start) {
			m_mappings.emplace(
			    block.vaddr, Mapping {block.vaddr, cut_start - block.vaddr, block.backing_offset});
		}
		if (cut_end < block_end) {
			m_mappings.emplace(cut_end, Mapping {cut_end, block_end - cut_end,
			                                     block.backing_offset + cut_end - block.vaddr});
		}
	}
	EXIT_IF(size > m_allocated_total);
	m_allocated_total -= size;
	return true;
}

uint64_t FlexibleMemory::Available() {
	return (Size() >= m_allocated_total ? Size() - m_allocated_total : 0);
}

void FlexibleMemory::Charge(uint64_t size) {
	m_allocated_total += size;
}

void FlexibleMemory::Release(uint64_t size) {
	EXIT_IF(size > m_allocated_total);
	m_allocated_total -= size;
}

void PooledMemory::Expand(uint64_t phys_addr, uint64_t size) {
	AddFreeRange(m_free, phys_addr, size);
}

bool PooledMemory::ReleaseExpansion(uint64_t phys_addr, uint64_t size) {
	auto next = m_free.upper_bound(phys_addr);
	if (next == m_free.begin()) return false;
	const auto range = std::prev(next);
	if (!GuestFreeRangeContains(range->first, range->second, phys_addr, size)) return false;
	RemoveFreeRange(m_free, phys_addr, size);
	return true;
}

bool PooledMemory::Allocate(uint64_t vaddr, uint64_t size, std::vector<Mapping>* mappings) {
	EXIT_IF(mappings == nullptr);
	mappings->clear();
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) return false;

	auto current   = vaddr;
	auto remaining = size;
	for (const auto& [start, free_size]: m_free) {
		if (remaining == 0) break;
		const auto part_size = std::min(free_size, remaining);
		mappings->push_back({current, part_size, start});
		current += part_size;
		remaining -= part_size;
	}
	if (remaining != 0) {
		mappings->clear();
		return false;
	}
	for (const auto& mapping: *mappings) {
		RemoveFreeRange(m_free, mapping.phys_addr, mapping.size);
		EXIT_IF(!m_mappings.emplace(mapping.vaddr, mapping).second);
	}
	return true;
}

bool PooledMemory::Release(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0 || size == 0 || UINT64_MAX - vaddr < size) return false;

	const auto end   = vaddr + size;
	auto       first = m_mappings.upper_bound(vaddr);
	if (first == m_mappings.begin()) return false;
	--first;
	auto current = vaddr;
	for (auto it = first; it != m_mappings.end() && current < end; ++it) {
		const auto& mapping = it->second;
		if (mapping.vaddr > current || current >= mapping.vaddr + mapping.size) return false;
		current = std::min(end, mapping.vaddr + mapping.size);
	}
	if (current != end) return false;

	for (auto it = first; it != m_mappings.end() && it->first < end;) {
		const auto mapping     = it->second;
		const auto mapping_end = mapping.vaddr + mapping.size;
		const auto cut_start   = std::max(vaddr, mapping.vaddr);
		const auto cut_end     = std::min(end, mapping_end);
		it                     = m_mappings.erase(it);
		AddFreeRange(m_free, mapping.phys_addr + cut_start - mapping.vaddr, cut_end - cut_start);
		if (mapping.vaddr < vaddr) {
			m_mappings.emplace(mapping.vaddr,
			                   Mapping {mapping.vaddr, vaddr - mapping.vaddr, mapping.phys_addr});
		}
		if (end < mapping_end) {
			m_mappings.emplace(
			    end, Mapping {end, mapping_end - end, mapping.phys_addr + end - mapping.vaddr});
		}
	}
	return true;
}

uint64_t PooledMemory::Available() {
	uint64_t available = 0;
	for (const auto& [_, size]: m_free)
		available += size;
	return available;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static bool IsReservedSpan(uint64_t start, uint64_t size,
                           VirtualRangeType expected = VirtualRangeType::Reserved) {
	std::vector<VirtualRanges::Range> ranges;
	return g_virtual_ranges->QuerySpan(start, size, &ranges) &&
	       std::all_of(ranges.begin(), ranges.end(),
	                   [expected](const auto& range) { return range.type == expected; });
}

static int MapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags,
                             const char* name) {
	EXIT_NOT_IMPLEMENTED(addr_in_out == nullptr);

	constexpr size_t   PAGE_SIZE                = 0x4000;
	constexpr size_t   MAXIMUM_NAME_SIZE        = 32;
	constexpr uint64_t DEFAULT_PS5_BASE         = 0x200000000;
	constexpr uint32_t GUEST_MAP_FIXED          = 0x10;
	constexpr uint32_t GUEST_MAP_NO_OVERWRITE   = 0x80;
	constexpr uint32_t GUEST_MAP_DMEM_COMPAT    = 0x400;
	constexpr uint32_t GUEST_MAP_UNKNOWN_8000   = 0x8000;
	constexpr uint32_t GUEST_MAP_NO_COALESCE    = 0x400000;
	constexpr uint32_t GUEST_MAP_ALIGNMENT_MASK = 0xff000000;
	constexpr uint32_t SUPPORTED_MAP_BITS       = GUEST_MAP_FIXED | GUEST_MAP_NO_OVERWRITE |
	                                              GUEST_MAP_DMEM_COMPAT | GUEST_MAP_UNKNOWN_8000 |
	                                              GUEST_MAP_NO_COALESCE | GUEST_MAP_ALIGNMENT_MASK;

	if (len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len > g_flexible_memory->Available()) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= MAXIMUM_NAME_SIZE) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	const auto map_flags       = static_cast<uint32_t>(flags);
	const auto alignment_shift = (map_flags & GUEST_MAP_ALIGNMENT_MASK) >> 24u;
	if ((map_flags & ~SUPPORTED_MAP_BITS) != 0 ||
	    (alignment_shift != 0 && (alignment_shift < 14 || alignment_shift > 31))) {
		LOGF_COLOR(Log::Color::Red, "\t unsupported flags = 0x%08" PRIx32 "\n", map_flags);
		return KERNEL_ERROR_EINVAL;
	}
	const uint64_t map_alignment =
	    alignment_shift != 0 ? uint64_t {1} << alignment_shift : PAGE_SIZE;

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		EXIT("unknown prot: %d\n", prot);
	}

	auto     in_addr         = reinterpret_cast<uint64_t>(*addr_in_out);
	uint64_t out_addr        = 0;
	bool     reserved_target = false;

	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0 ||
		    (in_addr & (map_alignment - 1u)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		if (!IsReservedSpan(in_addr, len)) {
			const int result = ReplaceFixedRangeWithReserved(in_addr, len);
			if (result != OK) {
				return result;
			}
		}
		PrepareGpuRange(in_addr, len);
		reserved_target = true;
		out_addr        = in_addr;
	} else {
		const auto search_addr = (in_addr != 0 ? in_addr : DEFAULT_PS5_BASE);
		out_addr               = FindGuestFreeRange(search_addr, len, map_alignment);
		if (out_addr != 0) {
			PrepareGpuRange(out_addr, len);
		}
	}

	*addr_in_out = reinterpret_cast<void*>(out_addr);

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto blocks = g_flexible_memory->PrepareMap(out_addr, len);
	char       range_name[KERNEL_MAXIMUM_NAME_LENGTH];
	CopyVirtualRangeName(range_name, name);
	{
		std::lock_guard state(g_memory_state_mutex);
		g_flexible_memory->Map(blocks, mode);
		const bool published =
		    reserved_target
		        ? g_virtual_ranges->ReplaceSpan(out_addr, len, VirtualRangeType::Reserved, 0, prot,
		                                        0, VirtualRangeType::Flexible, range_name,
		                                        (map_flags & GUEST_MAP_NO_COALESCE) != 0)
		        : g_virtual_ranges->Add(out_addr, len, 0, prot, 0, VirtualRangeType::Flexible,
		                                range_name, (map_flags & GUEST_MAP_NO_COALESCE) != 0);
		EXIT_IF(!published);
	}

	if (MapLogEnabled()) {
		LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
		     "\t out_addr = 0x%016" PRIx64 "\n"
		     "\t size     = %" PRIu64 "\n"
		     "\t mode     = %s\n"
		     "\t flags    = 0x%08" PRIx32 "\n"
		     "\t name     = %s\n",
		     in_addr, out_addr, len, magic_enum::enum_name(mode), static_cast<uint32_t>(flags),
		     name);
	}

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}

	return OK;
}

int32_t KYTY_SYSV_ABI KernelMapNamedFlexibleMemory(void** addr_in_out, size_t len, int prot,
                                                   int flags, const char* name) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, name);
}

int KYTY_SYSV_ABI KernelMapFlexibleMemory(void** addr_in_out, size_t len, int prot, int flags) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return MapFlexibleMemory(addr_in_out, len, prot, flags, "");
}

int KYTY_SYSV_ABI KernelSetPrtAperture(int index, void* addr, size_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto address = reinterpret_cast<uint64_t>(addr);

	LOGF("\t index = %d\n"
	     "\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     index, address, static_cast<uint64_t>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (len != 0 && (address == 0 || (address & (PRT_PAGE_SIZE - 1u)) != 0 ||
	                 (len & (PRT_PAGE_SIZE - 1u)) != 0 || address < PRT_APERTURE_START ||
	                 len > PRT_APERTURE_END - address)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto old = g_prt_apertures[static_cast<size_t>(index)];
	if (old.size != 0) {
		UnmapGpuRange(old.address, old.size);
	}
	{
		std::lock_guard state(g_memory_state_mutex);
		g_prt_apertures[static_cast<size_t>(index)] =
		    len == 0 ? PrtAperture {} : PrtAperture {address, static_cast<uint64_t>(len)};
	}
	if (len != 0) {
		MapGpuRange(address, len);
	}

	LOGF_COLOR(Log::Color::Green, "\t[Ok]\n");

	return OK;
}

int KYTY_SYSV_ABI KernelGetPrtAperture(int index, void** addr, size_t* len) {
	PRINT_NAME();

	LOGF("\t index = %d\n"
	     "\t addr  = %p\n"
	     "\t len   = %p\n",
	     index, static_cast<void*>(addr), static_cast<void*>(len));

	if (index < 0 || index > PRT_APERTURE_MAX_INDEX) {
		return KERNEL_ERROR_EINVAL;
	}

	if (addr == nullptr || len == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       aperture = g_prt_apertures[static_cast<size_t>(index)];
	state.unlock();

	*addr = reinterpret_cast<void*>(aperture.address);
	*len  = static_cast<size_t>(aperture.size);

	LOGF_COLOR(Log::Color::Green,
	           "\t *addr = 0x%016" PRIx64 "\n"
	           "\t *len  = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           aperture.address, aperture.size);

	return OK;
}

// Names change in whole 16 KiB pages, like protections.
static int RenameVirtualRange(uint64_t vaddr, uint64_t len, const char* name) {
	constexpr uint64_t page_size   = 0x4000;
	const auto         start       = vaddr & ~(page_size - 1);
	const auto         page_offset = vaddr - start;
	if (len > UINT64_MAX - (page_size - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	if (len != 0) {
		char range_name[KERNEL_MAXIMUM_NAME_LENGTH];
		CopyVirtualRangeName(range_name, name);
		std::lock_guard state(g_memory_state_mutex);
		g_virtual_ranges->Rename(start, (page_offset + len + page_size - 1) & ~(page_size - 1),
		                         range_name);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelSetVirtualRangeName(const void* addr, uint64_t len, const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n"
	     "\t name = %s\n",
	     vaddr, len, name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	return RenameVirtualRange(vaddr, len, name);
}

int KYTY_SYSV_ABI KernelClearVirtualRangeName(const void* addr, uint64_t len) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n"
	     "\t len  = 0x%016" PRIx64 "\n",
	     vaddr, len);

	return RenameVirtualRange(vaddr, len, "");
}

// The caller validated the span, unmapped it from the GPU and holds the state lock exclusively;
// failing here is an emulator fault.
static void UnmapMemoryOwner(const VirtualRanges::Range& range, bool keep_pool_reserved = false) {
	const auto vaddr    = range.start;
	const auto len      = range.size;
	bool       unmapped = false;
	switch (range.type) {
		case VirtualRangeType::Reserved:
		case VirtualRangeType::Prt:
		case VirtualRangeType::PoolReserved:
			unmapped = g_guest_address_space->ContainsFree(vaddr, len);
			break;
		case VirtualRangeType::Direct:
			unmapped = g_guest_address_space->UnmapBacking(vaddr, len) &&
			           g_physical_memory->Unmap(vaddr, len);
			break;
		case VirtualRangeType::Flexible: unmapped = g_flexible_memory->Unmap(vaddr, len); break;
		case VirtualRangeType::Pooled:
			unmapped = g_guest_address_space->UnmapBacking(vaddr, len) &&
			           g_pooled_memory->Release(vaddr, len);
			break;
		case VirtualRangeType::Stack:
		case VirtualRangeType::Code:
		case VirtualRangeType::Runtime:
			unmapped = g_guest_address_space->ReleaseCommitted(vaddr, len);
			break;
	}
	if (!unmapped) {
		EXIT("failed to unmap guest memory: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n", vaddr,
		     len);
	}

	g_virtual_ranges->Remove(vaddr, len);
	if (range.type == VirtualRangeType::Code || range.type == VirtualRangeType::Runtime) {
		return;
	}
	if (keep_pool_reserved) {
		EXIT_IF(!g_virtual_ranges->Add(vaddr, len, 0, 0, 0, VirtualRangeType::PoolReserved,
		                               range.name));
	}
	if (range.type == VirtualRangeType::Pooled) {
		MemoryPoolSubtractCommitted(len);
	}
}

// Runs after the state change that released the ranges' owners.
static void FreeCallbacks(const std::vector<VirtualRanges::Range>& ranges) {
	if (g_free_callback == nullptr) {
		return;
	}
	for (const auto& range: ranges) {
		if (IsCommittedRangeType(range.type) && range.type != VirtualRangeType::Code &&
		    range.type != VirtualRangeType::Runtime) {
			g_free_callback(range.start, range.size);
		}
	}
}

// Reserved fragments and holes hold nothing the GPU can cache, so each run of adjacent committed
// fragments is unmapped from the GPU with one call.
static void UnmapGpuRanges(const std::vector<VirtualRanges::Range>& ranges) {
	for (size_t i = 0; i < ranges.size(); i++) {
		if (IsReservedRangeType(ranges[i].type)) continue;
		const auto start = ranges[i].start;
		auto       end   = start + ranges[i].size;
		while (i + 1 < ranges.size() && ranges[i + 1].start == end &&
		       !IsReservedRangeType(ranges[i + 1].type)) {
			end += ranges[++i].size;
		}
		UnmapGpuRange(start, end - start);
	}
}

// Unmaps the ranges from the GPU, releases their owners and applies the caller's commit in one
// state change, then runs the free callbacks.
template <typename Commit>
static void UnmapMemoryOwners(const std::vector<VirtualRanges::Range>& ranges, Commit&& commit) {
	UnmapGpuRanges(ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			UnmapMemoryOwner(range);
		}
		commit();
	}
	FreeCallbacks(ranges);
}

// The ABI entry point and batch operations hold g_memory_operation_mutex.
static int UnmapMemory(uint64_t vaddr, size_t len) {
	if (MapLogEnabled()) {
		LOGF("\t start = 0x%016" PRIx64 "\n"
		     "\t len   = 0x%016" PRIx64 "\n",
		     vaddr, len);
	}

	constexpr uint64_t page_size = 0x4000;
	if (len == 0 || (vaddr & (page_size - 1)) != 0 || len > UINT64_MAX - vaddr - (page_size - 1)) {
		return KERNEL_ERROR_EINVAL;
	}
	len = (len + page_size - 1) & ~(page_size - 1);
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges)) {
		return KERNEL_ERROR_EACCES;
	}
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

int KYTY_SYSV_ABI KernelMunmap(uint64_t vaddr, size_t len) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return UnmapMemory(vaddr, len);
}

bool IsAmmMemoryRange(uint64_t vaddr, size_t size) {
	constexpr uint64_t page_size = 0x4000;
	return size != 0 && ((vaddr | size) & (page_size - 1)) == 0 &&
	       vaddr >= kExtendedMemoryBase && vaddr < kExtendedMemoryBase + kExtendedMemorySize &&
	       size <= kExtendedMemoryBase + kExtendedMemorySize - vaddr;
}

// A PRT range holds its addresses without physical memory; CPU access faults.
int MapPrtMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;
	return ReplaceFixedRangeWithReserved(vaddr, size, VirtualRangeType::Prt);
}

int UnmapAmmMemory(uint64_t vaddr, size_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	// AMM unmap accepts holes, including a completely unmapped range.
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(vaddr, size, &ranges);
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

size_t KYTY_SYSV_ABI KernelGetDirectMemorySize() {
	PRINT_NAME();

	return PhysicalMemory::Size();
}

int KYTY_SYSV_ABI KernelAvailableDirectMemorySize(int64_t search_start, int64_t search_end,
                                                  size_t alignment, int64_t* phys_addr_out,
                                                  size_t* size_out) {
	PRINT_NAME();

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(alignment));

	if (phys_addr_out == nullptr || size_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*phys_addr_out = 0;
	*size_out      = 0;

	if (search_start < 0 || search_end < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	if (search_end <= search_start) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	uint64_t         phys_addr = 0;
	uint64_t         size      = 0;
	std::shared_lock state(g_memory_state_mutex);
	const bool       available = g_physical_memory->Available(static_cast<uint64_t>(search_start),
	                                                          static_cast<uint64_t>(search_end),
	                                                          alignment, &phys_addr, &size);
	state.unlock();
	if (!available) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_ENOMEM;
	}

	*phys_addr_out = static_cast<int64_t>(phys_addr);
	*size_out      = static_cast<size_t>(size);

	LOGF_COLOR(Log::Color::Green,
	           "\t phys_addr = 0x%016" PRIx64 "\n"
	           "\t size      = 0x%016" PRIx64 "\n"
	           "\t[Ok]\n",
	           phys_addr, size);

	return OK;
}

int KYTY_SYSV_ABI KernelGetPageTableStats(int* cpu_total, int* cpu_available, int* gpu_total,
                                          int* gpu_available) {
	PRINT_NAME();

	if (cpu_total == nullptr || cpu_available == nullptr || gpu_total == nullptr ||
	    gpu_available == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       cpu_used = g_virtual_ranges->CountPageTableEntries(false);
	const auto       gpu_used = g_virtual_ranges->CountPageTableEntries(true);
	state.unlock();

	const auto cpu_tables = g_cpu_table_memory / MAPPING_TABLE_SIZE;
	const auto gpu_tables = g_gpu_table_memory / MAPPING_TABLE_SIZE;
	*cpu_total            = static_cast<int>(cpu_tables);
	*gpu_total            = static_cast<int>(gpu_tables);
	*cpu_available        = static_cast<int>(cpu_tables - std::min(cpu_used, cpu_tables));
	*gpu_available        = static_cast<int>(gpu_tables - std::min(gpu_used, gpu_tables));

	LOGF_COLOR(Log::Color::Green,
	           "\t cpu_total     = %d\n"
	           "\t cpu_available = %d\n"
	           "\t gpu_total     = %d\n"
	           "\t gpu_available = %d\n"
	           "\t[Ok]\n",
	           *cpu_total, *cpu_available, *gpu_total, *gpu_available);

	return OK;
}

int KYTY_SYSV_ABI KernelDirectMemoryQuery(int64_t offset, int flags, void* info, size_t info_size) {
	PRINT_NAME();

	LOGF("\t offset    = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     offset, flags, info_size);

	struct QueryInfo {
		int64_t start;
		int64_t end;
		int     memory_type;
	};

	if (offset < 0 || (flags != 0 && flags != 1) || info_size != sizeof(QueryInfo) ||
	    info == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	auto* query_info = static_cast<QueryInfo*>(info);

	PhysicalMemory::AllocatedBlock block {};
	std::shared_lock               state(g_memory_state_mutex);
	const auto&                    blocks  = g_physical_memory->GetPhysicalBlocks();
	auto                           current = blocks.upper_bound(static_cast<uint64_t>(offset));
	if (current != blocks.begin()) {
		auto previous = std::prev(current);
		if (static_cast<uint64_t>(offset) < previous->second.start_addr + previous->second.size) {
			current = previous;
		}
	}
	// current contains offset unless it is the first block past it.
	const bool found = current != blocks.end() &&
	                   (flags != 0 || static_cast<uint64_t>(offset) >= current->second.start_addr);
	if (found) {
		block        = current->second;
		uint64_t end = block.start_addr + block.size;
		for (auto following = std::next(current);
		     following != blocks.end() && following->second.start_addr == end &&
		     following->second.memory_type == block.memory_type;
		     ++following) {
			end += following->second.size;
		}
		block.size = end - block.start_addr;
	}
	state.unlock();
	if (!found) {
		if (flags == 1 && static_cast<uint64_t>(offset) < PhysicalMemory::Size()) {
			query_info->start       = static_cast<int64_t>(PhysicalMemory::Size());
			query_info->end         = static_cast<int64_t>(PhysicalMemory::Size());
			query_info->memory_type = 0;
			LOGF_COLOR(Log::Color::Green, "\t terminal    = true\n\t[Ok]\n");
			return OK;
		}

		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EACCES;
	}

	query_info->start       = static_cast<int64_t>(block.start_addr);
	query_info->end         = static_cast<int64_t>(block.start_addr + block.size);
	query_info->memory_type = block.memory_type;

	LOGF_COLOR(Log::Color::Green,
	           "\t start       = %016" PRIx64 "\n"
	           "\t end         = %016" PRIx64 "\n"
	           "\t memory_type = %d\n"
	           "\t[Ok]\n",
	           query_info->start, query_info->end, query_info->memory_type);

	return OK;
}

int AllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len, size_t alignment,
                         int memory_type, int64_t* phys_addr_out, bool automatic) {

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     search_start, search_end, len, alignment, memory_type);

	constexpr uint64_t PAGE_SIZE = 0x4000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (PAGE_SIZE - 1u)) != 0 || (alignment != 0 && (alignment & (PAGE_SIZE - 1u)) != 0) ||
	    phys_addr_out == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t addr = 0;
	const auto kind = automatic ? PhysicalMemory::AllocationKind::Automatic
	                            : PhysicalMemory::AllocationKind::Direct;
	std::unique_lock state(g_memory_state_mutex);
	const bool allocated = g_physical_memory->Alloc(search_start, search_end, len, alignment, &addr,
	                                                memory_type, kind);
	state.unlock();
	if (!allocated) {
		LOGF_COLOR(Log::Color::Red, "\t[Fail]\n");
		return KERNEL_ERROR_EAGAIN;
	}

	*phys_addr_out = static_cast<int64_t>(addr);

	LOGF_COLOR(Log::Color::Green, "\tphys_addr    = %016" PRIx64 "\n\t[Ok]\n", addr);

	return OK;
}

int KYTY_SYSV_ABI KernelAllocateDirectMemory(int64_t search_start, int64_t search_end, size_t len,
                                             size_t alignment, int memory_type,
                                             int64_t* phys_addr_out) {
	PRINT_NAME();
	return AllocateDirectMemory(search_start, search_end, len, alignment, memory_type,
	                            phys_addr_out);
}

int KYTY_SYSV_ABI KernelAllocateMainDirectMemory(size_t len, size_t alignment, int memory_type,
                                                 int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t memory_type  = %d\n",
	     len, alignment, memory_type);

	return KernelAllocateDirectMemory(0, static_cast<int64_t>(PhysicalMemory::Size()), len,
	                                  alignment, memory_type, phys_addr_out);
}

static int ReleaseDirectMemoryInternal(int64_t start, size_t len, bool skip_gaps) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	PhysicalMemory::AllocatedBlock allocation {};
	if (g_physical_memory->Find(static_cast<uint64_t>(start), &allocation) &&
	    allocation.start_addr == static_cast<uint64_t>(start) && allocation.size == len &&
	    allocation.kind == PhysicalMemory::AllocationKind::Pooled) {
		std::lock_guard state(g_memory_state_mutex);
		if (!g_pooled_memory->ReleaseExpansion(static_cast<uint64_t>(start), len)) {
			return KERNEL_ERROR_EACCES;
		}
		if (!g_physical_memory->ReleasePoolExpansion(static_cast<uint64_t>(start), len)) {
			EXIT("failed to release physical pool expansion\n");
		}
		return OK;
	}

	std::vector<PhysicalMemory::AllocatedBlock> allocated_span;
	if (!g_physical_memory->GetAllocatedSpan(static_cast<uint64_t>(start), len, skip_gaps,
	                                         &allocated_span)) {
		return KERNEL_ERROR_EACCES;
	}

	// Validation precedes the first unmap; failing after it is an emulator fault.
	UnmapMemoryOwners(g_physical_memory->FindMappings(start, len), [&] {
		for (const auto& block: allocated_span) {
			EXIT_IF(!g_physical_memory->Release(block.start_addr, block.size));
		}
	});
	return OK;
}

static int ValidateDirectReleaseRange(int64_t start, size_t len) {
	constexpr uint64_t PAGE_SIZE = 0x4000;
	return start < 0 || (static_cast<uint64_t>(start) & (PAGE_SIZE - 1u)) != 0 ||
	               (len & (PAGE_SIZE - 1u)) != 0
	           ? KERNEL_ERROR_EINVAL
	           : OK;
}

int KYTY_SYSV_ABI KernelReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK) {
		return validation;
	}
	if (len != 0) {
		// An unchecked release frees the allocated parts and skips the unallocated ones.
		(void)ReleaseDirectMemoryInternal(start, len, true);
	}
	return OK;
}

int KYTY_SYSV_ABI KernelCheckedReleaseDirectMemory(int64_t start, size_t len) {
	PRINT_NAME();

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n",
	     start, len);

	const int validation = ValidateDirectReleaseRange(start, len);
	if (validation != OK || len == 0) {
		return validation;
	}

	const int result = ReleaseDirectMemoryInternal(start, len, false);
	return result == KERNEL_ERROR_EACCES ? KERNEL_ERROR_ENOENT : result;
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int MapDirectMemory(void** addr, size_t len, int prot, int flags,
                           int64_t direct_memory_start, size_t alignment, const char* name,
                           int type = -1) {
	if (addr == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}
	constexpr uint64_t PAGE_SIZE              = 0x4000;
	constexpr int      GUEST_MAP_FIXED        = 0x10;
	constexpr int      GUEST_MAP_NO_OVERWRITE = 0x80;

	if (len == 0 || (len & (PAGE_SIZE - 1u)) != 0 || direct_memory_start < 0 ||
	    (static_cast<uint64_t>(direct_memory_start) & (PAGE_SIZE - 1u)) != 0 ||
	    (alignment != 0 && (alignment & (alignment - 1u)) != 0 &&
	     (alignment & (PAGE_SIZE - 1u)) != 0)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}

	bool fixed        = ((flags & GUEST_MAP_FIXED) != 0);
	bool no_overwrite = ((flags & GUEST_MAP_NO_OVERWRITE) != 0);

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (!g_physical_memory->CanMapDirect(static_cast<uint64_t>(direct_memory_start), len)) {
		return KERNEL_ERROR_ENOMEM;
	}

	auto                              in_addr        = reinterpret_cast<uint64_t>(*addr);
	uint64_t                          target         = 0;
	bool                              replace_target = false;
	auto                              replaced_type  = VirtualRangeType::Reserved;
	auto                              shared_failure = GuestBackingStore::FailureReason::None;
	std::vector<VirtualRanges::Range> replaced;
	if (fixed) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1u)) != 0 ||
		    (alignment != 0 && in_addr % alignment != 0)) {
			return KERNEL_ERROR_EINVAL;
		}
		if (no_overwrite && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}

		const bool homogeneous = g_virtual_ranges->QuerySpan(in_addr, len, &replaced) &&
		    std::all_of(replaced.begin(), replaced.end(), [&](const auto& range) {
			    return range.type == replaced.front().type;
		    });
		if (homogeneous && (replaced.front().type == VirtualRangeType::Reserved ||
#if KYTY_PLATFORM == KYTY_PLATFORM_LINUX
		                    // mmap atomically replaces direct views and keeps the old PA accessible until then.
		                    replaced.front().type == VirtualRangeType::Direct ||
#endif
		                    replaced.front().type == VirtualRangeType::Prt)) {
			replaced_type = replaced.front().type;
		} else {
			const int result = ReplaceFixedRangeWithReserved(in_addr, len);
			if (result != OK) {
				return result;
			}
		}
		target         = in_addr;
		replace_target = true;
	} else {
		constexpr size_t DEFAULT_ALIGNMENT = 0x4000;
		alignment                          = (alignment != 0 ? alignment : DEFAULT_ALIGNMENT);
		replace_target                     = in_addr != 0 && IsReservedSpan(in_addr, len);
		target = replace_target ? in_addr : FindGuestFreeRange(in_addr, len, alignment);
	}

	PhysicalMemory::AllocatedBlock mapped_block {};
	g_physical_memory->Find(direct_memory_start, &mapped_block);
	const int memory_type = type == -1 ? mapped_block.memory_type : type;
	char      range_name[KERNEL_MAXIMUM_NAME_LENGTH];
	CopyVirtualRangeName(range_name, name);
	uint64_t out_addr = 0;
	if (target != 0) {
		if (replaced_type == VirtualRangeType::Direct) {
			UnmapGpuRange(target, len);
		} else {
			PrepareGpuRange(target, len);
		}
		std::lock_guard state(g_memory_state_mutex);
		if (replaced_type == VirtualRangeType::Direct) {
			for (const auto& old: replaced) {
				EXIT_IF(!g_physical_memory->Unmap(old.start, old.size));
			}
		}
		// Direct mappings must remain views of the single backing object. Anonymous fallbacks
		// break aliasing and lose direct-memory contents when a range is unmapped and mapped again.
		if (g_guest_address_space->MapBacking(target, len, direct_memory_start, mode,
		                                      &shared_failure)) {
			out_addr = target;
			// CanMapDirect and the target were validated under the operation lock.
			EXIT_IF(!g_physical_memory->Map(out_addr, direct_memory_start, len));
			const bool published =
			    replace_target
			        ? g_virtual_ranges->ReplaceSpan(out_addr, len, replaced_type,
			                                        direct_memory_start, prot, memory_type,
			                                        VirtualRangeType::Direct, range_name)
			        : g_virtual_ranges->Add(out_addr, len, direct_memory_start, prot, memory_type,
			                                VirtualRangeType::Direct, range_name);
			EXIT_IF(!published);
		}
		// Failing to replace direct views after releasing their physical records is an emulator
		// fault.
		EXIT_IF(out_addr == 0 && replaced_type == VirtualRangeType::Direct);
	}

	*addr = reinterpret_cast<void*>(out_addr);

	if (MapLogEnabled() || out_addr == 0) {
		LOGF("\t in_addr  = 0x%016" PRIx64 "\n"
		     "\t out_addr = 0x%016" PRIx64 "\n"
		     "\t dmem     = 0x%016" PRIx64 "\n"
		     "\t size     = 0x%016" PRIx64 "\n"
		     "\t mode     = %s\n"
		     "\t flags    = 0x%08" PRIx32 "\n"
		     "\t align    = 0x%016" PRIx64 "\n"
		     "\t reason   = %s\n",
		     in_addr, out_addr, static_cast<uint64_t>(direct_memory_start), len,
		     magic_enum::enum_name(mode), static_cast<uint32_t>(flags), alignment,
		     GuestBackingStore::GetFailureReasonName(shared_failure));
	}

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	MapGpuRange(out_addr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(out_addr, len);
	}
	// The replaced views stay accessible until here, so their callbacks follow the new one.
	if (g_free_callback != nullptr && replaced_type == VirtualRangeType::Direct) {
		for (const auto& old: replaced) {
			g_free_callback(old.start, old.size);
		}
	}

	if (MapLogEnabled()) {
		LOGF_COLOR(Log::Color::Green, "\t [Ok]\n");
	}

	return OK;
}

int KYTY_SYSV_ABI KernelMapDirectMemory(void** addr, size_t len, int prot, int flags,
                                        int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestMapCalls,
	                                               Common::DebugCounters::Counter::GuestMapCallNs);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "");
}

int KYTY_SYSV_ABI KernelMapDirectMemory2(void** addr, size_t len, int type, int prot, int flags,
                                         int64_t direct_memory_start, size_t alignment) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestMapCalls,
	                                               Common::DebugCounters::Counter::GuestMapCallNs);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, "", type);
}

int MapAutomaticMemory(uint64_t vaddr, size_t size, int type, int prot, bool require_prt) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    page_size = 0x4000;
	if (!IsAmmMemoryRange(vaddr, size)) return KERNEL_ERROR_EINVAL;

	VirtualMemory::Mode mode = VirtualMemory::Mode::NoAccess;
	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}
	if ((prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EACCES;
	}
	if (require_prt && !IsReservedSpan(vaddr, size, VirtualRangeType::Prt)) {
		return KERNEL_ERROR_EACCES;
	}
	PhysicalMemory::PhysicalRanges ranges;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_physical_memory->ReserveAutomatic(size, &ranges)) {
			return require_prt ? AMM_ERROR_OUT_OF_PA_PAGES : KERNEL_ERROR_EAGAIN;
		}
	}
	const int result = require_prt ? OK : ReplaceFixedRangeWithReserved(vaddr, size);
	if (result != OK) {
		std::lock_guard state(g_memory_state_mutex);
		g_physical_memory->RestoreAutomatic(ranges);
		return result;
	}
	// The pieces map into the validated reservation.
	uint64_t mapped = 0;
	for (const auto& [offset, length]: ranges) {
		void* address = reinterpret_cast<void*>(vaddr + mapped);
		EXIT_IF(MapDirectMemory(&address, length, prot, 0x10, static_cast<int64_t>(offset),
		                        page_size, "", type) != OK);
		mapped += length;
	}
	return OK;
}

// Moves a mapped range onto PRT addresses; the pages keep their memory type.
int RemapIntoPrtMemory(uint64_t prt_vaddr, uint64_t old_vaddr, size_t size, int prot) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	if (!IsAmmMemoryRange(prt_vaddr, size) || !IsAmmMemoryRange(old_vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (!IsReservedSpan(prt_vaddr, size, VirtualRangeType::Prt)) {
		return KERNEL_ERROR_EACCES;
	}
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(old_vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Direct; })) {
		return AMM_ERROR_REGION_NOT_FULLY_MAPPED;
	}
	// The new mapping references the pages before the old one releases them.
	for (const auto& range: ranges) {
		void* address = reinterpret_cast<void*>(prt_vaddr + (range.start - old_vaddr));
		EXIT_IF(MapDirectMemory(&address, range.size, prot, 0x10,
		                        static_cast<int64_t>(range.offset), PRT_PAGE_SIZE, "",
		                        range.memory_type) != OK);
	}
	UnmapMemoryOwners(ranges, [] {});
	return OK;
}

int KYTY_SYSV_ABI KernelWriteRemapIntoPrtCommand(uint32_t* record, uint64_t prt_vaddr,
                                                 uint64_t old_vaddr, uint64_t size, int prot,
                                                 int prot_mask, uint64_t* record_size) {
	PRINT_NAME();
	if (!IsAmmMemoryRange(prt_vaddr, size) || !IsAmmMemoryRange(old_vaddr, size) ||
	    (prot & ~0x3f7) != 0 || prot_mask != 0x3f3) {
		return KERNEL_ERROR_EINVAL;
	}
	if (record != nullptr) {
		record[0] = 0x8327u | static_cast<uint32_t>(prot) << 12;
		record[1] = static_cast<uint32_t>(prt_vaddr >> 14);
		record[2] = static_cast<uint32_t>(old_vaddr >> 14);
		record[3] = static_cast<uint32_t>(size >> 14 << 5 | (old_vaddr >> 46 & 3) << 2 |
		                                  (prt_vaddr >> 46 & 3));
	}
	if (record_size != nullptr) {
		*record_size = 16;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelWriteUnmapToPrtCommand(uint32_t* record, uint64_t vaddr, uint64_t size,
                                               uint64_t* record_size) {
	PRINT_NAME();
	if (!IsAmmMemoryRange(vaddr, size)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (record != nullptr) {
		record[0] = 0x228u;
		record[1] = static_cast<uint32_t>(vaddr >> 14);
		record[2] = static_cast<uint32_t>(size >> 14 << 5 | (vaddr >> 46 & 3));
	}
	if (record_size != nullptr) {
		*record_size = 12;
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMapNamedDirectMemory(void** addr, size_t len, int prot, int flags,
                                             int64_t direct_memory_start, size_t alignment,
                                             const char* name) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t name = %s\n", name != nullptr ? name : "(null)");

	if (name == nullptr) {
		return KERNEL_ERROR_EFAULT;
	}

	if (std::strlen(name) >= KERNEL_MAXIMUM_NAME_LENGTH) {
		return KERNEL_ERROR_ENAMETOOLONG;
	}

	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestMapCalls,
	                                               Common::DebugCounters::Counter::GuestMapCallNs);
	return MapDirectMemory(addr, len, prot, flags, direct_memory_start, alignment, name);
}

int KYTY_SYSV_ABI KernelIsAddressSanitizerEnabled() {
	PRINT_NAME();

	return 0;
}

int KYTY_SYSV_ABI KernelQueryMemoryProtection(void* addr, void** start, void** end, int* prot) {
	PRINT_NAME();

	EXIT_NOT_IMPLEMENTED(addr == nullptr);

	VirtualRanges::Range range {};
	{
		std::shared_lock state(g_memory_state_mutex);
		if (!g_virtual_ranges->Query(reinterpret_cast<uint64_t>(addr), 0, &range)) {
			return KERNEL_ERROR_EACCES;
		}
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(range.start);
	}
	if (end != nullptr) {
		*end = reinterpret_cast<void*>(range.start + range.size);
	}
	if (prot != nullptr) {
		*prot = range.protection;
	}

	return OK;
}

// Validation precedes the first unmap; failing after it is an emulator fault.
static int ReplaceFixedRangeWithReserved(uint64_t start, uint64_t size, VirtualRangeType type) {
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(start, size, &ranges);
	if (!g_guest_address_space->Owns(start, size) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EINVAL;
	}
	UnmapMemoryOwners(ranges, [&] {
		EXIT_IF(!g_virtual_ranges->Add(start, size, 0, 0, 0, type, "anon"));
	});
	return OK;
}

int KYTY_SYSV_ABI KernelReserveVirtualRange(void** addr, size_t len, int flags, size_t alignment) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto in_addr = (addr != nullptr ? reinterpret_cast<uint64_t>(*addr) : 0);

	LOGF("\t in_addr   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n",
	     in_addr, len, flags, alignment);

	constexpr size_t PAGE_SIZE              = 0x4000;
	constexpr int    GUEST_MAP_FIXED        = 0x10;
	constexpr int    GUEST_MAP_NO_OVERWRITE = 0x80;

	if (addr == nullptr || len == 0 || (len & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 && (alignment & (alignment - 1)) != 0 &&
	    (alignment & (PAGE_SIZE - 1)) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	uint64_t out_addr            = 0;
	bool     range_already_added = false;
	if ((flags & GUEST_MAP_FIXED) != 0) {
		if (in_addr == 0 || (in_addr & (PAGE_SIZE - 1)) != 0) {
			return KERNEL_ERROR_EINVAL;
		}
		if ((flags & GUEST_MAP_NO_OVERWRITE) != 0 && g_virtual_ranges->HasOverlap(in_addr, len)) {
			return KERNEL_ERROR_ENOMEM;
		}
		const int result = ReplaceFixedRangeWithReserved(in_addr, len);
		if (result != OK) {
			return result;
		}
		out_addr            = in_addr;
		range_already_added = true;
	} else {
		alignment = (alignment != 0 ? alignment : PAGE_SIZE);
		out_addr  = FindGuestFreeRange(in_addr, len, alignment);
		if (out_addr != 0) {
			UnmapGpuRange(out_addr, len);
		}
	}

	if (out_addr == 0) {
		return KERNEL_ERROR_ENOMEM;
	}

	if (!range_already_added) {
		std::lock_guard state(g_memory_state_mutex);
		if (!g_virtual_ranges->Add(out_addr, len, 0, 0, 0, VirtualRangeType::Reserved, "anon")) {
			return KERNEL_ERROR_EBUSY;
		}
	}

	*addr = reinterpret_cast<void*>(out_addr);

	LOGF("\t out_addr  = 0x%016" PRIx64 "\n", out_addr);

	return OK;
}

#if defined(KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS)
void TestSetGpuRangeCallback(void (*callback)(bool, uint64_t, size_t)) {
	g_test_gpu_range = callback;
}

void TestBeforeNextBackingMap(callback_func_t callback) {
	g_test_before_backing_map = callback;
}

void TestSetBackingReadCallback(callback_func_t callback) {
	g_test_backing_read = callback;
}

bool TestPlaceholderRangeIsFree(uint64_t vaddr, uint64_t size) {
	std::shared_lock state(g_memory_state_mutex);
	return g_guest_address_space->ContainsFree(vaddr, size);
}

bool TestGuestAddressRangeIsOwned(uint64_t vaddr, uint64_t size) {
	return g_guest_address_space->Owns(vaddr, size);
}

bool TestGuestBackingOutsideAddressSpace() {
	return !g_guest_address_space->OverlapsOwned(g_guest_address_space->GetBackingBase(),
	                                             g_guest_address_space->GetBackingSize());
}

uint64_t TestGuestFreeRangeVisits() {
	return g_test_free_range_visits.load(std::memory_order_relaxed);
}

uint64_t TestDirectMappingCount() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_physical_memory->GetMappings().size();
}

uint64_t TestFlexibleMappingCount() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_flexible_memory->GetMappings().size();
}

uint64_t TestFlexibleBackingHighWater() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_flexible_memory->TestBackingHighWater();
}

uint64_t TestBackingBytesZeroed() {
	std::lock_guard lock(g_memory_operation_mutex);
	return g_test_backing_bytes_zeroed;
}

uint64_t TestGuestBackingSize() {
	return g_guest_address_space->GetBackingSize();
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool TestWindowsBackingViewModes() {
	constexpr uint64_t size = 0x10000;
	GuestBackingStore backing(size);
	void* placeholder = VirtualAlloc2(GetCurrentProcess(), nullptr, size,
	                                  MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS,
	                                  nullptr, 0);
	if (placeholder == nullptr) {
		return false;
	}
	const auto address = reinterpret_cast<uint64_t>(placeholder);
	bool valid = true;
	for (auto [mode, protection]: std::array {
	         std::pair {VirtualMemory::Mode::NoAccess, DWORD {PAGE_NOACCESS}},
	         std::pair {VirtualMemory::Mode::Read, DWORD {PAGE_READONLY}},
	         std::pair {VirtualMemory::Mode::ReadWrite, DWORD {PAGE_READWRITE}},
	         std::pair {VirtualMemory::Mode::ExecuteReadWrite, DWORD {PAGE_EXECUTE_READWRITE}}}) {
		if (!backing.MapFixed(address, size, 0, mode)) {
			valid = false;
			break;
		}
		MEMORY_BASIC_INFORMATION info {};
		// A no-access view is mapped read-write and then protected.
		const DWORD map_protection =
		    protection == PAGE_NOACCESS ? DWORD {PAGE_READWRITE} : protection;
		valid = VirtualQuery(placeholder, &info, sizeof(info)) != 0 && info.Type == MEM_MAPPED &&
		        info.Protect == protection && info.AllocationProtect == map_protection && valid;
		backing.Unmap(address, size);
	}
	return VirtualFree(placeholder, 0, MEM_RELEASE) != 0 && valid;
}
#endif

bool TestGuestFreeRangeBounds() {
	return GuestFreeRangeContains(0x10000, 0x20000, 0x18000, 0x4000) &&
	       !GuestFreeRangeContains(0x10000, 0x20000, 0x40000, 0x4000);
}
#endif

int KYTY_SYSV_ABI KernelVirtualQuery(const void* addr, int flags, VirtualQueryInfo* info,
                                     uint64_t info_size) {
	PRINT_NAME();

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr      = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t info_size = 0x%016" PRIx64 "\n",
	     vaddr, flags, info_size);

	if (info == nullptr || info_size != sizeof(VirtualQueryInfo) || (flags != 0 && flags != 1)) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualRanges::Range candidate {};
	std::shared_lock     state(g_memory_state_mutex);
	if (!g_virtual_ranges->Query(vaddr, flags, &candidate)) {
		return KERNEL_ERROR_EACCES;
	}
	PhysicalMemory::AllocatedBlock block {};
	const bool automatic = candidate.type == VirtualRangeType::Direct &&
	                       IsAmmMemoryRange(candidate.start, candidate.size) &&
	                       g_physical_memory->Find(candidate.offset, &block) &&
	                       block.kind == PhysicalMemory::AllocationKind::Automatic;
	state.unlock();

	std::memset(info, 0, sizeof(VirtualQueryInfo));
	info->start        = candidate.start;
	info->end          = candidate.start + candidate.size;
	info->offset       = candidate.offset;
	info->protection   = candidate.protection;
	info->memory_type  = candidate.memory_type;
	info->is_flexible  = (candidate.type == VirtualRangeType::Flexible ? 1 : 0);
	info->is_direct    = (candidate.type == VirtualRangeType::Direct ? 1 : 0);
	info->is_stack     = (candidate.type == VirtualRangeType::Stack ? 1 : 0);
	info->is_pooled    = (IsPooledRangeType(candidate.type) ? 1 : 0);
	info->is_committed = (IsCommittedRangeType(candidate.type) ? 1 : 0);
	info->is_gpu_prt   = candidate.type == VirtualRangeType::Prt;
	info->amm_usage    = automatic;
	CopyVirtualRangeName(info->name, candidate.name);

	static std::atomic<uint32_t> log_count {0};
	if (log_count.fetch_add(1) < 64) {
		LOGF("\t start       = 0x%016" PRIx64 "\n"
		     "\t end         = 0x%016" PRIx64 "\n"
		     "\t offset      = 0x%016" PRIx64 "\n"
		     "\t protection  = 0x%08" PRIx32 "\n"
		     "\t memory_type = %d\n"
		     "\t flexible    = %d\n"
		     "\t direct      = %d\n"
		     "\t name        = %s\n",
		     static_cast<uint64_t>(info->start), static_cast<uint64_t>(info->end), info->offset,
		     info->protection, info->memory_type, static_cast<int>(info->is_flexible),
		     static_cast<int>(info->is_direct), info->name);
	}

	return OK;
}

int KYTY_SYSV_ABI KernelIsStack(void* addr, void** start, void** end) {
	PRINT_NAME();

	auto vaddr = reinterpret_cast<uint64_t>(addr);

	LOGF("\t addr = 0x%016" PRIx64 "\n", vaddr);

	VirtualRanges::Range candidate {};
	{
		std::shared_lock state(g_memory_state_mutex);
		if (!g_virtual_ranges->Query(vaddr, 0, &candidate)) {
			return KERNEL_ERROR_EACCES;
		}
	}

	uint64_t stack_start = 0;
	uint64_t stack_end   = 0;
	if (candidate.type == VirtualRangeType::Stack) {
		stack_start = candidate.start;
		stack_end   = candidate.start + candidate.size;
	}

	if (start != nullptr) {
		*start = reinterpret_cast<void*>(stack_start);
	}

	if (end != nullptr) {
		*end = reinterpret_cast<void*>(stack_end);
	}

	LOGF("\t start = 0x%016" PRIx64 "\n"
	     "\t end   = 0x%016" PRIx64 "\n",
	     stack_start, stack_end);

	return OK;
}

int KYTY_SYSV_ABI KernelAvailableFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	std::shared_lock state(g_memory_state_mutex);
	const auto       available = g_flexible_memory->Available();
	state.unlock();
	*size = available;

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

int KYTY_SYSV_ABI KernelConfiguredFlexibleMemorySize(size_t* size) {
	PRINT_NAME();

	if (size == nullptr) {
		return KERNEL_ERROR_EINVAL;
	}

	*size = FlexibleMemory::Size();

	LOGF("\t *size = 0x%016" PRIx64 "\n", *size);

	return OK;
}

static int ProgramProtection(VirtualMemory::Mode mode) {
	const auto protection = static_cast<int>(mode);
	if ((protection & ~(PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC)) != 0) {
		EXIT("unsupported program-memory protection: 0x%08x\n", protection);
	}
	return protection;
}

static std::vector<VirtualRanges::Range> RequireGuestRuntimeMemory(uint64_t vaddr, uint64_t size) {
	std::vector<VirtualRanges::Range> ranges;
	if (g_virtual_ranges == nullptr || !g_virtual_ranges->QuerySpan(vaddr, size, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(), [](const auto& range) {
		    return range.type != VirtualRangeType::Code && range.type != VirtualRangeType::Runtime;
	    })) {
		EXIT("guest runtime range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}
	return ranges;
}

static uint64_t AllocateGuestRuntimeMemory(uint64_t search_addr, uint64_t size,
                                           VirtualMemory::Mode mode, const char* name,
                                           VirtualRangeType type, bool fixed) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (size == 0 || size > UINT64_MAX - (GuestPageSize - 1u) || name == nullptr ||
	    (fixed && (search_addr == 0 || (search_addr & (GuestPageSize - 1u)) != 0))) {
		return 0;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto vaddr =
	    fixed ? search_addr : FindGuestFreeRange(search_addr, mapped_size, GuestPageSize);
	if (vaddr == 0 || g_virtual_ranges->HasOverlap(vaddr, mapped_size)) {
		return 0;
	}
	UnmapGpuRange(vaddr, mapped_size);
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_guest_address_space->Commit(vaddr, mapped_size, mode)) {
			return 0;
		}
		if (!g_virtual_ranges->Add(vaddr, mapped_size, 0, ProgramProtection(mode), 0, type, name)) {
			EXIT_IF(!g_guest_address_space->ReleaseCommitted(vaddr, mapped_size));
			return 0;
		}
	}
	MapGpuRange(vaddr, mapped_size);
	return vaddr;
}

uint64_t AllocateProgramMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Code, false);
}

void ChargeFlexibleMemory(uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	std::lock_guard                       state(g_memory_state_mutex);
	g_flexible_memory->Charge(size);
}

void ReleaseFlexibleMemory(uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	std::lock_guard                       state(g_memory_state_mutex);
	g_flexible_memory->Release(size);
}

void SetProgramMemoryProtection(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	const auto ranges = RequireGuestRuntimeMemory(vaddr, size);
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type != VirtualRangeType::Code; })) {
		EXIT("program-memory range is not fully mapped: addr=0x%016" PRIx64 " size=0x%016" PRIx64
		     "\n",
		     vaddr, size);
	}

	const auto host_mode = VirtualMemory::IsExecute(mode) ? VirtualMemory::Mode::ExecuteReadWrite
	                                                      : VirtualMemory::Mode::ReadWrite;
	std::lock_guard state(g_memory_state_mutex);
	EXIT_IF(!g_guest_address_space->Protect(vaddr, size, host_mode));
	g_virtual_ranges->Protect(vaddr, size, ProgramProtection(mode));
}

uint64_t AllocateRuntimeMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                               const char* name, bool fixed) {
	return AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Runtime,
	                                  fixed);
}

uint64_t AllocateGuestStackMemory(uint64_t search_addr, uint64_t size, VirtualMemory::Mode mode,
                                  const char* name) {
	const auto vaddr =
	    AllocateGuestRuntimeMemory(search_addr, size, mode, name, VirtualRangeType::Stack, false);
	if (vaddr != 0 && g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, size);
	}
	return vaddr;
}

bool ProtectGuestMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode,
                        VirtualMemory::Mode* old_mode) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	constexpr uint64_t                    GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (vaddr & (GuestPageSize - 1u))) {
		return false;
	}
	const auto aligned_addr = vaddr & ~(GuestPageSize - 1u);
	const auto aligned_size =
	    (size + (vaddr - aligned_addr) + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	const auto ranges = RequireGuestRuntimeMemory(aligned_addr, aligned_size);
	if (old_mode != nullptr) {
		*old_mode = static_cast<VirtualMemory::Mode>(
		    ranges.front().protection & (PROT_CPU_READ | PROT_CPU_WRITE | PROT_CPU_EXEC));
	}
	std::lock_guard state(g_memory_state_mutex);
	if (!g_guest_address_space->Protect(aligned_addr, aligned_size, mode)) {
		return false;
	}
	g_virtual_ranges->Protect(aligned_addr, aligned_size, ProgramProtection(mode));
	return true;
}

bool ProtectGuestHostMemory(uint64_t vaddr, uint64_t size, VirtualMemory::Mode mode) {
	return g_guest_address_space->ProtectTransient(vaddr, size, mode);
}

bool FreeGuestMemory(uint64_t vaddr, uint64_t size) {
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t GuestPageSize = 0x4000;
	if (vaddr == 0 || size == 0 || size > UINT64_MAX - (GuestPageSize - 1u)) {
		return false;
	}
	const auto mapped_size = (size + GuestPageSize - 1u) & ~(GuestPageSize - 1u);
	(void)RequireGuestRuntimeMemory(vaddr, mapped_size);
	UnmapGpuRange(vaddr, mapped_size);
	std::lock_guard state(g_memory_state_mutex);
	return g_guest_address_space->ReleaseCommitted(vaddr, mapped_size) &&
	       g_virtual_ranges->Remove(vaddr, mapped_size);
}

// The ABI entry points and batch operations hold g_memory_operation_mutex.
static int ProtectMemory(const void* addr, size_t len, int prot) {
	auto vaddr = reinterpret_cast<uint64_t>(addr);

	if (MapLogEnabled()) {
		LOGF("\t addr = 0x%016" PRIx64 "\n"
		     "\t len  = 0x%016" PRIx64 "\n"
		     "\t prot = 0x%08" PRIx32 "\n",
		     vaddr, static_cast<uint64_t>(len), static_cast<uint32_t>(prot));
	}

	constexpr uint64_t PAGE_SIZE    = 0x4000;
	auto               aligned_addr = vaddr & ~(PAGE_SIZE - 1);
	const auto         page_offset  = vaddr - aligned_addr;
	if (len > UINT64_MAX - (PAGE_SIZE - 1) - page_offset) {
		return KERNEL_ERROR_EINVAL;
	}
	auto aligned_len = (len + page_offset + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1);

	if (aligned_len == 0) {
		return OK;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode) ||
	    !g_guest_address_space->Owns(aligned_addr, aligned_len)) {
		return KERNEL_ERROR_EINVAL;
	}
	// Reserved ranges and holes have nothing to protect.
	std::vector<VirtualRanges::Range> ranges;
	g_virtual_ranges->QueryFragments(aligned_addr, aligned_len, &ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			if (!IsCommittedRangeType(range.type)) continue;
			if (!g_guest_address_space->Protect(range.start, range.size, mode)) {
				EXIT("host memory-protection update failed: addr=0x%016" PRIx64 " size=0x%016" PRIx64
				     " prot=0x%08x\n",
				     range.start, range.size, prot);
			}
			g_virtual_ranges->Protect(range.start, range.size, prot);
		}
	}
	// The host protection just set replaced the GPU caches' page watches. A writable range takes
	// them back, so CPU writes over GPU-cached memory still fault (outside the state lock: a
	// watch takes it shared).
	if ((static_cast<uint32_t>(mode) & static_cast<uint32_t>(VirtualMemory::Mode::Write)) != 0) {
		for (const auto& range: ranges) {
			if (IsCommittedRangeType(range.type)) {
				RewatchGpuRange(range.start, range.size);
			}
		}
	}
	return OK;
}

int KYTY_SYSV_ABI KernelMprotect(const void* addr, size_t len, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	return ProtectMemory(addr, len, prot);
}

int KYTY_SYSV_ABI KernelMtypeprotect(const void* addr, size_t len, int type, int prot) {
	PRINT_NAME();
	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);
	LOGF("\t type = %d\n", type);
	return ProtectMemory(addr, len, prot);
}

int KYTY_SYSV_ABI KernelBatchMap2(KernelBatchMapEntry* entries, int num_entries,
                                  int* num_entries_out, int flags) {
	PRINT_NAME();
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestMapCalls,
	                                               Common::DebugCounters::Counter::GuestMapCallNs);

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (MapLogEnabled()) {
		LOGF("\t entries         = %p\n"
		     "\t num_entries     = %d\n"
		     "\t num_entries_out = %p\n"
		     "\t flags           = 0x%08" PRIx32 "\n",
		     static_cast<void*>(entries), num_entries, static_cast<void*>(num_entries_out),
		     static_cast<uint32_t>(flags));
	}

	enum MemoryOpTypes {
		MAP_OP_MAP_DIRECT   = 0,
		MAP_OP_UNMAP        = 1,
		MAP_OP_PROTECT      = 2,
		MAP_OP_MAP_FLEXIBLE = 3,
		MAP_OP_TYPE_PROTECT = 4,
	};

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	int processed = 0;

	for (int i = 0; i < num_entries; i++, processed++) {
		auto* entry = &entries[i];

		if (MapLogEnabled()) {
			LOGF("\t [%d] start = %p, offset = 0x%016" PRIx64 ", length = 0x%016" PRIx64
			     ", prot = 0x%02" PRIx32 ", type = 0x%02" PRIx32 ", op = %d\n",
			     i, entry->start, entry->offset, entry->length,
			     static_cast<uint32_t>(entry->protection), static_cast<uint32_t>(entry->type),
			     entry->operation);
		}

		if (entry->length == 0 || entry->operation < MAP_OP_MAP_DIRECT ||
		    entry->operation > MAP_OP_TYPE_PROTECT) {
			break;
		}

		int result = OK;
		switch (entry->operation) {
			case MAP_OP_MAP_DIRECT:
				result = MapDirectMemory(&entry->start, entry->length, entry->protection, flags,
				                         static_cast<int64_t>(entry->offset), 0, "anon");
				break;
			case MAP_OP_UNMAP:
				result = UnmapMemory(reinterpret_cast<uint64_t>(entry->start), entry->length);
				break;
			case MAP_OP_PROTECT:
			case MAP_OP_TYPE_PROTECT:
				result = ProtectMemory(entry->start, entry->length, entry->protection);
				break;
			case MAP_OP_MAP_FLEXIBLE:
				result = MapFlexibleMemory(&entry->start, entry->length, entry->protection, flags,
				                           "anon");
				break;
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			if (num_entries_out != nullptr) {
				*num_entries_out = processed;
			}
			return result;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	return (processed == num_entries ? OK : KERNEL_ERROR_EINVAL);
}

int KYTY_SYSV_ABI KernelBatchMap(KernelBatchMapEntry* entries, int num_entries,
                                 int* num_entries_out) {
	constexpr int GUEST_MAP_FIXED = 0x10;
	return KernelBatchMap2(entries, num_entries, num_entries_out, GUEST_MAP_FIXED);
}

static bool IsAligned(uint64_t value, uint64_t alignment) {
	return alignment == 0 || (value & (alignment - 1u)) == 0;
}

static void MemoryPoolSubtractCommitted(uint64_t len) {
	// Writers are serialized by g_memory_operation_mutex; readers take no lock.
	const auto current = g_memory_pool_committed.load(std::memory_order_relaxed);
	EXIT_IF(len > current);
	g_memory_pool_committed.store(current - len, std::memory_order_relaxed);
}

int KYTY_SYSV_ABI KernelMemoryPoolExpand(int64_t search_start, int64_t search_end, size_t len,
                                         size_t alignment, int64_t* phys_addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	constexpr uint64_t POOL_PAGE_SIZE = 0x10000;
	if (search_start < 0 || search_end <= search_start || len == 0 ||
	    (len & (POOL_PAGE_SIZE - 1u)) != 0 || phys_addr_out == nullptr ||
	    (alignment != 0 &&
	     (!std::has_single_bit(alignment) || (alignment & (POOL_PAGE_SIZE - 1u)) != 0))) {
		return KERNEL_ERROR_EINVAL;
	}
	if (static_cast<uint64_t>(search_end - search_start) < len) {
		return KERNEL_ERROR_ENOMEM;
	}

	const auto effective_alignment = (alignment != 0 ? alignment : POOL_PAGE_SIZE);
	uint64_t   phys_addr           = 0;
	{
		std::lock_guard state(g_memory_state_mutex);
		if (!g_physical_memory->Alloc(static_cast<uint64_t>(search_start),
		                              static_cast<uint64_t>(search_end), len, effective_alignment,
		                              &phys_addr, 0, PhysicalMemory::AllocationKind::Pooled)) {
			return KERNEL_ERROR_ENOMEM;
		}
		g_pooled_memory->Expand(phys_addr, len);
	}
	*phys_addr_out = static_cast<int64_t>(phys_addr);

	LOGF("\t search_start = 0x%016" PRIx64 "\n"
	     "\t search_end   = 0x%016" PRIx64 "\n"
	     "\t len          = 0x%016" PRIx64 "\n"
	     "\t alignment    = 0x%016" PRIx64 "\n"
	     "\t phys_addr    = 0x%016" PRIx64 "\n",
	     search_start, search_end, static_cast<uint64_t>(len), static_cast<uint64_t>(alignment),
	     phys_addr);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolReserve(void* addr_in, size_t len, size_t alignment, int flags,
                                          void** addr_out) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr_in   = 0x%016" PRIx64 "\n"
	     "\t len       = 0x%016" PRIx64 "\n"
	     "\t alignment = 0x%016" PRIx64 "\n"
	     "\t flags     = 0x%08" PRIx32 "\n"
	     "\t addr_out  = %p\n",
	     reinterpret_cast<uint64_t>(addr_in), static_cast<uint64_t>(len),
	     static_cast<uint64_t>(alignment), static_cast<uint32_t>(flags),
	     static_cast<void*>(addr_out));

	constexpr uint64_t POOL_RESERVE_ALIGNMENT = 0x200000;

	if (addr_out == nullptr || len == 0 || !IsAligned(len, POOL_RESERVE_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}
	if (alignment != 0 &&
	    (!std::has_single_bit(alignment) || !IsAligned(alignment, POOL_RESERVE_ALIGNMENT))) {
		return KERNEL_ERROR_EINVAL;
	}

	void*      out_addr          = addr_in;
	const auto reserve_alignment = (alignment != 0 ? alignment : POOL_RESERVE_ALIGNMENT);
	const int  ret = KernelReserveVirtualRange(&out_addr, len, flags, reserve_alignment);
	if (ret == OK) {
		{
			// The reservation may merge with a neighboring one, so only its own span changes type.
			std::lock_guard state(g_memory_state_mutex);
			EXIT_IF(!g_virtual_ranges->ReplaceSpan(reinterpret_cast<uint64_t>(out_addr), len,
			                                       VirtualRangeType::Reserved, 0, 0, 0,
			                                       VirtualRangeType::PoolReserved, "anon"));
		}
		*addr_out = out_addr;
		LOGF("\t out_addr  = 0x%016" PRIx64 "\n", reinterpret_cast<uint64_t>(out_addr));
	}

	return ret;
}

int KYTY_SYSV_ABI KernelMemoryPoolCommit(void* addr, size_t len, int type, int prot, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t type  = 0x%08" PRIx32 "\n"
	     "\t prot  = 0x%08" PRIx32 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len), static_cast<uint32_t>(type),
	     static_cast<uint32_t>(prot), static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;
	constexpr int      PROT_CPU_EXEC         = 0x04;

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT) ||
	    !IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || (prot & PROT_CPU_EXEC) != 0) {
		return KERNEL_ERROR_EINVAL;
	}

	VirtualMemory::Mode mode     = VirtualMemory::Mode::NoAccess;

	if (!DecodeMemoryProtection(prot, &mode)) {
		return KERNEL_ERROR_EINVAL;
	}

	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EINVAL;
	}
	if (std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return range.type == VirtualRangeType::Pooled; })) {
		return KERNEL_ERROR_EBUSY;
	}

	{
		std::lock_guard                    state(g_memory_state_mutex);
		std::vector<PooledMemory::Mapping> mappings;
		if (!g_pooled_memory->Allocate(vaddr, len, &mappings)) {
			return KERNEL_ERROR_ENOMEM;
		}
		// Validation precedes the first backing map; failing after it is an emulator fault.
		for (const auto& mapping: mappings) {
			auto failure_reason = GuestBackingStore::FailureReason::None;
			if (!g_guest_address_space->MapBacking(mapping.vaddr, mapping.size, mapping.phys_addr,
			                                       mode, &failure_reason)) {
				EXIT("failed to map pooled memory: %s\n",
				     GuestBackingStore::GetFailureReasonName(failure_reason));
			}
		}
		for (const auto& range: ranges) {
			EXIT_IF(!g_virtual_ranges->ReplaceSpan(range.start, range.size,
			                                       VirtualRangeType::PoolReserved, 0, prot, type,
			                                       VirtualRangeType::Pooled, range.name));
		}
	}

	MapGpuRange(vaddr, len);

	if (g_alloc_callback != nullptr) {
		g_alloc_callback(vaddr, len);
	}

	g_memory_pool_committed.fetch_add(len, std::memory_order_relaxed);

	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolDecommit(void* addr, size_t len, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	LOGF("\t addr  = 0x%016" PRIx64 "\n"
	     "\t len   = 0x%016" PRIx64 "\n"
	     "\t flags = 0x%08" PRIx32 "\n",
	     reinterpret_cast<uint64_t>(addr), static_cast<uint64_t>(len),
	     static_cast<uint32_t>(flags));

	constexpr uint64_t POOL_COMMIT_ALIGNMENT = 0x10000;

	if (addr == nullptr || len == 0 || !IsAligned(len, POOL_COMMIT_ALIGNMENT)) {
		return KERNEL_ERROR_EINVAL;
	}

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (!IsAligned(vaddr, POOL_COMMIT_ALIGNMENT) || UINT64_MAX - vaddr < len) {
		return KERNEL_ERROR_EINVAL;
	}
	std::vector<VirtualRanges::Range> ranges;
	if (!g_virtual_ranges->QuerySpan(vaddr, len, &ranges) ||
	    std::any_of(ranges.begin(), ranges.end(),
	                [](const auto& range) { return !IsPooledRangeType(range.type); })) {
		return KERNEL_ERROR_EACCES;
	}

	UnmapGpuRanges(ranges);
	{
		std::lock_guard state(g_memory_state_mutex);
		for (const auto& range: ranges) {
			if (range.type == VirtualRangeType::Pooled) {
				UnmapMemoryOwner(range, true);
			}
		}
	}
	FreeCallbacks(ranges);
	return OK;
}

int KYTY_SYSV_ABI KernelMemoryPoolBatch(const KernelMemoryPoolBatchEntry* entries, int num_entries,
                                        int* num_entries_out, int flags) {
	PRINT_NAME();

	std::lock_guard<std::recursive_mutex> memory_operation_lock(g_memory_operation_mutex);

	if (entries == nullptr || num_entries < 0) {
		return KERNEL_ERROR_EINVAL;
	}

	enum MemoryPoolOp {
		POOL_OP_COMMIT       = 1,
		POOL_OP_DECOMMIT     = 2,
		POOL_OP_PROTECT      = 3,
		POOL_OP_TYPE_PROTECT = 4,
		POOL_OP_MOVE         = 5,
	};

	int processed = 0;
	int result    = OK;

	for (int i = 0; i < num_entries; i++, processed++) {
		const auto& entry = entries[i];
		switch (entry.op) {
			case POOL_OP_COMMIT:
				result = KernelMemoryPoolCommit(entry.commit.addr, entry.commit.len,
				                                entry.commit.type, entry.commit.prot, entry.flags);
				break;
			case POOL_OP_DECOMMIT:
				result =
				    KernelMemoryPoolDecommit(entry.decommit.addr, entry.decommit.len, entry.flags);
				break;
			case POOL_OP_PROTECT:
				result = KernelMprotect(entry.protect.addr, entry.protect.len, entry.protect.prot);
				break;
			case POOL_OP_TYPE_PROTECT:
				result = KernelMtypeprotect(entry.type_protect.addr, entry.type_protect.len,
				                            entry.type_protect.type, entry.type_protect.prot);
				break;
			case POOL_OP_MOVE:
			default: result = KERNEL_ERROR_EINVAL; break;
		}

		if (result != OK) {
			break;
		}
	}

	if (num_entries_out != nullptr) {
		*num_entries_out = processed;
	}

	(void)flags;
	return result;
}

int KYTY_SYSV_ABI KernelMemoryPoolGetBlockStats(KernelMemoryPoolBlockStats* output,
                                                size_t                      output_size) {
	PRINT_NAME();

	if (output == nullptr && output_size != 0) {
		return KERNEL_ERROR_EFAULT;
	}

	KernelMemoryPoolBlockStats stats {};
	constexpr uint64_t         BLOCK_SIZE = 0x10000;
	const uint64_t             committed  = g_memory_pool_committed.load(std::memory_order_relaxed);
	std::shared_lock           state(g_memory_state_mutex);
	const uint64_t             available = g_pooled_memory->Available();
	state.unlock();

	stats.available_flushed_blocks = static_cast<int32_t>(available / BLOCK_SIZE);
	stats.available_cached_blocks  = 0;
	stats.allocated_flushed_blocks = static_cast<int32_t>(committed / BLOCK_SIZE);
	stats.allocated_cached_blocks  = 0;

	const auto copy_size = std::min(output_size, sizeof(stats));
	if (copy_size != 0) {
		std::memcpy(output, &stats, copy_size);
	}

	return OK;
}

DebugStats GetDebugStats() {
	DebugStats stats;
	stats.direct_total       = PhysicalMemory::Size();
	stats.flexible_total     = FlexibleMemory::Size();
	stats.pool_committed     = g_memory_pool_committed.load(std::memory_order_relaxed);
	stats.cpu_page_entries_total = g_cpu_table_memory / MAPPING_TABLE_SIZE;
	stats.gpu_page_entries_total = g_gpu_table_memory / MAPPING_TABLE_SIZE;
	std::shared_lock state(g_memory_state_mutex);
	if (g_physical_memory != nullptr) {
		for (const auto& [start, block]: g_physical_memory->GetPhysicalBlocks()) {
			switch (block.kind) {
				case PhysicalMemory::AllocationKind::Direct:
					stats.direct_allocated += block.size;
					break;
				case PhysicalMemory::AllocationKind::Pooled:
					stats.pooled_allocated += block.size;
					break;
				case PhysicalMemory::AllocationKind::Automatic:
					stats.automatic_allocated += block.size;
					break;
			}
		}
		for (const auto& [vaddr, mapping]: g_physical_memory->GetMappings()) {
			stats.direct_mapped += mapping.size;
		}
	}
	if (g_flexible_memory != nullptr) {
		stats.flexible_used = stats.flexible_total - g_flexible_memory->Available();
	}
	if (g_virtual_ranges != nullptr) {
		stats.cpu_page_entries = g_virtual_ranges->CountPageTableEntries(false);
		stats.gpu_page_entries = g_virtual_ranges->CountPageTableEntries(true);
	}
	return stats;
}

} // namespace Libs::LibKernel::Memory
