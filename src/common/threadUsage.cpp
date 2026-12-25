#include "common/threadUsage.h"

#include "common/common.h"
#include "common/logging/log.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep

#include <tlhelp32.h>

#include <intrin.h>

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <string>
#include <utility>
#include <mutex>
#include <unordered_map>
#include <vector>
#endif

namespace Common::ThreadUsage {

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

std::mutex                             g_names_mutex;
std::unordered_map<DWORD, std::string> g_names;

using GetDescription = HRESULT(WINAPI*)(HANDLE, PWSTR*);

std::string Describe(HANDLE thread) {
	static const auto get = reinterpret_cast<GetDescription>(reinterpret_cast<void*>(
	    GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription")));
	if (get == nullptr) {
		return {};
	}
	PWSTR wide = nullptr;
	if (FAILED(get(thread, &wide)) || wide == nullptr) {
		return {};
	}
	std::string name;
	for (const auto* c = wide; *c != 0 && name.size() < 48; c++) {
		name.push_back(*c < 128 ? static_cast<char>(*c) : '?');
	}
	LocalFree(wide);
	return name;
}

// The threads OnFlip looks at.
struct Tracked {
	DWORD       tid    = 0;
	HANDLE      thread = nullptr;
	std::string name;
	ULONG64     cycles = 0;
};
constexpr size_t     MaxTracked = 48;
std::mutex           g_tracked_mutex;
std::vector<Tracked> g_tracked;

void Track(DWORD tid, const std::string& name) {
	std::scoped_lock lock(g_tracked_mutex);
	const auto       found = std::ranges::find(g_tracked, tid, &Tracked::tid);
	if (found != g_tracked.end()) {
		found->name = name;
		return;
	}
	if (g_tracked.size() >= MaxTracked) {
		return;
	}
	Tracked entry {tid, OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, tid), name, 0};
	if (entry.thread == nullptr) {
		return;
	}
	if (QueryThreadCycleTime(entry.thread, &entry.cycles) == 0) {
		CloseHandle(entry.thread);
		return;
	}
	g_tracked.push_back(std::move(entry));
}

// Before Track, as an ended thread's number can come back.
void ForgetEnded() {
	std::scoped_lock lock(g_tracked_mutex);
	std::erase_if(g_tracked, [](const Tracked& entry) {
		DWORD code = 0;
		if (GetExitCodeThread(entry.thread, &code) != 0 && code == STILL_ACTIVE) {
			return false;
		}
		CloseHandle(entry.thread);
		return true;
	});
}

} // namespace

std::string NameOf(uint32_t tid) {
	std::string name;
	if (HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, tid);
	    thread != nullptr) {
		name = Describe(thread);
		CloseHandle(thread);
	}
	if (name.empty()) {
		std::scoped_lock lock(g_names_mutex);
		if (const auto named = g_names.find(tid); named != g_names.end()) {
			name = named->second;
		}
	}
	return name;
}

std::string OnFlip(bool describe) {
	using Clock = std::chrono::steady_clock;
	// Thread cycle times count at the rate of the time stamp counter.
	static const auto     first_time  = Clock::now();
	static const uint64_t first_stamp = __rdtsc();
	struct Row {
		const Tracked* thread;
		ULONG64        cycles;
	};
	std::vector<Row> rows;
	std::scoped_lock lock(g_tracked_mutex);
	for (auto& entry: g_tracked) {
		ULONG64 cycles = 0;
		if (QueryThreadCycleTime(entry.thread, &cycles) == 0) {
			continue;
		}
		const auto used = cycles - std::exchange(entry.cycles, cycles);
		if (describe) {
			rows.push_back({&entry, used});
		}
	}
	const auto passed = std::chrono::duration<double, std::milli>(Clock::now() - first_time).count();
	if (!describe || passed < 100.0) {
		return {};
	}
	const auto per_ms = static_cast<double>(__rdtsc() - first_stamp) / passed;
	std::ranges::sort(rows, [](const Row& a, const Row& b) { return a.cycles > b.cycles; });
	std::string line = "; threads:";
	char        text[96];
	for (size_t i = 0; i < std::min<size_t>(rows.size(), 8); i++) {
		const auto ms = static_cast<double>(rows[i].cycles) / per_ms;
		if (ms < 1.0) {
			break;
		}
		std::snprintf(text, sizeof(text), " %s/%lu=%.1f",
		              rows[i].thread->name.empty() ? "unnamed" : rows[i].thread->name.c_str(),
		              static_cast<unsigned long>(rows[i].thread->tid), ms);
		line += text;
	}
	return line;
}

void NameCurrentThread(const char* name) {
	std::scoped_lock lock(g_names_mutex);
	g_names[GetCurrentThreadId()] = name;
}

void Log(double seconds) {
	static std::unordered_map<DWORD, uint64_t> previous;
	const auto pid      = GetCurrentProcessId();
	HANDLE     snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
	if (snapshot == INVALID_HANDLE_VALUE) {
		return;
	}
	struct Row {
		double      ms_per_s;
		double      kernel; // The part spent in the host kernel: page faults, waits, protection.
		DWORD       tid;
		std::string name;
	};
	std::vector<Row>                    rows;
	std::unordered_map<DWORD, uint64_t> current;
	static std::unordered_map<DWORD, uint64_t> previous_kernel;
	std::unordered_map<DWORD, uint64_t>        current_kernel;
	double                                     total_kernel = 0;
	double                              total = 0;
	THREADENTRY32                       entry {};
	entry.dwSize = sizeof(entry);
	for (BOOL ok = Thread32First(snapshot, &entry); ok; ok = Thread32Next(snapshot, &entry)) {
		if (entry.th32OwnerProcessID != pid) {
			continue;
		}
		HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
		if (thread == nullptr) {
			continue;
		}
		FILETIME created {}, exited {}, kernel {}, user {};
		if (GetThreadTimes(thread, &created, &exited, &kernel, &user) != 0) {
			const auto ticks = (uint64_t {kernel.dwHighDateTime} << 32u | kernel.dwLowDateTime) +
			                   (uint64_t {user.dwHighDateTime} << 32u | user.dwLowDateTime);
			current[entry.th32ThreadID] = ticks;
			const auto kernel_ticks = uint64_t {kernel.dwHighDateTime} << 32u | kernel.dwLowDateTime;
			current_kernel[entry.th32ThreadID] = kernel_ticks;
			const auto it    = previous.find(entry.th32ThreadID);
			const auto delta = it == previous.end() || ticks < it->second ? 0 : ticks - it->second;
			const auto ms    = static_cast<double>(delta) / 1e4 / seconds; // 100 ns units
			total += ms;
			const auto kernel_it = previous_kernel.find(entry.th32ThreadID);
			const auto kernel_ms =
			    delta == 0 || kernel_it == previous_kernel.end() || kernel_ticks < kernel_it->second
			        ? 0.0
			        : static_cast<double>(kernel_ticks - kernel_it->second) / 1e4 / seconds;
			total_kernel += kernel_ms;
			if (ms >= 5.0) {
				auto name = Describe(thread);
				if (name.empty()) {
					std::scoped_lock lock(g_names_mutex);
					if (const auto named = g_names.find(entry.th32ThreadID); named != g_names.end()) {
						name = named->second;
					}
				}
				rows.push_back({ms, kernel_ms, entry.th32ThreadID, std::move(name)});
			}
		}
		CloseHandle(thread);
	}
	CloseHandle(snapshot);
	previous        = std::move(current);
	previous_kernel = std::move(current_kernel);
	std::sort(rows.begin(), rows.end(),
	          [](const Row& a, const Row& b) { return a.ms_per_s > b.ms_per_s; });
	ForgetEnded();
	for (const auto& row: rows) {
		Track(row.tid, row.name);
	}
	LOGF("ThreadUsage: %.0f ms/s CPU over all threads (1000 = one full core), %.0f of it in the kernel\n",
	     total, total_kernel);
	for (size_t i = 0; i < std::min<size_t>(rows.size(), 16); i++) {
		LOGF("ThreadUsage:   %6.0f ms/s tid=%-6lu %s, kernel %.0f\n", rows[i].ms_per_s,
		     static_cast<unsigned long>(rows[i].tid),
		     rows[i].name.empty() ? "(unnamed)" : rows[i].name.c_str(), rows[i].kernel);
	}
}

#else

void Log(double /*seconds*/) {}
void NameCurrentThread(const char* /*name*/) {}
std::string NameOf(uint32_t /*tid*/) {
	return {};
}
std::string OnFlip(bool /*describe*/) {
	return {};
}

#endif

} // namespace Common::ThreadUsage
