#include "common/threadUsage.h"

#include "common/common.h"
#include "common/logging/log.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep

#include <tlhelp32.h>

#include <algorithm>
#include <cinttypes>
#include <string>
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

} // namespace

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
		DWORD       tid;
		std::string name;
	};
	std::vector<Row>                    rows;
	std::unordered_map<DWORD, uint64_t> current;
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
			const auto it    = previous.find(entry.th32ThreadID);
			const auto delta = it == previous.end() || ticks < it->second ? 0 : ticks - it->second;
			const auto ms    = static_cast<double>(delta) / 1e4 / seconds; // 100 ns units
			total += ms;
			if (ms >= 5.0) {
				auto name = Describe(thread);
				if (name.empty()) {
					std::scoped_lock lock(g_names_mutex);
					if (const auto named = g_names.find(entry.th32ThreadID); named != g_names.end()) {
						name = named->second;
					}
				}
				rows.push_back({ms, entry.th32ThreadID, std::move(name)});
			}
		}
		CloseHandle(thread);
	}
	CloseHandle(snapshot);
	previous = std::move(current);
	std::sort(rows.begin(), rows.end(),
	          [](const Row& a, const Row& b) { return a.ms_per_s > b.ms_per_s; });
	LOGF("ThreadUsage: %.0f ms/s CPU over all threads (1000 = one full core)\n", total);
	for (size_t i = 0; i < std::min<size_t>(rows.size(), 16); i++) {
		LOGF("ThreadUsage:   %6.0f ms/s tid=%-6lu %s\n", rows[i].ms_per_s,
		     static_cast<unsigned long>(rows[i].tid),
		     rows[i].name.empty() ? "(unnamed)" : rows[i].name.c_str());
	}
}

#else

void Log(double /*seconds*/) {}
void NameCurrentThread(const char* /*name*/) {}

#endif

} // namespace Common::ThreadUsage
