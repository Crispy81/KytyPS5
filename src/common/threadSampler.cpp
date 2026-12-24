#include "common/threadSampler.h"

#include "common/common.h"
#include "common/hostException.h"
#include "common/logging/log.h"

#include <cstdlib>
#include <cstdio>
#include <cstring>

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep

#include <tlhelp32.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <map>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS && !defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace Common::ThreadSampler {

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

constexpr uint32_t MaxFrames = 32;

struct Sample {
	std::array<uint64_t, MaxFrames> frames {};
	uint32_t                        count = 0;
};

struct StackBounds {
	uint64_t low  = 0;
	uint64_t high = 0;
};

// Walks the suspended thread's stack. Allocates nothing: the target may hold the heap lock.
void Walk(CONTEXT context, const StackBounds& stack, Sample& sample) {
	sample.count = 0;
	for (uint32_t depth = 0; depth < MaxFrames; depth++) {
		const auto rip = context.Rip;
		// Unwinding reads the stack, so stop as soon as the stack pointer leaves it.
		if (rip == 0 || context.Rsp < stack.low || context.Rsp + 8 > stack.high) {
			return;
		}
		sample.frames[sample.count++] = rip;
		DWORD64    image_base = 0;
		const auto entry      = RtlLookupFunctionEntry(rip, &image_base, nullptr);
		if (entry == nullptr) {
			// A leaf function, or JIT code without unwind data: the return address is on top
			// only for a leaf; stop rather than guess for JIT code.
			if (depth > 0) {
				return;
			}
			context.Rip = *reinterpret_cast<const DWORD64*>(context.Rsp);
			context.Rsp += 8;
			continue;
		}
		void*   handler_data     = nullptr;
		DWORD64 establisher      = 0;
		(void)RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, rip, entry, &context, &handler_data,
		                       &establisher, nullptr);
	}
}

// A frame without valid unwind data can send the walk through bad memory; that sample ends
// there instead of taking the process down.
void SafeWalk(const CONTEXT& context, const StackBounds& stack, Sample& sample) {
	__try {
		Walk(context, stack, sample);
	} __except (EXCEPTION_EXECUTE_HANDLER) {
		// Keep the frames gathered so far.
	}
}

std::string ModuleName(uint64_t address) {
	HMODULE module = nullptr;
	if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
	                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
	                       reinterpret_cast<LPCSTR>(address), &module) == 0) {
		return "(no module)";
	}
	char path[MAX_PATH] {};
	GetModuleFileNameA(module, path, MAX_PATH);
	const char* slash = std::strrchr(path, '\\');
	return slash != nullptr ? slash + 1 : path;
}

void Run(HANDLE thread, StackBounds stack, std::string name) {
	::Common::HostException::BypassHandlerOnThisThread();
	const auto base = reinterpret_cast<uint64_t>(GetModuleHandleA(nullptr));
	const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
	const auto* nt  = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
	const auto  end = base + nt->OptionalHeader.SizeOfImage;

	HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
	                                      TIMER_ALL_ACCESS);
	std::unordered_map<uint64_t, uint64_t> self;
	std::unordered_map<uint64_t, uint64_t> inclusive;
	std::map<uint64_t, uint64_t>           foreign; // leaf address page -> samples
	std::unordered_map<std::string, uint64_t> stacks; // up to 20 frames, executable offsets
	uint64_t                               total = 0;
	auto                                   last  = std::chrono::steady_clock::now();
	Sample                                 sample;
	for (;;) {
		if (timer != nullptr) {
			LARGE_INTEGER due {};
			due.QuadPart = -10000; // 1 ms
			SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
			WaitForSingleObject(timer, INFINITE);
		} else {
			Sleep(1);
		}
		if (SuspendThread(thread) == static_cast<DWORD>(-1)) {
			return;
		}
		CONTEXT context {};
		context.ContextFlags = CONTEXT_FULL;
		const bool ok        = GetThreadContext(thread, &context) != 0;
		if (ok) {
			SafeWalk(context, stack, sample);
		}
		ResumeThread(thread);
		if (!ok || sample.count == 0) {
			continue;
		}
		total++;
		const auto leaf = sample.frames[0];
		if (leaf >= base && leaf < end) {
			self[leaf - base]++;
		} else {
			foreign[leaf >> 16u]++;
		}
		std::string path;
		for (uint32_t i = 0; i < sample.count; i++) {
			const auto address = sample.frames[i];
			if (address >= base && address < end) {
				inclusive[address - base]++;
			}
			if (i < 20) {
				char text[24];
				if (address >= base && address < end) {
					std::snprintf(text, sizeof(text), "%" PRIx64 ",", address - base);
				} else {
					std::snprintf(text, sizeof(text), "x,");
				}
				path += text;
			}
		}
		stacks[path]++;
		const auto now = std::chrono::steady_clock::now();
		if (now - last < std::chrono::seconds(10)) {
			continue;
		}
		last = now;
		LOGF("Sampler[%s]: %" PRIu64 " samples\n", name.c_str(), total);
		std::map<std::string, uint64_t> modules;
		for (const auto& [page, count]: foreign) {
			modules[ModuleName(page << 16u)] += count;
		}
		for (const auto& [module, count]: modules) {
			LOGF("SamplerModule[%s]: %-32s %" PRIu64 "\n", name.c_str(), module.c_str(), count);
		}
		const auto dump = [&](const char* kind, const std::unordered_map<uint64_t, uint64_t>& map,
		                      size_t limit) {
			std::vector<std::pair<uint64_t, uint64_t>> sorted(map.begin(), map.end());
			std::sort(sorted.begin(), sorted.end(),
			          [](const auto& a, const auto& b) { return a.second > b.second; });
			for (size_t i = 0; i < (std::min)(limit, sorted.size()); i++) {
				LOGF("Sampler%s[%s]: 0x%" PRIx64 " %" PRIu64 "\n", kind, name.c_str(),
				     sorted[i].first, sorted[i].second);
			}
		};
		dump("Self", self, 400);
		dump("Incl", inclusive, 1500);
		{
			std::vector<std::pair<std::string, uint64_t>> sorted(stacks.begin(), stacks.end());
			std::sort(sorted.begin(), sorted.end(),
			          [](const auto& a, const auto& b) { return a.second > b.second; });
			for (size_t i = 0; i < (std::min)(size_t {60}, sorted.size()); i++) {
				LOGF("SamplerStack[%s]: %" PRIu64 " %s\n", name.c_str(), sorted[i].second,
				     sorted[i].first.c_str());
			}
			stacks.clear();
		}
		self.clear();
		inclusive.clear();
		foreign.clear();
		total = 0;
	}
}

uint64_t ThreadCpuTicks(HANDLE thread) {
	FILETIME created {}, exited {}, kernel {}, user {};
	if (GetThreadTimes(thread, &created, &exited, &kernel, &user) == 0) {
		return 0;
	}
	return (uint64_t {kernel.dwHighDateTime} << 32u | kernel.dwLowDateTime) +
	       (uint64_t {user.dwHighDateTime} << 32u | user.dwLowDateTime);
}

// KYTY_SAMPLE_THREAD=busiest: once the game has run a minute, samples the thread that used the
// most CPU over three seconds, other than the GPU thread. Game threads run on guest stacks
// without unwind data, so their samples mostly name the leaf: game code shows as "(no module)".
void SampleBusiest(DWORD excluded) {
	::Common::HostException::BypassHandlerOnThisThread();
	Sleep(60000);
	const auto pid  = GetCurrentProcessId();
	const auto self = GetCurrentThreadId();
	std::unordered_map<DWORD, uint64_t> before;
	const auto snapshot_threads = [&](auto&& fn) {
		HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
		if (snapshot == INVALID_HANDLE_VALUE) {
			return;
		}
		THREADENTRY32 entry {};
		entry.dwSize = sizeof(entry);
		for (BOOL ok = Thread32First(snapshot, &entry); ok; ok = Thread32Next(snapshot, &entry)) {
			if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self ||
			    entry.th32ThreadID == excluded) {
				continue;
			}
			HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
			if (thread != nullptr) {
				fn(entry.th32ThreadID, ThreadCpuTicks(thread));
				CloseHandle(thread);
			}
		}
		CloseHandle(snapshot);
	};
	snapshot_threads([&](DWORD tid, uint64_t ticks) { before[tid] = ticks; });
	Sleep(3000);
	DWORD    busiest = 0;
	uint64_t most    = 0;
	snapshot_threads([&](DWORD tid, uint64_t ticks) {
		const auto it = before.find(tid);
		if (it != before.end() && ticks - it->second > most) {
			most    = ticks - it->second;
			busiest = tid;
		}
	});
	if (busiest == 0) {
		return;
	}
	HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
	                           FALSE, busiest);
	if (thread == nullptr) {
		return;
	}
	LOGF("Sampler: sampling busiest thread tid=%lu (%.0f ms/s)\n", static_cast<unsigned long>(busiest),
	     static_cast<double>(most) / 1e4 / 3.0);
	Run(thread, StackBounds {0x10000, 0x7fffffff0000ull}, "busy");
}

} // namespace

void StartForCurrentThread(const char* name) {
	const char* wanted = std::getenv("KYTY_SAMPLE_THREAD");
	if (wanted != nullptr && std::strcmp(wanted, "busiest") == 0 && std::strcmp(name, "gpu") == 0) {
		std::thread(SampleBusiest, GetCurrentThreadId()).detach();
		return;
	}
	if (wanted == nullptr || std::strcmp(wanted, name) != 0) {
		return;
	}
	HANDLE thread = nullptr;
	if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &thread,
	                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
	                    FALSE, 0) == 0) {
		return;
	}
	ULONG_PTR low  = 0;
	ULONG_PTR high = 0;
	GetCurrentThreadStackLimits(&low, &high);
	LOGF("Sampler: sampling thread %s\n", name);
	std::thread(Run, thread, StackBounds {low, high}, std::string {name}).detach();
}

#else

void StartForCurrentThread(const char* /*name*/) {}

#endif

} // namespace Common::ThreadSampler
