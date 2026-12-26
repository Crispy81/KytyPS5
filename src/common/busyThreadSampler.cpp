#include "common/busyThreadSampler.h"

#include "common/common.h"
#include "common/freezeTrace.h"
#include "common/frameTiming.h"
#include "common/hostException.h"
#include "common/logging/log.h"
#include "common/threadUsage.h"

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
#include <windows.h> // IWYU pragma: keep

#include <tlhelp32.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#endif

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS && !defined(CREATE_WAITABLE_TIMER_HIGH_RESOLUTION)
#define CREATE_WAITABLE_TIMER_HIGH_RESOLUTION 0x00000002
#endif

namespace Common::BusyThreadSampler {

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS

namespace {

constexpr size_t StackWords  = 256;
constexpr size_t MaxThreads  = 16;
constexpr size_t CodeBytes   = 96;
constexpr size_t CodeBlock   = 256;
constexpr size_t MaxCallers  = 3;
constexpr size_t LoggedPlaces = 90;
// KYTY_FREEZE_TRACE: fewer threads, so each is read often enough within one frame.
constexpr size_t   FreezeThreads = 8;
constexpr size_t   FreezePlaces  = 40;
constexpr uint32_t FreezeReports = 150;
// Threads are read once a frame is FreezeStartNs late, and the reading is logged when that went on
// for FreezeReportMs: frames of about 120 ms and more, far shorter than those the trace logs in full.
constexpr uint64_t FreezeStartNs  = 60'000'000;
constexpr double   FreezeReportMs = 60.0;

using StackCopy = std::array<uint64_t, StackWords>;

// Copies through the kernel, which stops at pages the emulator protects or the game unmaps
// instead of raising a fault, and takes no lock a suspended thread could hold.
size_t Copy(uint64_t from, void* to, size_t size) {
	SIZE_T copied = 0;
	(void)ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(from), to, size,
	                        &copied);
	return copied;
}

struct Image {
	uint64_t    begin = 0;
	uint64_t    end   = 0;
	std::string name;
	// Exported functions by address, so a system call shows by name.
	std::vector<std::pair<uint64_t, std::string>> exports;
};

Image LoadImageInfo(HMODULE module, std::string name, bool with_exports) {
	Image       image;
	const auto  base = reinterpret_cast<uint64_t>(module);
	const auto* dos  = reinterpret_cast<const IMAGE_DOS_HEADER*>(base);
	const auto* nt   = reinterpret_cast<const IMAGE_NT_HEADERS*>(base + dos->e_lfanew);
	image.begin      = base;
	image.end        = base + nt->OptionalHeader.SizeOfImage;
	image.name       = std::move(name);
	const auto& dir  = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT];
	if (with_exports && dir.VirtualAddress != 0) {
		const auto* table =
		    reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(base + dir.VirtualAddress);
		const auto* names     = reinterpret_cast<const DWORD*>(base + table->AddressOfNames);
		const auto* ordinals  = reinterpret_cast<const WORD*>(base + table->AddressOfNameOrdinals);
		const auto* functions = reinterpret_cast<const DWORD*>(base + table->AddressOfFunctions);
		for (DWORD i = 0; i < table->NumberOfNames; i++) {
			image.exports.emplace_back(base + functions[ordinals[i]],
			                           reinterpret_cast<const char*>(base + names[i]));
		}
		std::ranges::stable_sort(image.exports,
		                         [](const auto& a, const auto& b) { return a.first < b.first; });
	}
	return image;
}

class Names {
public:
	Names(): m_exe(LoadImageInfo(GetModuleHandleA(nullptr), "exe", false)) {}

	[[nodiscard]] bool InExe(uint64_t address) const {
		return address >= m_exe.begin && address < m_exe.end;
	}
	// The start of the emulator function holding the address; the linker map names it.
	[[nodiscard]] uint64_t ExeFunction(uint64_t address) const {
		DWORD64     base  = 0;
		const auto* entry = RtlLookupFunctionEntry(address, &base, nullptr);
		return entry != nullptr ? entry->BeginAddress : address - m_exe.begin;
	}
	// True when the address is code outside every module: guest code or generated code.
	[[nodiscard]] bool IsLooseCode(uint64_t address) {
		return Classify(address) == Loose;
	}
	std::string Describe(uint64_t address) {
		char text[160];
		if (InExe(address)) {
			std::snprintf(text, sizeof(text), "exe fn 0x%" PRIx64, ExeFunction(address));
			return text;
		}
		if (const auto* image = FindImage(address); image != nullptr) {
			const auto next = std::ranges::upper_bound(
			    image->exports, address, {}, [](const auto& item) { return item.first; });
			if (next != image->exports.begin()) {
				return image->name + "!" + std::prev(next)->second;
			}
			return image->name;
		}
		std::snprintf(text, sizeof(text), "guest 0x%" PRIx64, address);
		return text;
	}

private:
	enum Class : uint8_t { NotCode, Loose, Module };

	Class Classify(uint64_t address) {
		// Protection is per page, but guest code and modules come in far larger pieces. Stacks
		// hold any value, so forget now and then.
		if (address < 0x10000u || address >= (uint64_t {1} << 47u)) return NotCode;
		if (m_classes.size() > 100000) m_classes.clear();
		const auto [it, added] = m_classes.try_emplace(address >> 16u, NotCode);
		if (added) {
			MEMORY_BASIC_INFORMATION info {};
			constexpr DWORD Execute = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
			                          PAGE_EXECUTE_WRITECOPY;
			if (VirtualQuery(reinterpret_cast<const void*>(address), &info, sizeof(info)) != 0 &&
			    info.State == MEM_COMMIT && (info.Protect & Execute) != 0) {
				it->second = info.Type == MEM_IMAGE ? Module : Loose;
			}
		}
		return it->second;
	}

	const Image* FindImage(uint64_t address) {
		for (const auto& image: m_images) {
			if (address >= image.begin && address < image.end) return &image;
		}
		if (Classify(address) != Module) return nullptr;
		HMODULE module = nullptr;
		if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
		                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		                       reinterpret_cast<LPCSTR>(address), &module) == 0) {
			return nullptr;
		}
		char path[MAX_PATH] {};
		GetModuleFileNameA(module, path, MAX_PATH);
		const char* slash = std::strrchr(path, '\\');
		m_images.push_back(LoadImageInfo(module, slash != nullptr ? slash + 1 : path, true));
		return &m_images.back();
	}

	Image                               m_exe;
	std::vector<Image>                  m_images;
	std::unordered_map<uint64_t, Class> m_classes;
};

struct Target {
	DWORD  tid    = 0;
	HANDLE handle = nullptr;
};

// Keeps the threads that used the most CPU since the last call open for sampling.
class Targets {
public:
	// `always` is kept whether or not it used any CPU: a thread that waits is an answer too.
	Targets(size_t limit, DWORD always): m_limit(limit), m_always(always) {}
	~Targets() { Close(); }
	Targets(const Targets&)            = delete;
	Targets& operator=(const Targets&) = delete;

	void Refresh() {
		HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
		if (snapshot == INVALID_HANDLE_VALUE) return;
		const auto pid  = GetCurrentProcessId();
		const auto self = GetCurrentThreadId();
		std::unordered_map<DWORD, uint64_t>     current;
		std::vector<std::pair<uint64_t, DWORD>> used;
		THREADENTRY32                           entry {};
		entry.dwSize = sizeof(entry);
		for (BOOL ok = Thread32First(snapshot, &entry); ok; ok = Thread32Next(snapshot, &entry)) {
			if (entry.th32OwnerProcessID != pid || entry.th32ThreadID == self) continue;
			HANDLE thread = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, entry.th32ThreadID);
			if (thread == nullptr) continue;
			FILETIME created {}, exited {}, kernel {}, user {};
			if (GetThreadTimes(thread, &created, &exited, &kernel, &user) != 0) {
				const auto ticks =
				    (uint64_t {kernel.dwHighDateTime} << 32u | kernel.dwLowDateTime) +
				    (uint64_t {user.dwHighDateTime} << 32u | user.dwLowDateTime);
				current[entry.th32ThreadID] = ticks;
				const auto before           = m_previous.find(entry.th32ThreadID);
				if (before != m_previous.end() && ticks > before->second) {
					used.emplace_back(ticks - before->second, entry.th32ThreadID);
				}
			}
			CloseHandle(thread);
		}
		CloseHandle(snapshot);
		m_previous = std::move(current);
		std::ranges::sort(used, std::greater {});
		Close();
		if (m_always != 0) {
			std::erase_if(used, [this](const auto& item) { return item.second == m_always; });
			used.emplace(used.begin(), uint64_t {0}, m_always);
		}
		for (size_t i = 0; i < std::min(m_limit, used.size()); i++) {
			if (HANDLE thread = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
			                                   THREAD_QUERY_INFORMATION,
			                               FALSE, used[i].second);
			    thread != nullptr) {
				m_threads.push_back({used[i].second, thread});
			}
		}
	}
	[[nodiscard]] const std::vector<Target>& Threads() const { return m_threads; }

private:
	void Close() {
		for (const auto& thread: m_threads) CloseHandle(thread.handle);
		m_threads.clear();
	}
	std::unordered_map<DWORD, uint64_t> m_previous;
	std::vector<Target>                 m_threads;
	size_t                              m_limit;
	DWORD                               m_always;
};

// gpu_thread: with KYTY_FREEZE_TRACE, the thread to read in every freeze, or 0 to sample always.
void Run(DWORD gpu_thread) {
	const bool  freezes = gpu_thread != 0;
	const char* label   = freezes ? "FreezeSampler" : "BusySampler";
	::Common::HostException::BypassHandlerOnThisThread();
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
	Names   names;
	Targets targets(freezes ? FreezeThreads : MaxThreads, gpu_thread);
	targets.Refresh();
	bool     frozen  = false;
	bool     early   = false; // Still reading the threads that were busy before the freeze.
	uint32_t reports = 0;
	HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
	                                      TIMER_ALL_ACCESS);
	struct PerThread {
		uint64_t samples = 0, guest = 0, exe = 0, system = 0;
	};
	std::unordered_map<std::string, uint64_t> places;
	std::unordered_map<uint64_t, uint64_t>    guest_code;
	std::unordered_map<DWORD, PerThread>      per_thread;
	std::unordered_set<uint64_t>              dumped;
	std::unordered_map<DWORD, std::string>    names_of;
	uint64_t                                  total      = 0;
	size_t                                    turn       = 0;
	auto                                      refreshed  = std::chrono::steady_clock::now();
	auto                                      reported   = refreshed;
	StackCopy                                 stack;
	for (;;) {
		bool ended = false;
		if (freezes) {
			const bool late = ::Common::FrameTiming::SinceFlipNs() > FreezeStartNs;
			if (!late && !frozen) {
				if (reports >= FreezeReports) {
					return;
				}
				Sleep(10);
				if (std::chrono::steady_clock::now() - refreshed >= std::chrono::seconds(2)) {
					refreshed = std::chrono::steady_clock::now();
					targets.Refresh();
				}
				continue;
			}
			if (late && !frozen) {
				// The threads that were busy just now, whatever they did before the freeze.
				reported  = std::chrono::steady_clock::now();
				refreshed = reported;
				targets.Refresh();
				names_of.clear();
				early = true;
			}
			ended  = !late;
			frozen = late;
		}
		if (timer != nullptr) {
			LARGE_INTEGER due {};
			due.QuadPart = -10000; // 1 ms
			SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
			WaitForSingleObject(timer, INFINITE);
		} else {
			Sleep(1);
		}
		const auto now = std::chrono::steady_clock::now();
		// Soon after a freeze starts, the threads busy in the freeze itself take their place.
		if (now - refreshed >= std::chrono::milliseconds(!freezes ? 2000 : early ? 40 : 300)) {
			refreshed = now;
			early     = false;
			targets.Refresh();
		}
		if (!targets.Threads().empty()) {
			const auto target = targets.Threads()[turn++ % targets.Threads().size()];
			std::string* name = nullptr;
			if (freezes) {
				const auto [it, added] = names_of.try_emplace(target.tid);
				if (added) {
					it->second = target.tid == gpu_thread
					                 ? "gpu"
					                 : ::Common::ThreadUsage::NameOf(target.tid);
					if (it->second.empty()) it->second = "tid " + std::to_string(target.tid);
				}
				name = &it->second;
			}
			// Until ResumeThread this thread may take no lock, the heap's included: the
			// suspended thread can hold it.
			if (SuspendThread(target.handle) != static_cast<DWORD>(-1)) {
				CONTEXT context {};
				context.ContextFlags = CONTEXT_CONTROL;
				const bool   ok      = GetThreadContext(target.handle, &context) != 0;
				const size_t words =
				    ok ? Copy(context.Rsp & ~uint64_t {7}, stack.data(), sizeof(stack)) / 8u : 0;
				ResumeThread(target.handle);
				if (ok && context.Rip != 0) {
					total++;
					auto& thread = per_thread[target.tid];
					thread.samples++;
					// Within one short frame no guest address repeats: count the blocks they are in.
					const bool block = freezes && !names.InExe(context.Rip) &&
					                   names.IsLooseCode(context.Rip);
					const auto rip   = block ? context.Rip & ~uint64_t {CodeBlock - 1} : context.Rip;
					auto       place = names.Describe(rip);
					const bool loose = place.starts_with("guest");
					if (names.InExe(context.Rip)) {
						thread.exe++;
					} else if (loose) {
						thread.guest++;
						guest_code[rip]++;
					} else {
						thread.system++;
					}
					if (!loose) {
						// Return addresses, plus the odd stale one: enough to see who called.
						size_t   callers = 0;
						uint64_t last    = 0;
						for (size_t i = 0; i < words && callers < MaxCallers; i++) {
							if (names.InExe(stack[i])) {
								const auto function = names.ExeFunction(stack[i]);
								DWORD64    base     = 0;
								if (function == last ||
								    RtlLookupFunctionEntry(stack[i], &base, nullptr) == nullptr) {
									continue;
								}
								last = function;
								char text[32];
								std::snprintf(text, sizeof(text), " < 0x%" PRIx64, function);
								place += text;
								callers++;
							} else if (names.IsLooseCode(stack[i])) {
								char text[40];
								std::snprintf(text, sizeof(text), " < guest 0x%" PRIx64, stack[i]);
								place += text;
								break;
							}
						}
					}
					if (freezes) {
						place.insert(0, "[" + *name + "] ");
					}
					places[place]++;
				}
			}
		}
		if (now - reported < std::chrono::seconds(10) && !ended) continue;
		const auto window = std::chrono::duration<double, std::milli>(now - reported).count();
		reported          = now;
		if (freezes) {
			if (ended && window < FreezeReportMs) {
				// Late, but not by enough to say anything.
				places.clear();
				guest_code.clear();
				per_thread.clear();
				total = 0;
				continue;
			}
			reports++;
		}
		LOGF("%s: %" PRIu64 " samples of %zu threads in %zu places over %.0f ms\n", label, total,
		     per_thread.size(), places.size(), window);
		for (const auto& [tid, thread]: per_thread) {
			const auto named = names_of.find(tid);
			LOGF("%s:   tid=%lu %s %" PRIu64 " samples: guest %" PRIu64 ", emulator %" PRIu64
			     ", system %" PRIu64 "\n",
			     label, static_cast<unsigned long>(tid),
			     named != names_of.end() ? named->second.c_str() : "", thread.samples,
			     thread.guest, thread.exe, thread.system);
		}
		std::vector<std::pair<uint64_t, const std::string*>> sorted;
		sorted.reserve(places.size());
		for (const auto& [place, count]: places) sorted.emplace_back(count, &place);
		std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.first > b.first; });
		for (size_t i = 0; i < std::min(freezes ? FreezePlaces : LoggedPlaces, sorted.size()); i++) {
			LOGF("%s:   %" PRIu64 " %s\n", label, sorted[i].first, sorted[i].second->c_str());
		}
		// A thread spinning on a value sits on a handful of addresses: keep their code to read.
		for (const auto& [address, count]: guest_code) {
			if (count * (freezes ? 50 : 200) < total || dumped.size() >= 200 ||
			    !dumped.insert(address).second) {
				continue;
			}
			std::array<uint8_t, CodeBlock> code {};
			const auto start = freezes ? address : address - CodeBytes / 2;
			const auto size  = Copy(start, code.data(), freezes ? CodeBlock : CodeBytes);
			std::string bytes;
			for (size_t i = 0; i < size; i++) {
				char text[4];
				std::snprintf(text, sizeof(text), "%02x", code[i]);
				bytes += text;
			}
			LOGF("%s: code at 0x%" PRIx64 " from 0x%" PRIx64 ": %s\n", label, address, start,
			     bytes.c_str());
		}
		places.clear();
		guest_code.clear();
		per_thread.clear();
		total = 0;
	}
}

// Reads one thread and lists where it was: by function, by function with its callers, and by the
// code within the functions.
void RunOne(HANDLE thread, uint32_t seconds) {
	constexpr size_t   Listed   = 80;
	constexpr uint64_t CodeStep = 32;
	::Common::HostException::BypassHandlerOnThisThread();
	SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
	Names                                     names;
	std::unordered_map<std::string, uint64_t> functions;
	std::unordered_map<std::string, uint64_t> places;
	std::unordered_map<uint64_t, uint64_t>    code;
	uint64_t                                  total = 0;
	StackCopy                                 stack;
	HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
	                                      TIMER_ALL_ACCESS);
	const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
	while (std::chrono::steady_clock::now() < end) {
		if (timer != nullptr) {
			LARGE_INTEGER due {};
			due.QuadPart = -10000; // 1 ms
			SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
			WaitForSingleObject(timer, INFINITE);
		} else {
			Sleep(1);
		}
		// Until ResumeThread this thread may take no lock, the heap's included.
		if (SuspendThread(thread) == static_cast<DWORD>(-1)) {
			break;
		}
		CONTEXT context {};
		context.ContextFlags = CONTEXT_CONTROL;
		const bool   ok      = GetThreadContext(thread, &context) != 0;
		const size_t words =
		    ok ? Copy(context.Rsp & ~uint64_t {7}, stack.data(), sizeof(stack)) / 8u : 0;
		ResumeThread(thread);
		if (!ok || context.Rip == 0) {
			continue;
		}
		total++;
		auto place = names.Describe(context.Rip);
		functions[place]++;
		uint64_t last = 0;
		if (names.InExe(context.Rip)) {
			code[context.Rip & ~(CodeStep - 1u)]++;
			last = names.ExeFunction(context.Rip);
		}
		// Return addresses, plus the odd stale one.
		size_t callers = 0;
		for (size_t i = 0; i < words && callers < MaxCallers; i++) {
			if (!names.InExe(stack[i])) {
				continue;
			}
			DWORD64    base     = 0;
			const auto function = names.ExeFunction(stack[i]);
			if (function == last || RtlLookupFunctionEntry(stack[i], &base, nullptr) == nullptr) {
				continue;
			}
			last = function;
			char text[32];
			std::snprintf(text, sizeof(text), " < 0x%" PRIx64, function);
			place += text;
			callers++;
		}
		places[place]++;
	}
	if (timer != nullptr) {
		CloseHandle(timer);
	}
	CloseHandle(thread);

	const auto list = [&](const char* kind, const auto& counts, const auto& describe) {
		using Item = typename std::remove_cvref_t<decltype(counts)>::value_type;
		std::vector<const Item*> sorted;
		sorted.reserve(counts.size());
		for (const auto& item: counts) sorted.push_back(&item);
		std::ranges::sort(sorted, [](const Item* a, const Item* b) { return a->second > b->second; });
		for (size_t i = 0; i < std::min(Listed, sorted.size()); i++) {
			LOGF("ThreadSampler: %s %.2f%% %s\n", kind,
			     100.0 * static_cast<double>(sorted[i]->second) / static_cast<double>(total),
			     describe(sorted[i]->first).c_str());
		}
	};
	LOGF("ThreadSampler: %" PRIu64 " samples in %u s\n", total, seconds);
	const auto same = [](const std::string& name) { return name; };
	list("function", functions, same);
	list("callers", places, same);
	const auto base = reinterpret_cast<uint64_t>(GetModuleHandleA(nullptr));
	list("code", code, [&](uint64_t address) {
		char text[64];
		std::snprintf(text, sizeof(text), "0x%" PRIx64 " in fn 0x%" PRIx64, address - base,
		              names.ExeFunction(address));
		return std::string(text);
	});
	LOGF("ThreadSampler: end\n");
}

} // namespace

void SampleCurrentThread(uint32_t seconds) {
	HANDLE thread =
	    OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE,
	               GetCurrentThreadId());
	if (thread != nullptr) {
		std::thread(RunOne, thread, seconds).detach();
	}
}

void Start() {
	const char* text = std::getenv("KYTY_SAMPLE_BUSY");
	if (text != nullptr && *text != '\0' && *text != '0') {
		LOGF("BusySampler: on\n");
		std::thread(Run, DWORD {0}).detach();
	} else if (::Common::FreezeTrace::Enabled()) {
		LOGF("FreezeSampler: on\n");
		std::thread(Run, GetCurrentThreadId()).detach();
	}
}

#else

void Start() {}
void SampleCurrentThread(uint32_t) {}

#endif

} // namespace Common::BusyThreadSampler
