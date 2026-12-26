#include "common/liveSwitches.h"

#include "common/logging/log.h"

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string_view>
#include <system_error>
#include <thread>

namespace LiveSwitches {
namespace {

// Every switch whose code reads it through this module.
constexpr std::string_view LIVE_NAMES[] = {
    "KYTY_INSPECT_SHADERS",    "KYTY_INSPECT_ALWAYS",      "KYTY_INSPECT_MAX",
    "KYTY_BACKGROUND_DRAWS",
    "KYTY_SKIP_WORK",          "KYTY_FRESH_SHADERS",       "KYTY_DEPTH_FUNC",
    "KYTY_DEPTH_BIAS_SHADERS", "KYTY_DEPTH_BIAS_CONSTANT", "KYTY_DEPTH_BIAS_SLOPE",
    "KYTY_FORCE_DEPTH_ALWAYS", "KYTY_SKIP_DEPTH_SHADERS",  "KYTY_TRACE_DRAWS",
    "KYTY_TRACE_SRT",          "KYTY_TRACE_SRT_ALWAYS",    "KYTY_CAPTURE_SHADERS",
    "KYTY_CAPTURE_ONLY",       "KYTY_CAPTURE_BUFFERS",     "KYTY_CAPTURE_RAW",
    "KYTY_CAPTURE_MAX",        "KYTY_CAPTURE_BUDGET_MB",   "KYTY_REUPLOAD_TEXTURES",
    "KYTY_STENCIL_FROM_R8",    "KYTY_REWATCH_MPROTECT",    "KYTY_STENCIL_RAW_READ",
    "KYTY_ID_PASS_EMPTY_PS",   "KYTY_HTILE_PENDING_CLEAR", "KYTY_HTILE_CLEAR_WRITES",
    "KYTY_HTILE_FROM_DEPTH",   "KYTY_HTILE_TILE_CLEARS",   "KYTY_SAME_BASE_IMAGE_FIRST",
    "KYTY_ALPHA_VIEW_READS_RED", "KYTY_HTILE_COPY_KEEPS_DEPTH", "KYTY_ARRAY_VIEW_OFFSET",
    "KYTY_PARTIAL_GPU_WRITES", "KYTY_LABEL_PASS",          "KYTY_TARGET_MEMO",
    "KYTY_CLEAR_DRAW",
    "KYTY_LEAN_MEASURE",       "KYTY_BIG_TABLE",           "KYTY_SHADER_MEMOS",
    "KYTY_SRT_PREFETCH",       "KYTY_KEEP_DRAW_STATE",
    "KYTY_SUBMIT_THREAD",
};

bool IsLive(std::string_view name) {
	for (const auto live: LIVE_NAMES) {
		if (live == name) return true;
	}
	return false;
}

struct State {
	std::mutex            mutex;
	Entries               current;
	Entries               startup;
	std::atomic<uint32_t> generation {0};
};

// Never destroyed: the watcher and other threads may outlive static destruction.
State& GetState() {
	static auto* state = new State;
	return *state;
}

const std::string* Find(const Entries& entries, std::string_view name) {
	// The last line wins, as it does in the environment.
	for (auto it = entries.rbegin(); it != entries.rend(); ++it) {
		if (it->first == name) return &it->second;
	}
	return nullptr;
}

void Apply(Entries entries) {
	auto&                    state = GetState();
	std::vector<std::string> lines;
	{
		std::scoped_lock lock {state.mutex};
		const auto       note = [&lines](const std::string& name, const std::string& change) {
			lines.push_back("kyty_switches.txt changed: " + name + change +
			                (IsLive(name) ? "\n" : " (takes effect at the next start)\n"));
		};
		for (const auto& [name, value]: entries) {
			const auto* before = Find(state.current, name);
			if (Find(entries, name) == &value && (before == nullptr || *before != value)) {
				note(name, "=" + value);
			}
		}
		for (const auto& [name, value]: state.current) {
			if (Find(state.current, name) == &value && Find(entries, name) == nullptr) {
				note(name, " removed");
			}
		}
		if (lines.empty()) return;
		state.current = std::move(entries);
	}
	state.generation.fetch_add(1, std::memory_order_release);
	for (const auto& line: lines) {
		Log::WriteToConsoleAndLog(line);
	}
}

void Run(const std::string& path, std::filesystem::file_time_type applied) {
	auto seen = applied;
	for (;;) {
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
		std::error_code error;
		const auto      time = std::filesystem::last_write_time(path, error);
		if (error || time == applied) continue;
		// Wait until one interval passed without a write, so a half-saved file is not read.
		if (time != seen) {
			seen = time;
			continue;
		}
		Entries entries;
		if (!ReadFile(path, entries)) continue;
		applied = time;
		Apply(std::move(entries));
	}
}

} // namespace

bool ReadFile(const std::string& path, Entries& entries) {
	std::ifstream input(path);
	if (!input) return false;
	std::string text;
	while (std::getline(input, text)) {
		if (text.rfind("\xEF\xBB\xBF", 0) == 0) {
			text.erase(0, 3);
		}
		while (!text.empty() &&
		       (text.back() == '\r' || text.back() == ' ' || text.back() == '\t')) {
			text.pop_back();
		}
		const auto start = text.find_first_not_of(" \t");
		if (start == std::string::npos || text[start] == '#') {
			continue;
		}
		const auto equals = text.find('=', start);
		if (equals == std::string::npos || equals == start) {
			continue;
		}
		entries.emplace_back(text.substr(start, equals - start), text.substr(equals + 1));
	}
	return true;
}

void Watch(const std::string& path, Entries entries) {
	auto& state = GetState();
	{
		std::scoped_lock lock {state.mutex};
		state.current = entries;
		state.startup = std::move(entries);
	}
	std::error_code error;
	const auto      time = std::filesystem::last_write_time(path, error);
	std::thread([path, time] { Run(path, time); }).detach();
}

std::string Get(const char* name) {
	auto& state = GetState();
	{
		std::scoped_lock lock {state.mutex};
		if (const auto* value = Find(state.current, name); value != nullptr) return *value;
		// The environment still holds the file's start-up value; the line is gone, so it is unset.
		if (Find(state.startup, name) != nullptr) return {};
	}
	const char* text = std::getenv(name);
	return text != nullptr ? text : "";
}

uint32_t Generation() noexcept {
	return GetState().generation.load(std::memory_order_acquire);
}

bool Enabled(const char* name) {
	return Tristate(name) == 1;
}

int Tristate(const char* name) {
	const auto text = Get(name);
	return text.empty() ? -1 : (text[0] != '0' ? 1 : 0);
}

uint64_t Number(const char* name, uint64_t fallback) {
	const auto text = Get(name);
	return text.empty() ? fallback : std::strtoull(text.c_str(), nullptr, 10);
}

std::vector<uint64_t> Hashes(const char* name) {
	std::vector<uint64_t> list;
	const auto            text = Get(name);
	for (const char* cursor = text.c_str(); *cursor != '\0';) {
		char*      end   = nullptr;
		const auto value = std::strtoull(cursor, &end, 16);
		if (end == cursor) break;
		list.push_back(value);
		cursor = *end == ',' ? end + 1 : end;
	}
	return list;
}

} // namespace LiveSwitches
