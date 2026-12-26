#include "common/assert.h"

#include "common/flightRecorder.h"
#include "common/subsystems.h"
#include "kytyGitVersion.h"

#include <atomic>
#include <csetjmp>
#include <cstdio>
#include <cstdlib>
#include <fmt/format.h>

namespace Common {

namespace {

struct Recovery {
	std::jmp_buf buffer;
	std::string* message;
};
thread_local Recovery* t_recovery = nullptr;

std::atomic<void (*)(std::string_view)> g_exit_reporter {nullptr};

} // namespace

[[noreturn]] static void DbgReport(const char* title, std::string_view text, const char* file,
                                   int line) {
	if (auto* recovery = t_recovery; recovery != nullptr) {
		t_recovery         = nullptr;
		*recovery->message = fmt::format("{} in {}:{}", text, file, line);
		std::longjmp(recovery->buffer, 1);
	}
	if (const auto reporter = g_exit_reporter.load(); reporter != nullptr) {
		reporter(text);
	}
	Log::WriteToConsoleAndLog(fmt::format("--- Build ---\n{}\n{}\n{} in {}:{}\n", KYTY_BUILD_LABEL,
	                                      title, text, file, line));
	FlightRecorder::Flush(true);
	Subsystems::EmergencyShutdownActive();
	std::fflush(nullptr);
	std::_Exit(321);
}

void DbgExitIfHandler(const char* expr, const char* file, int line) {
	DbgReport("--- Fatal Error ---", fmt::format("Error: condition ({}) is true", expr), file,
	          line);
}

void DbgNotImplementedHandler(const char* expr, const char* file, int line) {
	DbgReport("--- Fatal Error ---", fmt::format("Not implemented ({})", expr), file, line);
}

void DbgExitHandler(const char* file, int line, std::string_view text) {
	DbgReport("--- Error ---", text, file, line);
}

void SetExitReporter(void (*reporter)(std::string_view text)) {
	g_exit_reporter = reporter;
}

bool RunRecoverable(void (*function)(void*), void* context, std::string& message) {
	Recovery recovery {.message = &message};
	if (setjmp(recovery.buffer) != 0) return false;
#if defined(_WIN64)
	// Without a frame longjmp restores the registers instead of unwinding the stack.
	reinterpret_cast<_JUMP_BUFFER*>(&recovery.buffer)->Frame = 0;
#endif
	t_recovery = &recovery;
	function(context);
	t_recovery = nullptr;
	return true;
}

} // namespace Common
