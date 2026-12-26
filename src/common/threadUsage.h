#pragma once

#include <cstdint>
#include <string>

// KYTY_PERF_LOG: the CPU time each emulator thread used since the last call, busiest first, so a
// stalled or saturated thread (the GPU thread, a game thread waiting on faults) shows by name.
namespace Common::ThreadUsage {

void Log(double seconds);
// After each flip (KYTY_FREEZE_TRACE): with `describe`, the CPU time the threads that were ever busy
// in Log used since the previous flip, busiest first; otherwise empty.
[[nodiscard]] std::string OnFlip(bool describe);
// Names the calling thread in the log when Windows has no description for it.
void NameCurrentThread(const char* name);
// The name a thread has in the log, empty when it has none.
[[nodiscard]] std::string NameOf(uint32_t tid);

} // namespace Common::ThreadUsage
