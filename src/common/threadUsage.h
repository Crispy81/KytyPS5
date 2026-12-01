#pragma once

// KYTY_PERF_LOG: the CPU time each emulator thread used since the last call, busiest first, so a
// stalled or saturated thread (the GPU thread, a game thread waiting on faults) shows by name.
namespace Common::ThreadUsage {

void Log(double seconds);
// Names the calling thread in the log when Windows has no description for it.
void NameCurrentThread(const char* name);

} // namespace Common::ThreadUsage
