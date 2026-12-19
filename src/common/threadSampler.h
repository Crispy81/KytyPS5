#pragma once

namespace Common::ThreadSampler {

// KYTY_SAMPLE_THREAD=<name>: when `name` matches, samples the calling thread's call stack about
// once per millisecond and logs, every ten seconds, where it spends its time as offsets into the
// executable (self and inclusive) and per module. Windows only.
void StartForCurrentThread(const char* name);

} // namespace Common::ThreadSampler
