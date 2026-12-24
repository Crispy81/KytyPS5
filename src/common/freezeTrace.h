#ifndef EMULATOR_SRC_COMMON_FREEZETRACE_H_
#define EMULATOR_SRC_COMMON_FREEZETRACE_H_

#include <cstdint>

// KYTY_FREEZE_TRACE=1 (with KYTY_PERF_LOG): for every frame longer than half a second, logs what
// the emulator's counters and the KYTY_HOST_PROFILE scopes added during that frame, and what the
// GPU thread and the busiest threads were executing (BusyThreadSampler, which reads threads only
// while a frame is that late), and what its draws rendered (DrawBreakdown).
namespace Common::FreezeTrace {

inline constexpr uint64_t LongFrameNs = 500'000'000;

[[nodiscard]] bool Enabled();
// After each flip, with the time since the previous one.
void OnFlip(uint64_t frame_ns);

} // namespace Common::FreezeTrace

#endif // EMULATOR_SRC_COMMON_FREEZETRACE_H_
