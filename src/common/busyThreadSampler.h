#pragma once

// KYTY_SAMPLE_BUSY=1: what the busiest threads execute. Every millisecond one of the 16 threads
// using the most CPU is read, in turn; every ten seconds the log lists where they were: guest
// code by address, emulator code by function, system calls by name, each with the emulator
// functions found on the stack. A hot guest address is logged once with the code around it.
// KYTY_FREEZE_TRACE=1 instead reads threads only while a frame takes longer than half a second: the
// calling thread and the busiest ones, listed when the frame ends ("FreezeSampler:").
// Windows only; elsewhere it does nothing.
namespace Common::BusyThreadSampler {

// Call from the GPU thread.
void Start();

} // namespace Common::BusyThreadSampler
