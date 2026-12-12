#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <cstddef>
#include <cstdint>

namespace Loader::X64InstructionEmulator {

[[nodiscard]] bool TryEmulate(void* native_context);
// Completes a faulting load into EAX with `value` and resumes after it.
void CompleteLoad(void* native_context, size_t length, uint32_t value);
// The memory store of the instruction at the context's instruction pointer: its width in bytes and
// whether it writes without reading the destination. False unless there is exactly one plain
// store operand.
[[nodiscard]] bool DecodeStore(void* native_context, uint32_t& width, bool& write_only);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
