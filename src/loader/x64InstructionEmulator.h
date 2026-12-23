#ifndef KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_
#define KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_

#include <array>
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

// The one data access of the instruction at the context's instruction pointer.
struct MemoryAccess {
	uint64_t    address = 0;
	uint32_t    size    = 0; // Bytes, all of them even if a mask leaves some out.
	bool        reads   = false;
	bool        writes  = false;
	uint32_t    length  = 0; // Of the instruction.
	const char* name    = "undecoded";
	// It only stores `value`, or only loads `size` bytes zero-extended into `load_register`.
	bool                    plain_store   = false;
	bool                    plain_load    = false;
	uint8_t                 load_register = 0;
	std::array<uint8_t, 32> value {};
	// It works on another address when its base register is moved by the difference.
	bool     redirectable  = false;
	bool     base_replaced = false; // It overwrites the base register, which then stays as it is.
	uint8_t  base_register = 0;
	uint64_t base_value    = 0;
};
// False when the instruction does not access exactly one operand in plain memory; `name` is set
// if it decoded at all.
[[nodiscard]] bool DecodeAccess(void* native_context, MemoryAccess& access);
void               SetRegister(void* native_context, uint8_t index, uint64_t value);
void               SkipInstruction(void* native_context, size_t length);

} // namespace Loader::X64InstructionEmulator

#endif /* KYTY_LOADER_X64_INSTRUCTION_EMULATOR_H_ */
