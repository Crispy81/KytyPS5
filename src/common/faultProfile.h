#pragma once

#include <cstdint>
#include <cstdlib>

// KYTY_FAULT_PROFILE=1: what page faults cost. Times the emulator's handler per kind of fault,
// memory block, faulting instruction and thread, and measures a complete fault round trip through
// the host kernel with a few faults of its own per report. Logged with KYTY_PERF_LOG.
namespace Common::FaultProfile {

enum class Kind : uint32_t {
	WalkerLoad,
	GpuThreadRead,
	GpuThreadWrite,
	GameRead,
	GameWrite,
	Count
};

[[nodiscard]] inline bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_FAULT_PROFILE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// What the current fault met, collected while it is handled.
enum Tag : uint32_t {
	TagImage    = 1u, // The write hit memory of a cached image.
	TagReadback = 2u, // GPU-written bytes were copied out.
};
inline thread_local uint32_t t_tags = 0;

// The instruction whose fault the calling thread is handling, or zero.
inline thread_local uint64_t t_instruction = 0;
struct InstructionScope {
	explicit InstructionScope(uint64_t instruction) noexcept: before(t_instruction) {
		t_instruction = instruction;
	}
	~InstructionScope() { t_instruction = before; }
	InstructionScope(const InstructionScope&)            = delete;
	InstructionScope& operator=(const InstructionScope&) = delete;
	uint64_t          before;
};

// Times one handled fault on the calling thread.
class Scope {
public:
	Scope(uint64_t vaddr, uint64_t instruction) noexcept;
	~Scope();
	void SetKind(Kind kind) noexcept { m_kind = kind; }
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	bool     m_enabled;
	uint64_t m_vaddr;
	uint64_t m_instruction;
	uint64_t m_start = 0;
	uint32_t m_tags  = 0;
	Kind     m_kind  = Kind::GameRead;
};

// True when the fault was one of the profiler's own; its page is open again.
bool HandleProbe(uint64_t vaddr) noexcept;

// Logs and resets the sums. Runs the probe faults on the calling thread.
void Report(double seconds);

} // namespace Common::FaultProfile
