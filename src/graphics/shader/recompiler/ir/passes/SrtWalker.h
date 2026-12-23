#ifndef EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_
#define EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_

#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <algorithm>
#include <span>

namespace Libs::Graphics::ShaderRecompiler::IR {

using SrtMemoryReader = bool (*)(void* userdata, uint64_t address, std::span<uint32_t> values);

// Image descriptors at base + first + k * step, k < count, within size bytes that a sampled
// root selects by GPU-computed byte offset. The host keeps them resident instead of
// materializing them.
struct ImageHeapRequest {
	uint64_t             base  = 0;
	uint64_t             size  = 0;
	uint64_t             step  = 0;
	uint64_t             first = 0;
	uint64_t             count = 0;
	const ImageResource* root  = nullptr;
};

struct ImageHeapView {
	uint64_t                         slots      = 0; // Device address of one slot per heap dword.
	uint32_t                         slot_count = 0; // Keys past it select a trailing null slot.
	std::span<const DescriptorValue> kinds; // One representative descriptor per kind.
};

class ImageHeapSource {
public:
	// False when the host does not keep the table resident.
	virtual bool Acquire(const ImageHeapRequest& request, ImageHeapView& view) = 0;

protected:
	~ImageHeapSource() = default;
};

struct SrtRuntime {
	std::span<const uint32_t> user_data;
	uint64_t                  shader_base                = 0;
	void*                     userdata                   = nullptr;
	SrtMemoryReader           read_specialization_memory = nullptr;
	// Reads callee shader code. Code is written by the CPU, so this may skip GPU synchronization.
	SrtMemoryReader           read_code_memory = nullptr;
	std::span<const uint32_t> workgroup_counts;
	uint64_t                  indirect_args_address = 0;
	ImageHeapSource*          image_heap            = nullptr;
};

class SrtReadCapture {
public:
	SrtReadCapture(SrtRuntime source, std::vector<std::pair<uint64_t, uint64_t>>& ranges):
	    m_source(source), m_ranges(ranges) {}
	SrtRuntime ObservedRuntime();

private:
	static bool Read(void* userdata, uint64_t address, std::span<uint32_t> values);

	SrtRuntime                                  m_source;
	std::vector<std::pair<uint64_t, uint64_t>>& m_ranges;
};

enum class RuntimeValueType { Any, Integer, ImmutableInteger };

bool ValidateRuntimeValue(const ResourcePlan& program, Value value,
                          RuntimeValueType type = RuntimeValueType::Any);
// Uniform across a compute wave, including values derived from its workgroup ID.
// This does not imply that the host can evaluate the value.
bool ValidateWaveUniformValue(const ResourcePlan& program, Value value);
// Compiles the plan's x86 walker. Without values it walks the plan's resources; otherwise it
// only evaluates the values, with every block reachable.
void CompileSrtWalker(ResourcePlan& plan, std::span<const Value> values = {});
// Runs the walker. flat receives the scalar reads of reachable blocks and reads, when non-null,
// one DWORD range per guest load. False when a reachable read is unknown.
bool WalkSrt(const ResourcePlan& plan, const SrtRuntime& runtime, std::vector<uint32_t>& flat,
             std::vector<std::pair<uint64_t, uint64_t>>* reads);
// Results of the last walk; false when unknown.
bool WalkedValue(const ResourcePlan& plan, Value value, uint32_t& result);
bool WalkedDescriptor(const ResourcePlan& plan, uint32_t source, DescriptorValue& result);
bool WalkedActive(const ResourcePlan& plan, uint32_t source);
bool WalkedImageActive(const ResourcePlan& plan, uint32_t image);
// Length of the guest load at rip if it belongs to the walker running on this thread, else 0.
// The exception handler completes such a load from the backing, else as a zero read.
uint32_t SrtWalkerLoadLength(uint64_t rip);
// When set before walkers compile, each walker load calls it instead of reading guest memory
// directly, so loads of GPU-pending memory take no page fault (KYTY_SPEC_SRT).
using SrtWalkerLoadHook = uint32_t (*)(uint64_t address);
// The hook compiled walkers call, or nullptr when they load guest memory directly.
[[nodiscard]] SrtWalkerLoadHook GetSrtWalkerLoadHook();
void SetSrtWalkerLoadHook(SrtWalkerLoadHook hook);
// Asked when a walker compiles and no hook is set: a hook for games without KYTY_SPEC_SRT
// (KYTY_WALKER_HOOK), or nullptr for the plain load that the fault handler completes.
using SrtWalkerLoadHookResolver = SrtWalkerLoadHook (*)();
void SetSrtWalkerLoadHookResolver(SrtWalkerLoadHookResolver resolver);
// KYTY_WALKER_INLINE (speed item 3c): pages the GPU thread found clean are read by the walker code
// itself from their backing alias, without the hook call or a page fault. Filled and owned by the
// GPU thread (kernel memory); an entry holds while both generation counters hold. Layout is read
// by generated code: keep the offsets.
struct SrtWalkerFastMemo {
	struct Entry {
		uint64_t page           = UINT64_MAX;
		uint64_t generation     = 0;
		uint64_t map_generation = 0;
		uint64_t host           = 0; // Backing alias of the page; 0 means take the slow path.
	};
	static constexpr uint32_t Entries = 1024; // Power of two.
	const uint64_t*           dirty_generation = nullptr; // offset 0
	const uint64_t*           map_generation   = nullptr; // offset 8
	uint64_t                  hits             = 0;       // offset 16
	uint64_t                  reserved         = 0;
	Entry                     entries[Entries] {};        // offset 32, 32 bytes each
};
// KYTY_SRT_AHEAD (speed plan step 1): while one is set on a thread, walks and materializations there
// keep their working state in it instead of in the shared plan, load guest words through it (the
// load hook must ask for it first) and stay silent about failures. The result is only a proposal:
// the GPU thread checks every word it was made from before using it.
struct SrtWalkContext {
	// Longest table read whole; a longer one, probably from stale words, fails the walk.
	static constexpr uint64_t MaxTableBytes = uint64_t {4} << 20u;

	std::vector<uint64_t>                   scratch;
	std::vector<uint32_t>                   material_keys;
	std::vector<ResourcePlan::SelectorKeys> selector_keys;
	uint32_t (*load)(void* userdata, uint64_t address) = nullptr;
	void*                                   userdata     = nullptr;
	bool                                    failed       = false; // Set by load or a table read.
};
[[nodiscard]] SrtWalkContext* CurrentSrtWalkContext();
void                          SetCurrentSrtWalkContext(SrtWalkContext* context);

// Returns the memo for a walk on this thread, or nullptr for the old path.
using SrtWalkerFastMemoProvider = SrtWalkerFastMemo* (*)();
void SetSrtWalkerFastMemoProvider(SrtWalkerFastMemoProvider provider);

// Nonnegative affine coefficients: element zero is constant, remaining elements are
// caller-selected leaves. Runtime range proofs must additionally exclude U32 wrap.
template <size_t Size>
std::optional<std::array<uint64_t, Size>> AffineIndex(
    Value value, const auto& resolve, const auto& leaf, uint32_t depth = 0) {
	value = resolve(value);
	if (depth > 32u || value.GetType() != Type::U32) return {};
	std::array<uint64_t, Size> result {};
	if (value.IsImmediate()) {
		result[0] = value.U32();
		return result;
	}
	if (const auto index = leaf(value)) {
		result[*index] = 1u;
		return result;
	}
	const auto* inst = value.TryInstruction();
	if (inst == nullptr) return {};
	const auto op = inst->GetOpcode();
	if (op != ValueOpcode::IAdd32 && op != ValueOpcode::IMul32 &&
	    op != ValueOpcode::ShiftLeftLogical32) return {};
	auto left = AffineIndex<Size>(inst->Arg(0), resolve, leaf, depth + 1u);
	auto right = AffineIndex<Size>(inst->Arg(1), resolve, leaf, depth + 1u);
	if (!left || !right) return {};
	const auto constant = [](const auto& coefficients) {
		return std::ranges::all_of(std::span(coefficients).subspan(1u),
		                          [](uint64_t coefficient) { return coefficient == 0u; });
	};
	if (op == ValueOpcode::IMul32 && !constant(*right)) std::swap(left, right);
	if (op != ValueOpcode::IAdd32 && !constant(*right)) return {};
	if (op == ValueOpcode::ShiftLeftLogical32) {
		if ((*right)[0] >= 32u) return {};
		(*right)[0] = uint64_t {1} << (*right)[0];
	}
	for (size_t index = 0; index < Size; ++index) {
		(*left)[index] = op == ValueOpcode::IAdd32
		    ? (*left)[index] + (*right)[index] : (*left)[index] * (*right)[0];
		if ((*left)[index] > UINT32_MAX) return {};
	}
	return left;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR

#endif /* EMULATOR_INCLUDE_EMULATOR_GRAPHICS_SHADER_RECOMPILER_SRTWALKER_H_ */
