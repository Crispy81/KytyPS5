#include "graphics/shader/recompiler/ir/passes/PredicatedForwarding.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

namespace Libs::Graphics::ShaderRecompiler::IR {

namespace {

// Operations whose result in a lane depends only on that lane's operands and that have no other
// effect. Cross-lane operations (DPP, lane reads, ballots, swizzles) and memory are excluded:
// their results would change if another lane's operand changed.
[[nodiscard]] bool IsLaneLocalPure(ValueOpcode opcode) {
	using O = ValueOpcode;
	switch (opcode) {
		case O::ConvertU16U32:
		case O::ConvertU32U16:
		case O::ConvertU8U32:
		case O::ConvertU32U8:
		case O::ConvertF32F16:
		case O::ConvertF16F32:
		case O::ConvertS32F32:
		case O::ConvertU32F32:
		case O::ConvertF32S32:
		case O::ConvertF32U32:
		case O::PackHalf2x16:
		case O::PackSnorm2x16:
		case O::PackUnorm2x16:
		case O::PackFloat2x16Rtz:
		case O::FPAbs32:
		case O::FPNeg32:
		case O::FPSaturate32:
		case O::FPAdd32:
		case O::FPSub32:
		case O::FPFma32:
		case O::FPMad32:
		case O::FPMul32:
		case O::FPMin32:
		case O::FPMax32:
		case O::FPMinTri32:
		case O::FPMaxTri32:
		case O::FPMedTri32:
		case O::FPRecip32:
		case O::FPRecipSqrt32:
		case O::FPSqrt:
		case O::FPSin:
		case O::FPCos:
		case O::FPExp2:
		case O::FPLog2:
		case O::FPLdexp:
		case O::FPRoundEven32:
		case O::FPFloor32:
		case O::FPCeil32:
		case O::FPTrunc32:
		case O::FPFract32:
		case O::SelectF32:
		case O::IAdd32:
		case O::ISub32:
		case O::IMul32:
		case O::IAbs32:
		case O::ShiftLeftLogical32:
		case O::ShiftRightLogical32:
		case O::ShiftRightArithmetic32:
		case O::BitwiseAnd32:
		case O::BitwiseOr32:
		case O::BitwiseXor32:
		case O::BitwiseNot32:
		case O::BitFieldInsert:
		case O::BitFieldUExtract:
		case O::BitFieldSExtract:
		case O::SMin32:
		case O::UMin32:
		case O::SMax32:
		case O::UMax32: return true;
		default: return false;
	}
}

// The condition every use of `inst` is predicated on: each use is a BitCastU32F32 whose every use
// is the new value of a SelectU32 on that one condition. Empty otherwise.
[[nodiscard]] Value CommonPredicate(const Inst& inst) {
	Value condition;
	bool  found = false;
	for (const auto& use: inst.Uses()) {
		const auto* cast = use.user;
		if (cast->GetOpcode() != ValueOpcode::BitCastU32F32 || !cast->HasUses()) {
			return {};
		}
		for (const auto& cast_use: cast->Uses()) {
			const auto* select = cast_use.user;
			if (select->GetOpcode() != ValueOpcode::SelectU32 || cast_use.operand != 1 ||
			    select->Arg(2).TryInstruction() == cast) {
				return {};
			}
			if (!found) {
				condition = select->Arg(0);
				found     = true;
			} else if (!(select->Arg(0) == condition)) {
				return {};
			}
		}
	}
	return found ? condition : Value {};
}

} // namespace

uint32_t ForwardPredicatedValues(const BlockList& blocks) {
	uint32_t rewritten = 0;
	bool     progress  = true;
	for (int round = 0; round < 4 && progress; round++) {
		progress = false;
		for (auto* block: blocks) {
			for (auto& inst: *block) {
				const auto opcode = inst.GetOpcode();
				// Select(c, a, Select(c, b, old)) keeps a where c holds and old elsewhere.
				if (opcode == ValueOpcode::SelectU32) {
					const auto* older = inst.Arg(2).TryInstruction();
					if (older != nullptr && older->GetOpcode() == ValueOpcode::SelectU32 &&
					    older->Arg(0) == inst.Arg(0)) {
						inst.SetArg(2, older->Arg(2));
						progress = true;
						rewritten++;
					}
					continue;
				}
				if (!IsLaneLocalPure(opcode) || !inst.HasUses()) {
					continue;
				}
				// Only lanes where the predicate holds keep this result, and there a register read
				// Select(c, BitCast(f), old) is f: read f directly.
				const auto condition = CommonPredicate(inst);
				if (condition.IsEmpty()) {
					continue;
				}
				for (size_t index = 0; index < inst.NumArgs(); index++) {
					const auto* read = inst.Arg(index).TryInstruction();
					if (read == nullptr || read->GetOpcode() != ValueOpcode::BitCastF32U32) {
						continue;
					}
					const auto* select = read->Arg(0).TryInstruction();
					if (select == nullptr || select->GetOpcode() != ValueOpcode::SelectU32 ||
					    !(select->Arg(0) == condition)) {
						continue;
					}
					const auto* write = select->Arg(1).TryInstruction();
					if (write == nullptr || write->GetOpcode() != ValueOpcode::BitCastU32F32) {
						continue;
					}
					inst.SetArg(index, write->Arg(0));
					progress = true;
					rewritten++;
				}
			}
		}
	}
	return rewritten;
}

} // namespace Libs::Graphics::ShaderRecompiler::IR
