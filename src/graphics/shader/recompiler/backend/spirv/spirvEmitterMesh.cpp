#include "common/logging/log.h"
#include "graphics/shader/recompiler/backend/spirv/spirvEmitterInstructions.h"

#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>
#include <array>
#include <atomic>
#include <cinttypes>
#include <mutex>
#include <unordered_map>
#include <string>

namespace Libs::Graphics::ShaderRecompiler::Spirv {

namespace {
// KYTY_NAN_TRACE_BIG=<value>: the NaN trace's "big" threshold (default 64512, the largest finite
// 10-bit float), to find where large but finite values come from.
float NanTraceBigThreshold() {
	static const float threshold = [] {
		const char* text = std::getenv("KYTY_NAN_TRACE_BIG");
		const float value = text != nullptr ? std::strtof(text, nullptr) : 0.0f;
		return value > 0.0f ? value : 64512.0f;
	}();
	return threshold;
}
} // namespace

namespace {
NanTraceTarget g_nan_trace_target;
} // namespace

void SetNanTraceTarget(const NanTraceTarget& target) {
	g_nan_trace_target = target;
}

bool NanTraceWritesSelected(uint64_t shader_hash) {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_NAN_TRACE_WRITES");
		return text == nullptr || std::strcmp(text, "0") != 0;
	}();
	if (!enabled || shader_hash == 0) {
		return false;
	}
	return std::ranges::find(g_nan_trace_target.shader_hashes, shader_hash) !=
	       g_nan_trace_target.shader_hashes.end();
}

namespace {
PixelProbeTarget g_pixel_probe_target;
} // namespace

void SetPixelProbeTarget(const PixelProbeTarget& target) {
	g_pixel_probe_target = target;
}

namespace {
std::atomic<uint64_t>                     g_export_watch_address {0};
std::mutex                                g_export_watch_mutex;
std::unordered_map<uint64_t, uint32_t>    g_export_watch_slots;
std::array<uint64_t, ExportWatchMaxSlots> g_export_watch_shaders {};
} // namespace

void SetExportWatchAddress(uint64_t address) {
	g_export_watch_address = address;
}

uint64_t ExportWatchShader(uint32_t slot) {
	std::lock_guard lock(g_export_watch_mutex);
	return slot < ExportWatchMaxSlots ? g_export_watch_shaders[slot] : 0;
}

namespace {

[[nodiscard]] bool NanTraceRegion(uint64_t hash, uint32_t& region) {
	for (uint32_t i = 0; i < NanTraceMaxTargets; i++) {
		if (hash != 0 && g_nan_trace_target.shader_hashes[i] == hash) {
			region = i;
			return true;
		}
	}
	return false;
}

} // namespace

} // namespace Libs::Graphics::ShaderRecompiler::Spirv

namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter {
namespace {

uint32_t MeshArray(EmitterState& state, spv::StorageClass storage, uint32_t type, uint32_t count) {
	const auto array = state.builder.Type(spv::OpTypeArray, type, ConstantU32(state, count));
	return state.builder.DefineGlobalVariable(TypePointer(state, storage, array), storage);
}

uint32_t MeshElement(EmitterState& state, uint32_t variable, spv::StorageClass storage,
                     uint32_t type, uint32_t index) {
	const auto pointer = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpAccessChain, TypePointer(state, storage, type), pointer,
	                          variable, index);
	return pointer;
}

uint32_t MeshLoad(EmitterState& state, uint32_t variable, spv::StorageClass storage, uint32_t type,
                  uint32_t index) {
	const auto pointer = MeshElement(state, variable, storage, type, index);
	const auto value   = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, type, value, pointer);
	return value;
}

uint32_t MeshOutputType(EmitterState& state, IR::StageOutputKind kind) {
	switch (kind) {
		case IR::StageOutputKind::Layer: return TypeU32(state);
		case IR::StageOutputKind::ClipDistance:
		case IR::StageOutputKind::CullDistance: return TypeF32(state);
		case IR::StageOutputKind::Position:
		case IR::StageOutputKind::Parameter: return TypeF32Vector(state, 4);
		default: EXIT("unsupported mesh output kind=%u\n", static_cast<uint32_t>(kind));
	}
}

uint32_t MeshPrimitiveType(EmitterState& state) {
	const auto size = state.input_info.vertex->mesh.output_primitive_size;
	return size == 1u ? TypeU32(state) : TypeU32Vector(state, size);
}

} // namespace

void DefineMeshOutputs(EmitterState& state, uint32_t clip_distance_count,
                       uint32_t cull_distance_count) {
	const auto& mesh = state.input_info.vertex->mesh;
	for (auto& output: state.outputs) {
		const auto type = MeshOutputType(state, output.kind);
		const bool clip = output.kind == IR::StageOutputKind::ClipDistance;
		const bool cull = output.kind == IR::StageOutputKind::CullDistance;
		auto& variable = clip ? state.clip_distance_variable
		                 : cull ? state.cull_distance_variable : output.variable_id;
		if (variable == 0) {
			const auto element_type = clip || cull
			                              ? state.builder.Type(spv::OpTypeArray, type,
			                                                   ConstantU32(state, clip ? clip_distance_count
			                                                                           : cull_distance_count))
			                              : type;
			variable = MeshArray(state, spv::StorageClassOutput, element_type,
			                     output.kind == IR::StageOutputKind::Layer ? mesh.max_primitives
			                                                             : mesh.max_vertices);
			state.interface_variables.push_back(variable);
			state.builder.AddName(variable, output.debug_name.c_str());
			if (output.kind == IR::StageOutputKind::Parameter) {
				state.builder.AddAnnotation(spv::OpDecorate, variable,
				                            spv::DecorationLocation, output.location);
			} else {
				const auto builtin = clip ? spv::BuiltInClipDistance
				                     : cull ? spv::BuiltInCullDistance
				                     : output.kind == IR::StageOutputKind::Layer ? spv::BuiltInLayer
				                                                                 : spv::BuiltInPosition;
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
				if (builtin == spv::BuiltInPosition && SpirvExactFloat()) {
					state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationInvariant);
				}
			}
			if (output.kind == IR::StageOutputKind::Layer) {
				state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
			}
		}
		output.variable_id = variable;
		// Only Layer is read by another invocation, through the primitive's provoking vertex.
		const bool shared = output.kind == IR::StageOutputKind::Layer;
		output.mesh_data_variable =
		    MeshArray(state, shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, type,
		              shared ? mesh.max_vertices : state.lane_count);
	}
	state.mesh_allocation = MeshArray(state, spv::StorageClassWorkgroup, TypeU32(state), 2);
	state.mesh_primitive_data[0] =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.mesh_primitives = MeshArray(state, spv::StorageClassOutput, MeshPrimitiveType(state),
	                                  mesh.max_primitives);
	const auto per_primitive = [&](uint32_t type, spv::BuiltIn builtin) {
		const auto variable = MeshArray(state, spv::StorageClassOutput, type, mesh.max_primitives);
		state.interface_variables.push_back(variable);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationBuiltIn, builtin);
		state.builder.AddAnnotation(spv::OpDecorate, variable, spv::DecorationPerPrimitiveEXT);
		return variable;
	};
	state.mesh_cull = per_primitive(TypeBool(state), spv::BuiltInCullPrimitiveEXT);
	if (mesh.output_primitive_id) {
		state.mesh_primitive_data[1] =
		    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		state.mesh_primitive_id = per_primitive(TypeI32(state), spv::BuiltInPrimitiveId);
	}
	state.interface_variables.push_back(state.mesh_primitives);
	constexpr spv::BuiltIn indices[] = {spv::BuiltInPrimitivePointIndicesEXT,
	                                    spv::BuiltInPrimitiveLineIndicesEXT,
	                                    spv::BuiltInPrimitiveTriangleIndicesEXT};
	state.builder.AddAnnotation(spv::OpDecorate, state.mesh_primitives, spv::DecorationBuiltIn,
	                            indices[mesh.output_primitive_size - 1u]);

}

namespace {

uint32_t NanTracePointer(EmitterState& state, uint32_t word) {
	const auto offset  = Unary(state, spv::OpUConvert, TypeU64(state),
	                           Binary(state, spv::OpShiftLeftLogical, TypeU32(state), word,
	                                  ConstantU32(state, 2u)));
	const auto address = Binary(state, spv::OpIAdd, TypeU64(state),
	                            ConstantU64(state, state.nan_trace_address), offset);
	return Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
}

uint32_t NanTraceAtomic(EmitterState& state, spv::Op op, uint32_t word, uint32_t value) {
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(op, TypeU32(state), result, NanTracePointer(state, word),
	                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u), value);
	return result;
}

} // namespace

bool ExportWatchSelected(const EmitterState& state) {
	return state.program.stage == ShaderType::Pixel && g_export_watch_address.load() != 0 &&
	       state.input_info.pixel != nullptr && state.input_info.pixel->target_ufloat_clamp_mask != 0;
}

void EmitExportWatch(EmitterState& state, uint32_t value, uint32_t target) {
	if (!ExportWatchSelected(state)) {
		return;
	}
	uint32_t slot = 0;
	{
		std::lock_guard lock(g_export_watch_mutex);
		auto [it, inserted] = g_export_watch_slots.try_emplace(
		    state.program.shader_hash, static_cast<uint32_t>(g_export_watch_slots.size()));
		slot = it->second;
		if (slot >= ExportWatchMaxSlots) {
			return;
		}
		if (inserted) {
			g_export_watch_shaders[slot] = state.program.shader_hash;
			LOGF("ExportWatch: slot %u is pixel shader %016" PRIx64 " (ufloat mask 0x%x)\n", slot,
			     state.program.shader_hash, state.input_info.pixel->target_ufloat_clamp_mask);
		}
	}
	const auto u32    = TypeU32(state);
	const auto f32    = TypeF32(state);
	const auto bool_t = TypeBool(state);
	const auto any_of = [&](spv::Op test) {
		const auto lanes = state.builder.AllocateId();
		state.builder.AddFunction(test, TypeBoolVector(state, 4), lanes, value);
		return Unary(state, spv::OpAny, bool_t, lanes);
	};
	const auto nan = any_of(spv::OpIsNan);
	const auto inf = any_of(spv::OpIsInf);
	auto       hi  = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpCompositeExtract, f32, hi, value, 0u);
	for (uint32_t i = 1; i < 4u; i++) {
		const auto c = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, f32, c, value, i);
		const auto m = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, f32, m, GlslStd450(state), GLSLstd450NMax, hi, c);
		hi = m;
	}
	const auto over = Binary(
	    state, spv::OpLogicalAnd, bool_t,
	    Unary(state, spv::OpLogicalNot, bool_t, Binary(state, spv::OpLogicalOr, bool_t, nan, inf)),
	    Binary(state, spv::OpFOrdGreaterThan, bool_t, hi, ConstantF32Value(state, NanTraceBigThreshold())));
	const auto one  = ConstantU32(state, 1u);
	const auto zero = ConstantU32(state, 0u);
	const auto add  = [&](uint32_t word, spv::Op op, uint32_t amount) {
		const auto address = ConstantU64(
		    state, g_export_watch_address.load() + (uint64_t {slot} * ExportWatchWords + word) * 4u);
		const auto pointer =
		    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
		const auto result = state.builder.AllocateId();
		state.builder.AddFunction(op, u32, result, pointer, ConstantU32(state, spv::ScopeDevice),
		                          zero, amount);
	};
	add(0, spv::OpAtomicIAdd, one);
	add(1, spv::OpAtomicIAdd, Select(state, u32, inf, one, zero));
	add(2, spv::OpAtomicIAdd, Select(state, u32, nan, one, zero));
	add(3, spv::OpAtomicIAdd, Select(state, u32, over, one, zero));
	add(4, spv::OpAtomicOr,
	    Select(state, u32, Binary(state, spv::OpLogicalOr, bool_t, inf, nan),
	           ConstantU32(state, 1u << (target & 31u)), zero));
}

bool NanTraceSelected(const EmitterState& state) {
	uint32_t region = 0;
	return (state.program.stage == ShaderType::Mesh || state.program.stage == ShaderType::Pixel ||
	        state.program.stage == ShaderType::Compute) &&
	       NanTraceRegion(state.program.shader_hash, region);
}

void DefineNanTrace(EmitterState& state) {
	uint32_t region = 0;
	if (PixelWritersMode()) {
		// Every pixel shader logs its hash at the probed pixel; no NaN trace.
		if (PixelProbeSelected(state)) {
			state.pixel_probe         = true;
			state.pixel_probe_address = g_pixel_probe_target.buffer_address;
			state.probe_hit_variable  = state.builder.DefineGlobalVariable(
			    TypePointer(state, spv::StorageClassPrivate, TypeBool(state)), spv::StorageClassPrivate);
			state.probe_id_variable = state.builder.DefineGlobalVariable(
			    TypePointer(state, spv::StorageClassPrivate, TypeU32(state)), spv::StorageClassPrivate);
		}
		return;
	}
	if (!NanTraceSelected(state) || !NanTraceRegion(state.program.shader_hash, region)) {
		return;
	}
	const auto& target       = g_nan_trace_target;
	state.nan_trace          = true;
	state.nan_trace_capacity = target.capacity;
	state.nan_trace_address  = target.buffer_address +
	                          uint64_t {region} * NanTraceRegionWords(target.capacity) * 4u;
	state.nan_first_variable =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.nan_last_variable =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.inf_last_variable =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	state.big_last_variable =
	    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	for (auto& variable: state.nan_sample_variables) {
		variable = MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
	}
	state.nan_write_probe = NanTraceWritesSelected(state.program.shader_hash);
	if (state.nan_write_probe) {
		state.nan_write_area = NanWriteAreaWord(target.capacity);
		state.nan_write_first_variable =
		    MeshArray(state, spv::StorageClassPrivate, TypeU32(state), state.lane_count);
		LOGF("NanTrace: write probe on for shader %016" PRIx64 "\n", state.program.shader_hash);
	}
	if (PixelProbeSelected(state)) {
		state.pixel_probe         = true;
		state.pixel_probe_address = g_pixel_probe_target.buffer_address;
		state.probe_hit_variable  = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, TypeBool(state)), spv::StorageClassPrivate);
		state.probe_id_variable = state.builder.DefineGlobalVariable(
		    TypePointer(state, spv::StorageClassPrivate, TypeU32(state)), spv::StorageClassPrivate);
		LOGF("PixelProbe: instrumenting pixel shader %016" PRIx64 " at %u,%u\n",
		     state.program.shader_hash, g_pixel_probe_target.x, g_pixel_probe_target.y);
	}
	LOGF("NanTrace: instrumenting %s shader %016" PRIx64 " (region %u)\n",
	     state.program.stage == ShaderType::Mesh    ? "mesh"
	     : state.program.stage == ShaderType::Pixel ? "pixel"
	                                                : "compute",
	     state.program.shader_hash,
	     region);
}

namespace {

uint32_t PixelProbeAtomic(EmitterState& state, spv::Op op, uint32_t word, uint32_t value) {
	const auto offset  = Unary(state, spv::OpUConvert, TypeU64(state),
	                           Binary(state, spv::OpShiftLeftLogical, TypeU32(state), word,
	                                  ConstantU32(state, 2u)));
	const auto address = Binary(state, spv::OpIAdd, TypeU64(state),
	                            ConstantU64(state, state.pixel_probe_address), offset);
	const auto pointer =
	    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state), address);
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(op, TypeU32(state), result, pointer,
	                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u), value);
	return result;
}

// No branch here: function variables may still follow in the entry block.
void EmitPixelProbeBegin(EmitterState& state) {
	const auto u32    = TypeU32(state);
	const auto f32    = TypeF32(state);
	const auto bool_t = TypeBool(state);
	if (state.program.stage == ShaderType::Compute) {
		// Set by the first image read.
		state.builder.AddFunction(spv::OpStore, state.probe_hit_variable, ConstantBool(state, false));
		return;
	}
	const auto frag   = InputVariableForKind(state, IR::StageInputKind::FragCoord);
	EXIT_IF(frag == 0);
	const auto coordinate = [&](uint32_t component, uint32_t wanted) {
		const auto pointer = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAccessChain,
		                          TypePointer(state, spv::StorageClassInput, f32), pointer, frag,
		                          ConstantU32(state, component));
		const auto value = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, f32, value, pointer);
		return Binary(state, spv::OpIEqual, bool_t, Unary(state, spv::OpConvertFToU, u32, value),
		              ConstantU32(state, wanted));
	};
	auto hit = Binary(state, spv::OpLogicalAnd, bool_t, coordinate(0u, g_pixel_probe_target.x),
	                  coordinate(1u, g_pixel_probe_target.y));
	// KYTY_PIXEL_PROBE_CLAIM=<hex mask> (writers mode): KYTY_PIXEL_HEAP's pixel shader probes
	// whichever of its fragments draws a claim ticket with (ticket & mask) == 0, wherever it is,
	// for draws whose pixels move between shots or resolutions. Header word 7 counts tickets.
	static const uint32_t claim_mask = [] {
		const char* text = std::getenv("KYTY_PIXEL_PROBE_CLAIM");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 16)) : 0u;
	}();
	static const uint64_t claim_shader = [] {
		const char* text = std::getenv("KYTY_PIXEL_HEAP");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : uint64_t {0};
	}();
	if (claim_mask != 0u && PixelWritersMode() && state.program.shader_hash == claim_shader) {
		const auto ticket = PixelProbeAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 7u),
		                                     ConstantU32(state, 1u));
		hit = Binary(state, spv::OpIEqual, bool_t,
		             Binary(state, spv::OpBitwiseAnd, u32, ticket, ConstantU32(state, claim_mask)),
		             ConstantU32(state, 0u));
		LOGF("PixelProbe: pixel shader %016" PRIx64 " probes claimed fragments (mask 0x%x)\n",
		     state.program.shader_hash, claim_mask);
	}
	state.builder.AddFunction(spv::OpStore, state.probe_hit_variable, hit);
	if (PixelWritersMode()) {
		// The first block's flush logs the shader: a branch cannot go here.
		return;
	}
	// Other pixels add 0 to a spare header word.
	const auto previous = PixelProbeAtomic(
	    state, spv::OpAtomicIAdd, Select(state, u32, hit, ConstantU32(state, 0u), ConstantU32(state, 1u)),
	    Select(state, u32, hit, ConstantU32(state, 1u), ConstantU32(state, 0u)));
	state.builder.AddFunction(spv::OpStore, state.probe_id_variable,
	                          Binary(state, spv::OpIAdd, u32, previous, ConstantU32(state, 1u)));
}

std::string PixelProbeArgText(const EmitterState& state, const IR::Value& arg) {
	if (const auto* inst = arg.TryInstruction(); inst != nullptr) {
		const auto* resolved = arg.ResolveInstruction();
		if (resolved != nullptr && resolved->GetOpcode() == IR::ValueOpcode::Phi) {
			return "phi";
		}
		if (resolved != nullptr) {
			if (const auto found = state.probe_index.find(resolved); found != state.probe_index.end()) {
				return "#" + std::to_string(found->second);
			}
			return std::string(IR::ValueOpcodeName(resolved->GetOpcode()));
		}
		return "?";
	}
	if (arg.IsEmpty()) {
		return "-";
	}
	char number[32] = {};
	if (arg.GetType() == IR::Type::F32) {
		std::snprintf(number, sizeof(number), "%gf", arg.F32Value());
		return number;
	}
	if (arg.GetType() == IR::Type::U32) {
		std::snprintf(number, sizeof(number), "0x%x", arg.U32());
		return number;
	}
	if (arg.GetType() == IR::Type::U1) {
		return arg.U1() ? "true" : "false";
	}
	return "imm";
}

} // namespace

// KYTY_PIXEL_PROBE_PC=blocks: record only which blocks the probed pixel runs (slot N holds
// the start PC of the N-th block), to choose a value range for the next run.
static bool PixelProbeBlocksOnly() {
	static const bool blocks_only = [] {
		const char* text = std::getenv("KYTY_PIXEL_PROBE_PC");
		return text != nullptr && std::string(text) == "blocks";
	}();
	return blocks_only;
}

// KYTY_PIXEL_PROBE_PC=<lo>-<hi> (hex): probe only blocks starting in that range, keeping the
// instrumented shader small enough to compile.
static bool PixelProbeBlockSelected(const EmitterState& state) {
	if (PixelProbeBlocksOnly()) {
		return false;
	}
	static const std::array<uint32_t, 2> range = [] {
		std::array<uint32_t, 2> result {0u, UINT32_MAX};
		if (const char* text = std::getenv("KYTY_PIXEL_PROBE_PC"); text != nullptr) {
			unsigned lo = 0;
			unsigned hi = UINT32_MAX;
			if (std::sscanf(text, "%x-%x", &lo, &hi) >= 1) {
				result = {lo, hi};
			}
		}
		return result;
	}();
	const uint32_t pc = state.current_block != nullptr ? state.current_block->start_pc : 0u;
	return pc >= range[0] && pc <= range[1];
}

// KYTY_PIXEL_WRITERS=1 (with KYTY_PIXEL_PROBE): every pixel shader that runs at the probed
// pixel logs the low 32 bits of its hash, in order, to find which draw writes that pixel.
bool PixelWritersMode() {
	static const bool writers = [] {
		const char* text = std::getenv("KYTY_PIXEL_WRITERS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return writers;
}

// Two entries: 0xfff00000 | table index, then the heap element the shader loaded from it.
void EmitPixelProbeHeapSlot(EmitterState& state, uint32_t index, uint32_t entry) {
	static const uint64_t wanted = [] {
		const char* text = std::getenv("KYTY_PIXEL_HEAP");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : uint64_t {0};
	}();
	if (!state.pixel_probe || state.probe_hit_variable == 0 || wanted == 0 ||
	    state.program.shader_hash != wanted) {
		return;
	}
	const auto u32 = TypeU32(state);
	const auto hit = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeBool(state), hit, state.probe_hit_variable);
	EmitIfCondition(state, hit, [&] {
		const auto previous =
		    PixelProbeAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 0u), ConstantU32(state, 2u));
		const auto record = [&](uint32_t seq, uint32_t payload) {
			const auto slot = Binary(state, spv::OpBitwiseAnd, u32, seq,
			                         ConstantU32(state, PixelProbeCapacity - 1u));
			const auto word = Binary(state, spv::OpIAdd, u32, ConstantU32(state, PixelProbeHeaderWords),
			                         Binary(state, spv::OpShiftLeftLogical, u32, slot, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange, word,
			                 Binary(state, spv::OpIAdd, u32, seq, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange,
			                 Binary(state, spv::OpIAdd, u32, word, ConstantU32(state, 1u)), payload);
		};
		// Marked so the report tells slots from shader hashes.
		record(previous, Binary(state, spv::OpBitwiseOr, u32, index, ConstantU32(state, 0xfff00000u)));
		record(Binary(state, spv::OpIAdd, u32, previous, ConstantU32(state, 1u)), entry);
	});
	LOGF("PixelProbe: records image heap slots of pixel shader %016" PRIx64 "\n",
	     state.program.shader_hash);
}

// KYTY_PIXEL_HEAP's shader also records each 32-bit buffer atomic at the pixel: two entries,
// 0xffe00000 | dword index, then 0xffd00000 | value (0xffc00000 | value when out of bounds).
void EmitPixelProbeAtomic(EmitterState& state, uint32_t index, uint32_t value, uint32_t in_bounds) {
	static const uint64_t wanted = [] {
		const char* text = std::getenv("KYTY_PIXEL_HEAP");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : uint64_t {0};
	}();
	if (!state.pixel_probe || state.probe_hit_variable == 0 || wanted == 0 ||
	    state.program.shader_hash != wanted) {
		return;
	}
	const auto u32 = TypeU32(state);
	const auto hit = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeBool(state), hit, state.probe_hit_variable);
	EmitIfCondition(state, hit, [&] {
		const auto previous =
		    PixelProbeAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 0u), ConstantU32(state, 2u));
		const auto record = [&](uint32_t seq, uint32_t payload) {
			const auto slot = Binary(state, spv::OpBitwiseAnd, u32, seq,
			                         ConstantU32(state, PixelProbeCapacity - 1u));
			const auto word = Binary(state, spv::OpIAdd, u32, ConstantU32(state, PixelProbeHeaderWords),
			                         Binary(state, spv::OpShiftLeftLogical, u32, slot, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange, word,
			                 Binary(state, spv::OpIAdd, u32, seq, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange,
			                 Binary(state, spv::OpIAdd, u32, word, ConstantU32(state, 1u)), payload);
		};
		const auto low = [&](uint32_t v) {
			return Binary(state, spv::OpBitwiseAnd, u32, v, ConstantU32(state, 0xfffffu));
		};
		record(previous, Binary(state, spv::OpBitwiseOr, u32, low(index), ConstantU32(state, 0xffe00000u)));
		const auto mark = Select(state, u32, in_bounds, ConstantU32(state, 0xffd00000u),
		                         ConstantU32(state, 0xffc00000u));
		record(Binary(state, spv::OpIAdd, u32, previous, ConstantU32(state, 1u)),
		       Binary(state, spv::OpBitwiseOr, u32, low(value), mark));
	});
	LOGF("PixelProbe: records buffer atomics of pixel shader %016" PRIx64 "\n",
	     state.program.shader_hash);
}

// Writers mode: each colour export at the pixel records three entries, 0xff900000 | MRT,
// the low 32 bits of the shader hash, and the bits of the exported red (0xffffffff when the
// export is not a float vector).
void EmitPixelProbeExport(EmitterState& state, uint32_t value, bool f32x4, uint32_t target) {
	if (!PixelWritersMode() || !state.pixel_probe || state.probe_hit_variable == 0) {
		return;
	}
	const auto u32 = TypeU32(state);
	uint32_t   red = ConstantU32(state, 0xffffffffu);
	if (f32x4) {
		const auto x = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, TypeF32(state), x, value, 0u);
		red = Unary(state, spv::OpBitcast, u32, x);
	}
	const auto hit = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeBool(state), hit, state.probe_hit_variable);
	EmitIfCondition(state, hit, [&] {
		const auto previous =
		    PixelProbeAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 0u), ConstantU32(state, 3u));
		const auto record = [&](uint32_t offset, uint32_t payload) {
			const auto seq  = Binary(state, spv::OpIAdd, u32, previous, ConstantU32(state, offset));
			const auto slot = Binary(state, spv::OpBitwiseAnd, u32, seq,
			                         ConstantU32(state, PixelProbeCapacity - 1u));
			const auto word = Binary(state, spv::OpIAdd, u32, ConstantU32(state, PixelProbeHeaderWords),
			                         Binary(state, spv::OpShiftLeftLogical, u32, slot, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange, word,
			                 Binary(state, spv::OpIAdd, u32, seq, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange,
			                 Binary(state, spv::OpIAdd, u32, word, ConstantU32(state, 1u)), payload);
		};
		record(0u, ConstantU32(state, 0xff900000u | (target & 0xffu)));
		record(1u, ConstantU32(state, static_cast<uint32_t>(state.program.shader_hash)));
		record(2u, red);
	});
}

// Compute shaders are probed only in writers mode and only KYTY_PIXEL_HEAP's shader: its
// thread is chosen by the coordinates of its first image read (see EmitPixelProbeComputeCoord).
bool PixelProbeSelected(const EmitterState& state) {
	static const uint64_t heap = [] {
		const char* text = std::getenv("KYTY_PIXEL_HEAP");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : uint64_t {0};
	}();
	if (g_pixel_probe_target.buffer_address == 0 || state.lane_count != 1) {
		return false;
	}
	if (state.program.stage == ShaderType::Compute) {
		return PixelWritersMode() && heap != 0 && state.program.shader_hash == heap;
	}
	return state.program.stage == ShaderType::Pixel && (PixelWritersMode() || NanTraceSelected(state));
}

// A compute thread has no fragment position: the probed thread is the one whose first image
// read is at the probed pixel. Values made before that read are not recorded.
void EmitPixelProbeComputeCoord(EmitterState& state, uint32_t x, uint32_t y) {
	if (!state.pixel_probe || state.program.stage != ShaderType::Compute || state.probe_coord_set) {
		return;
	}
	state.probe_coord_set = true;
	const auto bool_t     = TypeBool(state);
	const auto hit        = Binary(state, spv::OpLogicalAnd, bool_t,
	                               Binary(state, spv::OpIEqual, bool_t, x,
	                                      ConstantU32(state, g_pixel_probe_target.x)),
	                               Binary(state, spv::OpIEqual, bool_t, y,
	                                      ConstantU32(state, g_pixel_probe_target.y)));
	state.builder.AddFunction(spv::OpStore, state.probe_hit_variable, hit);
	LOGF("PixelProbe: compute shader %016" PRIx64 " probes the thread whose first image read is at %u,%u\n",
	     state.program.shader_hash, g_pixel_probe_target.x, g_pixel_probe_target.y);
}

// KYTY_PIXEL_VALUES=<lo>-<hi>[,<lo>-<hi>...] (hex block pcs; with KYTY_PIXEL_WRITERS and
// KYTY_PIXEL_HEAP=<hash>): that shader records each value of those blocks at the pixel as it is
// made, as two entries: 0xffa00000 | index, then the raw bits. No block flush is needed.
static void EmitPixelProbeValueInline(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto type  = inst.GetType();
	static const uint64_t wanted = [] {
		const char* text = std::getenv("KYTY_PIXEL_HEAP");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : uint64_t {0};
	}();
	static const std::vector<std::pair<uint32_t, uint32_t>> ranges = [] {
		std::vector<std::pair<uint32_t, uint32_t>> result;
		const char* text = std::getenv("KYTY_PIXEL_VALUES");
		while (text != nullptr && *text != '\0') {
			unsigned lo = 0, hi = 0;
			if (std::sscanf(text, "%x-%x", &lo, &hi) != 2) break;
			result.emplace_back(lo, hi);
			text = std::strchr(text, ',');
			if (text != nullptr) text++;
		}
		return result;
	}();
	if (ranges.empty() || !state.pixel_probe || state.probe_hit_variable == 0 || wanted == 0 ||
	    state.program.shader_hash != wanted || (type != IR::Type::F32 && type != IR::Type::U32) ||
	    inst.GetOpcode() == IR::ValueOpcode::Phi) {
		return;
	}
	const uint32_t pc = state.current_block != nullptr ? state.current_block->start_pc : 0u;
	if (std::none_of(ranges.begin(), ranges.end(),
	                 [&](const auto& r) { return pc >= r.first && pc <= r.second; })) {
		return;
	}
	auto [found, inserted] =
	    state.probe_index.try_emplace(&inst, static_cast<uint32_t>(state.probe_index.size()));
	const auto index = found->second;
	if (index >= 1024u) return;
	if (inserted) {
		std::string args;
		for (size_t arg = 0; arg < inst.NumArgs(); arg++) {
			args += (arg == 0 ? "" : ",") + PixelProbeArgText(state, inst.Arg(arg));
		}
		LOGF("PixelValueDef: shader %016" PRIx64 " index=%u op=%s type=%s pc=0x%x args=%s\n",
		     state.program.shader_hash, index, std::string(IR::ValueOpcodeName(inst.GetOpcode())).c_str(),
		     type == IR::Type::F32 ? "f32" : "u32", pc, args.c_str());
	}
	const auto u32    = TypeU32(state);
	const auto result = ctx.Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	const auto bits   = type == IR::Type::F32 ? Unary(state, spv::OpBitcast, u32, result) : result;
	const auto hit    = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, TypeBool(state), hit, state.probe_hit_variable);
	EmitIfCondition(state, hit, [&] {
		const auto previous =
		    PixelProbeAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 0u), ConstantU32(state, 2u));
		const auto record = [&](uint32_t seq, uint32_t payload) {
			const auto slot = Binary(state, spv::OpBitwiseAnd, u32, seq,
			                         ConstantU32(state, PixelProbeCapacity - 1u));
			const auto word = Binary(state, spv::OpIAdd, u32, ConstantU32(state, PixelProbeHeaderWords),
			                         Binary(state, spv::OpShiftLeftLogical, u32, slot, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange, word,
			                 Binary(state, spv::OpIAdd, u32, seq, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange,
			                 Binary(state, spv::OpIAdd, u32, word, ConstantU32(state, 1u)), payload);
		};
		record(previous, ConstantU32(state, 0xffa00000u | index));
		record(Binary(state, spv::OpIAdd, u32, previous, ConstantU32(state, 1u)), bits);
	});
}

void EmitPixelProbe(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto type  = inst.GetType();
	if (PixelWritersMode()) {
		EmitPixelProbeValueInline(ctx, inst);
		return;
	}
	if (PixelWritersMode() || (type != IR::Type::F32 && type != IR::Type::U32) || inst.GetOpcode() == IR::ValueOpcode::Phi ||
	    !PixelProbeBlockSelected(state)) {
		return;
	}
	auto [found, inserted] =
	    state.probe_index.try_emplace(&inst, static_cast<uint32_t>(state.probe_index.size()));
	const auto index = found->second;
	if (index >= PixelProbeCapacity) {
		return;
	}
	if (inserted) {
		std::string args;
		for (size_t arg = 0; arg < inst.NumArgs(); arg++) {
			args += (arg == 0 ? "" : ",") + PixelProbeArgText(state, inst.Arg(arg));
		}
		LOGF("PixelProbe: shader %016" PRIx64 " index=%u op=%s type=%s pc=0x%x args=%s\n",
		     state.program.shader_hash, index,
		     std::string(IR::ValueOpcodeName(inst.GetOpcode())).c_str(),
		     type == IR::Type::F32 ? "f32" : "u32",
		     state.current_block != nullptr ? state.current_block->start_pc : 0u, args.c_str());
	}
	const auto result = ctx.Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	state.probe_pending.emplace_back(
	    index, type == IR::Type::F32 ? Unary(state, spv::OpBitcast, TypeU32(state), result) : result);
}

// One branch per block: the probed pixel stores the block's values (a loop header keeps no
// branch before its merge instruction, so its values are dropped).
void EmitPixelProbeFlush(EmitterState& state, bool drop) {
	if (PixelWritersMode()) {
		if (drop || state.probe_writer_logged) {
			return;
		}
		state.probe_writer_logged = true;
		const auto u32 = TypeU32(state);
		const auto hit = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeBool(state), hit, state.probe_hit_variable);
		EmitIfCondition(state, hit, [&] {
			const auto previous = PixelProbeAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 0u),
			                                       ConstantU32(state, 1u));
			const auto slot = Binary(state, spv::OpBitwiseAnd, u32, previous,
			                         ConstantU32(state, PixelProbeCapacity - 1u));
			const auto word = Binary(state, spv::OpIAdd, u32, ConstantU32(state, PixelProbeHeaderWords),
			                         Binary(state, spv::OpShiftLeftLogical, u32, slot,
			                                ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange, word,
			                 Binary(state, spv::OpIAdd, u32, previous, ConstantU32(state, 1u)));
			PixelProbeAtomic(state, spv::OpAtomicExchange,
			                 Binary(state, spv::OpIAdd, u32, word, ConstantU32(state, 1u)),
			                 ConstantU32(state, static_cast<uint32_t>(state.program.shader_hash)));
		});
		LOGF("PixelProbe: writers mode instruments pixel shader %016" PRIx64 "\n",
		     state.program.shader_hash);
		return;
	}
	if (PixelProbeBlocksOnly() && !drop && state.probe_blocks < PixelProbeCapacity) {
		const uint32_t pc = state.current_block != nullptr ? state.current_block->start_pc : 0u;
		state.probe_pending.emplace_back(state.probe_blocks++, ConstantU32(state, pc));
	}
	if (state.probe_pending.empty()) {
		return;
	}
	if (!drop) {
		const auto u32 = TypeU32(state);
		const auto hit = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, TypeBool(state), hit, state.probe_hit_variable);
		EmitIfCondition(state, hit, [&] {
			const auto id = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpLoad, u32, id, state.probe_id_variable);
			const auto store = [&](uint32_t word, uint32_t value) {
				const auto pointer =
				    Unary(state, spv::OpConvertUToPtr, TypePhysicalU32Pointer(state),
				          ConstantU64(state, state.pixel_probe_address + uint64_t {word} * 4u));
				const auto result = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAtomicExchange, u32, result, pointer,
				                          ConstantU32(state, spv::ScopeDevice),
				                          ConstantU32(state, 0u), value);
			};
			for (const auto& [index, bits]: state.probe_pending) {
				store(PixelProbeHeaderWords + 2u * index, id);
				store(PixelProbeHeaderWords + 2u * index + 1u, bits);
			}
		});
	}
	state.probe_pending.clear();
}

// Lanes start with no origin.
void EmitNanTraceBegin(EmitterState& state) {
	for (uint32_t half = 0; state.nan_trace && half < state.lane_count; half++) {
		for (const auto variable:
		     {state.nan_first_variable, state.nan_last_variable, state.inf_last_variable,
		      state.big_last_variable}) {
			state.builder.AddFunction(spv::OpStore,
			                          MeshElement(state, variable, spv::StorageClassPrivate,
			                                      TypeU32(state), ConstantU32(state, half)),
			                          ConstantU32(state, UINT32_MAX));
		}
		if (state.nan_write_first_variable != 0) {
			state.builder.AddFunction(spv::OpStore,
			                          MeshElement(state, state.nan_write_first_variable,
			                                      spv::StorageClassPrivate, TypeU32(state),
			                                      ConstantU32(state, half)),
			                          ConstantU32(state, UINT32_MAX));
		}
	}
	for (auto& run: state.nan_write) {
		run.stage = 0;
	}
	if (state.pixel_probe) {
		EmitPixelProbeBegin(state);
	}
}

// Header: [9] NaN colour exports, [10] lowest first origin among them, [11] infinite colour
// exports, [12] MRT mask of NaN exports, [13] MRT mask of infinite exports.
void EmitNanTraceExport(EmitterState& state, uint32_t half, uint32_t value, uint32_t target) {
	const auto u32    = TypeU32(state);
	const auto bool_t = TypeBool(state);
	const auto any_of = [&](spv::Op test) {
		const auto lanes = state.builder.AllocateId();
		state.builder.AddFunction(test, TypeBoolVector(state, 4), lanes, value);
		return Unary(state, spv::OpAny, bool_t, lanes);
	};
	const auto nan     = any_of(spv::OpIsNan);
	const auto inf     = any_of(spv::OpIsInf);
	const auto counted = [&](uint32_t condition) {
		return Select(state, u32, condition, ConstantU32(state, 1u), ConstantU32(state, 0u));
	};
	const auto nan_one = counted(nan);
	const auto inf_one = counted(inf);
	const auto mask    = ConstantU32(state, 1u << (target & 31u));
	const auto load    = [&](uint32_t variable) {
		return MeshLoad(state, variable, spv::StorageClassPrivate, u32, ConstantU32(state, half));
	};
	const auto first = load(state.nan_first_variable);
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 9u), nan_one);
	(void)NanTraceAtomic(state, spv::OpAtomicUMin, ConstantU32(state, 10u),
	                     Select(state, u32, nan, first, ConstantU32(state, UINT32_MAX)));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 11u), inf_one);
	(void)NanTraceAtomic(state, spv::OpAtomicOr, ConstantU32(state, 12u),
	                     Select(state, u32, nan, mask, ConstantU32(state, 0u)));
	(void)NanTraceAtomic(state, spv::OpAtomicOr, ConstantU32(state, 13u),
	                     Select(state, u32, inf, mask, ConstantU32(state, 0u)));
	// Range of finite exports: [14] with a negative component, [16] above 64512, [17] bits of
	// the largest component, [18] bits of the most negative one, [19] all exports.
	const auto f32       = TypeF32(state);
	const auto component = [&](uint32_t i) {
		const auto c = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpCompositeExtract, f32, c, value, i);
		return c;
	};
	auto hi = component(0);
	auto lo = hi;
	for (uint32_t i = 1; i < 4u; i++) {
		const auto c  = component(i);
		const auto h2 = state.builder.AllocateId();
		const auto l2 = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpExtInst, f32, h2, GlslStd450(state), GLSLstd450NMax, hi, c);
		state.builder.AddFunction(spv::OpExtInst, f32, l2, GlslStd450(state), GLSLstd450NMin, lo, c);
		hi = h2;
		lo = l2;
	}
	const auto finite = Unary(state, spv::OpLogicalNot, bool_t,
	                          Binary(state, spv::OpLogicalOr, bool_t, nan, inf));
	const auto negative = Binary(state, spv::OpLogicalAnd, bool_t, finite,
	                             Binary(state, spv::OpFOrdLessThan, bool_t, lo,
	                                    ConstantF32Value(state, 0.0f)));
	const auto over = Binary(state, spv::OpLogicalAnd, bool_t, finite,
	                         Binary(state, spv::OpFOrdGreaterThan, bool_t, hi,
	                                ConstantF32Value(state, NanTraceBigThreshold())));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 14u), counted(negative));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 16u), counted(over));
	(void)NanTraceAtomic(
	    state, spv::OpAtomicUMax, ConstantU32(state, 17u),
	    Select(state, u32,
	           Binary(state, spv::OpLogicalAnd, bool_t, finite,
	                  Binary(state, spv::OpFOrdGreaterThan, bool_t, hi, ConstantF32Value(state, 0.0f))),
	           Unary(state, spv::OpBitcast, u32, hi), ConstantU32(state, 0u)));
	(void)NanTraceAtomic(state, spv::OpAtomicUMax, ConstantU32(state, 18u),
	                     Select(state, u32, negative, Unary(state, spv::OpBitcast, u32, lo),
	                            ConstantU32(state, 0u)));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 19u), ConstantU32(state, 1u));
	const auto histogram = [&](uint32_t table, uint32_t index, uint32_t one) {
		const auto capped =
		    Select(state, u32,
		           Binary(state, spv::OpULessThan, bool_t, index,
		                  ConstantU32(state, state.nan_trace_capacity)),
		           index, ConstantU32(state, state.nan_trace_capacity));
		const auto base = NanTraceHeaderWords + table * (state.nan_trace_capacity + 1u);
		(void)NanTraceAtomic(state, spv::OpAtomicIAdd,
		                     Binary(state, spv::OpIAdd, u32, ConstantU32(state, base), capped), one);
	};
	histogram(1u, load(state.nan_last_variable), nan_one);
	histogram(2u, first, nan_one);
	histogram(3u, load(state.inf_last_variable), inf_one);
	histogram(4u, load(state.big_last_variable), counted(over));
}

// Header: [0] lowest origin index, [1] reports with an origin, [2] sample claim, [3] sample
// index, [4..6] sample float operands, [7] sample result, [8] reports (heartbeat), [15] dummy.
void EmitNanTraceReport(EmitterState& state) {
	const auto u32 = TypeU32(state);
	for (uint32_t half = 0; half < state.lane_count; half++) {
		const auto first = MeshLoad(state, state.nan_first_variable, spv::StorageClassPrivate, u32,
		                            ConstantU32(state, half));
		const auto has   = Binary(state, spv::OpINotEqual, TypeBool(state), first,
		                          ConstantU32(state, UINT32_MAX));
		const auto one   = Select(state, u32, has, ConstantU32(state, 1u), ConstantU32(state, 0u));
		(void)NanTraceAtomic(state, spv::OpAtomicUMin, ConstantU32(state, 0u), first);
		(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 1u), one);
		(void)NanTraceAtomic(state, spv::OpAtomicIAdd, ConstantU32(state, 8u), ConstantU32(state, 1u));
		const auto capped_index =
		    Select(state, u32,
		           Binary(state, spv::OpULessThan, TypeBool(state), first,
		                  ConstantU32(state, state.nan_trace_capacity)),
		           first, ConstantU32(state, state.nan_trace_capacity));
		(void)NanTraceAtomic(state, spv::OpAtomicIAdd,
		                     Binary(state, spv::OpIAdd, u32, ConstantU32(state, NanTraceHeaderWords),
		                            capped_index),
		                     one);
		const auto claim = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAtomicCompareExchange, u32, claim,
		                          NanTracePointer(state, ConstantU32(state, 2u)),
		                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u),
		                          ConstantU32(state, 0u), one, ConstantU32(state, 0u));
		const auto claimed = Binary(state, spv::OpLogicalAnd, TypeBool(state), has,
		                            Binary(state, spv::OpIEqual, TypeBool(state), claim,
		                                   ConstantU32(state, 0u)));
		// Unclaimed lanes write the dummy word, so no branch is needed.
		const auto write = [&](uint32_t word, uint32_t value) {
			(void)NanTraceAtomic(state, spv::OpAtomicExchange,
			                     Select(state, u32, claimed, ConstantU32(state, word),
			                            ConstantU32(state, NanTraceHeaderWords - 1u)),
			                     value);
		};
		write(3u, first);
		for (uint32_t sample = 0; sample < 4; sample++) {
			write(4u + sample, MeshLoad(state, state.nan_sample_variables[sample],
			                            spv::StorageClassPrivate, u32, ConstantU32(state, half)));
		}
	}
}

void EmitNanTrace(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto& state = ctx.state;
	if (inst.GetType() != IR::Type::F32 || inst.GetOpcode() == IR::ValueOpcode::Phi) {
		return;
	}
	auto [found, inserted] = state.nan_trace_index.try_emplace(
	    &inst, static_cast<uint32_t>(state.nan_trace_index.size()));
	const auto index = found->second;
	if (index >= state.nan_trace_capacity) {
		return;
	}
	if (inserted) {
		LOGF("NanTrace: shader %016" PRIx64 " index=%u op=%s args=%zu pc=0x%x\n",
		     state.program.shader_hash, index,
		     std::string(IR::ValueOpcodeName(inst.GetOpcode())).c_str(), inst.NumArgs(),
		     state.current_block != nullptr ? state.current_block->start_pc : 0u);
	}
	const auto u32    = TypeU32(state);
	const auto bool_t = TypeBool(state);
	const auto result = ctx.Def(IR::Value(const_cast<IR::Inst*>(&inst)));
	auto       any_input_nan     = ConstantBool(state, false);
	auto       any_input_special = ConstantBool(state, false);
	auto       any_input_big     = ConstantBool(state, false);
	const auto f32_type          = TypeF32(state);
	const auto big               = [&](uint32_t v) {
        const auto magnitude = state.builder.AllocateId();
        state.builder.AddFunction(spv::OpExtInst, f32_type, magnitude, GlslStd450(state),
		                                         GLSLstd450FAbs, v);
        return Binary(state, spv::OpFOrdGreaterThan, bool_t, magnitude,
		                            ConstantF32Value(state, NanTraceBigThreshold()));
	};
	std::array<uint32_t, 3> operands {ConstantU32(state, 0u), ConstantU32(state, 0u),
	                                  ConstantU32(state, 0u)};
	uint32_t                float_args = 0;
	for (size_t arg = 0; arg < inst.NumArgs(); arg++) {
		if (inst.Arg(arg).GetType() != IR::Type::F32) {
			continue;
		}
		const auto value = ctx.Arg(inst, arg);
		const auto is_nan = Unary(state, spv::OpIsNan, bool_t, value);
		any_input_nan     = Binary(state, spv::OpLogicalOr, bool_t, any_input_nan, is_nan);
		any_input_special = Binary(state, spv::OpLogicalOr, bool_t, any_input_special,
		                           Binary(state, spv::OpLogicalOr, bool_t, is_nan,
		                                  Unary(state, spv::OpIsInf, bool_t, value)));
		any_input_big = Binary(state, spv::OpLogicalOr, bool_t, any_input_big, big(value));
		if (float_args < operands.size()) {
			operands[float_args++] = Unary(state, spv::OpBitcast, u32, value);
		}
	}
	const auto created = Binary(state, spv::OpLogicalAnd, bool_t,
	                            Unary(state, spv::OpIsNan, bool_t, result),
	                            Unary(state, spv::OpLogicalNot, bool_t, any_input_nan));
	// An infinity from finite inputs (a NaN input also counts as non-finite).
	const auto created_inf = Binary(state, spv::OpLogicalAnd, bool_t,
	                                Unary(state, spv::OpIsInf, bool_t, result),
	                                Unary(state, spv::OpLogicalNot, bool_t, any_input_special));
	// A finite value above 64512 from inputs that are all finite and at most 64512 (texture
	// reads have no float inputs, so a large texel counts as created here).
	const auto created_big = Binary(
	    state, spv::OpLogicalAnd, bool_t,
	    Binary(state, spv::OpLogicalAnd, bool_t, big(result),
	           Unary(state, spv::OpLogicalNot, bool_t, Unary(state, spv::OpIsInf, bool_t, result))),
	    Unary(state, spv::OpLogicalNot, bool_t,
	          Binary(state, spv::OpLogicalOr, bool_t, any_input_big, any_input_special)));
	const auto lane    = ConstantU32(state, state.lane_half);
	const auto first_pointer =
	    MeshElement(state, state.nan_first_variable, spv::StorageClassPrivate, u32, lane);
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, first, first_pointer);
	const auto take = Binary(state, spv::OpLogicalAnd, bool_t, created,
	                         Binary(state, spv::OpIEqual, bool_t, first,
	                                ConstantU32(state, UINT32_MAX)));
	state.builder.AddFunction(spv::OpStore, first_pointer,
	                          Select(state, u32, take, ConstantU32(state, index), first));
	const auto last_pointer =
	    MeshElement(state, state.nan_last_variable, spv::StorageClassPrivate, u32, lane);
	const auto last = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, last, last_pointer);
	state.builder.AddFunction(spv::OpStore, last_pointer,
	                          Select(state, u32, created, ConstantU32(state, index), last));
	const auto inf_pointer =
	    MeshElement(state, state.inf_last_variable, spv::StorageClassPrivate, u32, lane);
	const auto inf_last = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, inf_last, inf_pointer);
	state.builder.AddFunction(spv::OpStore, inf_pointer,
	                          Select(state, u32, created_inf, ConstantU32(state, index), inf_last));
	const auto big_pointer =
	    MeshElement(state, state.big_last_variable, spv::StorageClassPrivate, u32, lane);
	const auto big_last = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, big_last, big_pointer);
	state.builder.AddFunction(spv::OpStore, big_pointer,
	                          Select(state, u32, created_big, ConstantU32(state, index), big_last));
	// Arithmetic (float operands) that makes a NaN or an infinity: keep its operand values, one
	// sample per slot (slot = origin index mod 4), so the cause shows (0 * inf, rcp of a denormal,
	// inf - inf...). A texture read has no float operands and is not sampled here.
	if (float_args != 0) {
		const auto result_bits = Unary(state, spv::OpBitcast, u32, result);
		for (uint32_t table = 0; table < 2; table++) {
			EmitIfCondition(state, table == 0 ? created : created_inf, [&] {
				const auto slot = index % NanTraceArithSampleSlots;
				const auto word = NanTraceArithSampleWord +
				                  (table * NanTraceArithSampleSlots + slot) * 5u;
				const auto old  = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpAtomicCompareExchange, u32, old,
				                          NanTracePointer(state, ConstantU32(state, word)),
				                          ConstantU32(state, spv::ScopeDevice), ConstantU32(state, 0u),
				                          ConstantU32(state, 0u), ConstantU32(state, index + 1u),
				                          ConstantU32(state, 0u));
				EmitIfCondition(state, Binary(state, spv::OpIEqual, bool_t, old, ConstantU32(state, 0u)),
				                [&] {
					                for (uint32_t i = 0; i < 3; i++) {
						                (void)NanTraceAtomic(state, spv::OpAtomicExchange,
						                                     ConstantU32(state, word + 1u + i), operands[i]);
					                }
					                (void)NanTraceAtomic(state, spv::OpAtomicExchange,
					                                     ConstantU32(state, word + 4u), result_bits);
				                });
			});
		}
	}
	const std::array<uint32_t, 4> samples {operands[0], operands[1], operands[2],
	                                       Unary(state, spv::OpBitcast, u32, result)};
	for (uint32_t sample = 0; sample < samples.size(); sample++) {
		const auto pointer = MeshElement(state, state.nan_sample_variables[sample],
		                                 spv::StorageClassPrivate, u32, lane);
		const auto old     = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpLoad, u32, old, pointer);
		state.builder.AddFunction(spv::OpStore, pointer,
		                          Select(state, u32, take, samples[sample], old));
	}
}

void EmitNanWriteProbe(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto half  = state.lane_half < state.nan_write.size() ? state.lane_half : 0u;
	auto&      run   = state.nan_write[half];
	const auto arg   = inst.Arg(0);
	if (run.stage == 0) {
		if (arg.IsImmediate() && arg.GetType() == IR::Type::U32 &&
		    (arg.U32() & 0xffff0000u) == NanWriteMarker) {
			run.stage   = 1;
			run.pc_slot = std::min(arg.U32() & 0xffffu, NanWritePcSlots - 1u);
		}
		return;
	}
	run.ids[run.stage - 1] = ctx.Arg(inst, 0);
	if (run.stage++ < NanWriteValues) {
		return;
	}
	run.stage = 0;
	if (state.nan_write_function == 0) {
		return;
	}
	// One call per write: inlining the probe made a 3M-word shader the driver never finished.
	const auto result = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), result, state.nan_write_function,
	                          ConstantU32(state, run.pc_slot), ConstantU32(state, half), run.ids[0],
	                          run.ids[1], run.ids[2], run.ids[3], run.ids[4]);
}

// nan_write_probe(pc_slot, half, exec, value, src0, src1, src2)
void DefineNanWriteProbe(EmitterState& state) {
	if (!state.nan_write_probe || state.nan_write_first_variable == 0) {
		return;
	}
	const auto u32    = TypeU32(state);
	const auto f32    = TypeF32(state);
	const auto bool_t = TypeBool(state);
	const auto function_type =
	    state.builder.Type(spv::OpTypeFunction, TypeVoid(state), u32, u32, u32, u32, u32, u32, u32);
	state.nan_write_function = state.builder.AllocateId();
	std::array<uint32_t, 7> params {};
	for (auto& id: params) {
		id = state.builder.AllocateId();
	}
	state.builder.AddName(state.nan_write_function, "nan_write_probe");
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.nan_write_function,
	                          spv::FunctionControlMaskNone, function_type);
	for (const auto id: params) {
		state.builder.AddFunction(spv::OpFunctionParameter, u32, id);
	}
	EmitLabel(state, state.builder.AllocateId());
	const auto pc_slot = params[0];
	const auto half    = params[1];
	const auto exec    = params[2];
	const auto value   = params[3];
	const std::array<uint32_t, 3> sources {params[4], params[5], params[6]};

	const auto add    = [&](uint32_t a, uint32_t b) { return Binary(state, spv::OpIAdd, u32, a, b); };
	const auto mul    = [&](uint32_t a, uint32_t b) { return Binary(state, spv::OpIMul, u32, a, b); };
	const auto k      = [&](uint32_t v) { return ConstantU32(state, v); };
	const auto as_f32 = [&](uint32_t v) { return Unary(state, spv::OpBitcast, f32, v); };
	const auto is_nan = [&](uint32_t v) { return Unary(state, spv::OpIsNan, bool_t, as_f32(v)); };
	const auto is_inf = [&](uint32_t v) { return Unary(state, spv::OpIsInf, bool_t, as_f32(v)); };
	const auto both   = [&](uint32_t a, uint32_t b) { return Binary(state, spv::OpLogicalAnd, bool_t, a, b); };
	const auto either = [&](uint32_t a, uint32_t b) { return Binary(state, spv::OpLogicalOr, bool_t, a, b); };
	const auto none   = [&](uint32_t a) { return Unary(state, spv::OpLogicalNot, bool_t, a); };
	const auto one    = [&](uint32_t c) { return Select(state, u32, c, k(1u), k(0u)); };

	const auto active         = Binary(state, spv::OpINotEqual, bool_t, exec, k(0u));
	auto       source_nan     = ConstantBool(state, false);
	auto       source_special = ConstantBool(state, false);
	for (const auto source: sources) {
		const auto nan = is_nan(source);
		source_nan     = either(source_nan, nan);
		source_special = either(source_special, either(nan, is_inf(source)));
	}
	const auto nan      = both(active, is_nan(value));
	const auto inf      = both(active, is_inf(value));
	const auto made_nan = both(nan, none(source_nan));
	const auto made_inf = both(inf, none(source_special));
	const auto area     = state.nan_write_area;
	const auto table    = [&](uint32_t t) { return add(k(area + NanWriteHeaderWords + t * NanWritePcSlots), pc_slot); };
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, k(area + 0u), one(active));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, k(area + 1u), one(nan));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, k(area + 2u), one(inf));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, table(0), one(nan));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, table(1), one(made_nan));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, table(2), one(made_inf));
	const auto first_pointer =
	    MeshElement(state, state.nan_write_first_variable, spv::StorageClassPrivate, u32, half);
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpLoad, u32, first, first_pointer);
	const auto take = both(made_nan, Binary(state, spv::OpIEqual, bool_t, first, k(UINT32_MAX)));
	state.builder.AddFunction(spv::OpStore, first_pointer, Select(state, u32, take, pc_slot, first));
	(void)NanTraceAtomic(state, spv::OpAtomicIAdd, table(3), one(take));
	// One sample slot per (pc, kind); the host frees it after logging.
	EmitIfCondition(state, either(made_nan, made_inf), [&] {
		const auto kind = Select(state, u32, made_nan, k(0u), k(1u));
		const auto slot = Binary(state, spv::OpUMod, u32, add(mul(pc_slot, k(2u)), kind), k(NanWriteSampleSlots));
		const auto base = add(k(area + NanWriteHeaderWords + 4u * NanWritePcSlots), mul(slot, k(NanWriteSampleWords)));
		const auto old  = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpAtomicCompareExchange, u32, old, NanTracePointer(state, base),
		                          k(spv::ScopeDevice), k(0u), k(0u), add(pc_slot, k(1u)), k(0u));
		EmitIfCondition(state, Binary(state, spv::OpIEqual, bool_t, old, k(0u)), [&] {
			const auto put = [&](uint32_t offset, uint32_t v) {
				(void)NanTraceAtomic(state, spv::OpAtomicExchange, add(base, k(offset)), v);
			};
			put(1u, add(kind, k(1u)));
			put(2u, sources[0]);
			put(3u, sources[1]);
			put(4u, sources[2]);
			put(5u, value);
			const auto group_x = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 0);
			const auto group_y = EmitInputComponentU32(state, IR::StageInputKind::WorkgroupId, 1);
			put(6u, Binary(state, spv::OpBitwiseOr, u32,
			               Binary(state, spv::OpBitwiseAnd, u32, group_x, k(0xffffu)),
			               Binary(state, spv::OpShiftLeftLogical, u32, group_y, k(16u))));
			const auto saved_half = state.lane_half;
			state.lane_half       = 0;
			auto local            = EmitLocalInvocationIndex(state);
			state.lane_half       = saved_half;
			if (state.lane_count == 2) {
				local = add(local, mul(half, k(32u)));
			}
			put(7u, local);
			put(8u, half);
			put(9u, exec);
		});
	});
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}


uint32_t MeshOutputPointer(EmitterState& state, IR::StageOutputKind kind, uint32_t index) {
	const auto output = std::ranges::find_if(state.outputs, [=](const OutputBinding& binding) {
		return binding.kind == kind && binding.index == index;
	});
	if (output == state.outputs.end()) {
		EXIT("mesh export has no output binding: kind=%u index=%u\n", static_cast<uint32_t>(kind),
		     index);
	}
	const bool shared = kind == IR::StageOutputKind::Layer;
	return MeshElement(
	    state, output->mesh_data_variable,
	    shared ? spv::StorageClassWorkgroup : spv::StorageClassPrivate, MeshOutputType(state, kind),
	    shared ? EmitLocalInvocationIndex(state) : ConstantU32(state, state.lane_half));
}

uint32_t MeshPrimitivePointer(EmitterState& state, uint32_t component) {
	return MeshElement(state, state.mesh_primitive_data[component], spv::StorageClassPrivate, TypeU32(state),
	                   ConstantU32(state, state.lane_half));
}

void EmitMeshAllocate(ValueEmitContext& ctx, const IR::Inst& inst) {
	auto&      state = ctx.state;
	const auto first = state.builder.AllocateId();
	state.builder.AddFunction(spv::OpIEqual, TypeBool(state), first,
	                          EmitLocalInvocationIndex(state), ConstantU32(state, 0));
	EmitIfCondition(state, first, [&] {
		const auto allocation = ctx.Arg(inst, 0);
		for (uint32_t field = 0; field < 2; field++) {
			const auto value = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpBitFieldUExtract, TypeU32(state), value, allocation,
			                          ConstantU32(state, field * 12u),
			                          ConstantU32(state, field == 0 ? 10u : 11u));
			const auto pointer =
			    MeshElement(state, state.mesh_allocation, spv::StorageClassWorkgroup,
			                TypeU32(state), ConstantU32(state, field));
			state.builder.AddFunction(spv::OpStore, pointer, value);
		}
	});
}

void EmitMeshEntryPoint(EmitterState& state) {
	state.builder.AddFunction(spv::OpFunction, TypeVoid(state), state.main_func,
	                          spv::FunctionControlMaskNone, TypeFunction(state));
	EmitLabel(state, state.builder.AllocateId());
	if (state.nan_trace) {
		EmitNanTraceBegin(state);
	}
	state.builder.AddFunction(spv::OpFunctionCall, TypeVoid(state), state.builder.AllocateId(),
	                          state.mesh_guest_func);
	if (state.nan_trace) {
		EmitNanTraceReport(state);
	}
	// All guest waves finish before the uniform Vulkan allocation and output stores.
	EmitBarrier(state);
	const auto vertices   = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                 TypeU32(state), ConstantU32(state, 0));
	const auto primitives = MeshLoad(state, state.mesh_allocation, spv::StorageClassWorkgroup,
	                                 TypeU32(state), ConstantU32(state, 1));
	state.builder.AddFunction(spv::OpSetMeshOutputsEXT, vertices,
	                          primitives); // OpSetMeshOutputsEXT
	for (uint32_t half = 0; half < state.lane_count; half++) {
		state.lane_half      = half;
		const auto index     = EmitLocalInvocationIndex(state);
		const auto is_vertex = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_vertex, index, vertices);
		EmitIfCondition(state, is_vertex, [&] {
			for (const auto& output: state.outputs) {
				if (output.kind == IR::StageOutputKind::Layer) {
					continue;
				}
				const auto type  = MeshOutputType(state, output.kind);
				const auto value =
				    MeshLoad(state, output.mesh_data_variable, spv::StorageClassPrivate, type,
				             ConstantU32(state, half));
				uint32_t pointer;
				if (output.kind == IR::StageOutputKind::ClipDistance ||
				    output.kind == IR::StageOutputKind::CullDistance) {
					pointer = state.builder.AllocateId();
					state.builder.AddFunction(
					    spv::OpAccessChain, TypePointer(state, spv::StorageClassOutput, type), pointer,
					    output.variable_id, index, ConstantU32(state, output.index));
				} else {
					pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput, type, index);
				}
				state.builder.AddFunction(spv::OpStore, pointer, value);
			}
		});
		const auto is_primitive = state.builder.AllocateId();
		state.builder.AddFunction(spv::OpULessThan, TypeBool(state), is_primitive, index,
		                          primitives);
		EmitIfCondition(state, is_primitive, [&] {
			const auto packed = MeshLoad(state, state.mesh_primitive_data[0], spv::StorageClassPrivate,
			                             TypeU32(state), ConstantU32(state, half));
			const auto size = state.input_info.vertex->mesh.output_primitive_size;
			const auto type = MeshPrimitiveType(state);
			uint32_t   vertex[3] {};
			for (uint32_t component = 0; component < size; component++) {
				vertex[component] = state.builder.AllocateId();
				state.builder.AddFunction(
				    spv::OpBitFieldUExtract, TypeU32(state), vertex[component], packed,
				    ConstantU32(state, component * 10u), ConstantU32(state, 9));
			}
			auto primitive = vertex[0];
			if (size > 1u) {
				primitive = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpCompositeConstruct, type, primitive,
				                          std::span<const uint32_t>(vertex, size));
			}
			state.builder.AddFunction(
			    spv::OpStore,
			    MeshElement(state, state.mesh_primitives, spv::StorageClassOutput, type, index),
			    primitive);
			if (state.mesh_primitive_id) {
				const auto payload = MeshLoad(state, state.mesh_primitive_data[1], spv::StorageClassPrivate,
				                              TypeU32(state), ConstantU32(state, half));
				const auto id = state.builder.AllocateId();
				state.builder.AddFunction(spv::OpBitcast, TypeI32(state), id, payload);
				state.builder.AddFunction(spv::OpStore,
				                          MeshElement(state, state.mesh_primitive_id, spv::StorageClassOutput,
				                                      TypeI32(state), index), id);
			}
			const auto null_bit =
			    EmitBinaryU32(state, spv::OpBitwiseAnd, packed, ConstantU32(state, 0x80000000u));
			const auto culled = state.builder.AllocateId();
			state.builder.AddFunction(spv::OpINotEqual, TypeBool(state), culled, null_bit,
			                          ConstantU32(state, 0));
			state.builder.AddFunction(spv::OpStore,
			                          MeshElement(state, state.mesh_cull, spv::StorageClassOutput,
			                                      TypeBool(state), index),
			                          culled);
			for (const auto& output: state.outputs) {
				if (output.kind != IR::StageOutputKind::Layer) {
					continue;
				}
				const auto layer = MeshLoad(state, output.mesh_data_variable,
				                            spv::StorageClassWorkgroup, TypeU32(state),
				                            vertex[state.input_info.vertex->mesh.provoking_vertex]);
				const auto pointer = MeshElement(state, output.variable_id, spv::StorageClassOutput,
				                                 TypeU32(state), index);
				state.builder.AddFunction(spv::OpStore, pointer, layer);
			}
		});
	}
	state.lane_half = 0;
	state.builder.AddFunction(spv::OpReturn);
	state.builder.AddFunction(spv::OpFunctionEnd);
}

} // namespace Libs::Graphics::ShaderRecompiler::Spirv::Emitter
