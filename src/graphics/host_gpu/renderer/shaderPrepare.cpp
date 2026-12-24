#include "graphics/host_gpu/renderer/shaderPrepare.h"

#include "common/assert.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "common/stringUtils.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/computePipeline.h"
#include "graphics/host_gpu/renderer/pipelineParts.h"
#include "graphics/host_gpu/renderer/shaderFiles.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"
#include "graphics/shader/shaderVertexMetadata.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fmt/format.h>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics::ShaderPrepare {

namespace {

namespace IR = ShaderRecompiler::IR;
using Clock  = std::chrono::steady_clock;

const std::filesystem::path Folder       = "_PipelineCache";
constexpr auto              StallTimeout = std::chrono::seconds {90};
constexpr auto              SaveInterval = std::chrono::minutes {3};
constexpr uint32_t          GuessFormat  = 77; // k32_32_32_32Float
constexpr uint32_t          GuessVersion = 1;  // Bump when better guesses are worth a new run.

enum class Status : uint8_t {
	NotRun,
	Ready,
	Same, // As another shader, for the translation.
	TranslateFailed,
	DriverFailed,
	Stalled,
	Calls,         // Its callees are only known from memory.
	Indirect,      // Reads its resource list from memory.
	Unresolved,    // Its resources could not be tracked.
	DrawState,     // Geometry, tessellation: the program needs the draw's settings.
	RayTracing,    // A library function, not a program.
	NoHalves,      // Cannot be built without the other stage.
	CrashedBefore, // Ended an earlier run.
	Count
};

constexpr const char* StatusNames[] = {
    "not run",
    "ready",
    "the same as another",
    "translation failed",
    "driver failed",
    "did not finish",
    "calls functions chosen at run time",
    "resource list only known at run time",
    "resources not tracked",
    "needs the draw's settings (geometry, tessellation)",
    "ray tracing function",
    "needs the other stage on this card",
    "crashed an earlier run",
};
static_assert(std::size(StatusNames) == static_cast<size_t>(Status::Count));

// One guess that was built.
struct Variant {
	std::vector<uint32_t>                           state;
	std::vector<IR::ResourceSpecialization::Buffer> buffers;
	uint64_t                                        code = 0;

	bool operator==(const Variant& other) const {
		return state == other.state && buffers == other.buffers;
	}
};

struct Result {
	Status               status          = Status::NotRun;
	ShaderType           stage           = ShaderType::Unknown;
	uint32_t             user_data_count = 0;
	uint32_t             translate_us    = 0; // Up to the resource plan.
	uint32_t             compile_us      = 0; // This and what follows: all variants.
	uint32_t             driver_us       = 0;
	uint32_t             spirv_bytes     = 0;
	std::vector<Variant> variants;
};

struct Failure {
	uint32_t count  = 0;
	uint64_t sample = 0;
};

GraphicContext* g_graphics = nullptr;
Source          g_source;
bool            g_needed = false;

uint32_t EnvNumber(const char* name) {
	const char* text = std::getenv(name);
	return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 0u;
}

uint32_t MicrosSince(Clock::time_point start) {
	return static_cast<uint32_t>(
	    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count());
}

double SecondsSince(Clock::time_point start) {
	return std::chrono::duration<double>(Clock::now() - start).count();
}

template <typename Function>
bool Recoverable(Function&& function, std::string& message) {
	using Plain = std::remove_reference_t<Function>;
	return Common::RunRecoverable([](void* context) { (*static_cast<Plain*>(context))(); },
	                              &function, message);
}

// Numbers differ between shaders with the same problem.
std::string GroupName(std::string_view message) {
	std::string group;
	const auto  digit = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
	};
	for (size_t i = 0; i < message.size();) {
		if (message[i] >= '0' && message[i] <= '9') {
			if (message.substr(i, 2) == "0x") i += 2;
			while (i < message.size() && digit(message[i])) i++;
			group += '#';
		} else {
			group += message[i] == '\n' ? ' ' : message[i];
			i++;
		}
	}
	return group.substr(0, 220);
}

uint32_t SemanticWord(const ShaderSemantic& semantic) {
	uint32_t word = 0;
	std::memcpy(&word, &semantic, sizeof(word));
	return word;
}

// What AgcCreateInterpolantMapping gives for an input of a pixel shader and the output of the same
// semantic; null if the vertex shader writes none.
uint32_t InterpolantValue(uint32_t input, const uint32_t* output) {
	uint32_t value = 0;
	if ((input & 0x00300000u) != 0) {
		value = (input << 4u) & 0x03000000u;
		if (output == nullptr) {
			value |= 0x00180020u;
		} else {
			const auto common = input & *output;
			value |= (common >> 15u) & 0x20u;
			value ^= 0x00080020u;
			value |= (~common >> 1u) & 0x00100000u;
		}
		value = (value & ~0x00600000u) | (((input >> 30u) & 0x3u) << 21u);
	} else if ((input & 0x01000000u) != 0 || output == nullptr) {
		value = 0x20u;
	}
	value &= ~0x41fu;
	if (output != nullptr) {
		value |= (*output >> 8u) & 0x1fu;
		if ((input & 0x01400000u) != 0) value |= 0x400u;
	}
	return (value & ~0x300u) | (((input >> 28u) & 0x3u) << 8u);
}

// The registers a shader's header lists, as the game writes them before a draw.
class Registers {
public:
	explicit Registers(const Shader& shader) {
		for (uint32_t i = 0; i < shader.num_cx_registers; i++) {
			m_context[shader.cx_registers[i].offset & ~0x70000000u] = shader.cx_registers[i].value;
		}
		for (uint32_t i = 0; i < shader.num_sh_registers; i++) {
			m_shader[shader.sh_registers[i].offset & ~0x70000000u] = shader.sh_registers[i].value;
		}
	}
	[[nodiscard]] uint32_t Context(uint32_t offset) const { return Find(m_context, offset); }
	[[nodiscard]] uint32_t Stage(uint32_t offset) const { return Find(m_shader, offset); }

private:
	static uint32_t Find(const std::map<uint32_t, uint32_t>& map, uint32_t offset) {
		const auto found = map.find(offset);
		return found != map.end() ? found->second : 0u;
	}
	std::map<uint32_t, uint32_t> m_context;
	std::map<uint32_t, uint32_t> m_shader;
};

ShaderParams PrepareCompute(const Shader& shader, const Registers& registers, uint64_t code,
                            ShaderComputeInputInfo& info) {
	HW::ComputeShaderInfo regs;
	auto&                 cs = regs.cs_regs;
	const auto            r1 = registers.Stage(Pm4::COMPUTE_PGM_RSRC1);
	const auto            r2 = registers.Stage(Pm4::COMPUTE_PGM_RSRC2);
	cs.data_addr      = code;
	cs.num_thread_x   = registers.Stage(Pm4::COMPUTE_NUM_THREAD_X);
	cs.num_thread_y   = registers.Stage(Pm4::COMPUTE_NUM_THREAD_Y);
	cs.num_thread_z   = registers.Stage(Pm4::COMPUTE_NUM_THREAD_Z);
	cs.float_mode     = KYTY_PM4_GET(r1, COMPUTE_PGM_RSRC1, FLOAT_MODE);
	cs.scratch_en     = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, SCRATCH_EN) != 0;
	cs.user_sgpr      = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, USER_SGPR);
	cs.tgid_x_en      = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, TGID_X_EN) != 0;
	cs.tgid_y_en      = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, TGID_Y_EN) != 0;
	cs.tgid_z_en      = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, TGID_Z_EN) != 0;
	cs.tg_size_en     = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, TG_SIZE_EN) != 0;
	cs.tidig_comp_cnt = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, TIDIG_COMP_CNT);
	cs.lds_size       = KYTY_PM4_GET(r2, COMPUTE_PGM_RSRC2, LDS_SIZE);
	if (shader.specials != nullptr) {
		cs.wave_size = Pm4::ComputeWaveSize(shader.specials->dispatch_modifier);
	}
	info.host_subgroup_size = g_graphics->SupportsComputeWave64() ? 64u : 32u;
	const auto params       = PrepareProgram(regs, info);
	info.lds_storage        = info.lds_size_dwords * 4u >
	                   g_graphics->GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	return params;
}

ShaderParams PreparePixel(const Shader& shader, const Registers& registers, uint64_t code,
                          std::span<const uint32_t> inputs, ShaderPixelInputInfo& info) {
	HW::PixelShaderInfo regs;
	const auto          r2 = registers.Stage(Pm4::SPI_SHADER_PGM_RSRC2_PS);
	regs.ps_regs.data_addr        = code;
	regs.ps_regs.rsrc1.float_mode = KYTY_PM4_GET(registers.Stage(Pm4::SPI_SHADER_PGM_RSRC1_PS),
	                                             SPI_SHADER_PGM_RSRC1_PS, FLOAT_MODE);
	regs.ps_regs.rsrc2.user_sgpr =
	    KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_PS, USER_SGPR) +
	    (KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_PS, USER_SGPR_MSB) << 5u);
	regs.ps_regs.rsrc2.extra_lds_size =
	    KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_PS, EXTRA_LDS_SIZE);
	EXIT_NOT_IMPLEMENTED(regs.ps_regs.rsrc2.user_sgpr > HW::UserSgprInfo::SGPRS_MAX);

	HW::ShaderRegisters sh;
	const auto          formats = registers.Context(Pm4::SPI_SHADER_COL_FORMAT);
	for (uint32_t i = 0; i < 8u; i++) {
		sh.target_output_mode[i] = (formats >> (i * 4u)) & 0xfu;
	}
	sh.ps_input_ena   = registers.Context(Pm4::SPI_PS_INPUT_ENA);
	sh.ps_input_addr  = registers.Context(Pm4::SPI_PS_INPUT_ADDR);
	sh.ps_in_control  = registers.Context(Pm4::SPI_PS_IN_CONTROL);
	sh.baryc_cntl     = registers.Context(Pm4::SPI_BARYC_CNTL);
	sh.m_cbShaderMask = registers.Context(Pm4::CB_SHADER_MASK);
	const auto value = registers.Context(Pm4::DB_SHADER_CONTROL);
	auto&      db    = sh.db_shader_control;
	db.shader_stencil_test_export_enable = (value & 0x2u) != 0;
	db.shader_stencil_op_export_enable   = (value & 0x4u) != 0;
	db.shader_z_behavior         = KYTY_PM4_GET(value, DB_SHADER_CONTROL, Z_ORDER);
	db.shader_kill_enable        = KYTY_PM4_GET(value, DB_SHADER_CONTROL, KILL_ENABLE) != 0;
	db.shader_z_export_enable    = KYTY_PM4_GET(value, DB_SHADER_CONTROL, Z_EXPORT_ENABLE) != 0;
	db.shader_mask_export_enable = KYTY_PM4_GET(value, DB_SHADER_CONTROL, MASK_EXPORT_ENABLE) != 0;
	db.shader_dual_export_enable = KYTY_PM4_GET(value, DB_SHADER_CONTROL, DUAL_EXPORT_ENABLE) != 0;
	db.shader_execute_on_noop    = KYTY_PM4_GET(value, DB_SHADER_CONTROL, EXEC_ON_NOOP) != 0;
	db.alpha_to_mask_disable =
	    KYTY_PM4_GET(value, DB_SHADER_CONTROL, ALPHA_TO_MASK_DISABLE) != 0;
	db.depth_before_shader = KYTY_PM4_GET(value, DB_SHADER_CONTROL, DEPTH_BEFORE_SHADER) != 0;
	for (uint32_t i = 0; i < 32u; i++) {
		sh.ps_interpolator_settings[i] = i < inputs.size() ? inputs[i] : i;
	}
	const std::array<Prospero::ColorComponentMapping, 8> mapping {};
	return PrepareProgram(regs, sh, mapping, info);
}

ShaderParams PrepareVertex(const Shader& shader, const Registers& registers, uint64_t code,
                           ShaderVertexInputInfo& info) {
	HW::VertexShaderInfo regs;
	const auto           r1 = registers.Stage(Pm4::SPI_SHADER_PGM_RSRC1_GS);
	const auto           r2 = registers.Stage(Pm4::SPI_SHADER_PGM_RSRC2_GS);
	auto&                gs = regs.gs_regs;
	regs.es_regs.data_addr           = code;
	gs.rsrc1.float_mode              = KYTY_PM4_GET(r1, SPI_SHADER_PGM_RSRC1_GS, FLOAT_MODE);
	gs.rsrc1.gs_vgpr_component_count = KYTY_PM4_GET(r1, SPI_SHADER_PGM_RSRC1_GS, GS_VGPR_COMP_CNT);
	gs.rsrc2.user_sgpr = KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_GS, USER_SGPR) +
	                     (KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_GS, USER_SGPR_MSB) << 5u);
	gs.rsrc2.es_vgpr_component_count = KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_GS, ES_VGPR_COMP_CNT);
	gs.rsrc2.lds_size                = KYTY_PM4_GET(r2, SPI_SHADER_PGM_RSRC2_GS, LDS_SIZE);
	EXIT_NOT_IMPLEMENTED(gs.rsrc2.user_sgpr > HW::UserSgprInfo::SGPRS_MAX);

	// Every attribute reads its own buffer of four floats.
	std::array<uint32_t, 256> attributes {};
	std::array<uint32_t, 128> buffers {};
	for (uint32_t i = 0; i < 32u; i++) {
		buffers[i * 4u]      = i << 20u;
		buffers[i * 4u + 1u] = 1u | (16u << 16u);
		buffers[i * 4u + 2u] = 1024u;
		buffers[i * 4u + 3u] = (GuessFormat << 12u) | DstSel(4, 5, 6, 7);
	}
	for (uint32_t i = 0; i < shader.num_input_semantics; i++) {
		attributes[shader.input_semantics[i].semantic] = (i & 31u) | ((GuessFormat << 2u | 3u) << 5u);
	}
	const ShaderMappedData data {.user_data           = shader.user_data,
	                             .input_semantics     = shader.input_semantics,
	                             .num_input_semantics = shader.num_input_semantics};
	ShaderVertexMetadata   metadata;
	if (ShaderReadVertexMetadata(data, HW::UserSgprInfo::SGPRS_MAX, metadata) == nullptr) {
		const auto point = [&](int reg, const uint32_t* table) {
			if (reg < 0 || reg + 1 >= HW::UserSgprInfo::SGPRS_MAX) return;
			const auto address = reinterpret_cast<uint64_t>(table);
			regs.gs_user_sgpr.value[reg]     = static_cast<uint32_t>(address);
			regs.gs_user_sgpr.value[reg + 1] = static_cast<uint32_t>(address >> 32u);
		};
		point(metadata.vertex_buffer_reg, buffers.data());
		point(metadata.vertex_attrib_reg, attributes.data());
	}
	const auto context = std::make_unique<HW::Context>();
	const auto config  = std::make_unique<HW::UserConfig>();
	context->SetClVsOutCntl(registers.Context(Pm4::PA_CL_VS_OUT_CNTL));
	if (shader.specials != nullptr) {
		context->SetShaderStages(shader.specials->vgt_shader_stages_en.value);
	}
	return PrepareProgram(regs, *context, *config, info);
}

// What a null or plain resource gives (MaterializeResources).
IR::ResourceSpecialization GuessSpecialization(const IR::ResourcePlan& plan) {
	IR::ResourceSpecialization guess;
	guess.buffers.assign(plan.info.buffers.size(), {}); // Learned, unlike the rest.
	for (const auto& image: plan.info.images) {
		guess.images.push_back({.numeric_class = image.atomic ? Prospero::TextureNumericClass::Uint
		                                                      : Prospero::TextureNumericClass::Float,
		                        .dimension     = image.dimension,
		                        .cube          = image.cube});
	}
	guess.samplers.assign(plan.info.samplers.size(), {});
	return guess;
}

bool ReadsIndirectly(const IR::ResourcePlan& plan) {
	const auto indirect = [&](const auto& resources) {
		return std::ranges::any_of(resources, [&](const auto& resource) {
			return resource.source < plan.descriptor_sources.size() &&
			       plan.descriptor_sources[resource.source].indirect_descriptor.has_value();
		});
	};
	return indirect(plan.info.buffers) || indirect(plan.info.images) || indirect(plan.info.samplers);
}

// A version of a shader the game has used: what the draws decided. Kept in a text file per game,
// which outlives the shader store, because these are what the guesses are learned from.
struct Version {
	ShaderType                                      stage           = ShaderType::Unknown;
	uint64_t                                        hash            = 0;
	uint32_t                                        user_data_count = 0;
	std::vector<uint32_t>                           state;
	std::vector<IR::ResourceSpecialization::Buffer> buffers;
	bool     plain = true; // Every image and sampler as GuessSpecialization has it.
	uint64_t code  = 0;    // XXH3 of the SPIR-V; 0 if unknown.

	[[nodiscard]] std::string Line() const {
		auto text = fmt::format("{} {:x} {} {} {}", static_cast<uint32_t>(stage), hash,
		                        user_data_count, plain ? 1 : 0, state.size());
		for (const auto word: state) text += fmt::format(" {:x}", word);
		text += fmt::format(" {}", buffers.size());
		for (const auto& b: buffers) {
			text += fmt::format(" {:x} {:x} {:x} {} {} {:x} {:x} {:x}", b.packed_stride,
			                    static_cast<uint32_t>(b.descriptor_format), b.descriptor_swizzle,
			                    b.zero_stride_oob ? 1 : 0, b.scalar_empty ? 1 : 0, b.indirect_root,
			                    b.indirect_mapping_offset, b.indirect_search_iterations);
		}
		return text;
	}
	static std::optional<Version> Parse(const std::string& line) {
		Version            version;
		std::istringstream in(line);
		uint32_t           stage = 0, plain = 0, count = 0;
		in >> stage >> std::hex >> version.hash >> std::dec >> version.user_data_count >> plain >>
		    count;
		if (!in || count > 256u) return std::nullopt;
		version.stage = static_cast<ShaderType>(stage);
		version.plain = plain != 0;
		version.state.resize(count);
		for (auto& word: version.state) in >> std::hex >> word;
		in >> std::dec >> count;
		if (!in || count > 256u) return std::nullopt;
		version.buffers.resize(count);
		for (auto& b: version.buffers) {
			uint32_t format = 0, zero = 0, empty = 0;
			in >> std::hex >> b.packed_stride >> format >> b.descriptor_swizzle >> zero >> empty >>
			    b.indirect_root >> b.indirect_mapping_offset >> b.indirect_search_iterations;
			b.descriptor_format = static_cast<Prospero::BufferFormat>(format);
			b.zero_stride_oob   = zero != 0;
			b.scalar_empty      = empty != 0;
		}
		if (!in) return std::nullopt;
		return version;
	}
};

using Lines = std::map<std::string, Version>; // By their text, so none is there twice.

Lines ReadVersions(const std::filesystem::path& path) {
	Lines         result;
	std::ifstream file(path);
	for (std::string line; std::getline(file, line);) {
		if (auto version = Version::Parse(line)) {
			auto text = version->Line();
			result.emplace(std::move(text), std::move(*version));
		}
	}
	return result;
}

template <typename Map> std::vector<typename Map::key_type> Top(const Map& counts, size_t most) {
	std::vector<std::pair<uint32_t, const typename Map::key_type*>> sorted;
	for (const auto& [value, count]: counts) sorted.emplace_back(count, &value);
	std::ranges::stable_sort(sorted, [](const auto& a, const auto& b) { return a.first > b.first; });
	std::vector<typename Map::key_type> result;
	for (size_t i = 0; i < std::min(most, sorted.size()); i++) result.push_back(*sorted[i].second);
	return result;
}

// Predicts one value per slot from what is known of the slots: the lists that shaders with the
// same slots had, then lists of the values most common for each slot.
class Learner {
public:
	using Values   = std::vector<uint64_t>;
	using Features = std::vector<uint32_t>;

	// What a slot with this feature has when nothing better is known.
	void Seed(uint32_t feature, uint64_t value) { m_any[feature][value]++; }
	void Learn(const Features& features, const Values& values, uint32_t weight) {
		m_whole[features][values] += weight;
		for (uint32_t i = 0; i < features.size(); i++) {
			m_slot[{features[i], i, static_cast<uint32_t>(features.size())}][values[i]] += weight;
			m_any[features[i]][values[i]] += weight;
		}
	}
	[[nodiscard]] std::vector<Values> Guess(const Features& features, size_t most) const {
		std::vector<Values> result;
		if (const auto whole = m_whole.find(features); whole != m_whole.end()) {
			result = Top(whole->second, most);
		}
		const auto add = [&](const Values& values) {
			if (result.size() < most && std::ranges::find(result, values) == result.end()) {
				result.push_back(values);
			}
		};
		std::vector<Values> slots;
		Values              first;
		for (uint32_t i = 0; i < features.size(); i++) {
			Values values;
			if (const auto slot = m_slot.find({features[i], i, static_cast<uint32_t>(features.size())});
			    slot != m_slot.end()) {
				values = Top(slot->second, most);
			} else if (const auto any = m_any.find(features[i]); any != m_any.end()) {
				values = Top(any->second, most);
			}
			if (values.empty()) values.push_back(0);
			first.push_back(values.front());
			slots.push_back(std::move(values));
		}
		add(first);
		for (size_t rank = 1; rank < most; rank++) {
			for (size_t i = 0; i < slots.size(); i++) {
				if (rank >= slots[i].size()) continue;
				auto values = first;
				values[i]   = slots[i][rank];
				add(values);
			}
		}
		return result;
	}

private:
	std::map<Features, std::map<Values, uint32_t>>                   m_whole;
	std::map<std::array<uint32_t, 3>, std::map<uint64_t, uint32_t>> m_slot;
	std::map<uint32_t, std::map<uint64_t, uint32_t>>                 m_any;
};

uint64_t PackBuffer(const IR::ResourceSpecialization::Buffer& buffer) {
	return buffer.packed_stride | (uint64_t {static_cast<uint32_t>(buffer.descriptor_format)} << 32u) |
	       (uint64_t {buffer.descriptor_swizzle} << 41u) |
	       (uint64_t {buffer.zero_stride_oob} << 53u) | (uint64_t {buffer.scalar_empty} << 54u);
}

IR::ResourceSpecialization::Buffer UnpackBuffer(uint64_t value) {
	IR::ResourceSpecialization::Buffer buffer;
	buffer.packed_stride      = static_cast<uint32_t>(value);
	buffer.descriptor_format  = static_cast<Prospero::BufferFormat>((value >> 32u) & 0x1ffu);
	buffer.descriptor_swizzle = static_cast<uint32_t>(value >> 41u) & 0xfffu;
	buffer.zero_stride_oob    = ((value >> 53u) & 1u) != 0;
	buffer.scalar_empty       = ((value >> 54u) & 1u) != 0;
	return buffer;
}

constexpr uint32_t AttributeFeature = 0x100; // | registers the shader loads.
constexpr uint32_t BufferFeature    = 0x200; // | 1 if it is read through its format.
// Where the static key holds what a guess decides (BuildStageStaticKey).
constexpr size_t StateIndirect   = 9;  // Vertex: where an indirect draw has its offsets.
constexpr size_t StateAttributes = 12; // Vertex: registers, attribute, format class and swizzle.
constexpr size_t StateModes      = 26; // Pixel: output modes,
constexpr size_t StateTargets    = 34; // integer and packed targets,
constexpr size_t StateClamp      = 35; // targets without a sign,
constexpr size_t StateExports    = 44; // exported targets,
constexpr size_t StateInputs     = 47; // interpolants.

// Only a plain vertex shader has its attributes at StateAttributes.
uint32_t AttributeCount(std::span<const uint32_t> state) {
	return state.size() > StateAttributes && state[10] == 0 && state[11] == 0 &&
	               state.size() == StateAttributes + size_t {state[3]} * 3u
	           ? state[3]
	           : 0u;
}

// The buffer format that vertex fetch code treats as `type_class` (BuildStageStaticKey).
uint32_t AttributeFormat(uint32_t type_class) {
	static const auto formats = [] {
		std::map<uint32_t, uint32_t> result;
		for (uint32_t format = 1; format < 128u; format++) {
			ShaderVertexInputInfo info;
			std::vector<uint32_t> state;
			info.resources_num          = 1;
			info.resources[0].fields[3] = format << 12u;
			BuildStageStaticKey(info, state);
			result.emplace(state.back() >> 12u, format);
		}
		return result;
	}();
	const auto found = formats.find(type_class);
	return found != formats.end() ? found->second : GuessFormat;
}

using Words = std::vector<uint32_t>;

// What draws decide, learned from every version known. Formats and layouts are habits of an engine
// more than of a game, so the other games' versions count too.
class Knowledge {
public:
	Knowledge() {
		constexpr auto pack = [](uint32_t stride, uint32_t format, uint32_t swizzle) {
			IR::ResourceSpecialization::Buffer buffer;
			buffer.packed_stride      = stride;
			buffer.descriptor_format  = static_cast<Prospero::BufferFormat>(format);
			buffer.descriptor_swizzle = swizzle;
			return PackBuffer(buffer);
		};
		for (auto* learner: {&m_vertex, &m_pixel, &m_compute}) {
			learner->Seed(BufferFeature, pack(16, 0, DstSel(4, 5, 6, 7)));
			learner->Seed(BufferFeature | 1u, pack(4, 22, DstSel(4, 0, 0, 1)));
		}
		m_vertex.Seed(AttributeFeature | 1u, 0x9204u);
		m_vertex.Seed(AttributeFeature | 2u, 0x3a22cu);
		m_vertex.Seed(AttributeFeature | 3u, 0x3cfacu);
		m_vertex.Seed(AttributeFeature | 4u, 0x3cfacu);
	}

	void Learn(const Version& version, uint32_t weight, const Words* inputs) {
		if (version.stage == ShaderType::Pixel) {
			if (version.state.size() < StateInputs) return;
			m_targets[TargetFeatures(version.state)]
			         [{version.state[StateTargets], version.state[StateClamp]}] += weight;
			if (inputs != nullptr && inputs->size() == version.state.size() - StateInputs) {
				m_inputs[*inputs][Words(version.state.begin() + StateInputs, version.state.end())] +=
				    weight;
			}
		}
		Learner::Features features;
		Learner::Values   values;
		for (uint32_t i = 0; i < AttributeWords(version); i++) {
			const auto* word = &version.state[StateAttributes + size_t {i} * 3u];
			features.push_back(AttributeFeature | word[0]);
			values.push_back(word[2]);
		}
		for (const auto& buffer: version.buffers) {
			if (buffer.indirect_root != IR::BufferResource::NoIndirectBuffer) return;
			// A slot the draw left empty has no format whatever its shader reads. Nearly all of them
			// are read through one, and as plain ones they would teach that plain buffers are empty.
			features.push_back(BufferFeature |
			                   (static_cast<uint32_t>(buffer.descriptor_format) != 0 ||
			                    buffer.scalar_empty));
			values.push_back(PackBuffer(buffer));
		}
		Stage(version.stage).Learn(features, values, weight);
	}
	// The list of semantics and parameters a vertex shader writes.
	void AddOutputs(const Words& outputs) { m_outputs[outputs]++; }

	[[nodiscard]] const Learner& Resources(ShaderType stage) const {
		return stage == ShaderType::Vertex  ? m_vertex
		       : stage == ShaderType::Pixel ? m_pixel
		                                    : m_compute;
	}
	[[nodiscard]] std::vector<std::pair<uint32_t, uint32_t>> Targets(const Words& state) const {
		std::vector<std::pair<uint32_t, uint32_t>> result;
		if (const auto known = m_targets.find(TargetFeatures(state)); known != m_targets.end()) {
			result = Top(known->second, 2);
		}
		// A scene colour target often has no sign or alpha.
		for (const std::pair<uint32_t, uint32_t> value: {std::pair {0u, 1u}, std::pair {0u, 0u}}) {
			if ((state[StateExports] & 1u) == 0 && value.second != 0) continue;
			if (result.size() < 2u && std::ranges::find(result, value) == result.end()) {
				result.push_back(value);
			}
		}
		return result;
	}
	// The interpolant registers for a pixel shader that reads `inputs`, from vertex shaders that
	// write all of them.
	[[nodiscard]] std::vector<Words> Inputs(const Words& inputs) const {
		constexpr size_t   Most = 2;
		std::vector<Words> result;
		if (const auto known = m_inputs.find(inputs); known != m_inputs.end()) {
			result = Top(known->second, Most);
		}
		std::map<Words, uint32_t> counts;
		Words                     value(inputs.size());
		for (const auto& [outputs, count]: m_outputs) {
			bool all = true;
			for (size_t i = 0; i < inputs.size() && all; i++) {
				const auto output = std::ranges::find_if(
				    outputs, [&](uint32_t word) { return ((word ^ inputs[i]) & 0xffu) == 0; });
				all = output != outputs.end();
				if (all) value[i] = InterpolantValue(inputs[i], &*output);
			}
			if (all) counts[value] += count;
		}
		for (auto& values: Top(counts, Most)) {
			if (result.size() < Most && std::ranges::find(result, values) == result.end()) {
				result.push_back(std::move(values));
			}
		}
		if (result.empty()) {
			for (size_t i = 0; i < inputs.size(); i++) value[i] = InterpolantValue(inputs[i], nullptr);
			result.push_back(value);
		}
		return result;
	}

private:
	static uint32_t AttributeWords(const Version& version) {
		return version.stage == ShaderType::Vertex ? AttributeCount(version.state) : 0u;
	}
	static Words TargetFeatures(const Words& state) {
		Words result(state.begin() + StateModes, state.begin() + StateTargets);
		result.push_back(state[StateExports]);
		return result;
	}
	Learner& Stage(ShaderType stage) { return const_cast<Learner&>(Resources(stage)); }

	Learner m_vertex;
	Learner m_pixel;
	Learner m_compute;
	std::map<Words, std::map<std::pair<uint32_t, uint32_t>, uint32_t>> m_targets;
	std::map<Words, std::map<Words, uint32_t>>                         m_inputs;
	std::map<Words, uint32_t>                                          m_outputs;
};

// A shader with everything its translation needs.
struct Input {
	ShaderType                       stage = ShaderType::Unknown;
	ShaderParams                     params;
	ShaderVertexInputInfo            vertex {};
	ShaderPixelInputInfo             pixel {};
	ShaderComputeInputInfo           compute {};
	ShaderRecompiler::CompileOptions options;
	IR::PushData::Window             window;

	Input()                        = default;
	Input(const Input&)            = delete;
	Input& operator=(const Input&) = delete;

	[[nodiscard]] Words State() const {
		Words state;
		if (stage == ShaderType::Vertex) {
			BuildStageStaticKey(vertex, state);
		} else if (stage == ShaderType::Pixel) {
			BuildStageStaticKey(pixel, state);
		} else {
			BuildStageStaticKey(compute, state);
		}
		return state;
	}
};

// One guess at what a draw decides.
struct Guess {
	Learner::Values               resources; // Attributes, then buffers.
	uint32_t                      attributes = 0;
	std::pair<uint32_t, uint32_t> targets {};
	Words                         inputs;
	const Version*                known = nullptr; // Not a guess: a draw used this.
};

class Preparer {
public:
	Preparer(std::vector<ShaderFiles::Binary> binaries, const std::string& title_id)
	    : m_binaries(std::move(binaries)), m_results(m_binaries.size()),
	      m_report(Folder / (title_id + ".prepare.txt")), m_cache_path(PreparedCachePath(title_id)),
	      m_versions_path(Folder / (title_id + ".versions.txt")), m_profile(SpirvProfile(*g_graphics)),
	      m_halves(g_graphics->pipeline_library_enabled &&
	               g_graphics->pipeline_library_fast_linking) {
		// Starting again after an interrupted run finds what that run built.
		std::string problem;
		const auto  bytes = Common::File::IsFileExisting(m_cache_path)
		                        ? ReadDriverCacheFile(*g_graphics, m_cache_path, problem)
		                        : std::vector<uint8_t> {};
		vk::PipelineCacheCreateInfo create {};
		create.initialDataSize = bytes.size();
		create.pInitialData    = bytes.data();
		RequireVulkanSuccess(g_graphics->device.createPipelineCache(&create, nullptr, &m_cache),
		                     "create the preparation's pipeline cache");
	}
	~Preparer() { g_graphics->device.destroyPipelineCache(m_cache, nullptr); }
	KYTY_CLASS_NO_COPY(Preparer);

	// False when a worker never came back, so this process should not go on.
	bool Run(const ShaderFiles::Stats& stats, double scan_seconds) {
		Describe(stats, scan_seconds);
		m_threads = EnvNumber("KYTY_PREPARE_THREADS");
		if (m_threads == 0) m_threads = static_cast<uint32_t>(Common::ParallelThreads());
		LearnVersions();

		std::vector<size_t> alone;
		std::vector<size_t> together;
		ReadJournal(Distinct(), alone, together);
		m_total          = alone.size() + together.size();
		const auto start = Clock::now();
		if (!alone.empty()) {
			Say(fmt::format("Preparing {} shaders an earlier run did not finish, one at a time.\n",
			                alone.size()));
			Work(alone, 1);
		}
		Work(together, m_threads);
		m_wall_seconds = SecondsSince(start);
		m_journal.close();
		SaveCache();
		std::error_code ignored;
		std::filesystem::remove(JournalPath(), ignored);

		std::scoped_lock lock(m_mutex); // A worker given up on may still come back.
		Summarize();
		Compare();
		Write();
		return m_abandoned == 0;
	}

private:
	struct Slot {
		std::atomic<size_t>  index = SIZE_MAX;
		std::atomic<int64_t> since = 0;
		bool                 abandoned = false; // m_mutex.
	};
	struct Job {
		std::vector<size_t> items;
		std::atomic<size_t> next = 0;
		std::atomic<size_t> done = 0;
	};

	std::vector<ShaderFiles::Binary> m_binaries;
	std::vector<Result>              m_results;
	std::filesystem::path            m_report;
	std::filesystem::path            m_cache_path;
	std::filesystem::path            m_versions_path;
	ShaderRecompiler::Spirv::Profile m_profile;
	bool                             m_halves;
	Knowledge                        m_knowledge;
	Lines                            m_versions;
	std::unordered_map<uint64_t, std::vector<const Version*>> m_known; // By shader, plain ones.
	vk::PipelineCache                m_cache        = nullptr;
	uint32_t                         m_threads      = 1;
	uint32_t                         m_abandoned    = 0;
	size_t                           m_total        = 0;
	size_t                           m_finished     = 0;
	size_t                           m_cache_bytes  = 0;
	double                           m_wall_seconds = 0;
	std::mutex                       m_mutex; // What follows, and the results.
	std::map<std::string, Failure>   m_failures;
	std::ofstream                    m_journal;
	std::string                      m_text;

	void Say(const std::string& text) {
		m_text += text;
		Log::WriteToConsoleAndLog(text);
	}
	[[nodiscard]] std::filesystem::path JournalPath() const {
		auto path = m_report;
		return path.replace_extension(".journal");
	}
	[[nodiscard]] uint64_t Key(size_t index) const {
		const uint64_t both[] = {m_binaries[index].code_hash, m_binaries[index].settings_hash};
		return XXH3_64bits(both, sizeof(both));
	}
	[[nodiscard]] static bool HeldOut(uint64_t hash) {
		static const bool on = EnvNumber("KYTY_PREPARE_HOLDOUT") != 0;
		return on && hash % 5u == 0;
	}

	void Describe(const ShaderFiles::Stats& stats, double seconds) {
		Say(fmt::format("Shader files read in {:.1f} s: {} libraries, {} entries ({} without a "
		                "shader), {} binaries ({} rejected), {:.0f} MB packed\n"
		                "Different programs: {}; with different settings: {}, {:.0f} MB\n",
		                seconds, stats.libraries, stats.entries, stats.bad_entries, stats.binaries,
		                stats.bad_headers, stats.packed_bytes / 1048576.0, stats.unique_code,
		                m_binaries.size(), stats.unique_bytes / 1048576.0));
		for (const auto& note: stats.notes) {
			Say("  " + note + "\n");
		}
		if (!m_halves) {
			Say("The card cannot join pipeline halves fast: only compute shaders are prepared.\n");
		}
	}

	static Words Semantics(const ShaderSemantic* semantics, uint32_t count) {
		Words result;
		for (uint32_t i = 0; i < count; i++) result.push_back(SemanticWord(semantics[i]));
		return result;
	}

	// The versions of this game from its file and from the shader store, and those of other games.
	void LearnVersions() {
		m_versions = ReadVersions(m_versions_path);
		if (g_source.used) {
			g_source.used([&](ShaderType stage, uint64_t hash, uint32_t user_data_count,
			                  std::span<const uint32_t> state, const ShaderModule& module) {
				Version     version {.stage           = stage,
				                     .hash            = hash,
				                     .user_data_count = user_data_count,
				                     .state           = {state.begin(), state.end()},
				                     .buffers         = module.specialization.buffers};
				const auto& given = module.specialization;
				version.plain     = std::ranges::all_of(given.images, [](const auto& image) {
                    IR::ResourceSpecialization::Image plain;
                    plain.numeric_class = image.numeric_class;
                    plain.dimension     = image.dimension;
                    plain.cube          = image.cube;
                    return image == plain;
                }) && std::ranges::all_of(given.samplers, [](const auto& sampler) {
                    return sampler == IR::ResourceSpecialization::Sampler {};
                });
				if (module.spirv != nullptr) {
					version.code = XXH3_64bits(module.spirv->data(), module.spirv->size() * 4u);
				}
				m_versions.insert_or_assign(version.Line(), version);
			});
		}
		{
			std::ofstream file(m_versions_path);
			for (const auto& line: m_versions | std::views::keys) file << line << '\n';
		}
		for (const auto& version: m_versions | std::views::values) {
			if (version.plain && !HeldOut(version.hash)) m_known[version.hash].push_back(&version);
		}

		std::unordered_map<uint64_t, size_t> by_code;
		for (size_t i = 0; i < m_binaries.size(); i++) {
			const auto& binary = m_binaries[i];
			by_code.emplace(binary.code_hash, i);
			if (binary.Type() == Prospero::ShaderBinaryType::kGs) {
				const auto& shader = binary.Header();
				m_knowledge.AddOutputs(Semantics(shader.output_semantics,
				                                 shader.num_output_semantics));
			}
		}
		const auto learn = [&](const Lines& versions, uint32_t weight) {
			for (const auto& version: versions | std::views::values) {
				if (HeldOut(version.hash)) continue;
				std::optional<Words> inputs;
				if (const auto found = by_code.find(version.hash);
				    found != by_code.end() && version.stage == ShaderType::Pixel) {
					const auto& shader = m_binaries[found->second].Header();
					inputs = Semantics(shader.input_semantics, shader.num_input_semantics);
				}
				m_knowledge.Learn(version, weight, inputs ? &*inputs : nullptr);
			}
		};
		learn(m_versions, 8);
		size_t          others = 0;
		std::error_code error;
		for (const auto& entry: std::filesystem::directory_iterator(Folder, error)) {
			const auto name = Common::PathToString(entry.path().filename());
			if (!name.ends_with(".versions.txt") || entry.path().filename() == m_versions_path.filename()) {
				continue;
			}
			const auto versions = ReadVersions(entry.path());
			others += versions.size();
			learn(versions, 1);
		}
		Say(fmt::format("Learned from {} shader versions this game has used and {} of other games\n",
		                m_versions.size(), others));
	}

	// Many binaries differ only in settings no translation sees: one of each kind.
	std::vector<size_t> Distinct() {
		std::vector<uint64_t> keys(m_binaries.size());
		Common::ParallelFor(m_binaries.size(), [&](size_t i) {
			const auto& binary = m_binaries[i];
			auto&       result = m_results[i];
			switch (binary.Type()) {
				case Prospero::ShaderBinaryType::kCs: result.stage = ShaderType::Compute; break;
				case Prospero::ShaderBinaryType::kPs: result.stage = ShaderType::Pixel; break;
				case Prospero::ShaderBinaryType::kGs: result.stage = ShaderType::Vertex; break;
				case Prospero::ShaderBinaryType::kFs: result.status = Status::RayTracing; return;
				default: result.status = Status::DrawState; return;
			}
			if (!m_halves && result.stage != ShaderType::Compute) {
				result.status = Status::NoHalves;
				return;
			}
			std::string message;
			bool        plain = false;
			if (!Recoverable(
			        [&] {
				        Input input;
				        plain = SetUp(i, input, nullptr);
				        if (!plain) return;
				        auto words = input.State();
				        words.push_back(input.params.user_data_count);
				        if (input.stage == ShaderType::Pixel) {
					        const auto& shader = binary.Header();
					        const auto  inputs =
					            Semantics(shader.input_semantics, shader.num_input_semantics);
					        words.insert(words.end(), inputs.begin(), inputs.end());
				        }
				        const uint64_t both[] = {binary.code_hash,
				                                 XXH3_64bits(words.data(), words.size() * 4u)};
				        keys[i] = XXH3_64bits(both, sizeof(both));
			        },
			        message)) {
				result.status = Status::TranslateFailed;
				CountFailure(message, binary.code_hash);
			} else if (!plain) {
				result.status = Status::DrawState;
			}
		});
		std::vector<size_t>                  items;
		std::unordered_map<uint64_t, size_t> seen;
		for (size_t i = 0; i < keys.size(); i++) {
			if (m_results[i].status != Status::NotRun) continue;
			if (seen.emplace(keys[i], i).second) {
				items.push_back(i);
			} else {
				m_results[i].status = Status::Same;
			}
		}
		// The largest programs of a library follow each other; spread them over the run, so the
		// percentage on screen tells the time.
		std::ranges::sort(items, {}, [&](size_t i) { return keys[i]; });
		return items;
	}

	// The journal lists each shader when it starts and when it ends. After a crash, those that did
	// not end run alone; one that ends a run alone is left out from then on.
	void ReadJournal(const std::vector<size_t>& items, std::vector<size_t>& alone,
	                 std::vector<size_t>& together) {
		std::set<uint64_t> unfinished;
		std::set<uint64_t> crashed;
		{
			std::ifstream         file(JournalPath());
			std::string           kind;
			uint64_t              key = 0;
			std::vector<uint64_t> open;
			const auto            end_run = [&] {
                if (open.size() == 1) crashed.insert(open.front());
                unfinished.insert(open.begin(), open.end());
                open.clear();
			};
			while (file >> kind >> std::hex >> key) {
				if (kind == "run") {
					end_run();
				} else if (kind == "begin") {
					open.push_back(key);
				} else {
					std::erase(open, key);
				}
			}
			end_run();
		}
		m_journal.open(JournalPath(), std::ios::app);
		m_journal << "run 0" << std::endl;
		const auto step = std::max(1u, EnvNumber("KYTY_PREPARE_SHADERS"));
		for (size_t i = 0; i < items.size(); i++) {
			const auto key = Key(items[i]);
			if (crashed.contains(key)) {
				m_results[items[i]].status = Status::CrashedBefore;
				CountFailure("ended an earlier run", m_binaries[items[i]].code_hash);
			} else if (unfinished.contains(key)) {
				alone.push_back(items[i]);
			} else if (i % step == 0) {
				together.push_back(items[i]);
			}
		}
	}
	void CountFailure(std::string_view message, uint64_t hash) {
		std::scoped_lock lock(m_mutex);
		auto&            failure = m_failures[GroupName(message)];
		if (failure.count++ == 0) failure.sample = hash;
	}

	static int64_t Now() {
		return std::chrono::duration_cast<std::chrono::milliseconds>(
		           Clock::now().time_since_epoch())
		    .count();
	}

	// Threads are detached, so one that never returns can be left behind; they only touch the
	// shaders, the results under the lock, and what they own.
	std::shared_ptr<Slot> StartWorker(std::shared_ptr<Job> job) {
		auto slot = std::make_shared<Slot>();
		std::thread([this, slot, job = std::move(job)] {
			for (auto i = job->next++; i < job->items.size(); i = job->next++) {
				const auto index = job->items[i];
				slot->since      = Now();
				slot->index      = index;
				{
					std::scoped_lock lock(m_mutex);
					m_journal << "begin " << std::hex << Key(index) << std::endl;
				}
				auto        result = m_results[index];
				std::string message;
				if (!Recoverable([&] { result.status = Prepare(index, result); }, message)) {
					result.status =
					    result.driver_us != 0 ? Status::DriverFailed : Status::TranslateFailed;
				}
				{
					std::scoped_lock lock(m_mutex);
					if (slot->abandoned) return;
					m_results[index] = std::move(result);
					m_journal << "end " << std::hex << Key(index) << std::endl;
					slot->index = SIZE_MAX;
				}
				if (!message.empty()) CountFailure(message, m_binaries[index].code_hash);
				job->done++;
			}
		}).detach();
		return slot;
	}

	void Work(const std::vector<size_t>& items, uint32_t threads) {
		if (items.empty()) return;
		const auto job = std::make_shared<Job>();
		job->items     = items;
		std::vector<std::shared_ptr<Slot>> slots;
		for (uint32_t t = 0; t < threads; t++) slots.push_back(StartWorker(job));
		const auto start = Clock::now();
		auto       said  = start;
		auto       saved = start;
		while (job->done < items.size()) {
			std::this_thread::sleep_for(std::chrono::milliseconds {100});
			SetShaderProgress(m_finished + job->done, m_total);
			for (auto& slot: slots) {
				if (Now() - slot->since.load() > std::chrono::milliseconds {StallTimeout}.count() &&
				    slot->index.load() != SIZE_MAX && GiveUp(*slot)) {
					job->done++;
					slot = StartWorker(job);
				}
			}
			if (Clock::now() - saved > SaveInterval) {
				SaveCache();
				saved = Clock::now();
			}
			if (Clock::now() - said < std::chrono::seconds {5}) continue;
			said = Clock::now();
			const auto seconds = SecondsSince(start);
			Log::WriteToConsoleAndLog(
			    fmt::format("Preparing shaders: {} of {} ({:.0f} s, {:.0f} per second)\n",
			                job->done.load(), items.size(), seconds, job->done.load() / seconds));
		}
		m_finished += items.size();
		SetShaderProgress(m_finished, m_total);
	}

	// A worker that never returns (an endless loop, or a lock an error left closed) cannot be
	// stopped. Another one takes over.
	bool GiveUp(Slot& slot) {
		std::unique_lock lock(m_mutex, std::try_to_lock);
		if (!lock.owns_lock()) return false;
		const auto index = slot.index.load();
		if (index == SIZE_MAX ||
		    Now() - slot.since.load() <= std::chrono::milliseconds {StallTimeout}.count()) {
			return false;
		}
		slot.abandoned          = true;
		m_results[index].status = Status::Stalled;
		m_journal << "end " << std::hex << Key(index) << std::endl;
		m_abandoned++;
		Log::WriteToConsoleAndLog(
		    fmt::format("Preparing shaders: gave up on {:016x}\n", m_binaries[index].code_hash));
		if (m_abandoned > std::max(4u, m_threads)) {
			Log::WriteToConsoleAndLog("Preparing shaders stopped: too many do not finish.\n");
			std::fflush(nullptr);
			std::_Exit(2);
		}
		return true;
	}

	void SaveCache() {
		const auto           start = Clock::now();
		std::vector<uint8_t> bytes;
		size_t               size   = 0;
		auto                 result = vk::Result::eIncomplete;
		for (uint32_t i = 0; i < 4u && result == vk::Result::eIncomplete; i++) {
			// Workers keep adding, so leave room.
			result = g_graphics->device.getPipelineCacheData(m_cache, &size, nullptr);
			if (result != vk::Result::eSuccess) break;
			size += 16u << 20u;
			bytes.resize(size);
			result = g_graphics->device.getPipelineCacheData(m_cache, &size, bytes.data());
		}
		if (result != vk::Result::eSuccess) {
			Log::WriteToConsoleAndLog("Prepared shaders: the driver gave no cache data\n");
			return;
		}
		bytes.resize(size);
		m_cache_bytes = size;
		const bool ok = WriteDriverCacheFile(*g_graphics, m_cache_path, bytes);
		Log::WriteToConsoleAndLog(fmt::format("Prepared shaders: {} {:.0f} MB in {:.1f} s\n",
		                                      ok ? "saved" : "could not save", size / 1e6,
		                                      SecondsSince(start)));
	}

	// What a shader's files say, and `guess` for the rest. False if it needs more of the draw.
	bool SetUp(size_t index, Input& input, const Guess* guess) const {
		const auto&     binary = m_binaries[index];
		const auto&     shader = binary.Header();
		const auto      code   = reinterpret_cast<uint64_t>(binary.code.data());
		const Registers registers(shader);
		ShaderMapUserData(code, {.type                = binary.Type(),
		                         .user_data           = shader.user_data,
		                         .input_semantics     = shader.input_semantics,
		                         .num_input_semantics = shader.num_input_semantics,
		                         .code_size_bytes     = shader.shader_size,
		                         .scratch_size_dwords = shader.scratch_size_dw_per_thread});
		input.stage           = m_results[index].stage;
		auto& options         = input.options;
		options.stage         = input.stage;
		options.dump_ir       = false;
		options.profile       = &m_profile;
		if (input.stage == ShaderType::Vertex) {
			if (KYTY_PM4_GET(registers.Stage(Pm4::SPI_SHADER_PGM_RSRC2_GS), SPI_SHADER_PGM_RSRC2_GS,
			                 LDS_SIZE) != 0 ||
			    (shader.specials != nullptr &&
			     (shader.specials->vgt_shader_stages_en.value & 0x20u) != 0)) {
				ShaderUnmapUserData(code);
				return false;
			}
			input.params              = PrepareVertex(shader, registers, code, input.vertex);
			options.input_info.vertex = &input.vertex;
			options.user_data_base    = 8;
			options.wave_size         = input.vertex.wave_size;
			input.window              = IR::PushData::GraphicsWindow(false, false, 0);
			for (uint32_t i = 0; guess != nullptr && i < guess->attributes; i++) {
				const auto word = static_cast<uint32_t>(guess->resources[i]);
				input.vertex.resources[i].fields[3] =
				    (AttributeFormat(word >> 12u) << 12u) | (word & 0xfffu);
			}
			if (guess != nullptr && guess->known != nullptr) {
				const auto word                         = guess->known->state[StateIndirect];
				input.vertex.indirect_offsets.vertex   = static_cast<uint8_t>(word);
				input.vertex.indirect_offsets.instance = static_cast<uint8_t>(word >> 8u);
				input.vertex.indirect_draw             = (word >> 16u) != 0;
			}
		} else if (input.stage == ShaderType::Pixel) {
			input.params = PreparePixel(shader, registers, code,
			                            guess != nullptr ? std::span<const uint32_t>(guess->inputs)
			                                             : std::span<const uint32_t> {},
			                            input.pixel);
			options.input_info.pixel = &input.pixel;
			options.wave_size        = input.pixel.wave_size;
			input.window             = IR::PushData::GraphicsWindow(false, false, 0);
			if (guess != nullptr) {
				const auto targets                   = guess->targets.first;
				input.pixel.target_packed_unorm_mask = static_cast<uint8_t>(targets);
				input.pixel.target_round_mode        = static_cast<uint8_t>(targets >> 8u);
				input.pixel.target_uint_mask         = static_cast<uint8_t>(targets >> 16u);
				input.pixel.target_sint_mask         = static_cast<uint8_t>(targets >> 24u);
				input.pixel.target_ufloat_clamp_mask = static_cast<uint8_t>(guess->targets.second);
			}
		} else {
			input.params               = PrepareCompute(shader, registers, code, input.compute);
			options.input_info.compute = &input.compute;
			options.wave_size          = input.compute.wave_size;
		}
		ShaderUnmapUserData(code);
		options.shader_hash = input.params.hash;
		options.user_data   = std::span(input.params.user_data).first(input.params.user_data_count);
		options.back_code   = input.params.back_code;
		return true;
	}

	std::vector<Guess> Guesses(size_t index, const Input& input, const IR::ResourcePlan& plan) const {
		const auto        state = input.State();
		Learner::Features features;
		if (input.stage == ShaderType::Vertex) {
			for (uint32_t i = 0; i < AttributeCount(state); i++) {
				features.push_back(AttributeFeature | state[StateAttributes + size_t {i} * 3u]);
			}
		}
		const auto attributes = static_cast<uint32_t>(features.size());
		for (const auto& buffer: plan.info.buffers) {
			features.push_back(BufferFeature | uint32_t {buffer.formatted});
		}
		auto result = Known(index, input, plan, attributes);
		// Compute shaders vary the most, and are the cheapest to build.
		const size_t most = input.stage == ShaderType::Compute ? 3u : 2u;
		if (input.stage != ShaderType::Pixel) {
			for (auto& values: m_knowledge.Resources(input.stage).Guess(features, most)) {
				result.push_back({.resources = std::move(values), .attributes = attributes});
			}
			return result;
		}

		// Targets are uncertain more often than what the vertex shader writes, and buffers hardly.
		const auto& shader  = m_binaries[index].Header();
		auto        inputs  = m_knowledge.Inputs(
            Semantics(shader.input_semantics, shader.num_input_semantics));
		const auto targets = m_knowledge.Targets(state);
		auto       values  = m_knowledge.Resources(input.stage).Guess(features, 1);
		values.resize(1);
		Guess first {.resources  = std::move(values[0]),
		             .attributes = attributes,
		             .targets    = targets[0],
		             .inputs     = inputs[0]};
		result.push_back(first);
		auto other = first;
		if (targets.size() > 1) {
			other.targets = targets[1];
			result.push_back(other);
		}
		if (inputs.size() > 1) {
			other        = first;
			other.inputs = inputs[1];
			result.push_back(other);
		}
		return result;
	}

	// What draws of this game used the shader with.
	std::vector<Guess> Known(size_t index, const Input& input, const IR::ResourcePlan& plan,
	                         uint32_t attributes) const {
		std::vector<Guess> result;
		const auto         found = m_known.find(m_binaries[index].code_hash);
		if (found == m_known.end()) return result;
		for (const auto* version: found->second) {
			const auto& state = version->state;
			if (version->stage != input.stage || state.size() != input.State().size() ||
			    version->user_data_count != input.params.user_data_count ||
			    version->buffers.size() != plan.info.buffers.size() ||
			    std::ranges::any_of(version->buffers, [](const auto& buffer) {
				    return buffer.indirect_root != IR::BufferResource::NoIndirectBuffer;
			    })) {
				continue;
			}
			Guess guess {.attributes = attributes, .known = version};
			if (input.stage == ShaderType::Vertex && AttributeCount(state) != attributes) continue;
			for (uint32_t i = 0; i < attributes; i++) {
				guess.resources.push_back(state[StateAttributes + size_t {i} * 3u + 2u]);
			}
			for (const auto& buffer: version->buffers) guess.resources.push_back(PackBuffer(buffer));
			if (input.stage == ShaderType::Pixel) {
				if (state.size() < StateInputs) continue;
				guess.targets = {state[StateTargets], state[StateClamp]};
				guess.inputs.assign(state.begin() + StateInputs, state.end());
			}
			result.push_back(std::move(guess));
		}
		return result;
	}

	Status Prepare(size_t index, Result& result) {
		Input input;
		if (!SetUp(index, input, nullptr)) return Status::DrawState;
		result.user_data_count = input.params.user_data_count;

		auto       start  = Clock::now();
		const auto source = ShaderRecompiler::PrepareShaderSource(input.params.code, input.options);
		if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) return Status::Calls;
		const auto plan = IR::ExtractResourcePlan(
		    ShaderRecompiler::TranslateProgram(source.decoded, input.options).program);
		result.translate_us = MicrosSince(start);
		if (!plan.srt_plan_complete || !plan.resource_tracking_complete) return Status::Unresolved;
		if (ReadsIndirectly(plan)) return Status::Indirect;

		for (const auto& guess: Guesses(index, input, plan)) {
			Input attempt;
			if (!SetUp(index, attempt, &guess)) return Status::DrawState;
			Variant variant;
			variant.state   = attempt.State();
			// The same code with other settings has versions of its own.
			if (guess.known != nullptr && variant.state != guess.known->state) continue;
			auto       specialization = GuessSpecialization(plan);
			for (size_t i = 0; i < specialization.buffers.size(); i++) {
				specialization.buffers[i] = UnpackBuffer(guess.resources[guess.attributes + i]);
			}
			variant.buffers = specialization.buffers;
			if (std::ranges::find(result.variants, variant) != result.variants.end()) continue;

			start         = Clock::now();
			auto compiled = ShaderRecompiler::CompileProgram(
			    ShaderRecompiler::TranslateProgram(source.decoded, attempt.options), attempt.options,
			    specialization, attempt.window);
			ShaderModule module;
			module.info  = std::move(compiled.program).TakeCompiledInfo();
			variant.code = XXH3_64bits(compiled.spirv.data(), compiled.spirv.size() * 4u);
			result.compile_us += MicrosSince(start);
			result.spirv_bytes += static_cast<uint32_t>(compiled.spirv.size() * 4u);
			start            = Clock::now();
			result.driver_us = std::max(1u, result.driver_us); // Where an error came from.
			Build(module, compiled.spirv);
			result.driver_us += MicrosSince(start);
			result.variants.push_back(std::move(variant));
		}
		return Status::Ready;
	}

	// Has the driver build the stage as the game will ask for it; the cache keeps the result.
	void Build(ShaderModule& module, std::span<const uint32_t> spirv) const {
		const auto              device = g_graphics->device;
		PipelineCache::Pipeline pipeline;
		if (module.info.stage == ShaderType::Compute) {
			module.module = CompileSPV(spirv, device);
			CreateComputeLayouts(*g_graphics, pipeline, module);
			pipeline.pipeline = CreateComputePipeline(*g_graphics, pipeline.pipeline_layout,
			                                          ComputePipelineSource(module), m_cache);
		} else {
			const bool vertex = module.info.stage == ShaderType::Vertex;
			const auto part   = vertex ? PipelinePart::Vertex : PipelinePart::Pixel;
			module.module     = CompileSPV(PartCode(part, spirv), device);
			pipeline.descriptor_set_layout = CreatePartSetLayout(*g_graphics, &module);
			pipeline.pipeline_layout       = CreatePartLayout(
                *g_graphics, vertex ? pipeline.descriptor_set_layout : nullptr,
                vertex ? nullptr : pipeline.descriptor_set_layout);
			// The defaults are what nearly every draw has.
			pipeline.pipeline =
			    CreatePipelinePart(*g_graphics, part, PartKey(part, GraphicsPipelineKey {}), &module,
			                       module.module, pipeline.pipeline_layout, m_cache, false);
		}
		device.destroyPipeline(pipeline.pipeline, nullptr);
		device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
		device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
		device.destroyShaderModule(module.module, nullptr);
	}

	static std::string Times(std::vector<uint32_t>& values) {
		if (values.empty()) return "none";
		std::ranges::sort(values);
		uint64_t sum = 0;
		for (const auto value: values) sum += value;
		const auto at = [&](size_t percent) {
			return values[(values.size() - 1) * percent / 100] / 1000.0;
		};
		return fmt::format("{:.1f} s of processor time, mean {:.1f} ms, half under {:.1f}, "
		                   "95% under {:.1f}, slowest {:.0f}",
		                   sum / 1e6, sum / 1000.0 / values.size(), at(50), at(95), at(100));
	}

	void Summarize() {
		Say(fmt::format("\nPrepared {} shaders on {} threads in {:.1f} s; {:.0f} MB driver cache\n",
		                m_total, m_threads, m_wall_seconds, m_cache_bytes / 1e6));
		for (const auto stage:
		     {ShaderType::Vertex, ShaderType::Pixel, ShaderType::Compute, ShaderType::Unknown}) {
			std::array<uint32_t, static_cast<size_t>(Status::Count)> counts {};
			std::vector<uint32_t> translate, compile, driver;
			uint64_t              spirv = 0, variants = 0;
			uint32_t              total = 0;
			for (const auto& result: m_results) {
				if (result.stage != stage) continue;
				total++;
				counts[static_cast<size_t>(result.status)]++;
				if (result.status != Status::Ready) continue;
				translate.push_back(result.translate_us);
				compile.push_back(result.compile_us);
				driver.push_back(result.driver_us);
				spirv += result.spirv_bytes;
				variants += result.variants.size();
			}
			if (total == 0) continue;
			Say(fmt::format("\n{}: {}\n",
			                stage == ShaderType::Unknown ? "not attempted"
			                                             : ShaderRecompiler::StageName(stage),
			                total));
			for (size_t i = 0; i < counts.size(); i++) {
				if (counts[i] != 0) Say(fmt::format("  {:6} {}\n", counts[i], StatusNames[i]));
			}
			if (translate.empty()) continue;
			Say(fmt::format("  {} versions built, {:.0f} MB of SPIR-V\n", variants, spirv / 1e6));
			Say("  first look: " + Times(translate) + "\n");
			Say("  translate:  " + Times(compile) + "\n");
			Say("  driver:     " + Times(driver) + "\n");
		}
		std::vector<std::pair<std::string, Failure>> failures(m_failures.begin(), m_failures.end());
		std::ranges::sort(failures, [](const auto& a, const auto& b) {
			return a.second.count > b.second.count;
		});
		if (!failures.empty()) Say("\nFailures (count, one shader, reason)\n");
		for (size_t i = 0; i < std::min<size_t>(failures.size(), 60); i++) {
			Say(fmt::format("  {:5} {:016x} {}\n", failures[i].second.count,
			                failures[i].second.sample, failures[i].first));
		}
	}

	// What a used version has that the guess has not; empty when they are the same.
	static std::set<std::string> Differences(const Result& result, const Variant& guess,
	                                         const Version& used) {
		std::set<std::string> found;
		const auto            differ = [&](bool different, const char* name) {
            if (different) found.insert(name);
		};
		differ(result.user_data_count != used.user_data_count, "user data");
		if (guess.state.size() != used.state.size()) {
			found.insert("state length");
		} else {
			for (size_t i = 0; i < used.state.size(); i++) {
				if (guess.state[i] == used.state[i]) continue;
				found.insert(used.stage == ShaderType::Pixel && i >= StateInputs
				                 ? "interpolants"
				             : used.stage == ShaderType::Vertex && i >= StateAttributes
				                 ? "attributes"
				                 : fmt::format("state {}", i));
			}
		}
		differ(!used.plain, "images");
		differ(guess.buffers.size() != used.buffers.size(), "buffer count");
		for (size_t i = 0; i < std::min(guess.buffers.size(), used.buffers.size()); i++) {
			const auto& x = guess.buffers[i];
			const auto& y = used.buffers[i];
			differ(x.packed_stride != y.packed_stride, "buffer stride");
			differ(x.descriptor_format != y.descriptor_format, "buffer format");
			differ(x.descriptor_swizzle != y.descriptor_swizzle, "buffer swizzle");
			differ(x.zero_stride_oob != y.zero_stride_oob || x.scalar_empty != y.scalar_empty,
			       "buffer empty");
			differ(x.indirect_root != y.indirect_root, "buffer table");
		}
		if (found.empty()) differ(used.code != 0 && guess.code != used.code, "code");
		return found;
	}

	void Compare() {
		std::unordered_map<uint64_t, std::vector<size_t>> by_code;
		for (size_t i = 0; i < m_binaries.size(); i++) {
			if (m_results[i].status != Status::Same) by_code[m_binaries[i].code_hash].push_back(i);
		}
		struct Tally {
			uint32_t versions = 0, missing = 0, not_ready = 0, same = 0, held = 0, held_same = 0;
			std::map<std::string, uint32_t> combined;
			std::map<std::string, uint32_t> reasons;
		};
		std::map<ShaderType, Tally> tallies;
		for (const auto& used: m_versions | std::views::values) {
			auto& tally = tallies[used.stage];
			tally.versions++;
			tally.held += HeldOut(used.hash) ? 1u : 0u;
			const auto found = by_code.find(used.hash);
			if (found == by_code.end()) {
				tally.missing++;
				continue;
			}
			std::optional<std::set<std::string>> best;
			Status                               status = Status::NotRun;
			for (const auto index: found->second) {
				const auto& result = m_results[index];
				if (result.status != Status::Ready) status = result.status;
				for (const auto& variant: result.variants) {
					auto differences = Differences(result, variant, used);
					if (!best || differences.size() < best->size()) best = std::move(differences);
				}
			}
			if (!best) {
				tally.not_ready++;
				tally.reasons[StatusNames[static_cast<size_t>(status)]]++;
			} else if (best->empty()) {
				tally.same++;
				tally.held_same += HeldOut(used.hash) ? 1u : 0u;
			} else {
				std::string all;
				for (const auto& name: *best) all += (all.empty() ? "" : ", ") + name;
				tally.combined[all]++;
			}
		}
		if (!m_versions.empty()) {
			Say("\nPrepared shaders against the versions the game has used so far\n");
		}
		const auto list = [&](const std::map<std::string, uint32_t>& counts) {
			for (const auto& name: Top(counts, 20)) {
				Say(fmt::format("    {:5} {}\n", counts.at(name), name));
			}
		};
		for (const auto& [stage, tally]: tallies) {
			Say(fmt::format("{}: {} versions: {} right, {} wrong, {} not prepared, {} not in the files",
			                ShaderRecompiler::StageName(stage), tally.versions, tally.same,
			                tally.versions - tally.same - tally.not_ready - tally.missing,
			                tally.not_ready, tally.missing));
			if (tally.held != 0) {
				Say(fmt::format("; not learned from: {} right of {}", tally.held_same, tally.held));
			}
			Say("\n");
			if (!tally.reasons.empty()) Say("  not prepared because\n");
			list(tally.reasons);
			if (!tally.combined.empty()) Say("  wrong in\n");
			list(tally.combined);
		}
	}

	void Write() {
		std::ofstream(m_report) << m_text;
		auto          path = m_report;
		std::ofstream table(path.replace_extension(".csv"));
		table << "code,settings,type,status,code_bytes,versions,first_us,translate_us,driver_us,"
		         "spirv_bytes\n";
		for (size_t i = 0; i < m_binaries.size(); i++) {
			const auto& b = m_binaries[i];
			const auto& r = m_results[i];
			if (r.status == Status::Same || r.status == Status::NotRun) continue;
			table << fmt::format("{:016x},{:016x},{},{},{},{},{},{},{},{}\n", b.code_hash,
			                     b.settings_hash, static_cast<uint32_t>(b.Type()),
			                     static_cast<uint32_t>(r.status), b.code.size() * 4u,
			                     r.variants.size(), r.translate_us, r.compile_us, r.driver_us,
			                     r.spirv_bytes);
		}
	}
};

std::filesystem::path MarkerPath(const std::string& title_id) {
	return Folder / (title_id + ".prepared.key");
}

// What the prepared file depends on.
std::string Marker() {
	const auto& properties = g_graphics->GetPhysicalDeviceProperties();
	uint64_t    device     = XXH3_64bits(properties.pipelineCacheUUID.data(), VK_UUID_SIZE);
	return fmt::format("{:016x} {:016x} {:08x} {}", g_source.build_key, device,
	                   properties.driverVersion, GuessVersion);
}

} // namespace

bool Enabled() { return EnvNumber("KYTY_PREPARE_SHADERS") != 0; }

bool Needed() { return g_needed; }

void SetSource(GraphicContext& graphics, const std::string& title_id, Source source) {
	g_graphics = &graphics;
	g_source   = std::move(source);
	std::string   marker;
	std::ifstream file(MarkerPath(title_id));
	std::getline(file, marker);
	g_needed = Enabled() && !title_id.empty() &&
	           (EnvNumber("KYTY_PREPARE_SHADERS") > 1 || marker != Marker() ||
	            !Common::File::IsFileExisting(PreparedCachePath(title_id)));
}

bool Run(const std::filesystem::path& game, const std::string& title_id) {
	EXIT_IF(g_graphics == nullptr);
	Log::WriteToConsoleAndLog("Looking for the game's shaders\n");
	SetShaderProgress(0, 0);
	std::error_code ignored;
	std::filesystem::create_directories(Folder, ignored);
	ShaderFiles::Stats stats;
	const auto         start    = Clock::now();
	auto               binaries = ShaderFiles::Scan(game, stats);
	const bool         found    = !binaries.empty();
	// Never destroyed when a worker was left behind.
	auto       preparer = std::make_unique<Preparer>(std::move(binaries), title_id);
	const bool clean    = preparer->Run(stats, SecondsSince(start));
	const bool whole    = EnvNumber("KYTY_PREPARE_SHADERS") == 1;
	if (whole && found) std::ofstream(MarkerPath(title_id)) << Marker() << '\n';
	HideShaderProgress();
	if (!clean) {
		(void)preparer.release();
		Log::WriteToConsoleAndLog("The shaders are ready. Start the game again.\n");
		return false;
	}
	preparer.reset();
	g_needed = false;
	if (whole && g_source.finished) g_source.finished();
	return whole;
}

} // namespace Libs::Graphics::ShaderPrepare
