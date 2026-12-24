#include "graphics/host_gpu/renderer/shaderPrepare.h"

#include "common/assert.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/parallelFor.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/shaderFiles.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shaderCompiler.h"
#include "graphics/shader/shaderVertexMetadata.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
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
#include <set>
#include <thread>
#include <unordered_map>
#include <vector>
#include <xxhash.h>
#include <zstd.h>

namespace Libs::Graphics::ShaderPrepare {

namespace {

namespace IR = ShaderRecompiler::IR;
using Clock  = std::chrono::steady_clock;

// Every sampled shader is also compressed, built twice with a driver cache, and kept for the test
// of separately built halves.
constexpr uint32_t SampleStep   = 16;
constexpr size_t   MaxHalves    = 200;
constexpr auto     StallTimeout = std::chrono::seconds {180};
constexpr uint32_t GuessFormat  = 77; // k32_32_32_32Float

enum class Status : uint8_t {
	NotRun,
	Ready,
	TranslateFailed,
	DriverFailed,
	Calls,         // Its callees are only known from memory.
	Indirect,      // Reads its resource list from memory.
	Unresolved,    // Its resources could not be tracked.
	DrawState,     // Geometry, tessellation: the program needs the draw's settings.
	RayTracing,    // A library function, not a program.
	CrashedBefore, // Ended an earlier run.
	Count
};

constexpr const char* StatusNames[] = {
    "not run",
    "ready",
    "translation failed",
    "driver failed",
    "calls functions chosen at run time",
    "resource list only known at run time",
    "resources not tracked",
    "needs the draw's settings (geometry, tessellation)",
    "ray tracing function",
    "crashed an earlier run",
};
static_assert(std::size(StatusNames) == static_cast<size_t>(Status::Count));

struct Result {
	Status                     status = Status::NotRun;
	ShaderType                 stage  = ShaderType::Unknown;
	uint32_t                   user_data_count = 0;
	uint32_t                   push_start      = 0;
	uint32_t                   translate_us    = 0;
	uint32_t                   plan_us         = 0;
	uint32_t                   compile_us      = 0;
	uint32_t                   driver_us       = 0;
	uint32_t                   cached_us       = 0; // Built again with the driver's cache.
	uint32_t                   spirv_bytes     = 0;
	uint32_t                   packed_bytes    = 0;
	std::vector<uint32_t>      static_state;
	IR::ResourceSpecialization specialization;
};

// A translated stage kept for the test of halves.
struct Half {
	uint64_t               hash = 0;
	std::vector<uint32_t>  spirv;
	IR::CompiledShaderInfo info;
	uint32_t               attributes  = 0; // Vertex.
	uint32_t               inputs      = 0; // Pixel: interpolants read.
	uint32_t               target_mask = 0; // Pixel.
};

struct Failure {
	uint32_t count  = 0;
	uint64_t sample = 0;
};

GraphicContext*                          g_graphics = nullptr;
std::function<void(const UsedVisitor&)> g_used;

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

// The driver keeps finished pipelines on disk by their code. A debug string unique to this run
// makes each one new, so its build time is real.
std::vector<uint32_t> WithNonce(std::span<const uint32_t> spirv) {
	static std::atomic<uint32_t> next {
	    static_cast<uint32_t>(Clock::now().time_since_epoch().count() / 1000)};
	std::vector<uint32_t> result(spirv.begin(), spirv.end());
	size_t                at = 5;
	while (at < result.size()) {
		const auto op    = result[at] & 0xffffu;
		const auto words = result[at] >> 16u;
		const bool head  = op == 17u || op == 10u || op == 11u || op == 14u || op == 15u ||
		                  op == 16u || op == 331u;
		if (!head || words == 0) break;
		at += words;
	}
	if (at >= result.size()) return result;
	const auto name = fmt::format("{:08x}", next.fetch_add(1, std::memory_order_relaxed));
	std::array<uint32_t, 5> string {(5u << 16u) | 7u, result[3]};
	std::memcpy(&string[2], name.data(), 8);
	result[3]++;
	result.insert(result.begin() + static_cast<ptrdiff_t>(at), string.begin(), string.end());
	return result;
}

uint32_t SemanticWord(const ShaderSemantic& semantic) {
	uint32_t word = 0;
	std::memcpy(&word, &semantic, sizeof(word));
	return word;
}

// What AgcCreateInterpolantMapping gives when the vertex shader writes the same semantic to
// parameter `index`.
uint32_t GuessInterpolator(uint32_t index, uint32_t word) {
	uint32_t value = 0;
	if ((word & 0x00300000u) != 0) {
		value = (word << 4u) & 0x03000000u;
		value |= (word >> 15u) & 0x20u;
		value ^= 0x00080020u;
		value |= (~word >> 1u) & 0x00100000u;
		value = (value & ~0x00600000u) | (((word >> 30u) & 0x3u) << 21u);
	} else if ((word & 0x01000000u) != 0) {
		value = 0x20u;
	}
	value = (value & ~0x41fu) | (index & 0x1fu);
	if ((word & 0x01400000u) != 0) value |= 0x400u;
	return (value & ~0x300u) | (((word >> 28u) & 0x3u) << 8u);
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
                          ShaderPixelInputInfo& info) {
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
		sh.ps_interpolator_settings[i] =
		    i < shader.num_input_semantics
		        ? GuessInterpolator(i, SemanticWord(shader.input_semantics[i]))
		        : i;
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
	guess.buffers.assign(plan.info.buffers.size(), {});
	for (size_t i = 0; i < plan.info.buffers.size(); i++) {
		if (plan.info.buffers[i].formatted) {
			guess.buffers[i].descriptor_format = static_cast<Prospero::BufferFormat>(GuessFormat);
		}
	}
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

struct Layout {
	vk::DescriptorSetLayout set    = nullptr;
	vk::PipelineLayout      layout = nullptr;
};

// The layout of one stage, as CreateLayouts would make it.
Layout CreateStageLayout(const IR::CompiledShaderInfo& info) {
	Layout                                      result;
	std::vector<vk::DescriptorSetLayoutBinding> bindings;
	uint32_t                                    count = 0;
	const auto                                  stage = NativeShaderStage(info.stage);
	for (auto mask = info.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = static_cast<size_t>(std::countr_zero(mask));
		const auto kind  = static_cast<IR::DescriptorBindingKind>(index);
		bindings.push_back({IR::NativeBinding(info.stage, kind), NativeDescriptorType(kind),
		                    info.bindings.descriptor_counts[index], stage, nullptr});
		count += info.bindings.descriptor_counts[index];
	}
	vk::DescriptorSetLayoutCreateInfo set {};
	if (count <= g_graphics->max_push_descriptors) {
		set.flags = vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
	}
	set.bindingCount = static_cast<uint32_t>(bindings.size());
	set.pBindings    = bindings.data();
	RequireVulkanSuccess(g_graphics->device.createDescriptorSetLayout(&set, nullptr, &result.set),
	                     "create a prepared stage's set layout");
	const vk::PushConstantRange push {stage | vk::ShaderStageFlagBits::eFragment, 0,
	                                  IR::NativePushConstantSize};
	const std::array             sets {result.set, g_graphics->image_heap_layout};
	vk::PipelineLayoutCreateInfo layout {};
	layout.setLayoutCount         = info.info.uses_image_heap ? 2u : 1u;
	layout.pSetLayouts            = sets.data();
	layout.pushConstantRangeCount = 1;
	layout.pPushConstantRanges    = &push;
	RequireVulkanSuccess(
	    g_graphics->device.createPipelineLayout(&layout, nullptr, &result.layout),
	    "create a prepared stage's pipeline layout");
	return result;
}

void Destroy(const Layout& layout) {
	g_graphics->device.destroyPipelineLayout(layout.layout, nullptr);
	g_graphics->device.destroyDescriptorSetLayout(layout.set, nullptr);
}

enum class Part { VertexInput, Vertex, Pixel, Output };

// One quarter of a graphics pipeline, with the state CreatePipelineInternal gives it.
vk::Pipeline CreatePart(Part part, vk::PipelineLayout layout, vk::ShaderModule module,
                        uint32_t attributes, uint32_t target_mask, vk::PipelineCache cache) {
	vk::GraphicsPipelineLibraryCreateInfoEXT library {};
	vk::PipelineRenderingCreateInfo          rendering {};
	std::array<vk::Format, 8>                formats {};
	std::array<vk::PipelineColorBlendAttachmentState, 8> blend {};
	const auto targets = static_cast<uint32_t>(std::bit_width(target_mask));
	for (uint32_t i = 0; i < targets; i++) {
		if ((target_mask >> i & 1u) == 0) continue;
		formats[i]              = vk::Format::eR16G16B16A16Sfloat;
		blend[i].colorWriteMask = vk::ColorComponentFlags {0xfu};
	}
	rendering.colorAttachmentCount    = targets;
	rendering.pColorAttachmentFormats = formats.data();
	rendering.depthAttachmentFormat   = vk::Format::eD32Sfloat;
	library.pNext                     = &rendering;

	std::array<vk::VertexInputAttributeDescription, 32> input_attributes {};
	std::array<vk::VertexInputBindingDescription, 32>   input_bindings {};
	attributes = std::min(attributes, 32u);
	for (uint32_t i = 0; i < attributes; i++) {
		input_attributes[i].location = i;
		input_attributes[i].binding  = i;
		input_attributes[i].format   = vk::Format::eR32G32B32A32Sfloat;
		input_bindings[i].binding    = i;
		input_bindings[i].stride     = 16;
	}
	vk::PipelineVertexInputStateCreateInfo vertex_input {};
	vertex_input.vertexBindingDescriptionCount   = attributes;
	vertex_input.pVertexBindingDescriptions      = input_bindings.data();
	vertex_input.vertexAttributeDescriptionCount = attributes;
	vertex_input.pVertexAttributeDescriptions    = input_attributes.data();
	vk::PipelineInputAssemblyStateCreateInfo assembly {};
	assembly.topology = vk::PrimitiveTopology::eTriangleList;

	vk::PipelineViewportDepthClipControlCreateInfoEXT clip_control {};
	vk::PipelineViewportStateCreateInfo               viewport {};
	viewport.pNext = &clip_control;
	vk::PipelineRasterizationDepthClipStateCreateInfoEXT       clip {};
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking {};
	vk::PipelineRasterizationStateCreateInfo                   raster {};
#if !defined(__APPLE__)
	clip.depthClipEnable    = VK_TRUE;
	raster.depthClampEnable = VK_TRUE;
	raster.pNext            = &clip;
#endif
	if (g_graphics->provoking_vertex_last_enabled) {
		provoking.provokingVertexMode = vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking.pNext               = raster.pNext;
		raster.pNext                  = &provoking;
	}
	vk::PipelineMultisampleStateCreateInfo multisample {};
	multisample.rasterizationSamples = vk::SampleCountFlagBits::e1;
	multisample.minSampleShading     = 1.0f;
	vk::PipelineDepthStencilStateCreateInfo depth {};
	vk::PipelineColorBlendStateCreateInfo   color {};
	color.attachmentCount = targets;
	color.pAttachments    = blend.data();

	std::vector<vk::DynamicState> states {
	    vk::DynamicState::eViewportWithCount, vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,         vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,         vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,  vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,   vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable, vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask, vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,  vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (g_graphics->attachment_feedback_loop_enabled) {
		states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}
	vk::PipelineDynamicStateCreateInfo dynamic {};
	dynamic.dynamicStateCount = static_cast<uint32_t>(states.size());
	dynamic.pDynamicStates    = states.data();

	vk::PipelineShaderStageCreateInfo stage {};
	stage.module = module;
	stage.pName  = "main";
	vk::GraphicsPipelineCreateInfo info {};
	info.pNext         = &library;
	info.flags         = vk::PipelineCreateFlagBits::eLibraryKHR;
	info.pDynamicState = &dynamic;
	switch (part) {
		case Part::VertexInput:
			library.flags            = vk::GraphicsPipelineLibraryFlagBitsEXT::eVertexInputInterface;
			info.pVertexInputState   = &vertex_input;
			info.pInputAssemblyState = &assembly;
			break;
		case Part::Vertex:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders;
			stage.stage   = vk::ShaderStageFlagBits::eVertex;
			info.stageCount          = 1;
			info.pStages             = &stage;
			info.pViewportState      = &viewport;
			info.pRasterizationState = &raster;
			info.layout              = layout;
			break;
		case Part::Pixel:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentShader;
			stage.stage   = vk::ShaderStageFlagBits::eFragment;
			info.stageCount         = 1;
			info.pStages            = &stage;
			info.pMultisampleState  = &multisample;
			info.pDepthStencilState = &depth;
			info.layout             = layout;
			break;
		case Part::Output:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentOutputInterface;
			info.pMultisampleState = &multisample;
			info.pColorBlendState  = &color;
			break;
	}
	vk::Pipeline pipeline = nullptr;
	RequireVulkanSuccess(
	    g_graphics->device.createGraphicsPipelines(cache, 1, &info, nullptr, &pipeline),
	    "create a pipeline library");
	return pipeline;
}

class Preparer {
public:
	Preparer(std::vector<ShaderFiles::Binary> binaries, std::filesystem::path report)
	    : m_binaries(std::move(binaries)), m_results(m_binaries.size()), m_report(std::move(report)),
	      m_profile(SpirvProfile(*g_graphics)) {
		const vk::PipelineCacheCreateInfo create {};
		RequireVulkanSuccess(g_graphics->device.createPipelineCache(&create, nullptr, &m_cache),
		                     "create the preparation's pipeline cache");
	}

	void Run(const ShaderFiles::Stats& stats, double scan_seconds) {
		Describe(stats, scan_seconds);
		m_threads = EnvNumber("KYTY_PREPARE_THREADS");
		if (m_threads == 0) m_threads = static_cast<uint32_t>(Common::ParallelThreads());
		m_threads = std::min(m_threads, MaxThreads);

		std::vector<size_t> alone;
		std::vector<size_t> together;
		ReadJournal(alone, together);
		if (!alone.empty()) {
			Say(fmt::format("Preparing {} shaders an earlier run did not finish, one at a time.\n",
			                alone.size()));
			Work(alone, 1);
		}
		const auto start = Clock::now();
		Work(together, m_threads);
		m_wall_seconds = SecondsSince(start);
		m_journal.close();
		std::error_code ignored;
		std::filesystem::remove(JournalPath(), ignored);

		Summarize();
		Compare();
		TestHalves();
		Write();
	}

private:
	static constexpr uint32_t MaxThreads = 32;
	struct Worker {
		std::atomic<size_t>  index = SIZE_MAX;
		std::atomic<int64_t> since = 0;
	};

	std::vector<ShaderFiles::Binary> m_binaries;
	std::vector<Result>              m_results;
	std::filesystem::path            m_report;
	ShaderRecompiler::Spirv::Profile m_profile;
	vk::PipelineCache                m_cache   = nullptr;
	uint32_t                         m_threads = 1;
	double                           m_wall_seconds = 0;
	std::array<Worker, MaxThreads>   m_workers;
	std::mutex                       m_mutex; // What follows.
	std::map<std::string, Failure>   m_failures;
	std::vector<Half>                m_vertex_halves;
	std::vector<Half>                m_pixel_halves;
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
		if (!g_graphics->pipeline_library_enabled) {
			Say("The card cannot build pipeline halves apart: no pixel shader build times.\n");
		}
	}

	// The journal lists each shader when it starts and when it ends. After a crash, those that did
	// not end run alone; one that ends a run alone is left out from then on.
	void ReadJournal(std::vector<size_t>& alone, std::vector<size_t>& together) {
		std::unordered_map<uint64_t, uint32_t> unfinished;
		std::set<uint64_t>                     crashed;
		{
			std::ifstream file(JournalPath());
			std::string   kind;
			uint64_t      key = 0;
			std::vector<uint64_t> open;
			while (file >> kind >> std::hex >> key) {
				if (kind == "run") {
					if (open.size() == 1) crashed.insert(open.front());
					for (const auto id: open) unfinished[id]++;
					open.clear();
				} else if (kind == "begin") {
					open.push_back(key);
				} else {
					std::erase(open, key);
				}
			}
			if (open.size() == 1) crashed.insert(open.front());
			for (const auto id: open) unfinished[id]++;
		}
		m_journal.open(JournalPath(), std::ios::app);
		m_journal << "run 0" << std::endl;
		const auto step = std::max(1u, EnvNumber("KYTY_PREPARE_SHADERS"));
		for (size_t i = 0; i < m_binaries.size(); i++) {
			const auto key = Key(i);
			if (crashed.contains(key)) {
				m_results[i].status = Status::CrashedBefore;
				CountFailure("ended an earlier run", m_binaries[i].code_hash);
			} else if (unfinished.contains(key)) {
				alone.push_back(i);
			} else if (i % step == 0) {
				together.push_back(i);
			}
		}
	}
	void Note(const char* kind, size_t index) {
		std::scoped_lock lock(m_mutex);
		m_journal << kind << ' ' << std::hex << Key(index) << std::endl;
	}
	void CountFailure(std::string_view message, uint64_t hash) {
		std::scoped_lock lock(m_mutex);
		auto&            failure = m_failures[GroupName(message)];
		if (failure.count++ == 0) failure.sample = hash;
	}

	void Work(const std::vector<size_t>& items, uint32_t threads) {
		std::atomic<size_t> next = 0;
		std::atomic<size_t> done = 0;
		const auto          now  = [] {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                       Clock::now().time_since_epoch())
                .count();
		};
		std::vector<std::jthread> workers;
		for (uint32_t t = 0; t < threads; t++) {
			workers.emplace_back([&, t] {
				auto& worker = m_workers[t];
				for (auto i = next++; i < items.size(); i = next++) {
					worker.since = now();
					worker.index = items[i];
					Prepare(items[i]);
					worker.index = SIZE_MAX;
					done++;
				}
			});
		}
		const auto start = Clock::now();
		auto       said  = start;
		while (done < items.size()) {
			std::this_thread::sleep_for(std::chrono::milliseconds {100});
			for (uint32_t t = 0; t < threads; t++) {
				const auto index = m_workers[t].index.load();
				if (index != SIZE_MAX &&
				    now() - m_workers[t].since.load() >
				        std::chrono::milliseconds {StallTimeout}.count() &&
				    m_workers[t].index.load() == index) {
					Stalled(threads);
				}
			}
			if (Clock::now() - said < std::chrono::seconds {5}) continue;
			said = Clock::now();
			const auto seconds = SecondsSince(start);
			Log::WriteToConsoleAndLog(
			    fmt::format("Preparing shaders: {} of {} ({:.0f} s, {:.0f} per second)\n",
			                done.load(), items.size(), seconds, done.load() / seconds));
		}
	}

	// A worker that never returns (an endless loop, or a lock an error left closed) cannot be
	// stopped. The journal makes the next run find it.
	[[noreturn]] void Stalled(uint32_t threads) {
		std::string text = "Preparing shaders stopped: no progress on";
		for (uint32_t t = 0; t < threads; t++) {
			const auto index = m_workers[t].index.load();
			if (index != SIZE_MAX) text += fmt::format(" {:016x}", m_binaries[index].code_hash);
		}
		Log::WriteToConsoleAndLog(text + "\nStart it again to continue without them.\n");
		std::fflush(nullptr);
		std::_Exit(2);
	}

	void Prepare(size_t index) {
		const auto& binary = m_binaries[index];
		auto&       result = m_results[index];
		switch (binary.Type()) {
			case Prospero::ShaderBinaryType::kCs: result.stage = ShaderType::Compute; break;
			case Prospero::ShaderBinaryType::kPs: result.stage = ShaderType::Pixel; break;
			case Prospero::ShaderBinaryType::kGs: result.stage = ShaderType::Vertex; break;
			case Prospero::ShaderBinaryType::kFs: result.status = Status::RayTracing; return;
			default: result.status = Status::DrawState; return;
		}
		Note("begin", index);
		std::string message;
		if (!Recoverable([&] { Translate(index); }, message)) {
			result.status =
			    result.compile_us != 0 ? Status::DriverFailed : Status::TranslateFailed;
			CountFailure(message, binary.code_hash);
		}
		Note("end", index);
	}

	void Translate(size_t index) {
		const auto&     binary = m_binaries[index];
		const auto&     shader = binary.Header();
		auto&           result = m_results[index];
		const auto      code   = reinterpret_cast<uint64_t>(binary.code.data());
		const Registers registers(shader);
		auto            start = Clock::now();
		ShaderMapUserData(code, {.type                = binary.Type(),
		                         .user_data           = shader.user_data,
		                         .input_semantics     = shader.input_semantics,
		                         .num_input_semantics = shader.num_input_semantics,
		                         .code_size_bytes     = shader.shader_size,
		                         .scratch_size_dwords = shader.scratch_size_dw_per_thread});

		ShaderParams                     params;
		ShaderVertexInputInfo            vertex {};
		ShaderPixelInputInfo             pixel {};
		ShaderComputeInputInfo           compute {};
		ShaderRecompiler::CompileOptions options {.stage   = result.stage,
		                                          .dump_ir = false,
		                                          .profile = &m_profile};
		IR::PushData::Window             window;
		if (result.stage == ShaderType::Vertex) {
			if (KYTY_PM4_GET(registers.Stage(Pm4::SPI_SHADER_PGM_RSRC2_GS), SPI_SHADER_PGM_RSRC2_GS,
			                 LDS_SIZE) != 0 ||
			    (shader.specials != nullptr &&
			     (shader.specials->vgt_shader_stages_en.value & 0x20u) != 0)) {
				result.status = Status::DrawState;
				return;
			}
			params                    = PrepareVertex(shader, registers, code, vertex);
			options.input_info.vertex = &vertex;
			options.user_data_base    = 8;
			options.wave_size         = vertex.wave_size;
			window                    = IR::PushData::GraphicsWindow(false, false, 0);
			BuildStageStaticKey(vertex, result.static_state);
		} else if (result.stage == ShaderType::Pixel) {
			params                   = PreparePixel(shader, registers, code, pixel);
			options.input_info.pixel = &pixel;
			options.wave_size        = pixel.wave_size;
			window                   = IR::PushData::GraphicsWindow(false, false, 0);
			BuildStageStaticKey(pixel, result.static_state);
		} else {
			params                     = PrepareCompute(shader, registers, code, compute);
			options.input_info.compute = &compute;
			options.wave_size          = compute.wave_size;
			BuildStageStaticKey(compute, result.static_state);
		}
		result.user_data_count = params.user_data_count;
		options.shader_hash    = params.hash;
		options.user_data      = std::span(params.user_data).first(params.user_data_count);
		options.back_code      = params.back_code;

		const auto source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX || !source.calls.empty()) {
			result.status = Status::Calls;
			return;
		}
		auto translated     = ShaderRecompiler::TranslateProgram(source.decoded, options);
		result.translate_us = MicrosSince(start);

		start           = Clock::now();
		const auto plan = IR::ExtractResourcePlan(translated.program);
		result.plan_us  = MicrosSince(start);
		if (!plan.srt_plan_complete || !plan.resource_tracking_complete) {
			result.status = Status::Unresolved;
			return;
		}
		if (ReadsIndirectly(plan)) {
			result.status = Status::Indirect;
			return;
		}
		result.specialization = GuessSpecialization(plan);

		start         = Clock::now();
		auto compiled = ShaderRecompiler::CompileProgram(std::move(translated), options,
		                                                 result.specialization, window);
		ShaderModule module;
		module.info        = std::move(compiled.program).TakeCompiledInfo();
		result.compile_us  = std::max(1u, MicrosSince(start));
		result.push_start  = module.info.bindings.push_data_start_dword;
		result.spirv_bytes = static_cast<uint32_t>(compiled.spirv.size() * 4u);
		// Spread evenly over the shaders, whatever order they were found in.
		const bool sample = binary.code_hash % SampleStep == 0;
		if (sample) {
			std::vector<uint8_t> packed(ZSTD_compressBound(result.spirv_bytes));
			const auto size = ZSTD_compress(packed.data(), packed.size(), compiled.spirv.data(),
			                                result.spirv_bytes, 3);
			if (ZSTD_isError(size) == 0) result.packed_bytes = static_cast<uint32_t>(size);
			if (result.stage != ShaderType::Compute) {
				Keep(Half {.hash        = binary.code_hash,
				           .spirv       = compiled.spirv,
				           .info        = module.info,
				           .attributes  = static_cast<uint32_t>(vertex.resources_num),
				           .inputs      = pixel.input_num,
				           .target_mask = result.stage == ShaderType::Pixel ? TargetMask(pixel) : 0u},
				     result.stage);
			}
		}
		const auto spirv = WithNonce(compiled.spirv);
		result.driver_us = Build(module, spirv, sample ? m_cache : nullptr);
		if (sample) result.cached_us = Build(module, spirv, m_cache);
		result.status = Status::Ready;
	}

	static uint32_t TargetMask(const ShaderPixelInputInfo& pixel) {
		uint32_t mask = 0;
		for (uint32_t i = 0; i < 8u; i++) {
			const auto slot = ShaderPixelExportTarget(pixel.target_shader_mask, i);
			if (pixel.target_output_mode[i] != 0 && slot < 8u) mask |= 1u << slot;
		}
		return mask;
	}

	void Keep(Half half, ShaderType stage) {
		std::scoped_lock lock(m_mutex);
		auto& halves = stage == ShaderType::Vertex ? m_vertex_halves : m_pixel_halves;
		if (halves.size() < MaxHalves * 2u) halves.push_back(std::move(half));
	}

	// Builds the stage on its own in the driver and drops it. Returns the time, or 0 if the card
	// cannot build a pixel shader without its vertex shader.
	uint32_t Build(ShaderModule& module, std::span<const uint32_t> spirv, vk::PipelineCache cache) {
		const auto stage = module.info.stage;
		if (stage == ShaderType::Pixel && !g_graphics->pipeline_library_enabled) return 0;
		PipelineCache::Pipeline pipeline;
		uint32_t                time = 0;
		if (stage != ShaderType::Compute && g_graphics->pipeline_library_enabled) {
			const auto layout = CreateStageLayout(module.info);
			const auto start  = Clock::now();
			module.module     = CompileSPV(spirv, g_graphics->device);
			pipeline.pipeline =
			    CreatePart(stage == ShaderType::Vertex ? Part::Vertex : Part::Pixel, layout.layout,
			               module.module, 0, 0, cache);
			time = MicrosSince(start);
			pipeline.pipeline_layout       = layout.layout;
			pipeline.descriptor_set_layout = layout.set;
		} else {
			const auto start = Clock::now();
			module.module    = CompileSPV(spirv, g_graphics->device);
			if (stage == ShaderType::Compute) {
				CreatePipelineInternal(*g_graphics, pipeline, module, cache);
			} else {
				// Attribute formats are not known here; the times without halves are rough anyway.
				GraphicsPipelineKey key {};
				key.static_params.topology  = vk::PrimitiveTopology::eTriangleList;
				key.rendering.depth_format  = vk::Format::eD32Sfloat;
				key.vertex_input            = VertexInput(32);
				CreatePipelineInternal(*g_graphics, pipeline, key, {&module}, cache);
			}
			time = MicrosSince(start);
		}
		g_graphics->device.destroyPipeline(pipeline.pipeline, nullptr);
		Destroy({pipeline.descriptor_set_layout, pipeline.pipeline_layout});
		g_graphics->device.destroyShaderModule(module.module, nullptr);
		module.module = nullptr;
		return std::max(1u, time);
	}

	static PipelineVertexInputState VertexInput(uint32_t attributes) {
		PipelineVertexInputState input;
		attributes            = std::min(attributes, 32u);
		input.binding_count   = static_cast<uint8_t>(attributes);
		input.attribute_count = static_cast<uint8_t>(attributes);
		for (uint32_t i = 0; i < attributes; i++) {
			input.bindings[i].stride    = 16;
			input.attributes[i].binding = static_cast<uint8_t>(i);
			input.attributes[i].format  = static_cast<uint8_t>(GuessFormat);
		}
		return input;
	}

	static std::string Times(std::vector<uint32_t>& values) {
		std::erase(values, 0u);
		if (values.empty()) return "none";
		std::ranges::sort(values);
		uint64_t   sum = 0;
		for (const auto value: values) sum += value;
		const auto at  = [&](size_t percent) {
            return values[(values.size() - 1) * percent / 100] / 1000.0;
		};
		return fmt::format("{} built, {:.1f} s of processor time, mean {:.1f} ms, half under {:.1f}, "
		                   "95% under {:.1f}, slowest {:.0f}",
		                   values.size(), sum / 1e6, sum / 1000.0 / values.size(), at(50), at(95),
		                   at(100));
	}

	void Summarize() {
		Say(fmt::format("\nPrepared on {} threads in {:.1f} s\n", m_threads, m_wall_seconds));
		for (const auto stage:
		     {ShaderType::Vertex, ShaderType::Pixel, ShaderType::Compute, ShaderType::Unknown}) {
			std::array<uint32_t, static_cast<size_t>(Status::Count)> counts {};
			std::vector<uint32_t> translate, plan, compile, driver, cold, cached;
			uint64_t spirv = 0, sample_spirv = 0, sample_packed = 0;
			uint32_t total = 0;
			for (const auto& result: m_results) {
				if (result.stage != stage) continue;
				total++;
				counts[static_cast<size_t>(result.status)]++;
				if (result.status != Status::Ready) continue;
				translate.push_back(result.translate_us);
				plan.push_back(result.plan_us);
				compile.push_back(result.compile_us);
				driver.push_back(result.driver_us);
				spirv += result.spirv_bytes;
				if (result.cached_us != 0) {
					cold.push_back(result.driver_us);
					cached.push_back(result.cached_us);
				}
				if (result.packed_bytes != 0) {
					sample_spirv += result.spirv_bytes;
					sample_packed += result.packed_bytes;
				}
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
			Say("  translate: " + Times(translate) + "\n");
			Say("  resources: " + Times(plan) + "\n");
			Say("  SPIR-V:    " + Times(compile) + "\n");
			Say("  driver:    " + Times(driver) + "\n");
			Say("  sample without the driver's cache: " + Times(cold) + "\n");
			Say("  same sample with it:               " + Times(cached) + "\n");
			Say(fmt::format("  SPIR-V size {:.0f} MB, compressed about {:.0f} MB\n",
			                spirv / 1048576.0,
			                sample_spirv != 0
			                    ? spirv / 1048576.0 * sample_packed / sample_spirv
			                    : 0.0));
		}
		size_t cache_bytes = 0;
		(void)g_graphics->device.getPipelineCacheData(m_cache, &cache_bytes, nullptr);
		uint32_t sampled = 0;
		for (const auto& result: m_results) sampled += result.cached_us != 0 ? 1u : 0u;
		Say(fmt::format("\nDriver cache of the {} sampled shaders: {:.1f} MB\n", sampled,
		                cache_bytes / 1048576.0));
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
	static std::set<std::string> Differences(const Result& guess, uint32_t user_data_count,
	                                         std::span<const uint32_t> static_state,
	                                         const ShaderModule&       module) {
		std::set<std::string> found;
		const auto differ = [&](bool different, const char* name) {
			if (different) found.insert(name);
		};
		differ(guess.user_data_count != user_data_count, "user data");
		if (guess.static_state.size() != static_state.size()) {
			found.insert("state length");
		} else {
			for (size_t i = 0; i < static_state.size(); i++) {
				if (guess.static_state[i] != static_state[i]) {
					found.insert(fmt::format("state {}", i));
				}
			}
		}
		const auto& a = guess.specialization;
		const auto& b = module.specialization;
		differ(a.buffers.size() != b.buffers.size(), "buffer count");
		for (size_t i = 0; i < std::min(a.buffers.size(), b.buffers.size()); i++) {
			const auto& x = a.buffers[i];
			const auto& y = b.buffers[i];
			differ(x.packed_stride != y.packed_stride, "buffer stride");
			differ(x.descriptor_format != y.descriptor_format, "buffer format");
			differ(x.descriptor_swizzle != y.descriptor_swizzle, "buffer swizzle");
			differ(x.zero_stride_oob != y.zero_stride_oob, "buffer bounds");
			differ(x.scalar_empty != y.scalar_empty, "buffer empty");
			differ(x.indirect_root != y.indirect_root, "buffer table");
		}
		differ(a.images.size() != b.images.size(), "image count");
		for (size_t i = 0; i < std::min(a.images.size(), b.images.size()); i++) {
			const auto& x = a.images[i];
			const auto& y = b.images[i];
			differ(x.numeric_class != y.numeric_class, "image type");
			differ(x.dimension != y.dimension, "image dimension");
			differ(x.mip_count != y.mip_count, "image mips");
			differ(x.conversion_format != y.conversion_format, "image conversion");
			differ(x.shader_swizzle != y.shader_swizzle, "image swizzle");
			differ(x.srgb_decode != y.srgb_decode, "image srgb");
			differ(x.cube != y.cube, "image cube");
			differ(x.skip_degamma != y.skip_degamma, "image degamma");
			differ(x.fmask != y.fmask, "image fmask");
			differ(x.heap != y.heap, "image heap");
			differ(x.indirect_root != y.indirect_root, "image table");
		}
		differ(a.samplers != b.samplers, "samplers");
		if (found.empty()) {
			differ(guess.push_start != module.info.bindings.push_data_start_dword, "push start");
		}
		return found;
	}

	void Compare() {
		if (!g_used) return;
		std::unordered_map<uint64_t, std::vector<size_t>> by_code;
		for (size_t i = 0; i < m_binaries.size(); i++) {
			by_code[m_binaries[i].code_hash].push_back(i);
		}
		struct Tally {
			uint32_t versions = 0, missing = 0, not_ready = 0, same = 0;
			std::set<uint64_t>              programs;
			std::map<std::string, uint32_t> single;
			std::map<std::string, uint32_t> combined;
			std::map<std::string, uint32_t> reasons;
		};
		std::map<ShaderType, Tally> tallies;
		g_used([&](ShaderType stage, uint64_t hash, uint32_t user_data_count,
		           std::span<const uint32_t> static_state, const ShaderModule& module) {
			auto& tally = tallies[stage];
			tally.versions++;
			tally.programs.insert(hash);
			const auto found = by_code.find(hash);
			if (found == by_code.end()) {
				tally.missing++;
				return;
			}
			std::optional<std::set<std::string>> best;
			Status                               status = Status::NotRun;
			for (const auto index: found->second) {
				const auto& result = m_results[index];
				if (result.status != Status::Ready || result.stage != stage) {
					status = result.status;
					continue;
				}
				auto differences = Differences(result, user_data_count, static_state, module);
				if (!best || differences.size() < best->size()) best = std::move(differences);
			}
			if (!best) {
				tally.not_ready++;
				tally.reasons[StatusNames[static_cast<size_t>(status)]]++;
				return;
			}
			if (best->empty()) {
				tally.same++;
				return;
			}
			std::string all;
			for (const auto& name: *best) {
				tally.single[name]++;
				all += (all.empty() ? "" : ", ") + name;
			}
			tally.combined[all]++;
		});
		Say("\nGuesses against the versions the game has used so far\n");
		const auto list = [&](const std::map<std::string, uint32_t>& counts, size_t most) {
			std::vector<std::pair<std::string, uint32_t>> sorted(counts.begin(), counts.end());
			std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second > b.second; });
			for (size_t i = 0; i < std::min(sorted.size(), most); i++) {
				Say(fmt::format("    {:5} {}\n", sorted[i].second, sorted[i].first));
			}
		};
		for (const auto& [stage, tally]: tallies) {
			Say(fmt::format("{}: {} programs, {} versions: {} guessed right, {} guessed wrong, {} not "
			                "prepared, {} not in the files\n",
			                ShaderRecompiler::StageName(stage), tally.programs.size(), tally.versions,
			                tally.same,
			                tally.versions - tally.same - tally.not_ready - tally.missing,
			                tally.not_ready, tally.missing));
			if (!tally.reasons.empty()) {
				Say("  not prepared because\n");
				list(tally.reasons, 12);
			}
			if (!tally.single.empty()) {
				Say("  wrong in\n");
				list(tally.single, 60);
				Say("  wrong together\n");
				list(tally.combined, 25);
			}
		}
	}

	// Whole pipelines against the same shaders built apart and joined.
	void TestHalves() {
		if (!g_graphics->pipeline_library_enabled || m_vertex_halves.empty()) return;
		std::vector<uint32_t> whole, vertex, pixel, rest, join;
		uint32_t              failed = 0;
		uint32_t              alone  = 0;
		for (size_t i = 0; i < m_pixel_halves.size() && whole.size() < MaxHalves; i++) {
			const auto& ps   = m_pixel_halves[i];
			const auto  need = ps.inputs >= 32u ? UINT32_MAX : (1u << ps.inputs) - 1u;
			const Half* vs   = nullptr;
			for (size_t j = 0; j < m_vertex_halves.size() && vs == nullptr; j++) {
				const auto& candidate = m_vertex_halves[(i + j) % m_vertex_halves.size()];
				if ((candidate.info.param_export_mask & need) == need) vs = &candidate;
			}
			if (vs == nullptr) {
				alone++;
				continue;
			}
			std::string message;
			if (!Recoverable([&] { TestPair(*vs, ps, whole, vertex, pixel, rest, join); }, message)) {
				failed++;
				CountFailure(message, ps.hash);
				Say("Halves: " + GroupName(message) + "\n");
			}
		}
		Say(fmt::format("\nVertex and pixel shaders built apart and joined ({} pairs, {} failed, {} "
		                "without a partner)\n",
		                whole.size(), failed, alone));
		Say("  whole pipeline: " + Times(whole) + "\n");
		Say("  vertex half:    " + Times(vertex) + "\n");
		Say("  pixel half:     " + Times(pixel) + "\n");
		Say("  other two:      " + Times(rest) + "\n");
		Say("  joining:        " + Times(join) + "\n");
	}

	static void TestPair(const Half& vs, const Half& ps, std::vector<uint32_t>& whole,
	                     std::vector<uint32_t>& vertex, std::vector<uint32_t>& pixel,
	                     std::vector<uint32_t>& rest, std::vector<uint32_t>& join) {
		const auto device = g_graphics->device;
		const auto load   = [&](const Half& half) {
            ShaderModule module;
            module.info   = half.info;
            module.module = CompileSPV(WithNonce(half.spirv), device);
            return module;
		};
		GraphicsPipelineKey key {};
		key.static_params.topology  = vk::PrimitiveTopology::eTriangleList;
		key.rendering.depth_format  = vk::Format::eD32Sfloat;
		key.rendering.color_count   = static_cast<uint32_t>(std::bit_width(ps.target_mask));
		for (uint32_t i = 0; i < key.rendering.color_count; i++) {
			if ((ps.target_mask >> i & 1u) == 0) continue;
			key.rendering.color_formats[i]  = vk::Format::eR16G16B16A16Sfloat;
			key.static_params.color_mask[i] = 0xfu;
		}
		// The driver gets one attribute per buffer, in the format the guess used.
		key.vertex_input = VertexInput(vs.attributes);

		const auto              whole_vs = load(vs);
		const auto              whole_ps = load(ps);
		PipelineCache::Pipeline pipeline;
		auto                    start = Clock::now();
		CreatePipelineInternal(*g_graphics, pipeline, key, {&whole_vs, nullptr, nullptr, &whole_ps},
		                       nullptr);
		const auto whole_us = MicrosSince(start);

		const auto   half_vs = load(vs);
		const auto   half_ps = load(ps);
		const auto   layout  = pipeline.pipeline_layout;
		vk::Pipeline parts[4];
		start    = Clock::now();
		parts[0] = CreatePart(Part::Vertex, layout, half_vs.module, 0, 0, nullptr);
		const auto vertex_us = MicrosSince(start);
		start    = Clock::now();
		parts[1] = CreatePart(Part::Pixel, layout, half_ps.module, 0, ps.target_mask, nullptr);
		const auto pixel_us = MicrosSince(start);
		start    = Clock::now();
		parts[2] = CreatePart(Part::VertexInput, nullptr, nullptr, vs.attributes, 0, nullptr);
		parts[3] = CreatePart(Part::Output, nullptr, nullptr, 0, ps.target_mask, nullptr);
		const auto rest_us = MicrosSince(start);

		start = Clock::now();
		vk::PipelineLibraryCreateInfoKHR libraries {};
		libraries.libraryCount = 4;
		libraries.pLibraries   = parts;
		vk::GraphicsPipelineCreateInfo info {};
		info.pNext  = &libraries;
		info.layout = layout;
		vk::Pipeline joined = nullptr;
		RequireVulkanSuccess(device.createGraphicsPipelines(nullptr, 1, &info, nullptr, &joined),
		                     "join pipeline libraries");
		const auto join_us = MicrosSince(start);
		whole.push_back(std::max(1u, whole_us));
		vertex.push_back(std::max(1u, vertex_us));
		pixel.push_back(std::max(1u, pixel_us));
		rest.push_back(std::max(1u, rest_us));
		join.push_back(std::max(1u, join_us));

		device.destroyPipeline(joined, nullptr);
		for (const auto part: parts) device.destroyPipeline(part, nullptr);
		device.destroyPipeline(pipeline.pipeline, nullptr);
		Destroy({pipeline.descriptor_set_layout, pipeline.pipeline_layout});
		for (const auto* module: {&whole_vs, &whole_ps, &half_vs, &half_ps}) {
			device.destroyShaderModule(module->module, nullptr);
		}
	}

	void Write() {
		std::ofstream(m_report) << m_text;
		auto path = m_report;
		std::ofstream table(path.replace_extension(".csv"));
		table << "code,settings,type,status,code_bytes,translate_us,plan_us,compile_us,driver_us,"
		         "cached_us,spirv_bytes,packed_bytes,buffers,images,samplers\n";
		for (size_t i = 0; i < m_binaries.size(); i++) {
			const auto& b = m_binaries[i];
			const auto& r = m_results[i];
			table << fmt::format("{:016x},{:016x},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
			                     b.code_hash, b.settings_hash, static_cast<uint32_t>(b.Type()),
			                     static_cast<uint32_t>(r.status), b.code.size() * 4u, r.translate_us,
			                     r.plan_us, r.compile_us, r.driver_us, r.cached_us, r.spirv_bytes,
			                     r.packed_bytes, r.specialization.buffers.size(),
			                     r.specialization.images.size(), r.specialization.samplers.size());
		}
	}
};

} // namespace

bool Enabled() { return EnvNumber("KYTY_PREPARE_SHADERS") != 0; }

void SetSource(GraphicContext& graphics, std::function<void(const UsedVisitor&)> used) {
	g_graphics = &graphics;
	g_used     = std::move(used);
}

void Run(const std::filesystem::path& game, const std::string& title_id) {
	EXIT_IF(g_graphics == nullptr);
	Log::WriteToConsoleAndLog("Looking for the game's shaders\n");
	const std::filesystem::path folder = "_PipelineCache";
	std::error_code             ignored;
	std::filesystem::create_directories(folder, ignored);
	ShaderFiles::Stats stats;
	const auto         start    = Clock::now();
	auto               binaries = ShaderFiles::Scan(game, stats);
	Preparer(std::move(binaries), folder / (title_id + ".prepare.txt"))
	    .Run(stats, SecondsSince(start));
}

} // namespace Libs::Graphics::ShaderPrepare
