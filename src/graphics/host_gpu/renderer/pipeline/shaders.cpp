#include "common/assert.h"
#include "common/common.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "gpu_blit_shaders/gpu_mesh_indirect_spv.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/computePipeline.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/pipelineParts.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/renderTarget.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/rectListShader.h"
#include "graphics/shader/shader.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <span>
#include <vector>

namespace Libs::Graphics {

// KYTY_MESH_WAVE_SIZE=1: wave32 guest mesh shaders run in 32-lane host waves, as on the console,
// where the host can fix a mesh stage's subgroup size. Without it the driver picks the size, and
// two guest waves can share one 64-lane host wave.
static bool MeshWave32Enabled(const GraphicContext& graphics) {
	static const bool enabled = [&] {
		const char* text = std::getenv("KYTY_MESH_WAVE_SIZE");
		if (text == nullptr || text[0] != '1') {
			return false;
		}
		const auto properties =
		    graphics.physical_device
		        .getProperties2<vk::PhysicalDeviceProperties2,
		                        vk::PhysicalDeviceSubgroupSizeControlProperties>();
		const auto& control = properties.get<vk::PhysicalDeviceSubgroupSizeControlProperties>();
		const bool  supported =
		    graphics.compute_subgroup_size_control_enabled && control.minSubgroupSize <= 32u &&
		    control.maxSubgroupSize >= 32u &&
		    static_cast<bool>(control.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eMeshEXT);
		LOGF("Mesh shaders: wave32 host waves %s\n", supported ? "on" : "not supported");
		return supported;
	}();
	return enabled;
}

static vk::BlendFactor GetBlendFactor(uint32_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kZero: return vk::BlendFactor::eZero;
		case Prospero::BlendFactor::kOne: return vk::BlendFactor::eOne;
		case Prospero::BlendFactor::kSrcColor: return vk::BlendFactor::eSrcColor;
		case Prospero::BlendFactor::kOneMinusSrcColor: return vk::BlendFactor::eOneMinusSrcColor;
		case Prospero::BlendFactor::kSrcAlpha: return vk::BlendFactor::eSrcAlpha;
		case Prospero::BlendFactor::kOneMinusSrcAlpha: return vk::BlendFactor::eOneMinusSrcAlpha;
		case Prospero::BlendFactor::kDstAlpha: return vk::BlendFactor::eDstAlpha;
		case Prospero::BlendFactor::kOneMinusDstAlpha: return vk::BlendFactor::eOneMinusDstAlpha;
		case Prospero::BlendFactor::kDstColor: return vk::BlendFactor::eDstColor;
		case Prospero::BlendFactor::kOneMinusDstColor: return vk::BlendFactor::eOneMinusDstColor;
		case Prospero::BlendFactor::kSrcAlphaSaturate: return vk::BlendFactor::eSrcAlphaSaturate;
		case Prospero::BlendFactor::kConstantColor: return vk::BlendFactor::eConstantColor;
		case Prospero::BlendFactor::kOneMinusConstantColor:
			return vk::BlendFactor::eOneMinusConstantColor;
		case Prospero::BlendFactor::kSrc1Color: return vk::BlendFactor::eSrc1Color;
		case Prospero::BlendFactor::kOneMinusSrc1Color: return vk::BlendFactor::eOneMinusSrc1Color;
		case Prospero::BlendFactor::kSrc1Alpha: return vk::BlendFactor::eSrc1Alpha;
		case Prospero::BlendFactor::kOneMinusSrc1Alpha: return vk::BlendFactor::eOneMinusSrc1Alpha;
		case Prospero::BlendFactor::kConstantAlpha: return vk::BlendFactor::eConstantAlpha;
		case Prospero::BlendFactor::kOneMinusConstantAlpha:
			return vk::BlendFactor::eOneMinusConstantAlpha;
		default: EXIT("unknown factor: %u\n", factor);
	}
	return vk::BlendFactor::eZero;
}

static vk::BlendOp GetBlendOp(uint32_t op) {
	switch (static_cast<Prospero::BlendOp>(op)) {
		case Prospero::BlendOp::kAdd: return vk::BlendOp::eAdd;
		case Prospero::BlendOp::kSubtract: return vk::BlendOp::eSubtract;
		case Prospero::BlendOp::kMin: return vk::BlendOp::eMin;
		case Prospero::BlendOp::kMax: return vk::BlendOp::eMax;
		case Prospero::BlendOp::kReverseSubtract: return vk::BlendOp::eReverseSubtract;
		default: EXIT("unknown op: %u\n", op);
	}
	return vk::BlendOp::eAdd;
}

static void AddLayoutBindings(std::vector<vk::DescriptorSetLayoutBinding>& descriptor_bindings,
                              const ShaderRecompiler::IR::CompiledShaderInfo& program,
                              vk::ShaderStageFlagBits              stage) {
	for (auto mask = program.bindings.descriptor_mask; mask != 0; mask &= mask - 1) {
		const auto index = std::countr_zero(mask);
		const auto kind = static_cast<ShaderRecompiler::IR::DescriptorBindingKind>(index);
		descriptor_bindings.push_back(
		    {ShaderRecompiler::IR::NativeBinding(program.stage, kind), NativeDescriptorType(kind),
		     program.bindings.descriptor_counts[index], stage, nullptr});
	}
}

// Creates the descriptor set layout and the pipeline layout that uses it.
static void CreateLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          std::span<const vk::DescriptorSetLayoutBinding> bindings) {
	const auto& limits = graphics.GetPhysicalDeviceProperties().limits;
	uint64_t descriptor_count = 0;
	uint64_t storage_buffers = 0;
	uint64_t samplers = 0;
	std::array<uint64_t, 32> stage_buffers {}, stage_resources {}, stage_samplers {};
	for (const auto& binding: bindings) {
		descriptor_count += binding.descriptorCount;
		const bool storage = binding.descriptorType == vk::DescriptorType::eStorageBuffer;
		const bool sampler = binding.descriptorType == vk::DescriptorType::eSampler;
		if (storage) storage_buffers += binding.descriptorCount;
		if (sampler) samplers += binding.descriptorCount;
		for (auto stages = static_cast<uint32_t>(binding.stageFlags); stages != 0; stages &= stages - 1u) {
			const auto stage = std::countr_zero(stages);
			if (storage) stage_buffers[stage] += binding.descriptorCount;
			if (sampler) stage_samplers[stage] += binding.descriptorCount;
			else
				stage_resources[stage] += binding.descriptorCount;
			if (stage_buffers[stage] > limits.maxPerStageDescriptorStorageBuffers ||
			    stage_resources[stage] > limits.maxPerStageResources ||
			    stage_samplers[stage] > limits.maxPerStageDescriptorSamplers) {
				EXIT("native descriptor stage %u exceeds device limits: buffers=%" PRIu64
				     "/%u resources=%" PRIu64 "/%u samplers=%" PRIu64 "/%u\n", stage, stage_buffers[stage],
				     limits.maxPerStageDescriptorStorageBuffers, stage_resources[stage], limits.maxPerStageResources,
				     stage_samplers[stage], limits.maxPerStageDescriptorSamplers);
			}
		}
	}
	if (storage_buffers > limits.maxDescriptorSetStorageBuffers) {
		EXIT("native storage-buffer descriptors exceed device limit: %" PRIu64 "/%u\n",
		     storage_buffers, limits.maxDescriptorSetStorageBuffers);
	}
	if (samplers > limits.maxDescriptorSetSamplers) {
		EXIT("native sampler descriptors exceed device limit: %" PRIu64 "/%u\n",
		     samplers, limits.maxDescriptorSetSamplers);
	}
	pipeline.uses_push_descriptors = descriptor_count <= graphics.max_push_descriptors;

	vk::DescriptorSetLayoutCreateInfo create {};
	create.flags        = pipeline.uses_push_descriptors
	                          ? vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR
	                          : vk::DescriptorSetLayoutCreateFlags {};
	create.bindingCount = static_cast<uint32_t>(bindings.size());
	create.pBindings    = bindings.data();
	EXIT_IF(graphics.device.createDescriptorSetLayout(
	            &create, nullptr, &pipeline.descriptor_set_layout) != vk::Result::eSuccess);
	TableCheck::NoteLayout(pipeline.descriptor_set_layout, bindings);
	const vk::PushConstantRange push_constants {pipeline.push_stages, 0,
	                                            ShaderRecompiler::IR::NativePushConstantSize};
	const std::array set_layouts {pipeline.descriptor_set_layout, graphics.image_heap_layout};

	vk::PipelineLayoutCreateInfo pipeline_layout_info {};
	pipeline_layout_info.setLayoutCount         = pipeline.uses_image_heap ? 2u : 1u;
	pipeline_layout_info.pSetLayouts            = set_layouts.data();
	pipeline_layout_info.pushConstantRangeCount = 1;
	pipeline_layout_info.pPushConstantRanges    = &push_constants;

	EXIT_NOT_IMPLEMENTED(graphics.device.createPipelineLayout(&pipeline_layout_info, nullptr,
	                                                          &pipeline.pipeline_layout) !=
	                     vk::Result::eSuccess);
}

// Formats with a narrower host variant drop the components the shader does not read.
static vk::Format NarrowInputFormat(vk::Format format, uint32_t used_components) {
	switch (format) {
		case vk::Format::eR32G32B32A32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				case 3: return vk::Format::eR32G32B32Sfloat;
				default: return format;
			}
		case vk::Format::eR32G32B32Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR32Sfloat;
				case 2: return vk::Format::eR32G32Sfloat;
				default: return format;
			}
		case vk::Format::eR16G16B16A16Sfloat:
			switch (used_components) {
				case 1: return vk::Format::eR16Sfloat;
				case 2: return vk::Format::eR16G16Sfloat;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Unorm:
			switch (used_components) {
				case 1: return vk::Format::eR8Unorm;
				case 2: return vk::Format::eR8G8Unorm;
				default: return format;
			}
		case vk::Format::eR8G8B8A8Snorm:
			return used_components == 2 ? vk::Format::eR8G8Snorm : format;
		case vk::Format::eR8G8B8A8Uint:
			switch (used_components) {
				case 1: return vk::Format::eR8Uint;
				case 2: return vk::Format::eR8G8Uint;
				default: return format;
			}
		default: return format;
	}
}

// The host format of a vertex input attribute; 0 used components keeps every component.
static vk::Format InputFormat(uint8_t raw_format, uint32_t used_components) {
	switch (raw_format) {
		// Temporary: invalid PS5 buffer format 113 (VertexAttribFormat::k16_16SInt).
		case 113: return NarrowInputFormat(vk::Format::eR32G32B32A32Sfloat, used_components);
		case 121: return vk::Format::eR16G16Sfloat;
		default: break;
	}
	const auto guest_format = static_cast<Prospero::BufferFormat>(raw_format);
	const auto format       = VulkanFormat(guest_format);
	if (format == vk::Format::eUndefined ||
	    ShaderRecompiler::Format::GetFormatInfo(guest_format).component_count == 0) {
		EXIT("unknown vertex format: fmt = %u\n", raw_format);
	}
	return NarrowInputFormat(format, used_components);
}

namespace {

// The fixed state of a graphics pipeline. The structures point at each other.
struct GraphicsState {
	// `fetch_components`: the components each vertex attribute uses, 0 for all.
	GraphicsState(const GraphicContext& graphics, const GraphicsPipelineKey& key,
	              std::span<const uint8_t> fetch_components);
	KYTY_CLASS_NO_COPY(GraphicsState);

	std::array<vk::VertexInputAttributeDescription, ShaderVertexInputInfo::RES_MAX> attributes {};
	std::array<vk::VertexInputBindingDescription, ShaderVertexInputInfo::RES_MAX>   bindings {};
	std::array<vk::PipelineColorBlendAttachmentState, RENDER_COLOR_ATTACHMENTS_MAX> blend {};
	std::vector<vk::DynamicState>                                                   dynamic_states;
	vk::PipelineVertexInputStateCreateInfo                     vertex_input {};
	vk::PipelineInputAssemblyStateCreateInfo                   input_assembly {};
	vk::PipelineViewportDepthClipControlCreateInfoEXT          depth_clip_control {};
	vk::PipelineViewportStateCreateInfo                        viewport {};
	vk::PipelineRasterizationDepthClipStateCreateInfoEXT       depth_clip {};
	vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT provoking_vertex {};
	vk::PipelineRasterizationStateCreateInfo                   rasterizer {};
	vk::PipelineMultisampleStateCreateInfo                     multisampling {};
	vk::PipelineColorBlendStateCreateInfo                      color_blending {};
	vk::PipelineDepthStencilStateCreateInfo                    depth_stencil {};
	vk::PipelineDynamicStateCreateInfo                         dynamic {};
	vk::PipelineRenderingCreateInfo                            rendering {};
};

GraphicsState::GraphicsState(const GraphicContext& graphics, const GraphicsPipelineKey& key,
                             std::span<const uint8_t> fetch_components) {
	const auto& static_params = key.static_params;
	const auto& input         = key.vertex_input;
	for (uint32_t binding = 0; binding < input.binding_count; binding++) {
		bindings[binding].binding   = binding;
		bindings[binding].stride    = input.bindings[binding].stride;
		bindings[binding].inputRate = input.bindings[binding].instance
		                                  ? vk::VertexInputRate::eInstance
		                                  : vk::VertexInputRate::eVertex;
	}
	for (uint32_t index = 0; index < input.attribute_count; index++) {
		attributes[index].binding  = input.attributes[index].binding;
		attributes[index].location = index;
		attributes[index].offset   = input.attributes[index].offset;
		attributes[index].format =
		    InputFormat(input.attributes[index].format, fetch_components[index]);
	}
	vertex_input.vertexBindingDescriptionCount   = input.binding_count;
	vertex_input.pVertexBindingDescriptions      = bindings.data();
	vertex_input.vertexAttributeDescriptionCount = input.attribute_count;
	vertex_input.pVertexAttributeDescriptions    = attributes.data();

	input_assembly.topology = static_params.topology;
	input_assembly.primitiveRestartEnable =
	    static_params.primitive_restart_enable ? VK_TRUE : VK_FALSE;

	depth_clip_control.negativeOneToOne = static_params.negative_one_to_one ? VK_TRUE : VK_FALSE;
	viewport.pNext                      = &depth_clip_control;

	depth_clip.depthClipEnable = static_params.depth_clip_enable ? VK_TRUE : VK_FALSE;
	// MoltenVK lacks VK_EXT_depth_clip_enable; omit the depth-clip struct on macOS and accept
	// Vulkan's default depth clipping (enabled) instead of the PS5's clamp behavior.
#if !defined(__APPLE__)
	// The DB clamps depth to the viewport range after polygon offset is applied.
	rasterizer.depthClampEnable = VK_TRUE;
	rasterizer.pNext            = &depth_clip;
#endif
	EXIT_NOT_IMPLEMENTED(static_params.provoking_vtx_last &&
	                     !graphics.provoking_vertex_last_enabled);
	if (graphics.provoking_vertex_last_enabled) {
		provoking_vertex.provokingVertexMode = static_params.provoking_vtx_last
		                                           ? vk::ProvokingVertexModeEXT::eLastVertex
		                                           : vk::ProvokingVertexModeEXT::eFirstVertex;
		provoking_vertex.pNext               = rasterizer.pNext;
		rasterizer.pNext                     = &provoking_vertex;
	}
	rasterizer.polygonMode = static_params.polygon_mode;

	multisampling.sampleShadingEnable  = static_params.sample_shading_enable ? VK_TRUE : VK_FALSE;
	multisampling.rasterizationSamples = vulkan_sample_count(static_params.samples);
	multisampling.minSampleShading     = 1.0f;
	multisampling.alphaToCoverageEnable =
	    static_params.alpha_to_coverage_enable ? VK_TRUE : VK_FALSE;

	for (uint32_t i = 0; i < key.rendering.color_count; i++) {
		EXIT_NOT_IMPLEMENTED((static_params.color_mask[i] & ~0x0fu) != 0);
		blend[i].colorWriteMask      = vk::ColorComponentFlags {static_params.color_mask[i]};
		blend[i].blendEnable         = static_params.blend_enable[i] ? VK_TRUE : VK_FALSE;
		blend[i].srcColorBlendFactor = GetBlendFactor(static_params.color_srcblend[i]);
		blend[i].dstColorBlendFactor = GetBlendFactor(static_params.color_destblend[i]);
		blend[i].colorBlendOp        = GetBlendOp(static_params.color_comb_fcn[i]);
		const bool separate          = static_params.separate_alpha_blend[i];
		blend[i].srcAlphaBlendFactor = separate ? GetBlendFactor(static_params.alpha_srcblend[i])
		                                        : blend[i].srcColorBlendFactor;
		blend[i].dstAlphaBlendFactor = separate ? GetBlendFactor(static_params.alpha_destblend[i])
		                                        : blend[i].dstColorBlendFactor;
		blend[i].alphaBlendOp = separate ? GetBlendOp(static_params.alpha_comb_fcn[i])
		                                 : blend[i].colorBlendOp;
	}
	color_blending.attachmentCount = key.rendering.color_count;
	color_blending.pAttachments    = blend.data();

	dynamic_states = {
	    vk::DynamicState::eViewportWithCount,
	    vk::DynamicState::eScissorWithCount,
	    vk::DynamicState::eLineWidth,
	    vk::DynamicState::eCullMode,
	    vk::DynamicState::eFrontFace,
	    vk::DynamicState::eDepthTestEnable,
	    vk::DynamicState::eDepthWriteEnable,
	    vk::DynamicState::eDepthCompareOp,
	    vk::DynamicState::eDepthBiasEnable,
	    vk::DynamicState::eDepthBias,
	    vk::DynamicState::eStencilTestEnable,
	    vk::DynamicState::eStencilOp,
	    vk::DynamicState::eStencilCompareMask,
	    vk::DynamicState::eStencilReference,
	    vk::DynamicState::eStencilWriteMask,
	    vk::DynamicState::eBlendConstants,
	};
#if !defined(__APPLE__)
	dynamic_states.push_back(vk::DynamicState::eDepthBoundsTestEnable);
	dynamic_states.push_back(vk::DynamicState::eDepthBounds);
#endif
	if (graphics.attachment_feedback_loop_enabled) {
		dynamic_states.push_back(vk::DynamicState::eAttachmentFeedbackLoopEnableEXT);
	}
	dynamic.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
	dynamic.pDynamicStates    = dynamic_states.data();

	rendering.colorAttachmentCount    = key.rendering.color_count;
	rendering.pColorAttachmentFormats = key.rendering.color_formats.data();
	rendering.depthAttachmentFormat   = key.rendering.depth_format;
	rendering.stencilAttachmentFormat = key.rendering.stencil_format;
}

} // namespace

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const GraphicsPipelineKey&                 key,
                            const std::array<const ShaderModule*, 4>& stages,
                            vk::PipelineCache                          driver_cache) {
	const auto& rendering     = key.rendering;
	const auto& static_params = key.static_params;
	const auto& vertex        = *stages[0];
	const auto* pixel         = stages[3];
	const bool  with_depth    = rendering.depth_format != vk::Format::eUndefined ||
	                            rendering.stencil_format != vk::Format::eUndefined;
	const bool  mesh          = vertex.info.stage == ShaderType::Mesh;
	EXIT_NOT_IMPLEMENTED(mesh && !graphics.mesh_shader_enabled);
	const bool rect_list = static_params.patch_control_points != 0 && stages[1] == nullptr;

	vk::ShaderModule tess_control_shader_module = nullptr;
	vk::ShaderModule tess_eval_shader_module    = nullptr;
	const auto       task_module =
	    vertex.mesh_task ? CompileSPV(GPU_MESH_INDIRECT_SPV, graphics.device) : vk::ShaderModule {};

	if (rect_list) {
		std::span<const RectListParameter> parameters;
		if (pixel != nullptr) parameters = pixel->rect_parameters;
		const auto shaders = BuildRectListShaders(parameters, vertex.info.param_export_mask);
		tess_control_shader_module = CompileSPV(shaders.control, graphics.device);
		tess_eval_shader_module    = CompileSPV(shaders.evaluation, graphics.device);
	}

	vk::PipelineShaderStageCreateInfo shader_stages[4] {};
	uint32_t                          shader_stage_count = 0;
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo mesh_subgroup_size {};
	mesh_subgroup_size.requiredSubgroupSize = 32u;
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const bool mesh_wave32 = stage->info.stage == ShaderType::Mesh &&
			                         stage->info.wave_size == 32u && MeshWave32Enabled(graphics);
			shader_stages[shader_stage_count++] = {
			    .pNext  = mesh_wave32 ? &mesh_subgroup_size : nullptr,
			    .stage  = NativeShaderStage(stage->info.stage),
			    .module = stage->module,
			    .pName  = "main"};
		}
	}
	if (task_module) {
		shader_stages[shader_stage_count++] = {.stage  = vk::ShaderStageFlagBits::eTaskEXT,
		                                       .module = task_module,
		                                       .pName  = "main"};
	}
	if (rect_list) {
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationControl,
		                                       .module = tess_control_shader_module,
		                                       .pName  = "main"};
		shader_stages[shader_stage_count++] = {.stage =
		                                           vk::ShaderStageFlagBits::eTessellationEvaluation,
		                                       .module = tess_eval_shader_module,
		                                       .pName  = "main"};
	}

	const GraphicsState state(graphics, key, vertex.info.info.vertex_fetch_components);

	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	pipeline.push_stages = vk::ShaderStageFlagBits::eFragment;
	if (task_module) {
		pipeline.push_stages |= vk::ShaderStageFlagBits::eTaskEXT;
	}
	for (const auto* stage: stages) {
		if (stage != nullptr) {
			const auto native_stage = NativeShaderStage(stage->info.stage);
			AddLayoutBindings(descriptor_bindings, stage->info, native_stage);
			pipeline.uses_image_heap |= stage->info.info.uses_image_heap;
			pipeline.push_stages |= native_stage;
		}
	}
	CreateLayouts(graphics, pipeline, descriptor_bindings);

	vk::GraphicsPipelineCreateInfo pipeline_info {};
	pipeline_info.pNext               = &state.rendering;
	pipeline_info.stageCount          = shader_stage_count;
	pipeline_info.pStages             = shader_stages;
	pipeline_info.pVertexInputState   = mesh ? nullptr : &state.vertex_input;
	pipeline_info.pInputAssemblyState = mesh ? nullptr : &state.input_assembly;
	vk::PipelineTessellationStateCreateInfo tessellation_state {};
	tessellation_state.patchControlPoints = static_params.patch_control_points;
	pipeline_info.pTessellationState =
	    static_params.patch_control_points != 0 ? &tessellation_state : nullptr;
	pipeline_info.pViewportState      = &state.viewport;
	pipeline_info.pRasterizationState = &state.rasterizer;
	pipeline_info.pMultisampleState   = &state.multisampling;
	pipeline_info.pDepthStencilState  = (with_depth ? &state.depth_stencil : nullptr);
	pipeline_info.pColorBlendState    = &state.color_blending;
	pipeline_info.pDynamicState       = &state.dynamic;
	pipeline_info.layout              = pipeline.pipeline_layout;

	PipelineFeedback feedback;
	pipeline_info.pNext = feedback.Chain(pipeline_info.pNext, shader_stage_count);

	const auto result = graphics.device.createGraphicsPipelines(driver_cache, 1, &pipeline_info,
	                                                            nullptr, &pipeline.pipeline);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	const auto origin = feedback.Origin();
	if (!origin.empty()) {
		LOGF("PipelineMade: 0x%" PRIx64 " vs=0x%016" PRIx64 " ps=0x%016" PRIx64 " %s %s\n",
		     reinterpret_cast<uint64_t>(static_cast<VkPipeline>(pipeline.pipeline)),
		     vertex.info.shader_hash, pixel != nullptr ? pixel->info.shader_hash : uint64_t {0},
		     pipeline.uses_push_descriptors ? "pushed" : "bound", origin.c_str());
	}
	NotePipelineMade(pipeline.pipeline, origin);

	graphics.device.destroyShaderModule(tess_control_shader_module, nullptr);
	graphics.device.destroyShaderModule(tess_eval_shader_module, nullptr);
	graphics.device.destroyShaderModule(task_module, nullptr);
}

GraphicsPipelineKey PartKey(PipelinePart part, const GraphicsPipelineKey& key) {
	GraphicsPipelineKey result {};
	const auto&         from = key.static_params;
	auto&               to   = result.static_params;
	const auto          take_samples = [&] {
		to.samples                  = from.samples;
		to.sample_shading_enable    = from.sample_shading_enable;
		to.alpha_to_coverage_enable = from.alpha_to_coverage_enable;
	};
	switch (part) {
		case PipelinePart::VertexInput:
			result.stage_ids[0]         = key.stage_ids[0]; // The attribute components it reads.
			result.vertex_input         = key.vertex_input;
			to.topology                 = from.topology;
			to.primitive_restart_enable = from.primitive_restart_enable;
			break;
		case PipelinePart::Vertex:
			result.stage_ids[0]    = key.stage_ids[0];
			to.negative_one_to_one = from.negative_one_to_one;
			to.depth_clip_enable   = from.depth_clip_enable;
			to.provoking_vtx_last  = from.provoking_vtx_last;
			to.polygon_mode        = from.polygon_mode;
			break;
		case PipelinePart::Pixel:
			result.stage_ids[3] = key.stage_ids[3];
			take_samples();
			break;
		case PipelinePart::Output:
			result              = key;
			result.stage_ids    = {};
			result.vertex_input = {};
			to                  = {};
			take_samples();
			for (uint32_t i = 0; i < key.rendering.color_count; i++) {
				to.color_mask[i]           = from.color_mask[i];
				to.blend_enable[i]         = from.blend_enable[i];
				to.color_srcblend[i]       = from.color_srcblend[i];
				to.color_comb_fcn[i]       = from.color_comb_fcn[i];
				to.color_destblend[i]      = from.color_destblend[i];
				to.separate_alpha_blend[i] = from.separate_alpha_blend[i];
				to.alpha_srcblend[i]       = from.alpha_srcblend[i];
				to.alpha_comb_fcn[i]       = from.alpha_comb_fcn[i];
				to.alpha_destblend[i]      = from.alpha_destblend[i];
			}
			break;
	}
	return result;
}

std::vector<uint32_t> PartCode(PipelinePart part, std::span<const uint32_t> spirv) {
	constexpr uint32_t OpFunction = 54, OpDecorate = 71, DescriptorSet = 34;
	std::vector<uint32_t> code(spirv.begin(), spirv.end());
	for (size_t at = 5; at < code.size();) {
		const auto op    = code[at] & 0xffffu;
		const auto words = code[at] >> 16u;
		if (op == OpFunction || words == 0) break;
		if (op == OpDecorate && words == 4 && code[at + 2] == DescriptorSet) {
			auto& set = code[at + 3];
			set = set == ShaderRecompiler::IR::ImageHeapSet ? PartImageHeapSet
			      : part == PipelinePart::Pixel             ? PartPixelSet
			                                                : PartVertexSet;
		}
		at += words;
	}
	return code;
}

vk::DescriptorSetLayout CreatePartSetLayout(const GraphicContext& graphics,
                                            const ShaderModule*   module) {
	std::vector<vk::DescriptorSetLayoutBinding> bindings;
	if (module != nullptr) {
		AddLayoutBindings(bindings, module->info, NativeShaderStage(module->info.stage));
	}
	vk::DescriptorSetLayoutCreateInfo create {};
	create.bindingCount            = static_cast<uint32_t>(bindings.size());
	create.pBindings               = bindings.data();
	vk::DescriptorSetLayout result = nullptr;
	RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(&create, nullptr, &result),
	                     "create a pipeline part's set layout");
	return result;
}

vk::PipelineLayout CreatePartLayout(const GraphicContext& graphics, vk::DescriptorSetLayout vertex,
                                    vk::DescriptorSetLayout pixel) {
	const vk::PushConstantRange push {PartPushStages(graphics), 0,
	                                  ShaderRecompiler::IR::NativePushConstantSize};
	std::array<vk::DescriptorSetLayout, 3> sets {};
	sets[PartVertexSet]    = vertex;
	sets[PartPixelSet]     = pixel;
	sets[PartImageHeapSet] = graphics.image_heap_layout;
	vk::PipelineLayoutCreateInfo create {};
	create.flags                  = vk::PipelineLayoutCreateFlagBits::eIndependentSetsEXT;
	create.setLayoutCount         = static_cast<uint32_t>(sets.size());
	create.pSetLayouts            = sets.data();
	create.pushConstantRangeCount = 1;
	create.pPushConstantRanges    = &push;
	vk::PipelineLayout result     = nullptr;
	RequireVulkanSuccess(graphics.device.createPipelineLayout(&create, nullptr, &result),
	                     "create a pipeline part's layout");
	return result;
}

vk::Pipeline CreatePipelinePart(const GraphicContext& graphics, PipelinePart part,
                                const GraphicsPipelineKey& key, const ShaderModule* module,
                                vk::ShaderModule code, vk::PipelineLayout layout,
                                vk::PipelineCache cache, bool cached_only) {
	static constexpr std::array<uint8_t, 32> AllComponents {};
	const GraphicsState state(graphics, key,
	                          module != nullptr ? std::span<const uint8_t>(
	                                                  module->info.info.vertex_fetch_components)
	                                            : AllComponents);
	vk::GraphicsPipelineLibraryCreateInfoEXT library {};
	// Only the output part knows the attachments.
	const vk::PipelineRenderingCreateInfo no_attachments {};
	library.pNext = part == PipelinePart::Output ? &state.rendering : &no_attachments;

	vk::PipelineShaderStageCreateInfo stage {};
	stage.module = code;
	stage.pName  = "main";
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo mesh_subgroup_size {};
	mesh_subgroup_size.requiredSubgroupSize = 32u;
	vk::GraphicsPipelineCreateInfo info {};
	info.pNext = &library;
	info.flags = vk::PipelineCreateFlagBits::eLibraryKHR;
	if (cached_only) info.flags |= vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired;
	info.pDynamicState = &state.dynamic;
	info.pStages       = &stage;
	switch (part) {
		case PipelinePart::VertexInput:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eVertexInputInterface;
			info.pVertexInputState   = &state.vertex_input;
			info.pInputAssemblyState = &state.input_assembly;
			break;
		case PipelinePart::Vertex:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::ePreRasterizationShaders;
			stage.stage   = vk::ShaderStageFlagBits::eVertex;
			if (module != nullptr && module->info.stage == ShaderType::Mesh) {
				stage.stage = vk::ShaderStageFlagBits::eMeshEXT;
				if (module->info.wave_size == 32u && MeshWave32Enabled(graphics)) {
					stage.pNext = &mesh_subgroup_size;
				}
			}
			info.stageCount          = 1;
			info.pViewportState      = &state.viewport;
			info.pRasterizationState = &state.rasterizer;
			info.layout              = layout;
			break;
		case PipelinePart::Pixel:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentShader;
			stage.stage   = vk::ShaderStageFlagBits::eFragment;
			info.stageCount         = code ? 1u : 0u;
			info.pMultisampleState  = &state.multisampling;
			info.pDepthStencilState = &state.depth_stencil;
			info.layout             = layout;
			break;
		case PipelinePart::Output:
			library.flags = vk::GraphicsPipelineLibraryFlagBitsEXT::eFragmentOutputInterface;
			info.pMultisampleState = &state.multisampling;
			info.pColorBlendState  = &state.color_blending;
			break;
	}
	vk::Pipeline pipeline = nullptr;
	const auto   result =
	    graphics.device.createGraphicsPipelines(cache, 1, &info, nullptr, &pipeline);
	if (cached_only && result == vk::Result::ePipelineCompileRequired) return nullptr;
	RequireVulkanSuccess(result, "create a pipeline part");
	return pipeline;
}

vk::Pipeline JoinPipelineParts(const GraphicContext& graphics,
                               std::span<const vk::Pipeline> parts, vk::PipelineLayout layout) {
	vk::PipelineLibraryCreateInfoKHR libraries {};
	libraries.libraryCount = static_cast<uint32_t>(parts.size());
	libraries.pLibraries   = parts.data();
	vk::GraphicsPipelineCreateInfo info {};
	info.pNext            = &libraries;
	info.layout           = layout;
	vk::Pipeline pipeline = nullptr;
	RequireVulkanSuccess(
	    graphics.device.createGraphicsPipelines(nullptr, 1, &info, nullptr, &pipeline),
	    "join pipeline parts");
	NotePipelineMade(pipeline);
	return pipeline;
}

ComputePipelineSource::ComputePipelineSource(const ShaderModule& shader)
    : module(shader.module), wave_size(static_cast<uint32_t>(shader.info.wave_size)),
      uses_gds(shader.info.info.uses_gds) {}

void CreateComputeLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          const ShaderModule& module) {
	std::vector<vk::DescriptorSetLayoutBinding> descriptor_bindings;
	AddLayoutBindings(descriptor_bindings, module.info, vk::ShaderStageFlagBits::eCompute);
	pipeline.uses_image_heap = module.info.info.uses_image_heap;
	pipeline.push_stages     = vk::ShaderStageFlagBits::eCompute;
	CreateLayouts(graphics, pipeline, descriptor_bindings);
}

vk::Pipeline CreateComputePipeline(const GraphicContext& graphics, vk::PipelineLayout layout,
                                   const ComputePipelineSource& source,
                                   vk::PipelineCache driver_cache, vk::PipelineCreateFlags flags) {
	vk::PipelineShaderStageCreateInfo                     comp_shader_stage_info {};
	vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo comp_subgroup_size {};
	comp_shader_stage_info.stage  = vk::ShaderStageFlagBits::eCompute;
	comp_shader_stage_info.module = source.module;
	comp_shader_stage_info.pName  = "main";
	if (graphics.compute_subgroup_size_control_enabled &&
	    source.wave_size >= graphics.min_subgroup_size &&
	    source.wave_size <= graphics.max_subgroup_size) {
		comp_subgroup_size.requiredSubgroupSize = source.wave_size;
		comp_shader_stage_info.pNext            = &comp_subgroup_size;
	}

	vk::ComputePipelineCreateInfo info {};
	info.flags = flags;
	if (source.uses_gds) {
		info.flags |= vk::PipelineCreateFlagBits::eDispatchBase;
	}
	info.stage  = comp_shader_stage_info;
	info.layout = layout;

	PipelineFeedback feedback;
	info.pNext = feedback.Chain(info.pNext, 1);

	vk::Pipeline pipeline = nullptr;
	const auto   result =
	    graphics.device.createComputePipelines(driver_cache, 1, &info, nullptr, &pipeline);
	if ((flags & vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired) &&
	    result == vk::Result::ePipelineCompileRequired) {
		return nullptr;
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	NotePipelineMade(pipeline, feedback.Origin());
	return pipeline;
}

void CreatePipelineInternal(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                            const ShaderModule& module, vk::PipelineCache driver_cache) {
	CreateComputeLayouts(graphics, pipeline, module);
	pipeline.pipeline = CreateComputePipeline(graphics, pipeline.pipeline_layout,
	                                          ComputePipelineSource(module), driver_cache);
}

} // namespace Libs::Graphics
