#include "graphics/host_gpu/renderer/guestSync.h"
#include "common/hostProfile.h"
#include "graphics/host_gpu/renderer/renderDraw.h"

#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/drawBreakdown.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/flightRecorder.h"
#include "common/freezeTrace.h"
#include "common/liveSwitches.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/colorRenderTarget.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/depthRenderTarget.h"
#include "graphics/host_gpu/renderer/drawFeatures.h"
#include "graphics/host_gpu/renderer/drawReuse.h"
#include "graphics/host_gpu/renderer/meshDrawParts.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/slowDraws.h"
#include "graphics/host_gpu/renderer/cache/specGuard.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/traceCapture.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/BufferFormat.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/shader.h"
#include "kernel/eventQueue.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>
#include "graphics/host_gpu/renderer/debugBarrier.h"

namespace Libs::Graphics {

std::pair<int32_t, uint32_t> ResolveDrawOffsets(uint32_t index_offset,
	                                           const ShaderVertexInputInfo& vs_input_info) {
	auto     vertex_offset   = static_cast<int32_t>(index_offset);
	uint32_t instance_offset = 0;
	if (!vs_input_info.has_dynamic_vertex_fetch) {
		return {vertex_offset, instance_offset};
	}

	EXIT_IF(!vs_input_info.stage);
	const auto& program   = vs_input_info.stage.module->info;
	const auto& resources = *vs_input_info.stage.resources;
	if (index_offset == 0 &&
	    program.info.vertex_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.vertex_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			vertex_offset = static_cast<int32_t>(resources.user_data[index]);
		}
	}
	if (program.info.instance_offset_sgpr >= static_cast<int32_t>(program.user_data_base)) {
		const auto index =
		    static_cast<uint32_t>(program.info.instance_offset_sgpr) - program.user_data_base;
		if (index < resources.user_data.size()) {
			instance_offset = resources.user_data[index];
		}
	}

	return {vertex_offset, instance_offset};
}

static std::atomic<uint32_t> g_draw_state_log_count   = 0;
static std::atomic<uint32_t> g_draw_input_log_count   = 0;
static std::atomic<uint32_t> g_mrt_state_log_count    = 0;

static std::atomic<uint32_t> g_framebuffer_skip_log_count = 0;

static float ConvertPolygonOffsetConstantFactor(float guest_factor, const HW::PolyOffset& offset,
                                                vk::Format host_depth_format) {
	if (offset.db_is_float_fmt) {
		return guest_factor;
	}

	int host_depth_bits = 0;
	switch (host_depth_format) {
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: host_depth_bits = 16; break;
		case vk::Format::eD24UnormS8Uint: host_depth_bits = 24; break;
		default:
			// A fixed-point guest bias cannot be represented exactly by a floating-point host
			// attachment without VK_EXT_depth_bias_control.
			return guest_factor;
	}
	return std::ldexp(guest_factor, host_depth_bits + offset.neg_num_db_bits);
}

static const char* RenderColorTypeName(const RenderColorInfo& color) {
	return color.image_id ? "RenderTexture" : "NoColorOutput";
}

static void LogFramebufferSkip(const char* draw_name, const RenderDepthInfo& depth,
                               const CommandBuffer& buffer, uint32_t index_count, uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!graphics_debug_dump_enabled()) {
		return;
	}

	auto log_id = g_framebuffer_skip_log_count.fetch_add(1, std::memory_order_relaxed);
	if (log_id >= 128) {
		return;
	}

	LOGF("DrawFramebufferSkip[%u]: %s depth_format=%s depth_image=%s depth_vaddr_num=%d "
	     "target_mask=0x%08" PRIx32 " prim=%u index_count=%u flags=0x%08" PRIx32 "\n",
	     log_id, draw_name, vk::to_string(depth.desc.view_info.format).c_str(),
	     depth.image_id ? "yes" : "no",
	     static_cast<int>(!depth.desc.info.data.Empty()) +
	         static_cast<int>(depth.desc.info.HasStencil()),
	     ctx.GetRenderTargetMask(), static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags);
}

static void LogMrtState(const char* draw_name, const CommandBuffer& buffer,
                        const ShaderPixelInputInfo& ps_input_info) {
	const auto& ctx            = buffer.GetRegisters();
	const auto& sh_regs        = ctx.GetShaderRegisters();
	const auto  rt_mask        = ctx.GetRenderTargetMask();
	const auto  cb_shader_mask = sh_regs.m_cbShaderMask;
	const auto& bc0            = ctx.GetBlendControl(0);

	auto log_id = g_mrt_state_log_count.fetch_add(1);
	if (log_id >= 32) {
		return;
	}

	LOGF("MrtState[%u]: %s rt_mask=0x%08" PRIx32 " cb_shader_mask=0x%08" PRIx32
	     " blend0=%s src=%u dst=%u alpha_src=%u alpha_dst=%u sep_alpha=%s\n",
	     log_id, draw_name, rt_mask, cb_shader_mask, bc0.enable ? "true" : "false",
	     bc0.color_srcblend, bc0.color_destblend, bc0.alpha_srcblend, bc0.alpha_destblend,
	     bc0.separate_alpha_blend ? "true" : "false");

	for (uint32_t i = 0; i < 8; i++) {
		const auto& rt  = ctx.GetRenderTarget(i);
		const auto& bc  = ctx.GetBlendControl(i);
		const auto  ctm = (rt_mask >> (i * 4u)) & 0x0fu;
		const auto  csm = (cb_shader_mask >> (i * 4u)) & 0x0fu;

		if (rt.base.addr == 0 && ps_input_info.target_output_mode[i] == 0 && ctm == 0 && csm == 0 &&
		    !bc.enable) {
			continue;
		}

		LOGF("MrtState[%u]: slot=%u addr=0x%010" PRIx64
		     " target_mask=0x%x shader_mask=0x%x out_mode=%u"
		     " fmt=0x%08" PRIx32 " nfmt=0x%08" PRIx32 " order=0x%08" PRIx32
		     " width=%u height=%u tile=%u"
		     " blend=%s src=%u dst=%u alpha_src=%u alpha_dst=%u\n",
		     log_id, i, rt.base.addr, ctm, csm, ps_input_info.target_output_mode[i],
		     static_cast<uint32_t>(rt.info.format), static_cast<uint32_t>(rt.info.channel_type),
		     static_cast<uint32_t>(rt.info.channel_order), rt.attrib2.width + 1,
		     rt.attrib2.height + 1, static_cast<uint32_t>(rt.attrib3.tile_mode),
		     bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.alpha_srcblend,
		     bc.alpha_destblend);
	}
}

static void LogDrawTargetState(const char* draw_name, const RenderColorInfo& color,
                               const RenderDepthInfo& depth, const CommandBuffer& buffer,
                               const ShaderPixelInputInfo& ps_input_info, uint32_t index_count,
                               uint32_t flags) {
	const auto& ctx  = buffer.GetRegisters();
	const auto& ucfg = buffer.GetUserConfig();
	if (!color.image_id) {
		return;
	}

	auto log_id = g_draw_state_log_count.fetch_add(1);
	if (log_id >= 192) {
		return;
	}

	const auto& cc             = ctx.GetColorControl();
	const auto& bc             = ctx.GetBlendControl(color.target_slot);
	const auto& dc             = ctx.GetDepthControl();
	const auto& vp             = ctx.GetScreenViewport();
	const auto& vp0            = vp.viewports[0];
	const auto& ps_resources   = ps_input_info.stage.module->info.info;
	const auto  sampled_images = std::count_if(
	    ps_resources.images.begin(), ps_resources.images.end(), [](const auto& image) {
		    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
	    });

	const auto extent = color.Extent();
	const auto sc     = calc_final_scissor(vp, ctx.GetScanModeControl(), extent, 0);

	LOGF(
	    "DrawTargetState[%u]: frame=%d %s target=%s addr=0x%010" PRIx64
	    " extent=%ux%u prim=%u index_count=%u flags=0x%08" PRIx32 " color_mask=0x%08" PRIx32
	    " cc_mode=%u cc_op=0x%02x"
	    " blend=%s src=%u dst=%u comb=%u ps_tex=%d sampled=%d storage=%d ps_kill=%s target_mode0=%u"
	    " depth_test=%s depth_write=%s depth_func=%u depth_clear=%s viewport=(%.1f,%.1f %.1fx%.1f) "
	    "scissor=(%d,%d)-(%d,%d)\n",
	    log_id, buffer.GetContext().GetGpu().GetFrameNum(), draw_name, RenderColorTypeName(color),
	    color.desc.info.data.address, extent.width, extent.height,
	    static_cast<uint32_t>(ucfg.GetPrimType()), index_count, flags, ctx.GetRenderTargetMask(),
	    cc.mode, cc.op,
	    bc.enable ? "true" : "false", bc.color_srcblend, bc.color_destblend, bc.color_comb_fcn,
	    static_cast<int>(ps_resources.images.size()), static_cast<int>(sampled_images),
	    static_cast<int>(ps_resources.images.size() - sampled_images),
	    ps_input_info.ps_pixel_kill_enable ? "true" : "false", ps_input_info.target_output_mode[0],
	    dc.z_enable ? "true" : "false", dc.z_write_enable ? "true" : "false", dc.zfunc,
	    depth.depth_clear_enable ? "true" : "false", vp0.xoffset - vp0.xscale,
	    vp0.yoffset - vp0.yscale, vp0.xscale * 2.0f, vp0.yscale * 2.0f, sc.left, sc.top, sc.right,
	    sc.bottom);

	LogMrtState(draw_name, buffer, ps_input_info);
}

static void LogDrawInputState(const CommandBuffer& buffer, const RenderColorInfo& color,
                              const ShaderVertexInputInfo& vs_input_info,
                              uint32_t index_type_and_size, uint32_t index_count,
                              const void* index_addr) {
	auto log_id = g_draw_input_log_count.fetch_add(1);
	if (log_id >= 64) {
		return;
	}

	LOGF("DrawInputState[%u]: frame=%d target=%s addr=0x%010" PRIx64
	     " index_type=%u index_count=%u index_addr=0x%016" PRIx64
	     " vs_resources=%d vs_buffers=%d\n",
	     log_id, buffer.GetContext().GetGpu().GetFrameNum(), RenderColorTypeName(color),
	     color.desc.info.data.address, index_type_and_size, index_count,
	     reinterpret_cast<uint64_t>(index_addr), vs_input_info.resources_num,
	     vs_input_info.buffers_num);

	for (int bi = 0; bi < vs_input_info.buffers_num; bi++) {
		const auto& b = vs_input_info.buffers[bi];
		LOGF("DrawInputState[%u]: vb[%d] addr=0x%010" PRIx64
		     " stride=%u records=%u fetch_index=%u\n",
		     log_id, bi, b.addr, b.stride, b.num_records, b.fetch_index);

		const auto* bytes = reinterpret_cast<const uint8_t*>(b.addr);
		if (bytes != nullptr && b.stride != 0) {
			const uint32_t records = std::min<uint32_t>(b.num_records, 4u);
			for (uint32_t rec = 0; rec < records; rec++) {
				const auto* rec_bytes = bytes + static_cast<uint64_t>(rec) * b.stride;
				const auto  dword_num = std::min<uint32_t>(b.stride / 4u, 12u);
				uint32_t    raw[12]   = {};
				float       flt[12]   = {};
				for (uint32_t i = 0; i < dword_num; i++) {
					std::memcpy(&raw[i], rec_bytes + i * 4u, sizeof(raw[i]));
					std::memcpy(&flt[i], rec_bytes + i * 4u, sizeof(flt[i]));
				}
				LOGF("DrawInputState[%u]: vb[%d].rec[%u] stride=%u dwords=%u raw=%08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " %08" PRIx32 " %08" PRIx32 " %08" PRIx32
				     " f=(%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f)\n",
				     log_id, bi, rec, b.stride, dword_num, raw[0], raw[1], raw[2], raw[3], raw[4],
				     raw[5], raw[6], raw[7], raw[8], flt[0], flt[1], flt[2], flt[3], flt[4], flt[5],
				     flt[6], flt[7], flt[8]);

				for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
					const auto& r  = vs_input_info.resources[ai];
					const auto& rd = vs_input_info.resources_dst[ai];
					if (rd.buffer_index != bi) {
						continue;
					}
					const auto offset = static_cast<uint32_t>(r.Base48() - b.addr);
					if (offset + 4u <= b.stride &&
					    r.Format() == Prospero::BufferFormat::k8_8_8_8UNorm) {
						uint32_t packed = 0;
						std::memcpy(&packed, rec_bytes + offset, sizeof(packed));
						const auto r8 = (packed >> 0u) & 0xffu;
						const auto g8 = (packed >> 8u) & 0xffu;
						const auto b8 = (packed >> 16u) & 0xffu;
						const auto a8 = (packed >> 24u) & 0xffu;
						LOGF("DrawInputState[%u]: vb[%d].rec[%u].attr[%d] dst=v%d fmt=56 "
						     "rgba8=%02" PRIx32 "%02" PRIx32 "%02" PRIx32 "%02" PRIx32
						     " rgba=(%.3f,%.3f,%.3f,%.3f)\n",
						     log_id, bi, rec, ai, rd.register_start, r8, g8, b8, a8,
						     static_cast<double>(r8) / 255.0, static_cast<double>(g8) / 255.0,
						     static_cast<double>(b8) / 255.0, static_cast<double>(a8) / 255.0);
					}
				}
			}
		}

		for (int ai = 0; ai < vs_input_info.resources_num; ai++) {
			const auto& r  = vs_input_info.resources[ai];
			const auto& rd = vs_input_info.resources_dst[ai];
			if (rd.buffer_index != bi) {
				continue;
			}
			LOGF("DrawInputState[%u]: attr[%d] offset=%u dst=v%d regs=%d fetch_index=%u "
			     "sharp=%08" PRIx32 " %08" PRIx32 " %08" PRIx32 " %08" PRIx32 "\n",
			     log_id, ai, static_cast<uint32_t>(r.Base48() - b.addr), rd.register_start,
			     rd.registers_num, rd.fetch_index, r.fields[0], r.fields[1], r.fields[2], r.fields[3]);
		}
	}
}

static void UpdateGraphicsDynamicState(const CommandBuffer& buffer, DynamicState& dynamic_state,
                                       const ShaderVertexInputInfo& vs_input_info,
                                       const RenderDepthInfo& depth, const RenderState& rendering) {
	KYTY_PROFILER_FUNCTION();

	const auto& ctx = buffer.GetRegisters();
	const auto&        vp  = ctx.GetScreenViewport();
	const vk::Extent2D framebuffer_extent {rendering.width, rendering.height};
	const auto& outputs = vs_input_info.stage.module->info.info.outputs;
	const bool  indexed_viewports =
	    std::any_of(outputs.begin(), outputs.end(), [](const auto& output) {
		    return output.kind == ShaderRecompiler::IR::StageOutputKind::ViewportIndex;
	    });
	constexpr uint32_t viewport_slots = std::size(HW::ScreenViewport {}.viewports);
	std::array<vk::Viewport, viewport_slots> viewports {};
	std::array<vk::Rect2D, viewport_slots>   scissors {};
	const uint32_t viewport_count = indexed_viewports ? viewport_slots : 1;
	for (uint32_t i = 0; i < viewport_count; i++) {
		const auto& guest    = vp.viewports[i];
		auto&       viewport = viewports[i];
		if (ctx.GetClipControl().clip_disable) {
			const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
			viewport.width  = static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u));
			viewport.height = static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u));
		} else {
			viewport.x      = guest.xoffset - guest.xscale;
			viewport.y      = guest.yoffset - guest.yscale;
			viewport.width  = guest.xscale * 2.0f;
			viewport.height = guest.yscale * 2.0f;
		}
		viewport.minDepth =
		    guest.zoffset - (ctx.GetClipControl().dx_clip_space ? 0.0f : guest.zscale);
		viewport.maxDepth = guest.zscale + guest.zoffset;

		const auto final_scissor =
		    calc_final_scissor(vp, ctx.GetScanModeControl(), framebuffer_extent, i);
		auto& scissor  = scissors[i];
		scissor.offset = {final_scissor.left, final_scissor.top};
		scissor.extent = {static_cast<uint32_t>(final_scissor.right - final_scissor.left),
		                  static_cast<uint32_t>(final_scissor.bottom - final_scissor.top)};
		if (viewport.width == 0.0f) {
			// Keep empty slots at their guest index; Vulkan requires a positive viewport width.
			viewport.width = 1.0f;
			scissor.extent = {0, 0};
		}
	}
	dynamic_state.SetViewports(std::span {viewports}.first(viewport_count));
	dynamic_state.SetScissors(std::span {scissors}.first(viewport_count));

	float line_width = ctx.GetLineWidth();
	if (line_width != 1.0f) {
		static bool logged = false;
		if (!logged) {
			LOGF("Render: temporary: clamping Vulkan line width %f to 1.0 because wideLines is "
			     "not enabled\n",
			     line_width);
			logged = true;
		}
		line_width = 1.0f;
	}
	dynamic_state.SetLineWidth(line_width);
	const auto&      blend = ctx.GetBlendColor();
	const std::array blend_constants {blend.red, blend.green, blend.blue, blend.alpha};
	dynamic_state.SetBlendConstants(blend_constants);
	dynamic_state.SetDepthTestEnabled(depth.depth_test_enable);
	dynamic_state.SetDepthWriteEnabled(depth.depth_write_enable);
	dynamic_state.SetDepthCompareOp(depth.depth_compare_op);
#if !defined(__APPLE__)
	dynamic_state.SetDepthBoundsTestEnabled(depth.depth_bounds_test_enable);
	if (depth.depth_bounds_test_enable) {
		dynamic_state.SetDepthBounds(ctx.GetDepthBoundsMin(), ctx.GetDepthBoundsMax());
	}
#endif

	const auto& mode              = ctx.GetModeControl();
	const auto& poly_offset       = ctx.GetPolyOffset();
	const bool  use_front         = mode.poly_offset_front_enable && !mode.cull_front;
	const bool  use_back          = mode.poly_offset_back_enable && !mode.cull_back;
	const bool  depth_bias_enable = use_front || use_back;
	dynamic_state.SetDepthBiasEnabled(depth_bias_enable);
	if (depth_bias_enable) {
		// Vulkan has one bias for both faces. Prefer a visible front face when both are enabled.
		const float guest_constant_factor =
		    use_front ? poly_offset.front_offset : poly_offset.back_offset;
		const float constant_factor = ConvertPolygonOffsetConstantFactor(
		    guest_constant_factor, poly_offset, depth.desc.view_info.format);
		const float slope_factor =
		    (use_front ? poly_offset.front_scale : poly_offset.back_scale) / 16.0f;
		dynamic_state.SetDepthBias(constant_factor, poly_offset.clamp, slope_factor);
	}

	// Rect lists are drawn without culling.
	vk::CullModeFlags cull_mode {};
	if (!Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		if (mode.cull_front) {
			cull_mode |= vk::CullModeFlagBits::eFront;
		}
		if (mode.cull_back) {
			cull_mode |= vk::CullModeFlagBits::eBack;
		}
	}
	dynamic_state.SetCullMode(cull_mode);
	dynamic_state.SetFrontFace(mode.face ? vk::FrontFace::eClockwise
	                                     : vk::FrontFace::eCounterClockwise);

	dynamic_state.SetStencilTestEnabled(depth.stencil_test_enable);
	if (depth.stencil_test_enable) {
		const auto& front = depth.stencil_front;
		const auto& back  = depth.stencil_back;
		dynamic_state.SetStencilOps({front.failOp, front.passOp, front.depthFailOp, front.compareOp},
		                            {back.failOp, back.passOp, back.depthFailOp, back.compareOp});
		dynamic_state.SetStencilCompareMasks(front.compareMask, back.compareMask);
		dynamic_state.SetStencilWriteMasks(front.writeMask, back.writeMask);
		dynamic_state.SetStencilReferences(front.reference, back.reference);
	}
}

static bool DrawHasValidVertexShader(const HW::Shader& sh_ctx) {

	const auto& vs = sh_ctx.GetVs();
	return vs.es_regs.data_addr != 0;
}

struct DrawCallInfo {
	bool     indexed        = true;
	uint32_t index_count    = 0;
	uint32_t instance_count = 0;
	uint64_t index_address  = 0; // For KYTY_DROP_LOG.
	bool     from_memory    = false; // The counts were read from an indirect record.

	[[nodiscard]] const char* Name() const { return indexed ? "DrawIndex" : "DrawIndexAuto"; }
};

RenderState RenderExecutor::AcquireRenderTargets(CommandBuffer& buffer, RenderColorInfo* colors,
                                                 uint32_t color_count, RenderDepthInfo& depth,
                                                 vk::ImageAspectFlags& feedback_aspects,
                                                 std::span<PreparedBindings* const> stages) {
	EXIT_IF(colors == nullptr || color_count > RENDER_COLOR_ATTACHMENTS_MAX);
	feedback_aspects = {};
	auto&       cache = m_context.GetTextureCache();
	RenderState state {};
	state.width                 = std::numeric_limits<uint32_t>::max();
	state.height                = std::numeric_limits<uint32_t>::max();
	state.num_layers            = std::numeric_limits<uint32_t>::max();
	state.num_color_attachments = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		auto& target = colors[i];
		EXIT_IF(!target.image_id);
		const auto image_view = cache.FindRenderTarget(target.image_id, target.desc);
		auto&      image      = cache.GetImage(target.image_id);
		EXIT_IF(image.backing.samples != target.desc.info.samples || image_view == nullptr);
		const auto& view   = target.desc.view_info;
		const auto  layout = image.binding.is_bound ? vk::ImageLayout::eGeneral
		                                            : vk::ImageLayout::eColorAttachmentOptimal;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access =
		    vk::AccessFlagBits2::eColorAttachmentRead | vk::AccessFlagBits2::eColorAttachmentWrite;
		image.Transit(layout, image.binding.attachment_access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Stream());
		const auto extent       = target.Extent();
		state.width             = std::min(state.width, extent.width);
		state.height            = std::min(state.height, extent.height);
		state.num_layers        = std::min(state.num_layers, view.layer_count);
		state.num_color_attachments = std::max(state.num_color_attachments, target.target_slot + 1);
		auto& attachment            = state.color_attachments[target.target_slot];
		attachment.image_view   = image_view;
		attachment.image_layout = layout;
	}
	if (depth.image_id) {
		const auto  image_view = cache.FindDepthTarget(depth.image_id, depth.desc);
		const auto& metadata   = depth.desc.info.metadata;
		const auto  aspects    = depth.desc.view_info.aspect;
		const auto  meta_slice = depth.desc.view_info.base_layer - depth.desc.image_layer;
		const bool meta_clear =
		    metadata.kind == ImageMetadataKind::Htile &&
		    cache.IsMetaCleared(metadata.range.address, meta_slice);
		depth.load_clear_aspects = {};
		if (depth.depth_clear_enable || (meta_clear && (aspects & vk::ImageAspectFlagBits::eDepth)))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eDepth;
		// Apply pending clears to compressed stencil as well as depth.
		if (depth.stencil_clear_enable || (meta_clear && metadata.stencil_compressed))
			depth.load_clear_aspects |= vk::ImageAspectFlagBits::eStencil;
		if (meta_clear &&
		    !cache.TouchMeta(metadata.range.address, meta_slice, false)) {
			EXIT("failed to consume HTile clear state\n");
		}
		auto& image = cache.GetImage(depth.image_id);
		EXIT_IF(image_view == nullptr || image.backing.samples != depth.desc.info.samples);
		const auto draw_writes = depth.AttachmentWriteAspects();
		vk::ImageAspectFlags sampled_aspects;
		for (const auto* stage: stages) {
			for (const auto& binding: stage->images) {
				if (binding.image_id != depth.image_id ||
				    binding.desc.type != TextureCache::BindingType::Texture) continue;
				const auto native =
				    std::ranges::find(image.views, binding.image_view, &CachedImageView::view);
				EXIT_IF(native == image.views.end());
				sampled_aspects |= native->info.aspect;
				feedback_aspects |= DepthFeedbackAspects(draw_writes, depth.desc.view_info,
				                                         native->info);
			}
		}
		if (feedback_aspects && !m_context.GetGraphics().attachment_feedback_loop_enabled) {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("depth attachment feedback loop is not supported by the host\n");
			}
		}
		auto layout = depth_attachment_layout(depth);
		if (sampled_aspects & ~DepthReadableAspects(layout)) {
			layout = m_context.GetGraphics().attachment_feedback_loop_enabled
			             ? vk::ImageLayout::eAttachmentFeedbackLoopOptimalEXT
			             : vk::ImageLayout::eGeneral;
		}
		// The attachment store writes even when guest depth/stencil tests do not.
		const auto access = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
		                    vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
		image.binding.attachment_layout = layout;
		image.binding.attachment_access = access;
		const auto& view                = depth.desc.view_info;
		image.Transit(layout, access,
		              ImageSubresourceRange {view.base_level, view.level_count, view.base_layer,
		                                     view.layer_count},
		              buffer.Stream());
		state.width               = std::min(state.width, depth.desc.info.extent.width);
		state.height              = std::min(state.height, depth.desc.info.extent.height);
		state.num_layers          = std::min(state.num_layers, view.layer_count);
		auto&      attachment     = state.depth_stencil_attachment;
		attachment.image_view     = image_view;
		attachment.image_layout   = layout;
		attachment.clear_value[0] = std::bit_cast<uint32_t>(depth.depth_clear_value);
		attachment.clear_value[1] = depth.stencil_clear_value;
		attachment.has_depth      = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.depth_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eDepth);
		attachment.has_stencil    = static_cast<bool>(aspects & vk::ImageAspectFlagBits::eStencil);
		attachment.stencil_clear =
		    static_cast<bool>(depth.load_clear_aspects & vk::ImageAspectFlagBits::eStencil);
	}
	if (color_count == 0 && !depth.image_id) {
		const auto& limits = buffer.GetGraphics().GetPhysicalDeviceProperties().limits;
		state.width        = limits.maxFramebufferWidth;
		state.height       = limits.maxFramebufferHeight;
	}
	if (state.num_layers == std::numeric_limits<uint32_t>::max()) {
		state.num_layers = 1;
	}
	EXIT_IF(state.width == 0 || state.height == 0 || state.num_layers == 0 ||
	        state.width == std::numeric_limits<uint32_t>::max() ||
	        state.height == std::numeric_limits<uint32_t>::max());
	return state;
}

enum class CbColorMode : uint8_t {
	Disable            = 0,
	Normal             = 1,
	EliminateFastClear = 2,
	Resolve            = 3,
	FmaskDecompress    = 5,
	DccDecompress      = 6,
};

bool RenderExecutor::ConsumeMetadataColorOperation(CommandBuffer& buffer) {
	const auto& ctx  = buffer.GetRegisters();
	const auto  mode = ctx.GetColorControl().mode;
	if (mode == static_cast<uint8_t>(CbColorMode::EliminateFastClear)) {
		// FCE can precede any ordinary draw. Discover the target to materialize its native
		// clear metadata before the expanded image is sampled.
		RenderColorInfo target {};
		ResolveRenderColorTarget(buffer, target, 0, true);
		return true;
	}
	// Metadata/decompression shaders must not export colors into the expanded image.
	return mode == static_cast<uint8_t>(CbColorMode::FmaskDecompress) ||
	       mode == static_cast<uint8_t>(CbColorMode::DccDecompress);
}

// vertex_offset is the first vertex of non-indexed draws.
struct DrawEmitInfo {
	int32_t          vertex_offset  = 0;
	uint32_t         first_instance = 0;
	DrawIndirectArgs indirect;
};

struct DrawIndexBufferSource {
	uint64_t    address            = 0;
	const void* host_data          = nullptr;
	uint64_t    size               = 0;
	uint32_t    guest_element_size = 0;
};

// The task shader's inputs for an indirect mesh draw: Params in gpu_mesh_indirect.task.
struct MeshTaskParams {
	vk::DeviceAddress records        = 0;
	vk::DeviceAddress index_address  = 0;
	uint32_t          stride         = 0;
	uint32_t          index_size     = 0;
	uint32_t          index_limit    = 0;
	uint32_t          primitive_size = 0;
	uint32_t          group_step     = 0;
	uint32_t          max_groups     = 0;
	uint32_t          max_instances  = 0;
	uint32_t          max_total      = 0;
};

struct PreparedIndexBuffer {
	vk::Buffer     buffer = nullptr;
	vk::DeviceSize offset = 0;
	vk::IndexType  type   = vk::IndexType::eUint16;
};

static uint64_t VertexBufferDescriptorSize(int binding, const ShaderVertexInputInfo& info) {
	const auto& buffer = info.buffers[binding];
	if (buffer.stride != 0 || buffer.num_records == 0) {
		return static_cast<uint64_t>(buffer.stride) * buffer.num_records;
	}

	uint64_t size = 0;
	for (int i = 0; i < info.resources_num; i++) {
		if (info.resources_dst[i].buffer_index != binding) {
			continue;
		}
		const auto& resource = info.resources[i];
		// RDNA2 OOB_SELECT=2 only checks NumRecords != 0. A constant attribute still
		// fetches its entire format; NumRecords is not a byte count in this mode.
		const uint64_t extent = resource.OutOfBounds() == 2
		                            ? resource.Base48() - buffer.addr +
		                                  ShaderRecompiler::Format::GetFormatInfo(resource.Format()).byte_size
		                            : buffer.num_records;
		size = std::max(size, extent);
	}
	return size;
}

struct VertexBufferRange {
	uint64_t base_address;
	uint64_t requested_end;
	uint64_t acquired_end;
	Buffer*  buffer;
	uint64_t offset;

	[[nodiscard]] uint64_t RequestedSize() const { return requested_end - base_address; }
};

struct PreparedVertexBuffers {
	static constexpr uint32_t MaxBuffers = ShaderVertexInputInfo::RES_MAX;

	// Filled only up to count.
	std::array<vk::Buffer, MaxBuffers>     buffers;
	std::array<vk::DeviceSize, MaxBuffers> offsets;
	std::array<vk::DeviceSize, MaxBuffers> sizes;
	uint32_t                               count = 0;
};

static void AcquireVertexBuffers(CommandBuffer& buffer, const ShaderVertexInputInfo& vs_input_info,
                                 PreparedVertexBuffers& prepared) {
	EXIT_IF(vs_input_info.buffers_num < 0 ||
	        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX);

	// Collect the non-empty guest vertex ranges.
	std::array<uint64_t, ShaderVertexInputInfo::RES_MAX>          sizes;
	std::array<VertexBufferRange, ShaderVertexInputInfo::RES_MAX> ranges;
	uint32_t                                                      range_count = 0;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = VertexBufferDescriptorSize(i, vs_input_info);
		sizes[i]           = size;
		if (size == 0) {
			continue;
		}
		if (vertex.addr == 0 || size > UINT64_MAX - vertex.addr) {
			EXIT("invalid vertex buffer range: addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
			     vertex.addr, size);
		}
		ranges[range_count++] = {.base_address = vertex.addr, .requested_end = vertex.addr + size};
	}

	std::sort(ranges.begin(), ranges.begin() + range_count,
	          [](const VertexBufferRange& left, const VertexBufferRange& right) {
		          return left.base_address < right.base_address;
	          });

	// Merge overlapping or touching ranges in place before acquiring host buffers.
	uint32_t merged_count = 0;
	for (uint32_t i = 0; i < range_count; i++) {
		const auto& range = ranges[i];
		if (merged_count != 0 && ranges[merged_count - 1].requested_end >= range.base_address) {
			auto& merged         = ranges[merged_count - 1];
			merged.requested_end = std::max(merged.requested_end, range.requested_end);
			continue;
		}
		ranges[merged_count++] = range;
	}
	const auto merged_ranges = std::span(ranges).first(merged_count);

	auto& cache = buffer.GetContext().GetBufferCache();
	for (auto& range: merged_ranges) {
		// PPSA20298
		const auto size =
		    Libs::LibKernel::Memory::ClampRangeSize(range.base_address, range.RequestedSize());
		if (size == 0) {
			EXIT("Memory: vertex buffer at invalid address 0x%016" PRIx64 " with size 0x%016" PRIx64
			     "\n",
			     static_cast<uint64_t>(range.base_address),
			     static_cast<uint64_t>(range.RequestedSize()));
		}
		range.acquired_end = range.base_address + size;
		std::tie(range.buffer, range.offset) = cache.ObtainBuffer(range.base_address, size, false);
	}

	// Rebuild slot bindings, offsetting non-empty slots into their acquired merged range.
	prepared.count         = static_cast<uint32_t>(vs_input_info.buffers_num);
	vk::Buffer null_buffer = nullptr;
	for (int i = 0; i < vs_input_info.buffers_num; i++) {
		const auto& vertex = vs_input_info.buffers[i];
		const auto  size   = sizes[i];
		if (size == 0) {
			if (null_buffer == nullptr) {
				null_buffer = cache.GetBuffer(NULL_BUFFER_ID).Handle();
			}
			prepared.buffers[i] = null_buffer;
			prepared.offsets[i] = 0;
			prepared.sizes[i]   = 0;
			continue;
		}

		const auto range = std::ranges::find_if(merged_ranges, [&](const VertexBufferRange& value) {
			return vertex.addr >= value.base_address && vertex.addr < value.acquired_end;
		});
		if (range == merged_ranges.end()) {
			EXIT("vertex buffer address is outside the acquired range: addr=0x%016" PRIx64 "\n",
			     vertex.addr);
		}

		prepared.buffers[i] = range->buffer->Handle();
		prepared.offsets[i] = range->offset + vertex.addr - range->base_address;
		prepared.sizes[i]   = std::min(size, range->acquired_end - vertex.addr);
	}
}

static bool GetDrawTopology(const HW::UserConfig& ucfg, vk::PrimitiveTopology& topology) {

	topology = vk::PrimitiveTopology::ePointList;

	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kNone: return false;
		case Prospero::PrimitiveType::kPointList:
			topology = vk::PrimitiveTopology::ePointList;
			break;
		case Prospero::PrimitiveType::kLineList: topology = vk::PrimitiveTopology::eLineList; break;
		case Prospero::PrimitiveType::kLineStrip:
			topology = vk::PrimitiveTopology::eLineStrip;
			break;
		case Prospero::PrimitiveType::kTriList:
			topology = vk::PrimitiveTopology::eTriangleList;
			break;
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kPolygon:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		case Prospero::PrimitiveType::kTriStrip:
			topology = vk::PrimitiveTopology::eTriangleStrip;
			break;
		case Prospero::PrimitiveType::kPatch:
			if (!Config::TessellationEnabled()) return false;
			[[fallthrough]];
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kRectListLegacy:
			topology = vk::PrimitiveTopology::ePatchList;
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			topology = vk::PrimitiveTopology::eTriangleFan;
			break;
		default: {
			static std::atomic_bool logged = false;
			if (!logged.exchange(true, std::memory_order_relaxed)) {
				std::printf("Skipping draw with unknown primitive type: %u\n",
				            static_cast<uint32_t>(ucfg.GetPrimType()));
			}
			return false;
		}
	}

	return true;
}

static bool ResolvePrimitiveRestart(const CommandBuffer& buffer,
                                    const DrawIndexBufferSource& source) {
	const auto control = buffer.GetUserConfig().GetPrimitiveResetControl();
	EXIT_NOT_IMPLEMENTED((control & ~0x3u) != 0);
	if ((control & 0x1u) == 0) {
		return false;
	}
	switch (buffer.GetUserConfig().GetPrimType()) {
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip: break;
		default: return false;
	}

	const auto element_size = source.guest_element_size;
	const auto index_mask   = UINT32_MAX >> ((4 - element_size) * 8);
	const auto reset_index  = buffer.GetRegisters().GetPrimitiveResetIndex();
	if ((control & 0x2u) != 0 && (reset_index & ~index_mask) != 0) {
		return false;
	}
	const auto restart_index = reset_index & index_mask;
	if (restart_index == index_mask) {
		// Use native restart; the 8-bit path widens its marker to 0xffff.
		return true;
	}

	// A game can set a custom reset value without using it in the index buffer.
	// Keep restart off in that case; fail if we actually find the value.
	// Scan before preparing draw resources: readback can restart the command buffer.
	EXIT_NOT_IMPLEMENTED(source.address == 0);
	const auto* indices = reinterpret_cast<const uint8_t*>(source.address);
	for (uint64_t offset = 0; offset < source.size; offset += element_size) {
		uint32_t index = 0;
		std::memcpy(&index, indices + offset, element_size);
		EXIT_NOT_IMPLEMENTED(index == restart_index);
	}
	return false;
}

// KYTY_FRAME_DIFF: a draw the emulator itself drops (FrameDrop), so the frame diff can tell it from
// a draw the game did not submit.
static void NoteFrameDrop(const char* reason, const DrawCallInfo& draw, uint64_t shader,
                          uint64_t ps) {
	if (!FrameDiffActive()) {
		return;
	}
	LOGF("FrameDrop frame=%" PRIu64 " reason=%s shader=%016" PRIx64 " ps=%016" PRIx64
	     " a=%u b=%u\n",
	     FrameDiffFrame(), reason, shader, ps, draw.index_count, draw.instance_count);
}

// What a draw writes, from its registers: a paint has no depth test, so a game may draw it once
// and keep the result; a depth-only draw has no colour target; the rest is scene geometry.
enum class DrawPurpose : uint8_t { Paint, DepthOnly, Scene };

static DrawPurpose PurposeOf(const HW::Context& regs) {
	if (!regs.GetDepthControl().z_enable ||
	    regs.GetDepthRenderTarget().z_info.format == Prospero::DepthFormat::kInvalid) {
		return DrawPurpose::Paint;
	}
	return regs.GetRenderTarget(0).base.addr == 0 || regs.GetRenderTargetMask() == 0
	           ? DrawPurpose::DepthOnly
	           : DrawPurpose::Scene;
}

// KYTY_KEEP_DRAWS=<sum>, off by default: draws that wait for their shaders instead of being dropped
// while a worker builds them. 1 paints, 2 depth-only draws. For passes a game draws only once.
static bool KeepDraw(const HW::Context& regs) {
	static thread_local LiveSwitches::Cached<uint64_t> kinds(
	    [] { return LiveSwitches::Number("KYTY_KEEP_DRAWS", 0); });
	const auto wanted = kinds.Value();
	if (wanted == 0) return false;
	switch (PurposeOf(regs)) {
		case DrawPurpose::Paint: return (wanted & 1u) != 0;
		case DrawPurpose::DepthOnly: return (wanted & 2u) != 0;
		default: return false;
	}
}

// KYTY_BACKGROUND_DRAWS=<sum>, off by default: scene geometry that PrepareDrawRenderState would
// otherwise take for a feedback pass and wait for while its shaders compile. Only draws with a
// real depth comparison count, so clears and copies (compare always) keep waiting.
// 1: depth-only draws, whose colour target registers may still hold an earlier small target.
// 2: single triangles and quads (cards, decals) that only write depth or fill several targets.
// 4: the same with one colour target. A full-screen pass with a depth comparison, such as fog or a
// light, looks alike and is missing for the same moment, once.
struct GeometryKind {
	bool leftover_target = false;
	bool card            = false;
};

static GeometryKind BackgroundGeometry(const HW::Context& regs) {
	static thread_local LiveSwitches::Cached<uint64_t> kinds(
	    [] { return LiveSwitches::Number("KYTY_BACKGROUND_DRAWS", 0); });
	const auto wanted = kinds.Value();
	if (wanted == 0) return {};
	const auto purpose = PurposeOf(regs);
	const auto zfunc   = regs.GetDepthControl().zfunc;
	if (purpose == DrawPurpose::Paint || zfunc == 0u || zfunc == 7u) return {};
	uint32_t targets = 0;
	for (uint32_t mask = regs.GetRenderTargetMask(); mask != 0; mask >>= 4u) {
		targets += (mask & 0xfu) != 0 ? 1u : 0u;
	}
	const bool depth_only = purpose == DrawPurpose::DepthOnly && targets == 0;
	return {.leftover_target = (wanted & 1u) != 0 && depth_only,
	        .card            = ((wanted & 2u) != 0 && (depth_only || targets >= 2u)) ||
	                           ((wanted & 4u) != 0 && targets == 1u)};
}

// KYTY_DROP_LOG=1: remembers every draw dropped because its shaders or pipeline were not ready,
// forgets it once the same draw (shaders, target, indices) runs, and lists those that never came
// back with the state of the image they should have filled. GPU thread only.
struct LostDraw {
	const char* reason = "";
	DrawPurpose purpose {};
	uint64_t    vertex = 0, pixel = 0;           // Guest addresses of the code.
	uint64_t    vertex_hash = 0, pixel_hash = 0; // 0: not known yet.
	uint64_t    target = 0, depth = 0;
	uint32_t    width = 0, height = 0;
	uint64_t    index_address = 0;
	uint32_t    indices = 0, instances = 0;
	uint32_t    drops    = 0;
	bool        reported = false;
	std::chrono::steady_clock::time_point last;
};

struct LostDraws {
	std::unordered_map<uint64_t, LostDraw> draws;
	uint64_t                               dropped = 0, recovered = 0, forgotten = 0;
	std::array<uint32_t, 3>                listed {};
	std::chrono::steady_clock::time_point  next_report;
};

static LostDraws& GetLostDraws() {
	static LostDraws lost;
	return lost;
}

static bool DropLogEnabled() {
	static thread_local LiveSwitches::Flag enabled("KYTY_DROP_LOG");
	return enabled.Value();
}

static LostDraw DescribeDraw(const CommandBuffer& buffer, const DrawCallInfo& draw) {
	const auto& regs = buffer.GetRegisters();
	const auto& vs   = buffer.GetShaders().GetVs();
	const auto& rt   = regs.GetRenderTarget(0);
	LostDraw    result;
	result.purpose       = PurposeOf(regs);
	result.vertex        = vs.es_regs.data_addr != 0 ? vs.es_regs.data_addr : vs.gs_regs.data_addr;
	result.pixel         = buffer.GetShaders().GetPs().ps_regs.data_addr;
	result.target        = rt.base.addr;
	result.depth         = regs.GetDepthRenderTarget().z_write_base_addr;
	result.width         = static_cast<uint32_t>(rt.attrib2.width) + 1u;
	result.height        = static_cast<uint32_t>(rt.attrib2.height) + 1u;
	result.index_address = draw.index_address;
	result.indices       = draw.index_count;
	result.instances     = draw.instance_count;
	return result;
}

static uint64_t LostDrawKey(const LostDraw& draw) {
	uint64_t key = 0xcbf29ce484222325ull;
	for (const uint64_t value: {draw.vertex, draw.pixel, draw.target, draw.depth, draw.index_address,
	                            uint64_t {draw.indices} << 32u | draw.instances}) {
		key = (key ^ value) * 0x9e3779b97f4a7c15ull;
		key ^= key >> 32u;
	}
	return key;
}

static void NoteDroppedDraw(const CommandBuffer& buffer, const DrawCallInfo& draw,
                            const char* reason, uint64_t vertex_hash, uint64_t pixel_hash) {
	if (::Common::FlightRecorder::Enabled()) {
		const auto lost_draw = DescribeDraw(buffer, draw);
		::Common::FlightRecorder::Note(
		    std::string_view {reason} == "program" ? "dropped-draw-program" : "dropped-draw-pipeline",
		    lost_draw.target != 0 ? lost_draw.target : lost_draw.depth,
		    std::max<uint64_t>(uint64_t {lost_draw.width} * lost_draw.height * 4u, 2u), lost_draw.vertex,
		    pixel_hash, draw.index_count);
	}
	if (!DropLogEnabled()) return;
	auto& lost = GetLostDraws();
	auto  info = DescribeDraw(buffer, draw);
	lost.dropped++;
	const auto key = LostDrawKey(info);
	auto       it  = lost.draws.find(key);
	if (it == lost.draws.end()) {
		if (lost.draws.size() >= 20000u) {
			lost.forgotten++;
			return;
		}
		it = lost.draws.emplace(key, info).first;
	}
	auto& entry  = it->second;
	entry.reason = reason;
	if (vertex_hash != 0) entry.vertex_hash = vertex_hash;
	if (pixel_hash != 0) entry.pixel_hash = pixel_hash;
	entry.last = std::chrono::steady_clock::now();
	entry.drops++;
}

static void NoteExecutedDraw(const CommandBuffer& buffer, const DrawCallInfo& draw) {
	auto& lost = GetLostDraws();
	if (lost.draws.empty()) return;
	lost.recovered += lost.draws.erase(LostDrawKey(DescribeDraw(buffer, draw)));
}

void RenderExecutor::ReportLostDraws() {
	if (!DropLogEnabled()) return;
	static uint32_t draws = 0; // GPU thread.
	if (DrawFeatures::On(DrawFeatures::LeanMeasure) && ++draws % 1024u != 0) return;
	auto&      lost = GetLostDraws();
	const auto now  = std::chrono::steady_clock::now();
	if (now < lost.next_report) return;
	lost.next_report = now + std::chrono::seconds {10};
	if (lost.dropped == 0) return;

	static constexpr std::array<const char*, 3> names {"paint", "depth-only", "scene"};
	static constexpr std::array<uint32_t, 3>    limits {1000u, 300u, 300u};
	std::array<uint32_t, 3>                     waiting {};
	auto&                                       textures = m_context.GetTextureCache();
	std::string                                 lines;
	for (auto& [key, draw]: lost.draws) {
		const auto kind = static_cast<size_t>(draw.purpose);
		waiting[kind]++;
		const auto age = std::chrono::duration_cast<std::chrono::seconds>(now - draw.last).count();
		if (draw.reported || age < 10 || lost.listed[kind] >= limits[kind]) continue;
		draw.reported = true;
		lost.listed[kind]++;
		const auto address = draw.purpose == DrawPurpose::DepthOnly ? draw.depth : draw.target;
		std::string images;
		if (address != 0) {
			std::scoped_lock lock {textures.m_lock};
			textures.ForEachImageWithAddress(address, [&](ImageId, const Image& image) {
				images += fmt::format(
				    " [{} {}x{} levels={} gpu={} gpu-tick={} cpu-dirty={} in-tables={}]",
				    vk::to_string(image.info.pixel_format), image.info.extent.width,
				    image.info.extent.height, image.info.resources.levels,
				    image.IsGpuModified() ? 1 : 0, image.tick_gpu_written,
				    image.IsCpuDirty() ? 1 : 0, image.heap_refs.load(std::memory_order_relaxed));
			});
		}
		lines += fmt::format(
		    "LostDraw: {} {} drops={} idle={}s vs=0x{:x}/{:016x} ps=0x{:x}/{:016x} "
		    "target=0x{:x} {}x{} depth=0x{:x} indices={}@0x{:x} instances={} image:{}\n",
		    names[kind], draw.reason, draw.drops, age, draw.vertex, draw.vertex_hash, draw.pixel,
		    draw.pixel_hash, draw.target, draw.width, draw.height, draw.depth, draw.indices,
		    draw.index_address, draw.instances, images.empty() ? " none" : images);
	}
	LOGF("LostDraws: dropped %" PRIu64 " so far, %" PRIu64 " ran later, not run since: %u paint, "
	     "%u depth-only, %u scene, %" PRIu64 " not kept\n",
	     lost.dropped, lost.recovered, waiting[0], waiting[1], waiting[2], lost.forgotten);
	if (!lines.empty()) LOGF("%s", lines.c_str());
}

// KYTY_FORCE_DEPTH_ALWAYS=<hex hash>[,...]: diagnostic, draws whose pixel shader has one of these
// hashes use depth compare ALWAYS (depth write and stencil unchanged), to see what a draw that
// fails its depth test would contribute.
static bool ForceDepthAlways(uint64_t ps) {
	static thread_local LiveSwitches::HashList hashes("KYTY_FORCE_DEPTH_ALWAYS");
	return ps != 0 && hashes.Contains(ps);
}

// KYTY_DEPTH_FUNC=<hex hash>:<0-7>[,...]: diagnostic, draws whose vertex/mesh or pixel shader has
// that hash use that depth compare (0 never, 1 less, 2 equal, 3 less-equal, 4 greater,
// 5 not-equal, 6 greater-equal, 7 always).
static std::optional<vk::CompareOp> DiagnosticDepthFunc(uint64_t shader, uint64_t ps) {
	using Entry = std::pair<uint64_t, vk::CompareOp>;
	static thread_local LiveSwitches::Cached<std::vector<Entry>> entries([] {
		std::vector<Entry> list;
		const auto         text = LiveSwitches::Get("KYTY_DEPTH_FUNC");
		for (const char* cursor = text.c_str(); *cursor != '\0';) {
			char*          end  = nullptr;
			const uint64_t hash = std::strtoull(cursor, &end, 16);
			if (end == cursor || *end != ':' || end[1] < '0' || end[1] > '7') break;
			list.emplace_back(hash, static_cast<vk::CompareOp>(end[1] - '0'));
			cursor = end[2] == ',' ? end + 3 : end + 2;
		}
		return list;
	});
	for (const auto& [hash, func]: entries.Value()) {
		if (hash != 0 && (hash == shader || hash == ps)) return func;
	}
	return std::nullopt;
}

// KYTY_DEPTH_BIAS_SHADERS=<hex hash>[,...]: diagnostic, draws whose vertex/mesh or pixel shader
// has one of these hashes get a depth bias of KYTY_DEPTH_BIAS_CONSTANT (default 8) plus
// KYTY_DEPTH_BIAS_SLOPE (default 0), to test whether a pass that should match an earlier depth
// pre-pass loses its depth test by a few ulps.
struct DiagnosticDepthBias {
	std::vector<uint64_t> hashes;
	float                 constant = 8.0f;
	float                 slope    = 0.0f;
};

static const DiagnosticDepthBias& GetDiagnosticDepthBias() {
	static thread_local LiveSwitches::Cached<DiagnosticDepthBias> bias([] {
		DiagnosticDepthBias result;
		result.hashes = LiveSwitches::Hashes("KYTY_DEPTH_BIAS_SHADERS");
		if (const auto text = LiveSwitches::Get("KYTY_DEPTH_BIAS_CONSTANT"); !text.empty()) {
			result.constant = std::strtof(text.c_str(), nullptr);
		}
		if (const auto text = LiveSwitches::Get("KYTY_DEPTH_BIAS_SLOPE"); !text.empty()) {
			result.slope = std::strtof(text.c_str(), nullptr);
		}
		return result;
	});
	return bias.Value();
}

// See KYTY_SKIP_DEPTH_RANGE in PrepareDrawRenderState.
static bool SkipDepthRange(uint64_t address) {
	static const auto ranges = [] {
		std::vector<std::pair<uint64_t, uint64_t>> list;
		if (const char* text = std::getenv("KYTY_SKIP_DEPTH_RANGE"); text != nullptr) {
			const char* cursor = text;
			while (*cursor != '\0') {
				char*          end   = nullptr;
				const uint64_t start = std::strtoull(cursor, &end, 16);
				uint64_t       size  = 0;
				if (end != nullptr && *end == '+') {
					size = std::strtoull(end + 1, &end, 16);
				}
				if (end == cursor || end == nullptr) {
					break;
				}
				if (size != 0) {
					list.emplace_back(start, start + size);
					Log::WriteToConsoleAndLog(
					    fmt::format("SkipDepthRange: 0x{:016x}-0x{:016x}\n", start, start + size));
				}
				cursor = *end == ',' ? end + 1 : end;
				if (*end != ',') {
					break;
				}
			}
		}
		return list;
	}();
	return std::ranges::any_of(ranges, [&](const auto& range) {
		return address >= range.first && address < range.second;
	});
}

// KYTY_SKIP_DEPTH_SHADERS=<hex hash>[,...]: narrows KYTY_SKIP_DEPTH_RANGE to draws whose vertex,
// mesh or pixel shader has one of these hashes. Unset, every depth-only draw in the range drops.
static bool SkipDepthShader(uint64_t shader, uint64_t ps) {
	static thread_local LiveSwitches::HashList hashes("KYTY_SKIP_DEPTH_SHADERS");
	return hashes.Empty() || hashes.Contains(shader) || hashes.Contains(ps);
}

static uint64_t StageHash(const ShaderStageRuntime& stage) {
	return stage.module != nullptr ? stage.module->info.shader_hash : 0;
}

static uint64_t PixelHash(const DrawRenderState& state) {
	return state.ps_active ? StageHash(state.ps_input_info.stage) : 0;
}

// KYTY_ASYNC_SMALL_SCENES=1: depth-tested geometry in small colour targets compiles in the
// background like the main scene (title default for PPSA03396, see ApplyTitleDefaults).
static bool AsyncSmallScenes() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_ASYNC_SMALL_SCENES");
		return text != nullptr && text[0] == '1';
	}();
	return enabled;
}

bool RenderExecutor::PrepareDrawRenderState(CommandBuffer& buffer, const DrawCallInfo& draw,
                                            DrawRenderState& state) {
	SlowDraws::Mark(SlowDraws::Start);
	ReportLostDraws();
	m_context.GetImageHeap().BeginDraw();
	{
		KYTY_HOST_SCOPE("draw.programs");
		// Draws into colour targets up to 1024x1024 (half-res, exposure and luminance chains, LUTs)
		// and full-screen passes (one triangle or quad: post-processing, history and grading
		// passes) are never dropped for an asynchronous compile: games feed those values back
		// frame after frame, so one skipped draw leaves garbage that tints or blows the picture
		// out for good. Only scene geometry, which merely pops in late, waits in the background.
		const auto& rt0   = buffer.GetRegisters().GetRenderTarget(0);
		const bool  small_target = rt0.base.addr != 0 && rt0.attrib2.width + 1u <= 1024u &&
		                   rt0.attrib2.height + 1u <= 1024u;
		const bool  full_screen  = draw.index_count != 0 && draw.index_count <= 6u &&
		                         draw.instance_count <= 1u;
		auto&       cache = m_context.GetPipelineCache();
		// A mirror or another small view draws whole scenes into a small target. Its geometry is
		// depth tested, which the feedback passes above never are.
		const bool  small_scene = small_target && !full_screen && AsyncSmallScenes() &&
		                         buffer.GetRegisters().GetDepthControl().z_enable;
		const auto  geometry = BackgroundGeometry(buffer.GetRegisters());
		cache.SetSyncCompile((full_screen && !geometry.card) ||
		                     (small_target && !small_scene && !geometry.leftover_target) ||
		                     KeepDraw(buffer.GetRegisters()));
		cache.GetGraphicsPrograms(buffer, state);
	}
	SlowDraws::NoteShaders(StageHash(state.vertex_info[0].stage), PixelHash(state), draw.index_count);
	SlowDraws::Mark(SlowDraws::Programs);
	if (const auto* pixel = state.ps_active ? state.ps_input_info.stage.module : nullptr; pixel != nullptr) {
		m_context.GetBufferCache().NoteWork(pixel->info.shader_hash);
	} else if (const auto* vertex = state.vertex_info[0].stage.module; vertex != nullptr) {
		m_context.GetBufferCache().NoteWork(vertex->info.shader_hash);
	}
	if (TextureCacheTraceActive()) {
		TraceCapture::SetWorkShaders(
		    state.vertex_info[0].stage.module != nullptr ? state.vertex_info[0].stage.module->info.shader_hash : 0,
		    state.ps_active && state.ps_input_info.stage.module != nullptr
		        ? state.ps_input_info.stage.module->info.shader_hash
		        : 0);
	}
	KYTY_HOST_SCOPE("draw.targets");
	// Vertex programs the host cannot run are not compiled.
	if (state.vertex_info[0].stage.module == nullptr) {
		NoteFrameDrop("program", draw, 0, 0);
		NoteDroppedDraw(buffer, draw, "program", 0, PixelHash(state));
		return false;
	}
	if (SkippingWork(StageHash(state.vertex_info[0].stage)) || SkippingWork(PixelHash(state))) {
		return false;
	}
	// An empty screen scissor rasterizes nothing in any viewport, so only vertex-stage buffer
	// writes would remain (PPSA02110 ends mip reductions with a 0x0 pass past the last level).
	const auto& vp = buffer.GetRegisters().GetScreenViewport();
	if ((vp.screen_scissor_right <= vp.screen_scissor_left ||
	     vp.screen_scissor_bottom <= vp.screen_scissor_top) &&
	    std::ranges::none_of(state.VertexStages(), HasShaderBufferWrites,
	                         &ShaderVertexInputInfo::stage)) {
		return false;
	}
	auto& targets       = m_targets;
	targets.color_count = 0;
	{
		KYTY_HOST_SCOPE("targets.colors");
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			if ((state.mrt_mask & (1u << slot)) != 0) {
				ResolveRenderColorTarget(buffer, targets.colors[targets.color_count], slot);
				if (targets.colors[targets.color_count].image_id) {
					targets.color_count++;
				}
			}
		}
	}
	{
		KYTY_HOST_SCOPE("targets.depth");
		ResolveRenderDepthTarget(buffer, targets.depth);
	}
	{
		KYTY_HOST_SCOPE("targets.tile-clears");
		ApplyPendingTileClears(buffer, targets.depth);
	}
	// KYTY_SKIP_DEPTH_RANGE=<hex addr>+<hex size>[,...]: diagnostic, drops depth-only draws whose
	// depth target lies in a range (for example a shadow atlas) to see what they contribute.
	if (targets.color_count == 0 && targets.depth.image_id &&
	    SkipDepthRange(targets.depth.desc.info.data.address) &&
	    SkipDepthShader(
	        state.vertex_info[0].stage.module != nullptr
	            ? state.vertex_info[0].stage.module->info.shader_hash
	            : 0,
	        state.ps_active && state.ps_input_info.stage.module != nullptr
	            ? state.ps_input_info.stage.module->info.shader_hash
	            : 0)) {
		return false;
	}
	// TODO(PPSA09243): Vulkan passes take one sample count. Where PS5 attachments mix counts,
	// keep those matching the raster count instead of resolving multisampled shadows.
	const auto colors       = std::span {targets.colors, targets.color_count};
	const auto pass_samples = targets.depth.image_id ? targets.depth.desc.info.samples
	                                                 : targets.colors[0].desc.info.samples;
	if (std::ranges::any_of(colors, [&](const RenderColorInfo& color) {
		    return color.desc.info.samples != pass_samples;
	    })) {
		const auto raster =
		    render_sample_count(buffer.GetRegisters().GetAaConfig().msaa_num_samples);
		const auto dropped = std::ranges::remove_if(colors, [&](const RenderColorInfo& color) {
			return color.desc.info.samples != raster;
		});
		targets.color_count -= static_cast<uint32_t>(dropped.size());
		if (targets.depth.image_id && targets.depth.desc.info.samples != raster) {
			targets.depth = {};
		}
		static std::atomic_bool logged = false;
		if (!logged.exchange(true, std::memory_order_relaxed)) {
			Log::WriteToConsoleAndLog(
			    "Warning: dropping attachments whose sample count differs from the raster.\n");
		}
	}

	if (targets.color_count == 0 && !targets.depth.image_id && !state.ps_active) {
		LogFramebufferSkip(draw.Name(), targets.depth, buffer, draw.index_count, 0);
		return false;
	}

	return true;
}

static PreparedIndexBuffer PrepareIndexBuffer(CommandBuffer&               buffer,
                                              const DrawIndexBufferSource& source) {
	PreparedIndexBuffer prepared;
	if (source.size == 0) {
		return prepared;
	}
	prepared.type =
	    source.guest_element_size == 4 ? vk::IndexType::eUint32 : vk::IndexType::eUint16;
	if (source.host_data != nullptr) {
		auto& stream = buffer.GetContext().GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		prepared.offset = stream.Copy(source.host_data, source.size, 16);
		prepared.buffer = stream.Handle();
	} else {
		auto [buffer_ptr, offset] =
		    buffer.GetContext().GetBufferCache().ObtainBuffer(source.address, source.size, false);
		prepared.buffer = buffer_ptr->Handle();
		prepared.offset = offset;
	}
	return prepared;
}

static void CommitVertexBuffers(const CommandStream& vk_buffer, DynamicState& bound,
                                const PreparedVertexBuffers& prepared) {
	if (prepared.count != 0) {
		if (DrawReuse::BindReuseEnabled()) {
			if (!bound.TakeVertexBuffers(std::span(prepared.buffers).first(prepared.count),
			                             std::span(prepared.offsets).first(prepared.count),
			                             std::span(prepared.sizes).first(prepared.count))) {
				DrawReuse::g_binds.vertex_kept++;
				return;
			}
			DrawReuse::g_binds.vertex_bound++;
		}
		// Guest descriptor bounds must survive allocation merging in the cache.
		vk_buffer.bindVertexBuffers2(0, prepared.count, prepared.buffers.data(),
		                             prepared.offsets.data(), prepared.sizes.data(), nullptr);
	}
}

static void CommitIndexBuffer(const CommandStream& vk_buffer, DynamicState& bound,
                              const PreparedIndexBuffer& prepared) {
	if (prepared.buffer == nullptr) {
		return;
	}
	if (DrawReuse::BindReuseEnabled()) {
		if (!bound.TakeIndexBuffer(prepared.buffer, prepared.offset, prepared.type)) {
			DrawReuse::g_binds.index_kept++;
			return;
		}
		DrawReuse::g_binds.index_bound++;
	}
	vk_buffer.bindIndexBuffer(prepared.buffer, prepared.offset, prepared.type);
}

// KYTY_TRACE_DRAWS=1: log every draw's state while an F9 / KYTY_TRACE_AT trace runs.
static bool TraceDrawsActive() {
	static thread_local LiveSwitches::Flag enabled("KYTY_TRACE_DRAWS");
	return enabled.Value() && TextureCacheTraceActive();
}

static void LogDrawStateIfNeeded(const CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawRenderState& state, const DrawTargets& targets,
                                 uint32_t index_type_and_size, const void* index_addr) {
	const bool tracing = TraceDrawsActive() ||
	                     InspectingShader(StageHash(state.vertex_info[0].stage)) ||
	                     InspectingShader(PixelHash(state));
	if (!graphics_debug_dump_enabled() && !tracing) {
		return;
	}

	if (!tracing && !draw.indexed && !Prospero::IsRectList(buffer.GetUserConfig().GetPrimType())) {
		return;
	}
	if (tracing) {
		const auto& regs = buffer.GetRegisters();
		const auto& vp   = regs.GetScreenViewport();
		const auto& aa   = regs.GetAaConfig();
		LOGF("TraceDraw: %s count=%u instances=%u prim=%u vs=0x%016" PRIx64 " ps=0x%016" PRIx64
		     " colors=%u cliprule=0x%04x rect0=(%d,%d)-(%d,%d) rect1=(%d,%d)-(%d,%d) "
		     "rect2=(%d,%d)-(%d,%d) rect3=(%d,%d)-(%d,%d) msaa=%u samples=%u exposed=%u\n",
		     draw.Name(), draw.index_count, draw.instance_count,
		     static_cast<uint32_t>(buffer.GetUserConfig().GetPrimType()),
		     state.vertex_info[0].stage.module != nullptr ? state.vertex_info[0].stage.module->info.shader_hash : 0,
		     state.ps_active && state.ps_input_info.stage.module != nullptr
		         ? state.ps_input_info.stage.module->info.shader_hash
		         : 0,
		     targets.color_count, vp.clip_rect_rule, vp.clip_rect_left[0], vp.clip_rect_top[0],
		     vp.clip_rect_right[0], vp.clip_rect_bottom[0], vp.clip_rect_left[1], vp.clip_rect_top[1],
		     vp.clip_rect_right[1], vp.clip_rect_bottom[1], vp.clip_rect_left[2], vp.clip_rect_top[2],
		     vp.clip_rect_right[2], vp.clip_rect_bottom[2], vp.clip_rect_left[3], vp.clip_rect_top[3],
		     vp.clip_rect_right[3], vp.clip_rect_bottom[3],
		     regs.GetScanModeControl().msaa_enable ? 1u : 0u, aa.msaa_num_samples,
		     aa.msaa_exposed_samples);
		const auto& dc = regs.GetDepthControl();
		const auto& sc = regs.GetStencilControl();
		const auto& sm = regs.GetStencilMask();
		const auto& zt = regs.GetDepthRenderTarget();
		const auto& v0 = vp.viewports[0];
		const auto  rt_extent = targets.color_count != 0 ? targets.colors[0].Extent() : vk::Extent2D {};
		LOGF("TraceDepth: z=%u zwrite=%u zfunc=%u stencil=%u func=%u fail=%u zpass=%u zfail=%u "
		     "ref=%u mask=0x%02x wmask=0x%02x opval=%u ztarget=0x%010" PRIx64 " htile=0x%010" PRIx64
		     " rt0=%ux%u vp=(%.1f,%.1f s%.1f,%.1f) generic=(%d,%d)-(%d,%d) screen=(%d,%d)-(%d,%d) "
		     "window=(%d,%d)-(%d,%d) vpsc=(%d,%d)-(%d,%d)\n",
		     dc.z_enable ? 1u : 0u, dc.z_write_enable ? 1u : 0u, dc.zfunc, dc.stencil_enable ? 1u : 0u,
		     dc.stencilfunc, sc.stencil_fail, sc.stencil_zpass, sc.stencil_zfail, sm.stencil_testval,
		     sm.stencil_mask, sm.stencil_writemask, sm.stencil_opval, zt.z_write_base_addr,
		     zt.htile_data_base_addr, rt_extent.width, rt_extent.height, v0.xoffset, v0.yoffset,
		     v0.xscale, v0.yscale, vp.generic_scissor_left, vp.generic_scissor_top,
		     vp.generic_scissor_right, vp.generic_scissor_bottom, vp.screen_scissor_left,
		     vp.screen_scissor_top, vp.screen_scissor_right, vp.screen_scissor_bottom,
		     vp.window_scissor_left, vp.window_scissor_top, vp.window_scissor_right,
		     vp.window_scissor_bottom, v0.viewport_scissor_left, v0.viewport_scissor_top,
		     v0.viewport_scissor_right, v0.viewport_scissor_bottom);
		const auto& mc = regs.GetModeControl();
		const auto& po = regs.GetPolyOffset();
		LOGF("TraceRaster: cull=%u%u face=%u polyoff=%u%u dbbits=%d float=%u clamp=%g "
		     "front=%g/%g back=%g/%g zscale=%g zoffset=%g\n",
		     mc.cull_front ? 1u : 0u, mc.cull_back ? 1u : 0u, mc.face ? 1u : 0u,
		     mc.poly_offset_front_enable ? 1u : 0u, mc.poly_offset_back_enable ? 1u : 0u,
		     static_cast<int>(po.neg_num_db_bits), po.db_is_float_fmt ? 1u : 0u, po.clamp,
		     po.front_scale, po.front_offset, po.back_scale, po.back_offset, v0.zscale, v0.zoffset);
		const auto& b0 = regs.GetBlendControl(0);
		const auto& bc = regs.GetBlendColor();
		LOGF("TraceBlend: en=%u color=%u,%u,%u alpha=%u,%u,%u sep=%u mask=0x%08x const=%g,%g,%g,%g\n",
		     b0.enable ? 1u : 0u, b0.color_srcblend, b0.color_comb_fcn, b0.color_destblend,
		     b0.alpha_srcblend, b0.alpha_comb_fcn, b0.alpha_destblend, b0.separate_alpha_blend ? 1u : 0u,
		     regs.GetRenderTargetMask(), bc.red, bc.green, bc.blue, bc.alpha);
	}

	static const RenderColorInfo none {};

	const auto& color = targets.color_count != 0 ? targets.colors[0] : none;
	if (state.ps_active) {
		LogDrawTargetState(draw.Name(), color, targets.depth, buffer, state.ps_input_info,
		                   draw.index_count, 0);
	}
	LogDrawInputState(buffer, color, state.vertex_info[0], index_type_and_size, draw.index_count,
	                  index_addr);
}

static void EmitDrawPrimitives(const HW::UserConfig& ucfg, const CommandStream& vk_buffer,
                               const DrawCallInfo& draw, const DrawEmitInfo& emit) {
	switch (ucfg.GetPrimType()) {
		case Prospero::PrimitiveType::kPointList:
		case Prospero::PrimitiveType::kLineList:
		case Prospero::PrimitiveType::kLineStrip:
		case Prospero::PrimitiveType::kTriList:
		case Prospero::PrimitiveType::kTriFan:
		case Prospero::PrimitiveType::kTriStrip:
		case Prospero::PrimitiveType::kRectList:
		case Prospero::PrimitiveType::kPolygon:
		case Prospero::PrimitiveType::kRectListLegacy:
		case Prospero::PrimitiveType::kPatch:
			if (draw.indexed) {
				vk_buffer.drawIndexed(draw.index_count, draw.instance_count, 0, emit.vertex_offset,
				                      emit.first_instance);
			} else {
				vk_buffer.draw(draw.index_count, draw.instance_count,
				               static_cast<uint32_t>(emit.vertex_offset), emit.first_instance);
			}
			break;
		case Prospero::PrimitiveType::kQuadListLegacy:
			EXIT_NOT_IMPLEMENTED((draw.index_count & 0x3u) != 0);
			for (uint32_t i = 0; i < draw.index_count; i += 4) {
				if (draw.indexed) {
					vk_buffer.drawIndexed(4, draw.instance_count, i, emit.vertex_offset,
					                      emit.first_instance);
				} else {
					vk_buffer.draw(4, draw.instance_count,
					               i + static_cast<uint32_t>(emit.vertex_offset),
					               emit.first_instance);
				}
			}
			break;
		default: EXIT("unknown primitive type: %u\n", static_cast<uint32_t>(ucfg.GetPrimType()));
	}
}

bool RenderExecutor::CopyDepthToColor(CommandBuffer& buffer, const DrawCallInfo& draw,
                                      const DrawEmitInfo& emit, const DrawRenderState& state) {
	if (!buffer.GetRegisters().GetRenderControl().copy_depth_to_color) {
		return false;
	}
	auto& ucfg = buffer.GetUserConfig();
	const auto& hw = buffer.GetRegisters();
	auto&       depth = m_targets.depth;
	auto&       color = m_targets.colors[0];
	EXIT_NOT_IMPLEMENTED(
	    !m_context.GetGraphics().maintenance8_enabled ||
	    !Prospero::IsRectList(ucfg.GetPrimType()) || draw.indexed || draw.index_count != 3 ||
	    draw.instance_count != 1 || emit.vertex_offset != 0 || emit.first_instance != 0 ||
	    m_targets.color_count != 1 || color.target_slot != 0 || !depth.image_id ||
	    color.desc.info.samples != 1 || depth.desc.info.extent.width != color.Extent().width ||
	    depth.desc.info.extent.height != color.Extent().height ||
	    depth.desc.view_info.layer_count != 1 || color.desc.view_info.layer_count != 1 ||
	    hw.GetBlendControl(0).enable || state.ps_input_info.ps_pixel_kill_enable ||
	    state.ps_input_info.ps_depth_export_enable ||
	    state.ps_input_info.ps_sample_mask_export_enable ||
	    state.ps_input_info.ps_stencil_export_enable);
	vk::ImageAspectFlags feedback;
	const auto rendering = AcquireRenderTargets(buffer, &color, 1, depth, feedback);
	if (depth.load_clear_aspects) {
		buffer.BeginRendering(rendering);
	}
	auto& cache = m_context.GetTextureCache();
	auto& source = cache.GetImage(depth.image_id);
	auto& destination = cache.GetImage(color.image_id);
	EXIT_NOT_IMPLEMENTED((source.backing.format != vk::Format::eD32Sfloat &&
	                      source.backing.format != vk::Format::eD32SfloatS8Uint) ||
	                     destination.backing.format != vk::Format::eR32Sfloat);
	const auto rect = calc_final_scissor(hw.GetScreenViewport(), hw.GetScanModeControl(),
	                                    {rendering.width, rendering.height}, 0);
	if (rect.right > rect.left && rect.bottom > rect.top) {
		const vk::ImageCopy region {
		    {vk::ImageAspectFlagBits::eDepth, depth.desc.view_info.base_level,
		     depth.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {vk::ImageAspectFlagBits::eColor, color.desc.view_info.base_level,
		     color.desc.view_info.base_layer, 1}, {rect.left, rect.top, 0},
		    {static_cast<uint32_t>(rect.right - rect.left),
		     static_cast<uint32_t>(rect.bottom - rect.top), 1}};
		buffer.EndRendering();
		const auto command = buffer.Handle();
		source.Transit(vk::ImageLayout::eTransferSrcOptimal, vk::AccessFlagBits2::eTransferRead,
		               {}, command);
		destination.Transit(vk::ImageLayout::eTransferDstOptimal,
		                    vk::AccessFlagBits2::eTransferWrite, {}, command);
		command.copyImage(source.backing.image, vk::ImageLayout::eTransferSrcOptimal,
		                  destination.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                  1, &region);
	}
	return true;
}

// KYTY_FRAME_DIFF with KYTY_CULL_STATS=1: after an indirect draw, copies its records out and logs, once the GPU is past
// them, how many the game's GPU culling left non-empty (CullStat). Keyed like the FrameKey lines
// (kind, shaders, a, b) plus the records' address, so a culled object shows as a dip in `live`.
static void TraceIndirectRecords(RenderContext& context, CommandBuffer& command, const char* kind,
                                 uint64_t shader, uint64_t ps, const DrawCallInfo& draw,
                                 const DrawIndirectArgs& indirect, Buffer& args, uint64_t offset) {
	static uint64_t seq_frame = 0;
	static uint32_t seq       = 0;
	const auto      frame     = FrameDiffFrame();
	if (frame != seq_frame) {
		seq_frame = frame;
		seq       = 0;
	}
	const uint32_t index  = seq++;
	const uint64_t record = draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                     : sizeof(vk::DrawIndirectCommand);
	const uint64_t size   = static_cast<uint64_t>(indirect.count - 1) * indirect.stride + record;
	auto download =
	    context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Download).MapDownload(size, 64);
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = args.Handle();
	before.offset              = offset;
	before.size                = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	const vk::BufferCopy copy {offset, download.offset, size};
	native.copyBuffer(args.Handle(), download.buffer->Handle(), 1, &copy);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	context.GetCommandScheduler().DeferPriorityOperation(
	    [kind, shader, ps, frame, index, size, a = draw.index_count, b = draw.instance_count,
	     address = indirect.address, count = indirect.count, stride = indirect.stride,
	     download = std::move(download)] {
		    download.buffer->Invalidate(download.offset, size);
		    uint32_t live     = 0;
		    uint64_t elements = 0;
		    std::array<uint32_t, 5> first {};
		    std::memcpy(first.data(), download.mapped, std::min<uint64_t>(size, sizeof(first)));
		    for (uint32_t i = 0; i < count; i++) {
			    uint32_t words[2] {};
			    std::memcpy(words, download.mapped + static_cast<uint64_t>(i) * stride, sizeof(words));
			    const uint64_t n = static_cast<uint64_t>(words[0]) * words[1];
			    live += n != 0 ? 1u : 0u;
			    elements += n;
		    }
		    LOGF("CullStat frame=%" PRIu64 " seq=%u %s shader=%016" PRIx64 " ps=%016" PRIx64
		         " a=%u b=%u args=%010" PRIx64 " recs=%u live=%u elems=%" PRIu64
		         " first=%08x %08x %08x %08x %08x\n",
		         frame, index, kind, shader, ps, a, b, address, count, live, elements, first[0],
		         first[1], first[2], first[3], first[4]);
	    });
}

// KYTY_FREEZE_TRACE: this draw for the breakdown of its frame.
static void NoteDrawForBreakdown(const CommandBuffer& buffer, const DrawCallInfo& draw,
                                 const DrawRenderState& state, const DrawTargets& targets,
                                 const DrawEmitInfo& emit, uint64_t index_address) {
	namespace Breakdown = ::Common::DrawBreakdown;
	Breakdown::Draw note;
	if (targets.color_count != 0) {
		const auto& color  = targets.colors[0];
		const auto  extent = color.Extent();
		note.color         = color.desc.info.data.address;
		note.width         = extent.width;
		note.height        = extent.height;
		note.format        = static_cast<uint32_t>(color.desc.info.pixel_format);
		note.layer         = color.guest_array_layer;
	}
	if (targets.depth.image_id) {
		const auto& depth = targets.depth.desc;
		note.depth        = depth.info.data.address;
		if (targets.color_count == 0) {
			note.width  = depth.info.extent.width;
			note.height = depth.info.extent.height;
			note.format = static_cast<uint32_t>(depth.info.pixel_format);
			note.layer  = depth.view_info.base_layer;
		}
	}
	note.colors        = targets.color_count;
	note.indices       = draw.index_count;
	note.instances     = draw.instance_count;
	note.indirect      = emit.indirect.address != 0 ? emit.indirect.count : 0;
	note.mesh          = Breakdown::Mix(Breakdown::Mix(index_address, draw.index_count),
	                                    static_cast<uint32_t>(emit.vertex_offset));
	note.mesh          = Breakdown::Mix(note.mesh, emit.indirect.address);
	note.vertex_shader = state.vertex_info[0].stage.module->info.shader_hash;
	note.pixel_shader =
	    state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0;
	const auto& viewport = buffer.GetRegisters().GetScreenViewport().viewports[0];
	for (const float value: {viewport.xscale, viewport.xoffset, viewport.yscale, viewport.yoffset}) {
		note.viewport = Breakdown::Mix(note.viewport, std::bit_cast<uint32_t>(value));
	}
	Breakdown::Note(note);
}

// A mesh draw past what the host launches at once: the first 32, then every doubling.
static void NoteLongMeshDraw(const DrawCallInfo& draw, const DrawRenderState& state,
                             const DrawEmitInfo& emit, const DrawIndexBufferSource& index_source,
                             uint32_t groups, uint32_t instances, uint32_t per_launch,
                             const char* note) {
	static uint64_t seen = 0;
	seen++;
	if (seen > 32 && !std::has_single_bit(seen)) {
		return;
	}
	const auto& mesh = state.vertex_info[0].mesh;
	LOGF("MeshDrawParts: draw %" PRIu64 " past the host's launch limit: groups=%u instances=%u "
	     "launched in parts of %u, %u instances%s | %s count=%u from_memory=%d first_vertex=%d "
	     "index_size=%u index_addr=0x%010" PRIx64 " primitive=%u per_group=%u/%u fast_launch=%d "
	     "primitive_id=%d vs=%016" PRIx64 " ps=%016" PRIx64 "\n",
	     seen, groups, draw.instance_count, per_launch, instances,
	     note, draw.Name(), draw.index_count, draw.from_memory ? 1 : 0,
	     emit.vertex_offset, index_source.guest_element_size, index_source.address,
	     mesh.input_primitive, mesh.primitives_per_group, mesh.vertices_per_group,
	     mesh.fast_launch ? 1 : 0, mesh.input_primitive_id ? 1 : 0,
	     state.vertex_info[0].stage.module->info.shader_hash,
	     state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0);
}

void RenderExecutor::ExecutePreparedDraw(CommandBuffer& buffer, const DrawCallInfo& draw,
                                         const DrawRenderState& state, const DrawEmitInfo& emit,
                                         const DrawIndexBufferSource& index_source) {
	auto&      ucfg                     = buffer.GetUserConfig();
	const bool primitive_restart_enable = state.primitive_restart_enable;
	if (CopyDepthToColor(buffer, draw, emit, state)) {
		return;
	}
	const auto  vertex_stages = state.VertexStages();
	const bool  mesh_active   = state.vertex_info[0].stage.module->info.stage == ShaderType::Mesh;
	const bool  mesh_task     = state.vertex_info[0].stage.module->mesh_task;
	const auto& mesh          = state.vertex_info[0].mesh;
	const auto& limits        = m_context.GetGraphics().mesh_shader_properties;
	uint32_t    mesh_groups    = 0; // Of the draw, along x, and of each launch.
	uint32_t    launch_groups  = 0;
	uint32_t    mesh_instances = 0;
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(mesh.fast_launch && (draw.indexed || primitive_restart_enable));
		static std::atomic_bool restart_warned = false;
		if (primitive_restart_enable && !restart_warned.exchange(true, std::memory_order_relaxed)) {
			std::printf("Warning: primitive restart is not implemented for mesh shaders; "
			            "continuing draw (primitive=%u indexed=%u)\n",
			            static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed);
		}
		if (mesh.primitives_per_group == 0) {
			EXIT("unsupported mesh draw: primitive=%u indexed=%u restart=%u\n",
			     static_cast<uint32_t>(ucfg.GetPrimType()), draw.indexed, primitive_restart_enable);
		}
	}
	if (mesh_task) {
		EXIT_NOT_IMPLEMENTED(emit.indirect.count > std::min(limits.maxTaskWorkGroupCount[0],
		                                                    limits.maxTaskWorkGroupTotalCount));
	} else if (mesh_active) {
		const auto primitives = mesh.InputPrimitiveCount(draw.index_count);
		if (primitives == 0 || draw.instance_count == 0) {
			return;
		}
		mesh_groups = (primitives - 1u) / mesh.primitives_per_group + 1u;
		const MeshLaunchLimits launch {.groups    = limits.maxMeshWorkGroupCount[0],
		                               .instances = limits.maxMeshWorkGroupCount[1],
		                               .total     = limits.maxMeshWorkGroupTotalCount};
		mesh_instances = MeshInstancesPerLaunch(draw.instance_count, launch);
		launch_groups  = MeshGroupsPerLaunch(mesh_groups, mesh_instances, launch);
		if (launch_groups < mesh_groups || mesh_instances < draw.instance_count) {
			// Later parts cannot reach a fan's center or tell the shader their first primitive.
			// The fan ends after its first part; primitive IDs start over in every part.
			const bool fan = mesh.input_primitive ==
			                 static_cast<uint32_t>(Prospero::PrimitiveType::kTriFan);
			const bool exact = mesh_instances == draw.instance_count && !fan &&
			                   !mesh.input_primitive_id;
			// No real draw is this long: a wrong count must not hang the host GPU.
			constexpr uint32_t MaxLaunches = 64;
			const bool drop = launch_groups == 0 || mesh_groups / launch_groups >= MaxLaunches;
			NoteLongMeshDraw(draw, state, emit, index_source, mesh_groups, mesh_instances,
			                 launch_groups, drop ? ", DROPPED" : exact ? "" : ", NOT EXACT");
			if (drop) {
				return;
			}
			if (fan) {
				mesh_groups = launch_groups;
			}
		}
	}

	// Mesh shaders read the original guest indices in whole DWORDs by device address. Their buffer
	// exists before the descriptors bind, so creating it merges no buffer this draw binds.
	uint64_t index_begin = 0;
	uint64_t index_end   = 0;
	if (mesh_active && draw.indexed) {
		const auto size = static_cast<uint64_t>(draw.index_count) * index_source.guest_element_size;
		index_begin     = index_source.address & ~uint64_t {3};
		index_end       = (index_source.address + size + 3u) & ~uint64_t {3};
		(void)m_context.GetBufferCache().FindBuffer(index_begin, index_end - index_begin);
	}
	auto&                            bindings = m_graphics_bindings;
	std::array<PreparedBindings*, 4> descriptor_stages {};
	uint32_t                         stage_count = 0;
	KYTY_HOST_SCOPE("draw.execute");
	SlowDraws::Mark(SlowDraws::Targets);
	std::optional<::Common::HostProfile::Scope> phase;
	static auto* const bindings_slot = ::Common::HostProfile::Register("draw.execute.bindings");
	phase.emplace(bindings_slot);
	for (uint32_t i = 0; i < vertex_stages.size(); i++) {
		PrepareBindings(state.vertex_info[i].stage, bindings.vertex[i]);
		descriptor_stages[stage_count++] = &bindings.vertex[i];
	}
	if (state.ps_active) {
		PrepareBindings(state.ps_input_info.stage, bindings.pixel);
		descriptor_stages[stage_count++] = &bindings.pixel;
	}
	const auto stages = std::span {descriptor_stages.data(), stage_count};
	PrepareGraphicsBindings(stages, m_targets);
	SlowDraws::Mark(SlowDraws::Bindings);
	static auto* const vertex_slot = ::Common::HostProfile::Register("draw.execute.vertex");
	phase.reset();
	phase.emplace(vertex_slot);
	PreparedVertexBuffers vertex_bindings;
	PreparedIndexBuffer   index_binding;
	vk::DeviceAddress     mesh_indices = 0;
	if (!mesh_active) {
		AcquireVertexBuffers(buffer, state.vertex_info[0], vertex_bindings);
		index_binding = PrepareIndexBuffer(buffer, index_source);
	} else if (draw.indexed) {
		const auto [indices, offset] =
		    m_context.GetBufferCache().ObtainBuffer(index_begin, index_end - index_begin, false);
		mesh_indices = indices->BufferDeviceAddress() + offset + (index_source.address & 3u);
	}
	std::pair<Buffer*, uint64_t> args_buffer {};
	if (emit.indirect.address != 0) {
		const auto size = static_cast<uint64_t>(emit.indirect.count - 1) * emit.indirect.stride +
		                  (draw.indexed ? sizeof(vk::DrawIndexedIndirectCommand)
		                                : sizeof(vk::DrawIndirectCommand));
		args_buffer = m_context.GetBufferCache().ObtainBuffer(emit.indirect.address, size, false);
		EXIT_IF((args_buffer.second & 3u) != 0);
		// KYTY_INSPECT_SHADERS: the records as the CPU and the GPU hold them. The GPU copy is
		// waited for here, so it is logged even if the draw then hangs the GPU.
		const auto shader = state.vertex_info[0].stage.module->info.shader_hash;
		static uint32_t inspected = 0;
		if (InspectingShader(shader) && inspected < 100) {
			inspected++;
			std::array<uint32_t, 5> words {};
			const bool read = Libs::LibKernel::Memory::TryReadBacking(
			    emit.indirect.address, words.data(), std::min<uint64_t>(size, sizeof(words)));
			auto& cache = m_context.GetBufferCache();
			LOGF("InspectArgs: shader=%016" PRIx64 " args=0x%010" PRIx64 " recs=%u stride=%u "
			     "read=%d gpu=%d stream=%d cpu=%08x %08x %08x %08x %08x | mesh=%d task=%d "
			     "wave=%u host=%u threads=%u per_group=%u max=%u/%u lds=%u\n",
			     shader, emit.indirect.address, emit.indirect.count, emit.indirect.stride,
			     read ? 1 : 0, cache.IsRegionGpuModified(emit.indirect.address, size) ? 1 : 0,
			     args_buffer.first == &cache.GetUtilityBuffer(MemoryUsage::Stream) ? 1 : 0,
			     words[0], words[1], words[2], words[3], words[4], mesh_active ? 1 : 0,
			     mesh_task ? 1 : 0, mesh.wave_size, mesh.host_subgroup_size, mesh.threads_num[0],
			     mesh.primitives_per_group, mesh.max_vertices, mesh.max_primitives,
			     mesh.lds_size_dwords);
			TraceIndirectRecords(m_context, buffer, "inspect", shader, PixelHash(state), draw,
			                     emit.indirect, *args_buffer.first, args_buffer.second);
			auto& scheduler = m_context.GetCommandScheduler();
			scheduler.Wait(scheduler.CurrentTick());
		}
	}
	SlowDraws::Mark(SlowDraws::Vertex);
	static auto* const pipeline_slot = ::Common::HostProfile::Register("draw.execute.pipeline");
	phase.reset();
	phase.emplace(pipeline_slot);
	auto& pipeline = m_context.GetPipelineCache().GetGraphicsPipeline(buffer, state, m_targets);
	if (pipeline.pipeline == nullptr) {
		// KYTY_ASYNC_PIPELINES: a worker is still creating it; this draw is dropped.
		NoteFrameDrop("pipeline", draw, state.vertex_info[0].stage.module->info.shader_hash,
		              state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0);
		NoteDroppedDraw(buffer, draw, "pipeline", StageHash(state.vertex_info[0].stage),
		                PixelHash(state));
		return;
	}
	m_context.GetCommandScheduler().WaitForNewPipeline(pipeline.pipeline,
	                                                   CommandScheduler::NewPipeline::Draw);
	SlowDraws::Mark(SlowDraws::Pipeline);
	static auto* const rest_slot = ::Common::HostProfile::Register("draw.execute.rest");
	phase.reset();
	phase.emplace(rest_slot);
	std::optional<::Common::HostProfile::Scope> step;
	static auto* const targets_slot = ::Common::HostProfile::Register("draw.rest.targets");
	step.emplace(targets_slot);
	vk::ImageAspectFlags feedback_aspects;
	const auto rendering = AcquireRenderTargets(buffer, m_targets.colors, m_targets.color_count,
	                                            m_targets.depth, feedback_aspects, stages);
	SlowDraws::Mark(SlowDraws::Attach);
	vk::DeviceAddress task_params = 0;
	if (mesh_task) {
		const MeshTaskParams params {
		    .records        = args_buffer.first->BufferDeviceAddress() + args_buffer.second,
		    .index_address  = mesh_indices,
		    .stride         = emit.indirect.stride,
		    .index_size     = index_source.guest_element_size,
		    .index_limit    = draw.index_count,
		    .primitive_size = mesh.InputPrimitiveSize(),
		    .group_step     = mesh.primitives_per_group * mesh.InputPrimitiveStep(),
		    .max_groups     = limits.maxMeshWorkGroupCount[0],
		    .max_instances  = limits.maxMeshWorkGroupCount[1],
		    .max_total      = limits.maxMeshWorkGroupTotalCount,
		};
		auto& stream = m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream);
		task_params  = stream.BufferDeviceAddress() + stream.Copy(&params, sizeof(params), 8);
	}

	auto& dynamic_state = m_context.GetCommandScheduler().GetDynamicState();
	static auto* const commit_slot = ::Common::HostProfile::Register("draw.rest.commit");
	step.reset();
	step.emplace(commit_slot);
	auto* spec_guard = m_context.GetBufferCache().GetSpecGuard();
	if (spec_guard != nullptr && spec_guard->HasGuard()) {
		// Before anything of the draw is bound: its upload can submit the command buffer too.
		spec_guard->EmitGuard(buffer, m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream));
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eGraphics, pipeline, stages);
	SlowDraws::Mark(SlowDraws::Commit);
	// Resource preparation above, the image heap's upload in CommitBindings included, may finish
	// and restart the scheduler. From this point onward, every operation targets the current
	// command buffer, which holds the draw's descriptors, and cannot touch guest memory.
	const auto vk_buffer = buffer.Stream();
	if (!mesh_active) {
		CommitVertexBuffers(vk_buffer, dynamic_state, vertex_bindings);
		CommitIndexBuffer(vk_buffer, dynamic_state, index_binding);
	}
	using ShaderRecompiler::IR::PushData;
	static_assert(std::tuple_size_v<MeshDrawData> == PushData::MeshDrawDwordCount);
	MeshDrawData draw_data {};
	if (mesh_active) {
		if (mesh_task) {
			draw_data[0] = static_cast<uint32_t>(task_params);
			draw_data[1] = static_cast<uint32_t>(task_params >> 32u);
		} else {
			draw_data = {draw.index_count,
			             static_cast<uint32_t>(emit.vertex_offset),
			             index_source.guest_element_size,
			             static_cast<uint32_t>(mesh_indices),
			             static_cast<uint32_t>(mesh_indices >> 32u)};
		}
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
		                        sizeof(draw_data), draw_data.data());
	}
	if (state.ps_input_info.object_primitive_id) {
		const auto object_id = buffer.GetUserConfig().GetObjectId();
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                        PushData::ObjectIdDword * sizeof(uint32_t), sizeof(object_id), &object_id);
	}
	if (const auto planes = vertex_stages.back().user_clip_planes; planes != 0) {
		vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages,
		                        PushData::UserClipPlaneDword * sizeof(uint32_t),
		                        std::bit_width(planes) * 4u * sizeof(uint32_t),
		                        buffer.GetRegisters().GetUserClipPlanes().data());
	}

	static auto* const state_slot = ::Common::HostProfile::Register("draw.rest.state");
	step.reset();
	step.emplace(state_slot);
	UpdateGraphicsDynamicState(buffer, dynamic_state, vertex_stages.back(), m_targets.depth,
	                           rendering);
	if (m_targets.depth.depth_test_enable && state.ps_active &&
	    state.ps_input_info.stage.module != nullptr &&
	    ForceDepthAlways(state.ps_input_info.stage.module->info.shader_hash)) {
		dynamic_state.SetDepthCompareOp(vk::CompareOp::eAlways);
	}
	if (m_targets.depth.depth_test_enable) {
		const auto func =
		    DiagnosticDepthFunc(StageHash(state.vertex_info[0].stage), PixelHash(state));
		if (func) dynamic_state.SetDepthCompareOp(*func);
	}
	if (const auto& bias = GetDiagnosticDepthBias();
	    !bias.hashes.empty() && m_targets.depth.depth_test_enable) {
		const uint64_t vs = state.vertex_info[0].stage.module != nullptr
		                        ? state.vertex_info[0].stage.module->info.shader_hash
		                        : 0;
		const uint64_t ps = state.ps_active && state.ps_input_info.stage.module != nullptr
		                        ? state.ps_input_info.stage.module->info.shader_hash
		                        : 0;
		const auto listed = [&](uint64_t hash) {
			return hash != 0 && std::ranges::find(bias.hashes, hash) != bias.hashes.end();
		};
		if (listed(vs) || listed(ps)) {
			dynamic_state.SetDepthBiasEnabled(true);
			dynamic_state.SetDepthBias(bias.constant, 0.0f, bias.slope);
		}
	}
	dynamic_state.SetAttachmentFeedbackLoopAspects(feedback_aspects);
	dynamic_state.Commit(m_context.GetGraphics(), vk_buffer);

	static auto* const emit_slot = ::Common::HostProfile::Register("draw.rest.emit");
	step.reset();
	step.emplace(emit_slot);
	vk::PipelineStageFlags shader_write_stages = {};
	for (const auto& stage: vertex_stages) {
		if (HasShaderBufferWrites(stage.stage)) {
			shader_write_stages |= ShaderPipelineStages(NativeShaderStage(stage.logical_stage));
		}
	}
	if (state.ps_active && HasShaderBufferWrites(state.ps_input_info.stage)) {
		shader_write_stages |= vk::PipelineStageFlagBits::eFragmentShader;
	}
	if (GuestBarriers()) {
		if (TakeGuestBarrier()) {
			buffer.EndRendering();
			m_context.GetCommandScheduler().ProfileMark("guest-barrier");
			DebugFullBarrier(vk_buffer);
		}
	} else if (shader_write_stages) {
		// As for dispatches, buffer writes wait for earlier accesses to the memory.
		buffer.EndRendering();
		ShaderWriteHazardBarrier(vk_buffer, shader_write_stages);
	}
	if (DebugFullBarriers()) {
		buffer.EndRendering();
		DebugFullBarrier(vk_buffer);
	}
	buffer.BeginRendering(rendering);
	if (dynamic_state.TakePipelineBind(pipeline.pipeline) || !DrawReuse::Enabled()) {
		vk_buffer.bindPipeline(vk::PipelineBindPoint::eGraphics, pipeline.pipeline);
		DrawReuse::g_stats.pipelines_bound++;
	} else {
		DrawReuse::g_stats.pipelines_kept++;
	}
	auto&         occlusion_queries = m_context.GetOcclusionQueries();
	const int32_t occlusion_query   = occlusion_queries.Begin(vk_buffer);
	if (spec_guard != nullptr) {
		spec_guard->BeginCondition(vk_buffer);
	}
	if (TraceDrawsActive()) {
		// KYTY_TRACE_DRAWS=1: mesh draws skip LogDrawStateIfNeeded; log their depth/stencil state.
		const auto& regs = buffer.GetRegisters();
		const auto& dc   = regs.GetDepthControl();
		const auto& sc   = regs.GetStencilControl();
		const auto& sm   = regs.GetStencilMask();
		const auto& db   = regs.GetShaderRegisters().db_shader_control;
		const auto& d    = m_targets.depth;
		LOGF("TraceMesh: ps=0x%016" PRIx64 " z=%u zw=%u zf=%u st=%u func=%u ops=%u/%u/%u ref=%u "
		     "mask=0x%02x wmask=0x%02x opval=%u bf=%u dbsc=zx%u sx%u/%u kill=%u cbmask=0x%08x "
		     "shmask=0x%08x vk_st=%u vk_ops=%u/%u/%u vk_cmp=%u vk_ref=%u vk_wm=0x%02x colors=%u "
		     "| bf_func=%u bf_ops=%u/%u/%u bf_ref=%u bf_mask=0x%02x bf_wmask=0x%02x bf_opval=%u "
		     "cull=%u%u face=%u vkb_ops=%u/%u/%u vkb_ref=%u vkb_wm=0x%02x\n",
		     state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0,
		     dc.z_enable ? 1u : 0u, dc.z_write_enable ? 1u : 0u, dc.zfunc,
		     dc.stencil_enable ? 1u : 0u, dc.stencilfunc, sc.stencil_fail, sc.stencil_zpass,
		     sc.stencil_zfail, sm.stencil_testval, sm.stencil_mask, sm.stencil_writemask,
		     sm.stencil_opval, dc.backface_enable ? 1u : 0u, db.shader_z_export_enable ? 1u : 0u,
		     db.shader_stencil_test_export_enable ? 1u : 0u,
		     db.shader_stencil_op_export_enable ? 1u : 0u, db.shader_kill_enable ? 1u : 0u,
		     regs.GetRenderTargetMask(), regs.GetShaderRegisters().m_cbShaderMask,
		     d.stencil_test_enable ? 1u : 0u, static_cast<uint32_t>(d.stencil_front.failOp),
		     static_cast<uint32_t>(d.stencil_front.passOp),
		     static_cast<uint32_t>(d.stencil_front.depthFailOp),
		     static_cast<uint32_t>(d.stencil_front.compareOp), d.stencil_front.reference,
		     d.stencil_front.writeMask, m_targets.color_count, dc.stencilfunc_bf,
		     sc.stencil_fail_bf, sc.stencil_zpass_bf, sc.stencil_zfail_bf, sm.stencil_testval_bf,
		     sm.stencil_mask_bf, sm.stencil_writemask_bf, sm.stencil_opval_bf,
		     regs.GetModeControl().cull_front ? 1u : 0u,
		     regs.GetModeControl().cull_back ? 1u : 0u, regs.GetModeControl().face ? 1u : 0u,
		     static_cast<uint32_t>(d.stencil_back.failOp),
		     static_cast<uint32_t>(d.stencil_back.passOp),
		     static_cast<uint32_t>(d.stencil_back.depthFailOp), d.stencil_back.reference,
		     d.stencil_back.writeMask);
		if (d.depth_test_enable || d.stencil_test_enable) {
			// Pictures the depth/stencil after the draw when its shader is a chosen one.
			TextureCacheTraceNoteWritten(d.image_id);
		}
	}
	m_context.GetCommandScheduler().NoteGpuPipeline(pipeline.pipeline, pipeline.joined,
	                                                pipeline.uses_push_descriptors);
	m_context.GetCommandScheduler().ProfilePass(
	    m_targets.color_count != 0 ? m_targets.colors[0].desc.info.data.address : 0,
	    m_targets.depth.image_id ? m_targets.depth.desc.info.data.address : 0);
	m_context.GetCommandScheduler().TraceGpuWork(
	    mesh_task ? "mesh-task" : mesh_active ? "mesh" : draw.Name(),
	    state.vertex_info[0].stage.module->info.shader_hash,
	    state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0,
	    draw.index_count, draw.instance_count, emit.indirect.address);
	m_table_check.Work(m_context.GetCommandScheduler(), vk_buffer.Target(), pipeline.pipeline,
	                   "a draw");
	if (mesh_task) {
		vk_buffer.drawMeshTasksEXT(emit.indirect.count, 1, 1);
	} else if (mesh_active) {
		vk_buffer.drawMeshTasksEXT(launch_groups, mesh_instances, 1);
		for (uint32_t first = launch_groups; first < mesh_groups;) {
			const auto groups = std::min(launch_groups, mesh_groups - first);
			const auto part   = MeshDrawFrom(
			    draw_data, first * mesh.primitives_per_group * mesh.InputPrimitiveStep());
			vk_buffer.pushConstants(pipeline.pipeline_layout, pipeline.push_stages, 0,
			                        sizeof(part), part.data());
			vk_buffer.drawMeshTasksEXT(groups, mesh_instances, 1);
			first += groups;
		}
	} else if (args_buffer.first == nullptr) {
		EmitDrawPrimitives(ucfg, vk_buffer, draw, emit);
	} else if (draw.indexed) {
		vk_buffer.drawIndexedIndirect(args_buffer.first->Handle(), args_buffer.second,
		                              emit.indirect.count, emit.indirect.stride);
	} else {
		vk_buffer.drawIndirect(args_buffer.first->Handle(), args_buffer.second,
		                       emit.indirect.count, emit.indirect.stride);
	}
	if (spec_guard != nullptr) {
		spec_guard->EndCondition(vk_buffer);
	}
	occlusion_queries.End(vk_buffer, occlusion_query);
	// KYTY_CULL_STATS=1 (with KYTY_FRAME_DIFF): costly, a copy per draw that breaks the pass;
	// at a quarter of the frame rate the vanishing meshes stop vanishing.
	static const bool cull_stats = [] {
		const char* text = std::getenv("KYTY_CULL_STATS");
		return text != nullptr && *text == '1';
	}();
	if (cull_stats && args_buffer.first != nullptr && FrameDiffActive()) {
		TraceIndirectRecords(m_context, buffer,
		                     mesh_task ? "mesh-task" : mesh_active ? "mesh" : draw.Name(),
		                     state.vertex_info[0].stage.module->info.shader_hash,
		                     state.ps_active ? state.ps_input_info.stage.module->info.shader_hash : 0,
		                     draw, emit.indirect, *args_buffer.first, args_buffer.second);
	}
	NoteExecutedDraw(buffer, draw);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Draws);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::DrawInstances, draw.instance_count);
	if (::Common::FreezeTrace::Enabled() && !DrawFeatures::On(DrawFeatures::LeanMeasure)) {
		NoteDrawForBreakdown(buffer, draw, state, m_targets, emit, index_source.address);
	}

	if (shader_write_stages && !GuestBarriers()) {
		buffer.EndRendering();
		ShaderWriteBarrier(vk_buffer, shader_write_stages);
	}
}

// Vulkan offsets for a prepared draw, or nullopt when its indirect records need the CPU:
// quad-list draws for counts, tessellation draws for the index/SGPR prolog and mesh draws without
// room for the task payload. Indirect records carry their own offsets.
static std::optional<DrawEmitInfo> ResolveDrawEmit(const HW::UserConfig&        ucfg,
                                                   const ShaderVertexInputInfo& vs,
                                                   DrawOffsetSource             source,
                                                   int32_t                      first_vertex,
                                                   uint32_t                     first_instance,
                                                   const DrawIndirectArgs&      indirect) {
	if ((indirect.address != 0 || source == DrawOffsetSource::IndirectArgs) &&
	    ucfg.GetIndexOffset() != 0) {
		static std::once_flag warning_once;
		std::call_once(warning_once, [&] {
			Log::WriteToConsoleAndLog(fmt::format(
			    "GPU: indirect draw ignores GE_INDX_OFFSET=0x{:08x}; geometry may be incorrect.\n",
			    ucfg.GetIndexOffset()));
		});
	}
	if (indirect.address != 0) {
		if (!vs.indirect_draw ||
		    ucfg.GetPrimType() == Prospero::PrimitiveType::kQuadListLegacy ||
		    vs.indirect_offsets != indirect.offsets) {
			return std::nullopt;
		}
		return DrawEmitInfo {.indirect = indirect};
	}
	if (source == DrawOffsetSource::IndirectArgs) {
		// Native fetches consume the patched SGPRs; rewritten fetches need Vulkan offsets.
		return vs.has_dynamic_vertex_fetch ? DrawEmitInfo {first_vertex, first_instance} : DrawEmitInfo {};
	}
	const auto [vertex_offset, instance_offset] = ResolveDrawOffsets(ucfg.GetIndexOffset(), vs);
	return DrawEmitInfo {vertex_offset + first_vertex, instance_offset};
}

// A reset state for the next draw. It is several KiB, and all but a tessellated draw use only the
// first of its three vertex stages. GPU thread, one draw at a time.
static DrawRenderState& NextDrawState(const HW::UserConfig& ucfg, const DrawIndirectArgs& indirect) {
	static DrawRenderState state;
	static bool            used_stages = false; // The other two.
	if (used_stages || !DrawFeatures::On(DrawFeatures::KeepDrawState)) {
		std::destroy_at(&state);
		::new (static_cast<void*>(&state)) DrawRenderState {};
	} else {
		auto& vertex = state.vertex_info[0];
		auto& pixel  = state.ps_input_info;
		std::destroy_at(&vertex);
		::new (static_cast<void*>(&vertex)) ShaderVertexInputInfo {};
		std::destroy_at(&pixel);
		::new (static_cast<void*>(&pixel)) ShaderPixelInputInfo {};
		state.mrt_mask                 = 0;
		state.topology                 = vk::PrimitiveTopology::ePointList;
		state.primitive_restart_enable = false;
		state.ps_active                = false;
	}
	used_stages            = ucfg.GetPrimType() == Prospero::PrimitiveType::kPatch;
	state.indirect_offsets = indirect.offsets;
	state.indirect_draw    = indirect.address != 0;
	return state;
}

bool RenderExecutor::DrawIndex(CommandBuffer& buffer, const DrawIndexArgs& args) {
	DrawFeatures::OnDraw();
	if (auto* spec_guard = m_context.GetBufferCache().GetSpecGuard(); spec_guard != nullptr) {
		spec_guard->BeginWork();
	}
	KYTY_PROFILER_FUNCTION();
	const SlowDraws::Draw                    slow_draw;
	const ::Common::HostProfile::SampledDraw sampled;
	KYTY_HOST_SCOPE("draw");

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().BeginGuestWork();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	if (args.index_count == 0 || (args.instance_count == 0 && args.indirect.address == 0)) {
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndex():Shader:\n");
		uc_print("GraphicsRenderDrawIndex():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndex():Parameters:\n"
		     "\t index_type_and_size = 0x%08" PRIx32 "\n"
		     "\t index_count         = 0x%08" PRIx32 "\n"
		     "\t index_addr          = 0x%016" PRIx64 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t base_vertex         = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.index_type_and_size, args.index_count,
		     reinterpret_cast<uint64_t>(args.index_addr), args.instance_count,
		     static_cast<uint32_t>(args.base_vertex), args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	auto& state = NextDrawState(ucfg, args.indirect);
	if (!GetDrawTopology(ucfg, state.topology)) {
		return true;
	}

	DrawIndexBufferSource index_source {};
	index_source.address = reinterpret_cast<uint64_t>(args.index_addr);
	switch (static_cast<Prospero::IndexType>(args.index_type_and_size)) {
		case Prospero::IndexType::kIndex16: index_source.guest_element_size = 2; break;
		case Prospero::IndexType::kIndex32: index_source.guest_element_size = 4; break;
		case Prospero::IndexType::kIndex8: index_source.guest_element_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", args.index_type_and_size);
	}
	index_source.size = static_cast<uint64_t>(args.index_count) * index_source.guest_element_size;
	state.primitive_restart_enable = ResolvePrimitiveRestart(buffer, index_source);

	std::vector<uint16_t> expanded_indices;
	if (index_source.guest_element_size == 1) {
		EXIT_NOT_IMPLEMENTED(args.index_addr == nullptr);
		const auto* src = static_cast<const uint8_t*>(args.index_addr);
		expanded_indices.resize(args.index_count);
		for (uint32_t i = 0; i < args.index_count; i++) {
			expanded_indices[i] =
			    state.primitive_restart_enable && src[i] == 0xffu ? 0xffffu : src[i];
		}
		index_source.host_data = expanded_indices.data();
		index_source.size      = expanded_indices.size() * sizeof(uint16_t);
	}

	const DrawCallInfo draw {true, args.index_count, args.instance_count,
	                         reinterpret_cast<uint64_t>(args.index_addr),
	                         args.offset_source == DrawOffsetSource::IndirectArgs};
	if (!PrepareDrawRenderState(buffer, draw, state)) {
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, args.index_type_and_size, args.index_addr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  args.base_vertex, args.first_instance, args.indirect);
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, index_source);
	}
	ResetBindings();
	return emit.has_value();
}

// NOLINTNEXTLINE(readability-function-cognitive-complexity)
bool RenderExecutor::DrawAuto(CommandBuffer& buffer, const DrawAutoArgs& args) {
	DrawFeatures::OnDraw();
	if (auto* spec_guard = m_context.GetBufferCache().GetSpecGuard(); spec_guard != nullptr) {
		spec_guard->BeginWork();
	}
	const SlowDraws::Draw                    slow_draw;
	const ::Common::HostProfile::SampledDraw sampled;
	KYTY_HOST_SCOPE("draw");
	KYTY_PROFILER_FUNCTION();

	EXIT_IF(args.offset_source == DrawOffsetSource::DrawState && args.first_instance != 0);
	m_context.GetCommandScheduler().BeginGuestWork();
	auto& ucfg   = buffer.GetUserConfig();
	auto& sh_ctx = buffer.GetShaders();

	Common::LockGuard lock(m_context.GetMutex());
	if (args.indirect.address == 0 && (args.vertex_count == 0 || args.instance_count == 0)) {
		return true;
	}

	if (ConsumeMetadataColorOperation(buffer) || DepthStencilCopy(buffer) ||
	    ResolveColorTargets(buffer)) {
		ResetBindings();
		return true;
	}

	if (!DrawHasValidVertexShader(sh_ctx)) {
		return true;
	}

	if (graphics_debug_dump_enabled()) {
		LOGF("GraphicsRenderDrawIndexAuto():Shader:\n");
		uc_print("GraphicsRenderDrawIndexAuto():UserConfig:", ucfg);
		hw_print(buffer);

		LOGF("GraphicsRenderDrawIndexAuto():Parameters:\n"
		     "\t vertex_count        = 0x%08" PRIx32 "\n"
		     "\t instance_count      = 0x%08" PRIx32 "\n"
		     "\t first_vertex        = 0x%08" PRIx32 "\n"
		     "\t first_instance      = 0x%08" PRIx32 "\n",
		     args.vertex_count, args.instance_count, args.first_vertex, args.first_instance);
	}

	uc_check(ucfg);

	hw_check(buffer);

	const DrawCallInfo draw {false, args.vertex_count, args.instance_count, 0,
	                         args.offset_source == DrawOffsetSource::IndirectArgs};

	auto& state = NextDrawState(ucfg, args.indirect);
	if (!GetDrawTopology(ucfg, state.topology)) {
		ResetBindings();
		return true;
	}
	if (!PrepareDrawRenderState(buffer, draw, state)) {
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, 0, nullptr);
	const bool rect_list = Prospero::IsRectList(ucfg.GetPrimType());
	if (rect_list && state.vertex_info[0].buffers_num == 0 &&
	    state.vertex_info[0].stage.module->info.param_export_mask == 0 &&
	    state.ps_input_info.input_num != 0) {
		if (graphics_debug_dump_enabled()) {
			LOGF("DrawIndexAuto: skipping rect-list draw with no VS param exports and PS inputs: "
			     "ps_inputs=%u ps=0x%016" PRIx64 " es=0x%016" PRIx64 " gs=0x%016" PRIx64 "\n",
			     state.ps_input_info.input_num, sh_ctx.GetPs().ps_regs.data_addr,
			     sh_ctx.GetVs().es_regs.data_addr, sh_ctx.GetVs().gs_regs.data_addr);
		}
		ResetBindings();
		return true;
	}

	LogDrawStateIfNeeded(buffer, draw, state, m_targets, 0, nullptr);
	const auto emit = ResolveDrawEmit(ucfg, state.vertex_info[0], args.offset_source,
	                                  static_cast<int32_t>(args.first_vertex), args.first_instance,
	                                  args.indirect);
	if (emit) {
		ExecutePreparedDraw(buffer, draw, state, *emit, {});
	}
	ResetBindings();
	return emit.has_value();
}

bool RenderExecutor::ResolveColorTargets(CommandBuffer& buffer) {
	const auto& hw = buffer.GetRegisters();
	if (hw.GetColorControl().mode != 3) {
		return false;
	}

	const auto& src_rt = hw.GetRenderTarget(0);
	const auto& dst_rt = hw.GetRenderTarget(1);
	if (src_rt.base.addr == 0 || dst_rt.base.addr == 0) {
		return false;
	}

	RenderColorInfo src {};
	RenderColorInfo dst {};
	ResolveRenderColorTarget(buffer, src, 0, true, true);
	ResolveRenderColorTarget(buffer, dst, 1, true, true);
	if (src.desc.info.data.address == dst.desc.info.data.address &&
	    src.guest_mip_level == dst.guest_mip_level &&
	    src.guest_array_layer == dst.guest_array_layer) {
		return true;
	}

	auto& cache = m_context.GetTextureCache();
	cache.MarkGpuWritten(dst.image_id);
	auto& source      = cache.GetImage(src.image_id);
	auto& destination = cache.GetImage(dst.image_id);
	destination.Resolve(source,
	                    {src.desc.view_info.base_level, 1, src.desc.view_info.base_layer, 1},
	                    {dst.desc.view_info.base_level, 1, dst.desc.view_info.base_layer, 1});
	return true;
}

} // namespace Libs::Graphics
