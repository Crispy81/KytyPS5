#include <atomic>
#include <bit>
#include <string>
#include <cstdlib>
#include <optional>
#include <utility>
#include "graphics/host_gpu/renderer/guestSync.h"
#include "common/hostProfile.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/freezeTrace.h"
#include "common/flightRecorder.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_defs.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/guest_gpu/tile.h"
#include "gpu_blit_shaders/gpu_blit_fs_triangle_spv.h"
#include "gpu_blit_shaders/gpu_depth_from_htile_spv.h"
#include "gpu_blit_shaders/gpu_htile_from_depth_spv.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/pipeline/shaderResourceBarrier.h"
#include "graphics/host_gpu/renderer/helperPass.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/cache/specGuard.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/traceCapture.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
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
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <span>
#include <thread>
#include <unordered_map>
#include <vector>
#include "graphics/host_gpu/renderer/debugBarrier.h"

namespace Libs::Graphics {
static bool FillSourcesDisjoint(std::span<const ShaderRecompiler::IR::DescriptorValue> sources,
                                 GuestRange destination, uint32_t output_buffer = UINT32_MAX) {
	for (uint32_t i = 0; i < sources.size(); ++i) {
		if (i == output_buffer) continue;
		const auto source = DecodeNativeDescriptor<ShaderBufferResource>(sources[i]);
		const auto bytes  = source.GetSize();
		if (source.Base48() < destination.End() && destination.address < source.Base48() + bytes)
			return false;
	}
	return true;
}

// KYTY_HTILE_FILL_VALUE_SGPR=<hex hash>:<sgpr>: the fill shader with that hash stores the user
// SGPR's value (TLOU Part II's HTile fill stores s4 and s5, two words a thread, a shape the fill
// recognizer does not read). Its value tells an HTile clear (ZMASK 0) from a fill that marks
// depth written by compute as expanded, which must not clear it.
static std::optional<std::pair<uint32_t, uint32_t>> KnownHtileFillValue(uint64_t hash, const uint32_t* user_sgpr) {
	static const auto rule = [] {
		std::pair<uint64_t, uint32_t> parsed {0, UINT32_MAX};
		const char*                   text = std::getenv("KYTY_HTILE_FILL_VALUE_SGPR");
		if (text == nullptr || *text == '\0') {
			return parsed;
		}
		char*      end   = nullptr;
		const auto value = std::strtoull(text, &end, 16);
		if (end != nullptr && *end == ':') {
			const auto reg = std::strtoul(end + 1, nullptr, 10);
			if (reg < 31) {
				parsed = {value, static_cast<uint32_t>(reg)};
			}
		}
		return parsed;
	}();
	if (user_sgpr == nullptr || rule.second == UINT32_MAX || hash != rule.first) {
		return std::nullopt;
	}
	// The value and the next SGPR's, which holds the second word of each pair.
	return std::pair {user_sgpr[rule.second], user_sgpr[rule.second + 1]};
}

bool RenderExecutor::TryConsumeComputeMetaClear(const ShaderComputeInputInfo& input,
                                                const CommandBuffer&          buffer,
                                                const uint32_t*               user_sgpr) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	if (resources.buffers.size() != program.info.buffers.size()) {
		EXIT("compute runtime buffer count does not match shader metadata\n");
	}
	auto& cache = buffer.GetContext().GetTextureCache();
	// One read-only and one write-only buffer of the same size: a copy. When it copies the HTile of a
	// depth image, the depth target that takes the copy holds real depth, not a clear.
	if (Config::HtileCopyKeepsDepthEnabled() && program.info.buffers.size() == 2 &&
	    program.info.images.empty() && !program.info.has_bitwise_xor) {
		const uint32_t target      = program.info.buffers[0].written ? 0 : 1;
		const auto&    source_info = program.info.buffers[1 - target];
		const auto&    target_info = program.info.buffers[target];
		if (target_info.written && !target_info.read && !source_info.written) {
			const auto source =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[1 - target]);
			const auto destination =
			    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[target]);
			if (source.GetSize() == destination.GetSize()) {
				(void)cache.NoteMetaCopy(source.Base48(), destination.Base48(),
				                         destination.GetSize());
			}
		}
	}
	for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
		const auto& resource   = program.info.buffers[i];
		const auto  descriptor = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
		// A metadata resource that is also read is not proven to be a full overwrite. Execute it
		// conservatively instead of replacing the dispatch with a coarse full-surface clear.
		if ((!resource.written || resource.read) && cache.IsMeta(descriptor.Base48())) {
			return false;
		}
	}

	if (!program.info.has_bitwise_xor) {
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& resource = program.info.buffers[i];
			if (resource.written) {
				const auto descriptor =
				    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
				// Games reuse the memory of HTile ranges for other data, and a cached depth image
				// can outlive that reuse. Only a write of exactly the live HTile range is a
				// metadata clear; consuming any other drops the dispatch's real writes (a work
				// queue that is then never reset hangs the GPU, a larger buffer is never filled).
				const auto base      = descriptor.Base48();
				const auto meta_size = descriptor.GetSize();
				const auto value = KnownHtileFillValue(program.shader_hash, user_sgpr);
				if (value && (value->first & 0xfu) == 0) {
					static std::atomic_uint clears_logged = 0;
					if (clears_logged.fetch_add(1, std::memory_order_relaxed) < 16) {
						LOGF("HTile fill clears: addr=0x%016" PRIx64 " size=0x%" PRIx64 " value=0x%08x/0x%08x\n",
						     base, static_cast<uint64_t>(meta_size), value->first, value->second);
					}
				}
				if (value && (value->first & 0xfu) != 0 && !resource.read) {
					// ZMASK is not 0: the tiles are expanded, the depth plane holds the values (TLOU
					// Part II writes a downsampled depth from compute, then marks its HTile so).
					// Drop any clear still pending for these slices; the dispatch runs as written.
					const bool slices = cache.ClearMetaSlices(base, meta_size, false);
					cache.NoteMetaFill(base, meta_size, value->first);
					static std::atomic_uint logged = 0;
					if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
						LOGF("HTile fill keeps depth: shader=0x%016" PRIx64 " addr=0x%016" PRIx64
						     " size=0x%" PRIx64 " value=0x%08x/0x%08x slices=%d\n",
						     program.shader_hash, base, static_cast<uint64_t>(meta_size), value->first,
						     value->second, static_cast<int>(slices));
					}
					continue;
				}
				if (cache.ClaimMetaRange(base, meta_size) && cache.ClearMeta(base)) {
					m_context.GetCommandScheduler().TraceGpuWork("meta-clear", program.shader_hash, 0,
					                                             base, meta_size, 0);
					// The host depth image keeps no HTile, so the guest range keeps old words
					// unless the clear runs too; some games read them back from compute.
					if (Config::HtileClearWritesEnabled()) {
						static std::atomic_uint logged = 0;
						if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
							LOGF("HTile clear also writes: shader=0x%016" PRIx64 " addr=0x%016" PRIx64
							     " size=0x%" PRIx64 "\n",
							     program.shader_hash, base, static_cast<uint64_t>(meta_size));
						}
						continue;
					}
					return true;
				}
				// Requiem clears single slices of its shadow atlas by writing their part of
				// the HTile. The dispatch still runs; the next draw to a cleared slice loads the
				// clear value instead of stale depth from earlier frames.
				if (!resource.read && cache.ClearMetaSlices(base, meta_size)) {
					m_context.GetCommandScheduler().TraceGpuWork("meta-clear-slices",
					                                             program.shader_hash, 0, base,
					                                             meta_size, 0);
				} else if (const auto& fill = resources.uniform_fill;
				           !resource.read && Config::HtilePendingFillsEnabled() &&
				           fill.kind == ShaderRecompiler::IR::UniformFillKind::Buffer &&
				           fill.resource == i) {
					// Perhaps the HTile of a depth image that does not exist yet.
					cache.NoteMetaFill(base, meta_size, fill.value);
				} else if (!resource.read && Config::HtilePendingFillsEnabled() &&
				           program.info.buffers.size() == 1 && program.info.images.empty()) {
					// A write-only fill whose pattern is not recognised (TLOU's HTile clear stores
					// two words a thread). It counts only if a depth image then appears with its
					// HTile at exactly this range, which a clear of a new frame's target does.
					cache.NoteMetaFill(base, meta_size, 0);
				}
			}
		}
	}
	return false;
}

bool ResolveComputeBufferFill(const ShaderComputeInputInfo& input, uint32_t group_x,
                              uint32_t group_y, uint32_t group_z, uint32_t mode,
                              ShaderBufferResource& resolved_descriptor, uint32_t& resolved_clear,
                              uint64_t& resolved_size) {
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	if (fill.kind != ShaderRecompiler::IR::UniformFillKind::Buffer) {
		return false;
	}
	const auto element_size = fill.words * sizeof(uint32_t);
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[fill.resource]);
	constexpr std::array formats {
	    Prospero::BufferFormat::k32UInt, Prospero::BufferFormat::k32_32UInt,
	    Prospero::BufferFormat::k32_32_32UInt, Prospero::BufferFormat::k32_32_32_32UInt};
	// Offset-or-swizzle bounds do not describe the element range proved by the shader.
	if (descriptor.Stride() != element_size || descriptor.Format() != formats[fill.words - 1] ||
	    descriptor.SwizzleEnabled() || descriptor.IndexStride() != 0 || descriptor.AddTid() ||
	    descriptor.OutOfBounds() == 3 || descriptor.Base48() == 0) {
		return false;
	}
	if (input.threads_num[0] == 0 || input.threads_num[0] != fill.group_stride[0] ||
	    input.threads_num[1] != 1 || input.threads_num[2] != 1 || group_x == 0 || group_y != 1 ||
	    group_z != 1 || mode != (input.dispatch_thread_dimensions ? 0x61u : 0x41u)) {
		return false;
	}
	const uint64_t invocations = input.dispatch_thread_dimensions
	                                 ? group_x
	                                 : static_cast<uint64_t>(group_x) * input.threads_num[0];
	const auto     size        = descriptor.GetSize();
	const auto elements = descriptor.NumRecords();
	const bool covered = fill.bounded_elements != 0
	                         ? fill.bounded_elements == elements && invocations >= elements
	                         : invocations == elements;
	if (!covered || invocations > uint64_t {UINT32_MAX} + 1 || size == 0 || size > UINT32_MAX ||
	    (input.dispatch_thread_dimensions &&
	     (group_x % input.threads_num[0] != 0 || input.dispatch_threads_num[0] != group_x ||
	      input.dispatch_threads_num[1] != 1 || input.dispatch_threads_num[2] != 1))) {
		return false;
	}
	if (!FillSourcesDisjoint(resources.buffers, {descriptor.Base48(), size}, fill.resource))
		return false;
	resolved_descriptor = descriptor;
	resolved_clear      = fill.value;
	resolved_size       = size;
	return true;
}

bool RenderExecutor::TryConsumeComputeFill(const ShaderComputeInputInfo& input,
                                          CommandBuffer& command, uint32_t group_x,
                                          uint32_t group_y, uint32_t group_z, uint32_t mode) {
	const auto& program   = input.stage.module->info;
	const auto& resources = *input.stage.resources;
	const auto& fill      = resources.uniform_fill;
	auto&       cache     = command.GetContext().GetTextureCache();
	if (fill.kind == ShaderRecompiler::IR::UniformFillKind::Image) {
		if (mode != 0x41u || input.dispatch_thread_dimensions || fill.value > 255 ||
		    input.threads_num[2] != 1)
			return false;
		const auto  descriptor = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[0]);
		const auto& resource   = program.info.images[0];
		if (descriptor.IsNull() || descriptor.Format() != Prospero::BufferFormat::k8UInt ||
		    descriptor.Type() != Prospero::ImageType::kColor2DArray || descriptor.MetaCompress() ||
		    descriptor.WriteCompress() || descriptor.BaseLevel() > descriptor.LastLevel() ||
		    descriptor.BaseLevel() > descriptor.MaxMip() ||
		    descriptor.BaseArray5() > descriptor.Depth() || descriptor.DstSelX() != 4)
			return false;
		const std::array extents {
		    std::max(1u, (descriptor.Width5() + 1u) >> descriptor.BaseLevel()),
		    std::max(1u, (descriptor.Height5() + 1u) >> descriptor.BaseLevel()),
		    descriptor.Depth() - descriptor.BaseArray5() + 1u};
		const std::array groups {group_x, group_y, group_z};
		for (uint32_t axis = 0; axis < 3; ++axis) {
			const uint64_t threads = input.threads_num[axis];
			// Guest image writes outside the descriptor dimensions are discarded. Only the
			// final workgroup may extend beyond the selected image view.
			if (threads == 0 || threads != fill.group_stride[axis] ||
			    groups[axis] != (extents[axis] + threads - 1) / threads ||
			    groups[axis] * threads > UINT32_MAX) return false;
		}
		const auto  binding     = ResolveTexture(resource, resources.images[0]);
		const auto& destination = binding.desc.info.data;
		if (!FillSourcesDisjoint(resources.buffers, destination)) return false;
		std::scoped_lock lock {cache.m_lock};
		const auto&      image = cache.GetImage(binding.image_id);
		const auto&      view  = binding.desc.view_info;
		if (image.backing.format != vk::Format::eD32SfloatS8Uint || image.info.samples != 1 ||
		    image.info.stencil != destination || view.base_level >= image.backing.mip_levels ||
		    view.base_layer >= image.backing.layers || view.layer_count != extents[2] ||
		    view.layer_count > image.backing.layers - view.base_layer ||
		    std::max(1u, image.info.extent.width >> view.base_level) != extents[0] ||
		    std::max(1u, image.info.extent.height >> view.base_level) != extents[1]) return false;
		const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eStencil, view.base_level,
		                                       1, view.base_layer, view.layer_count};
		vk::ClearValue clear {};
		clear.depthStencil = vk::ClearDepthStencilValue {0.0f, fill.value};
		cache.ClearImage(command, binding.image_id, image.backing.format, range, clear);
		return true;
	}
	ShaderBufferResource descriptor;
	uint32_t             packed_clear = 0;
	uint64_t             size         = 0;
	if (!ResolveComputeBufferFill(input, group_x, group_y, group_z, mode, descriptor, packed_clear,
	                              size)) {
		return false;
	}
	const bool image_clear =
	    cache.ClearImageFromBuffer(command, descriptor.Base48(), size, packed_clear);
	if (!image_clear) {
		// CPU fills invalidate overlapping cached images. Preserve the native dispatch for
		// partial or ambiguous image backings, including pooled metadata aliases.
		if ((descriptor.Base48() & 3u) != 0 ||
		    !m_context.IsMapped(descriptor.Base48(), size) ||
		    cache.IsRegionRegistered(descriptor.Base48(), size)) {
			return false;
		}
		// Metadata need not have an image backing yet. Keep proven fills in guest memory
		// when CPU-owned, so color-clear discovery can read them without a GPU download.
		m_context.GetBufferCache().FillBuffer(descriptor.Base48(), size, packed_clear, false);
	}
	m_context.GetCommandScheduler().TraceGpuWork(image_clear ? "image-clear" : "buffer-fill",
	                                             input.stage.module->info.shader_hash, 0,
	                                             descriptor.Base48(), size, packed_clear);
	static std::atomic<uint32_t> logged_clears {0};
	if (logged_clears.fetch_add(1, std::memory_order_relaxed) < 32) {
		LOGF("GraphicsRenderDispatchDirect: compute %s shader=0x%016" PRIx64
		     " addr=0x%016" PRIx64 " size=0x%016" PRIx64 " value=0x%08" PRIx32 "\n",
		     image_clear ? "image clear" : "buffer fill", input.stage.module->info.shader_hash,
		     descriptor.Base48(), size, packed_clear);
	}
	return true;
}

// The host depth image keeps no HTile, and nothing updates its guest range as depth is drawn.
// Before a compute shader reads the HTile of a live depth image, build it from the depth image:
// each 8x8 tile's nearest and farthest depth, with every tile expanded.
void RenderExecutor::BuildHtileFromDepth(CommandBuffer& buffer, const ShaderStageRuntime& stage) {
	if (!Config::HtileFromDepthEnabled()) return;
	auto&       cache   = m_context.GetTextureCache();
	const auto& buffers = stage.module->info.info.buffers;
	for (size_t i = 0; i < buffers.size(); ++i) {
		if (buffers[i].written) continue;
		const auto descriptor =
		    DecodeNativeDescriptor<ShaderBufferResource>(stage.resources->buffers[i]);
		const uint64_t base = descriptor.Base48();
		const uint64_t size = descriptor.GetSize();
		const auto     id   = cache.HtileDepthImage(base, size);
		if (!id) continue;
		auto&          image  = cache.GetImage(id);
		const auto&    info   = image.info;
		const uint32_t layers = info.resources.layers;
		uint32_t       slice  = 0;
		auto&          graphics = m_context.GetGraphics();
		const bool     sampled  = static_cast<bool>(
		    graphics.GetFormatProperties(info.pixel_format).optimalTilingFeatures &
		    vk::FormatFeatureFlagBits::eSampledImage);
		if (!sampled || info.samples != 1 || layers == 0 ||
		    !TileGetHtileSliceSize(info.extent.width, info.extent.height, slice) ||
		    static_cast<uint64_t>(slice) * layers != size) {
			continue;
		}
		ImageViewInfo view_info {};
		view_info.format      = info.pixel_format;
		view_info.type        = vk::ImageViewType::e2DArray;
		view_info.aspect      = vk::ImageAspectFlagBits::eDepth;
		view_info.layer_count = layers;
		const auto view = image.FindView(view_info);
		if (!view) continue;
		if (m_htile_pipeline == nullptr) {
			const std::array bindings {
			    vk::DescriptorSetLayoutBinding {0, vk::DescriptorType::eSampledImage, 1,
			                                    vk::ShaderStageFlagBits::eCompute},
			    vk::DescriptorSetLayoutBinding {1, vk::DescriptorType::eStorageBuffer, 1,
			                                    vk::ShaderStageFlagBits::eCompute}};
			vk::DescriptorSetLayoutCreateInfo descriptor_info {};
			descriptor_info.flags = HelperSetFlags();
			descriptor_info.bindingCount = bindings.size();
			descriptor_info.pBindings    = bindings.data();
			RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(
			                         &descriptor_info, nullptr, &m_htile_descriptor_layout),
			                     "create HTile build descriptor layout");
			const vk::PushConstantRange push {vk::ShaderStageFlagBits::eCompute, 0,
			                                  6 * sizeof(uint32_t)};
			vk::PipelineLayoutCreateInfo layout_info {};
			layout_info.setLayoutCount         = 1;
			layout_info.pSetLayouts            = &m_htile_descriptor_layout;
			layout_info.pushConstantRangeCount = 1;
			layout_info.pPushConstantRanges    = &push;
			RequireVulkanSuccess(graphics.device.createPipelineLayout(
			                         &layout_info, nullptr, &m_htile_pipeline_layout),
			                     "create HTile build pipeline layout");
			m_htile_pipeline = CreateComputePipeline(graphics.device, GPU_HTILE_FROM_DEPTH_SPV,
			                                         m_htile_pipeline_layout,
			                                         "create HTile build pipeline");
		}
		cache.InvalidateMemoryFromGPU(base, size);
		auto [htile, offset] = m_context.GetBufferCache().ObtainBuffer(base, size, true);
		// 256 bytes is the largest storage buffer offset alignment Vulkan allows.
		const uint64_t aligned = offset & ~uint64_t {255};
		const std::array<uint32_t, 6> parameters {
		    info.extent.width, info.extent.height, static_cast<uint32_t>((offset - aligned) / 4),
		    (info.extent.width + 1023u) / 1024u, slice / 4u,
		    info.HasSeparateStencil() ? 1u : 0u};
		buffer.EndRendering();
		const auto command = buffer.Handle();
		image.Transit(vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eShaderRead, std::nullopt,
		              command);
		constexpr auto memory = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		const vk::MemoryBarrier before {.srcAccessMask = memory,
		                                .dstAccessMask = vk::AccessFlagBits::eShaderWrite};
		command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                        vk::PipelineStageFlagBits::eComputeShader, {}, 1, &before, 0,
		                        nullptr, 0, nullptr);
		const vk::DescriptorImageInfo  image_info {nullptr, view, vk::ImageLayout::eGeneral};
		const vk::DescriptorBufferInfo buffer_info {htile->Handle(), aligned,
		                                            offset - aligned + size};
		std::array<vk::WriteDescriptorSet, 2> writes {};
		writes[0].dstBinding      = 0;
		writes[0].descriptorCount = 1;
		writes[0].descriptorType  = vk::DescriptorType::eSampledImage;
		writes[0].pImageInfo      = &image_info;
		writes[1].dstBinding      = 1;
		writes[1].descriptorCount = 1;
		writes[1].descriptorType  = vk::DescriptorType::eStorageBuffer;
		writes[1].pBufferInfo     = &buffer_info;
		BindHelperPass(m_context.GetCommandScheduler(), command,
		               vk::PipelineBindPoint::eCompute, m_htile_pipeline,
		               m_htile_descriptor_layout, m_htile_pipeline_layout,
		               static_cast<uint32_t>(writes.size()),
		               writes.data());
		command.pushConstants(m_htile_pipeline_layout, vk::ShaderStageFlagBits::eCompute, 0,
		                      sizeof(parameters), parameters.data());
		m_context.GetCommandScheduler().MarkGpuWork("host-compute", info.data.address);
		command.dispatch((info.extent.width + 63u) / 64u, (info.extent.height + 63u) / 64u,
		                 layers);
		const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eShaderWrite,
		                               .dstAccessMask = memory};
		command.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
		                        vk::PipelineStageFlagBits::eAllCommands, {}, 1, &after, 0,
		                        nullptr, 0, nullptr);
		static std::atomic_uint logged = 0;
		if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
			LOGF("HTile built from depth: shader=0x%016" PRIx64 " addr=0x%016" PRIx64
			     " size=0x%" PRIx64 " image %u %ux%u x%u%s\n",
			     stage.module->info.shader_hash, base, size, static_cast<uint32_t>(id.index),
			     info.extent.width, info.extent.height, layers,
			     info.HasSeparateStencil() ? " stencil" : "");
		}
	}
}

// A compute shader with one write-only buffer and one image (the mask) that covers exactly one
// depth slice's HTile clears that slice tile by tile. The host depth image keeps no HTile, so the
// cleared tiles are drawn into it, or depth of earlier frames stays (Naughty Dog's shadow maps).
void RenderExecutor::NoteHtileTileClears(CommandBuffer& buffer, const ShaderStageRuntime& stage) {
	if (!Config::HtileTileClearsEnabled()) return;
	const auto& info = stage.module->info.info;
	if (info.buffers.size() != 1 || info.images.size() != 1 || !info.has_bitwise_xor ||
	    !info.buffers[0].written || info.buffers[0].read || info.images[0].written ||
	    stage.resources->buffers.size() != 1) {
		return;
	}
	const auto descriptor =
	    DecodeNativeDescriptor<ShaderBufferResource>(stage.resources->buffers[0]);
	const uint64_t base  = descriptor.Base48();
	const uint64_t size  = descriptor.GetSize();
	auto&          cache = m_context.GetTextureCache();
	if (base == 0 || size == 0) return;
	// These words replace a whole-slice clear still pending. The depth image may appear only with
	// the first draw, so that draw applies them too.
	(void)cache.ClearMetaSlices(base, size, false);
	cache.NoteTileClears(base, size);
	const auto [id, layer] = cache.HtileSliceImage(base, size);
	if (id) {
		DrawTileClears(buffer, id, layer, base, size);
		cache.MarkGpuWritten(id);
	}
	static std::atomic_uint logged = 0;
	if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
		LOGF("HTile cleared by tile: shader=0x%016" PRIx64 " addr=0x%016" PRIx64 " size=0x%" PRIx64
		     " image %d layer %u\n",
		     stage.module->info.shader_hash, base, size, id ? static_cast<int>(id.index) : -1,
		     layer);
	}
}

void RenderExecutor::ApplyPendingTileClears(CommandBuffer& buffer, const RenderDepthInfo& depth) {
	if (!Config::HtileTileClearsEnabled() || !depth.image_id) return;
	const auto& info  = depth.desc.info;
	const auto& view  = depth.desc.view_info;
	uint32_t    slice = 0;
	if (info.metadata.kind != ImageMetadataKind::Htile || info.samples != 1 ||
	    !TileGetHtileSliceSize(info.extent.width, info.extent.height, slice) || slice == 0) {
		return;
	}
	auto& cache = m_context.GetTextureCache();
	for (uint32_t layer = view.base_layer; layer < view.base_layer + view.layer_count; ++layer) {
		const uint64_t address =
		    info.metadata.range.address + uint64_t {slice} * (layer - depth.desc.image_layer);
		if (!cache.TakeTileClears(address, slice)) continue;
		// Uploads what the guest wrote to the image first.
		(void)cache.FindDepthTarget(depth.image_id, depth.desc);
		DrawTileClears(buffer, depth.image_id, layer, address, slice);
		static std::atomic_uint logged = 0;
		if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
			LOGF("HTile tile clear applied: addr=0x%016" PRIx64 " image %u %ux%u layer %u\n",
			     address, static_cast<uint32_t>(depth.image_id.index), info.extent.width,
			     info.extent.height, layer);
		}
	}
}

void RenderExecutor::DrawTileClears(CommandBuffer& buffer, ImageId id, uint32_t layer,
                                    uint64_t address, uint64_t size) {
	auto& graphics = m_context.GetGraphics();
	auto [htile, offset] = m_context.GetBufferCache().ObtainBuffer(address, size, false);
	auto&       image = m_context.GetTextureCache().GetImage(id);
	const auto& info  = image.info;
	if (m_tile_clear_pipeline_layout == nullptr) {
		const vk::DescriptorSetLayoutBinding binding {0, vk::DescriptorType::eStorageBuffer, 1,
		                                              vk::ShaderStageFlagBits::eFragment};
		vk::DescriptorSetLayoutCreateInfo descriptor_info {};
		descriptor_info.flags        = HelperSetFlags();
		descriptor_info.bindingCount = 1;
		descriptor_info.pBindings    = &binding;
		RequireVulkanSuccess(graphics.device.createDescriptorSetLayout(
		                         &descriptor_info, nullptr, &m_tile_clear_descriptor_layout),
		                     "create HTile tile clear descriptor layout");
		const vk::PushConstantRange push {vk::ShaderStageFlagBits::eFragment, 0,
		                                  3 * sizeof(uint32_t)};
		vk::PipelineLayoutCreateInfo layout_info {};
		layout_info.setLayoutCount         = 1;
		layout_info.pSetLayouts            = &m_tile_clear_descriptor_layout;
		layout_info.pushConstantRangeCount = 1;
		layout_info.pPushConstantRanges    = &push;
		RequireVulkanSuccess(graphics.device.createPipelineLayout(&layout_info, nullptr,
		                                                          &m_tile_clear_pipeline_layout),
		                     "create HTile tile clear pipeline layout");
	}
	const auto format   = info.pixel_format;
	const auto cached   = std::ranges::find(m_tile_clear_pipelines, format,
	                                        &std::pair<vk::Format, vk::Pipeline>::first);
	vk::Pipeline pipeline = nullptr;
	if (cached != m_tile_clear_pipelines.end()) {
		pipeline = cached->second;
	} else {
		const auto vertex   = CompileSPV(GPU_BLIT_FS_TRIANGLE_SPV, graphics.device);
		const auto fragment = CompileSPV(GPU_DEPTH_FROM_HTILE_SPV, graphics.device);
		std::array<vk::PipelineShaderStageCreateInfo, 2> stages {};
		stages[0].stage  = vk::ShaderStageFlagBits::eVertex;
		stages[0].module = vertex;
		stages[0].pName  = "main";
		stages[1].stage  = vk::ShaderStageFlagBits::eFragment;
		stages[1].module = fragment;
		stages[1].pName  = "main";
		vk::PipelineVertexInputStateCreateInfo   vertex_input {};
		vk::PipelineInputAssemblyStateCreateInfo input_assembly {};
		input_assembly.topology = vk::PrimitiveTopology::eTriangleList;
		vk::PipelineViewportStateCreateInfo viewport_state {};
		viewport_state.viewportCount = 1;
		viewport_state.scissorCount  = 1;
		vk::PipelineRasterizationStateCreateInfo rasterization {};
		rasterization.lineWidth = 1.0f;
		vk::PipelineMultisampleStateCreateInfo multisample {};
		multisample.rasterizationSamples = vk::SampleCountFlagBits::e1;
		vk::PipelineDepthStencilStateCreateInfo depth_state {};
		depth_state.depthTestEnable  = VK_TRUE;
		depth_state.depthWriteEnable = VK_TRUE;
		depth_state.depthCompareOp   = vk::CompareOp::eAlways;
		vk::PipelineColorBlendStateCreateInfo color_blend {};
		const std::array dynamic_states {vk::DynamicState::eViewport, vk::DynamicState::eScissor};
		vk::PipelineDynamicStateCreateInfo dynamic {};
		dynamic.dynamicStateCount = static_cast<uint32_t>(dynamic_states.size());
		dynamic.pDynamicStates    = dynamic_states.data();
		vk::PipelineRenderingCreateInfo rendering_info {};
		rendering_info.depthAttachmentFormat = format;
		vk::GraphicsPipelineCreateInfo create {};
		create.pNext               = &rendering_info;
		create.stageCount          = static_cast<uint32_t>(stages.size());
		create.pStages             = stages.data();
		create.pVertexInputState   = &vertex_input;
		create.pInputAssemblyState = &input_assembly;
		create.pViewportState      = &viewport_state;
		create.pRasterizationState = &rasterization;
		create.pMultisampleState   = &multisample;
		create.pDepthStencilState  = &depth_state;
		create.pColorBlendState    = &color_blend;
		create.pDynamicState       = &dynamic;
		create.layout              = m_tile_clear_pipeline_layout;
		RequireVulkanSuccess(
		    graphics.device.createGraphicsPipelines(nullptr, 1, &create, nullptr, &pipeline),
		    "create HTile tile clear pipeline");
		graphics.device.destroyShaderModule(vertex, nullptr);
		graphics.device.destroyShaderModule(fragment, nullptr);
		m_tile_clear_pipelines.emplace_back(format, pipeline);
	}
	ImageViewInfo view_info {};
	view_info.format      = format;
	view_info.type        = vk::ImageViewType::e2D;
	view_info.aspect      = vk::ImageAspectFlagBits::eDepth;
	view_info.base_layer  = layer;
	view_info.layer_count = 1;
	view_info.usage       = vk::ImageUsageFlagBits::eDepthStencilAttachment;
	const auto view = image.FindView(view_info);
	if (!view) return;

	buffer.EndRendering();
	const auto     command = buffer.Handle();
	constexpr auto layout  = vk::ImageLayout::eDepthStencilAttachmentOptimal;
	constexpr auto access  = vk::AccessFlagBits2::eDepthStencilAttachmentRead |
	                        vk::AccessFlagBits2::eDepthStencilAttachmentWrite;
	image.Transit(layout, access, ImageSubresourceRange {0, 1, layer, 1}, command);
	constexpr auto memory = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	const vk::MemoryBarrier before {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                .dstAccessMask = memory};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eAllGraphics, {}, 1, &before, 0, nullptr, 0,
	                        nullptr);
	vk::RenderingAttachmentInfo depth_attachment {};
	depth_attachment.imageView   = view;
	depth_attachment.imageLayout = layout;
	depth_attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	depth_attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent.width  = info.extent.width;
	rendering.renderArea.extent.height = info.extent.height;
	rendering.layerCount               = 1;
	rendering.pDepthAttachment         = &depth_attachment;
	command.beginRendering(&rendering);
	// 256 bytes is the largest storage buffer offset alignment Vulkan allows.
	const uint64_t                 aligned = offset & ~uint64_t {255};
	const vk::DescriptorBufferInfo buffer_info {htile->Handle(), aligned, offset - aligned + size};
	vk::WriteDescriptorSet         write {};
	write.dstBinding      = 0;
	write.descriptorCount = 1;
	write.descriptorType  = vk::DescriptorType::eStorageBuffer;
	write.pBufferInfo     = &buffer_info;
	BindHelperPass(m_context.GetCommandScheduler(), command, vk::PipelineBindPoint::eGraphics,
	               pipeline, m_tile_clear_descriptor_layout, m_tile_clear_pipeline_layout, 1, &write);
	const std::array<uint32_t, 3> parameters {static_cast<uint32_t>((offset - aligned) / 4),
	                                          (info.extent.width + 1023u) / 1024u, layer};
	command.pushConstants(m_tile_clear_pipeline_layout, vk::ShaderStageFlagBits::eFragment, 0,
	                      sizeof(parameters), parameters.data());
	const vk::Viewport viewport {0.0f,
	                             0.0f,
	                             static_cast<float>(info.extent.width),
	                             static_cast<float>(info.extent.height),
	                             0.0f,
	                             1.0f};
	const vk::Rect2D   scissor {{0, 0}, {info.extent.width, info.extent.height}};
	command.setViewport(0, 1, &viewport);
	command.setScissor(0, 1, &scissor);
	command.draw(3, 1, 0, 0);
	command.endRendering();
	const vk::MemoryBarrier after {.srcAccessMask =
	                                   vk::AccessFlagBits::eDepthStencilAttachmentWrite,
	                               .dstAccessMask = memory};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllGraphics,
	                        vk::PipelineStageFlagBits::eAllCommands, {}, 1, &after, 0, nullptr, 0,
	                        nullptr);
	// This pipeline's static state invalidates the guest draws' dynamic state.
	m_context.GetCommandScheduler().GetDynamicState().Invalidate();
}

// Global loads read pages without a buffer as zero. Cache the 32 KiB after each base the shader
// takes from user data or scalar loads before the dispatch reads it.
static void CacheDmaBases(RenderContext& context, const ShaderStageRuntime& stage) {
	const auto back = [&context](uint32_t low, uint32_t high) {
		const auto base = low | uint64_t {high} << 32u;
		for (uint64_t index = 0; index <= 2; ++index) {
			const auto page = base + index * BufferCache::CACHING_PAGESIZE;
			if (context.IsMapped(page, 1)) (void)context.GetBufferCache().FindBuffer(page, 1);
		}
	};
	const auto& info = stage.module->info.info;
	const auto& flat = stage.resources->flattened_srt;
	const auto& user = stage.resources->user_data;
	for (const auto [low, high]: info.address_bases) back(flat[low], flat[high]);
	for (const auto [low, high]: info.user_address_bases) back(user[low], user[high]);
}

// KYTY_PROBE_CS=<hex hash>: before each dispatch of that shader, read the guest memory its
// scalar loads fetch (paths specific to Resident Evil Requiem's ambient probe shader) and log
// them when any holds a NaN, to see whether the NaN is already in memory at submission.
// KYTY_PROBE_PATHS=<hex hash>|<A>+<B>:<N>[,...]: before each dispatch of that shader, read the
// 64-bit pointer at (user SGPR pair s0:s1) + A, then N dwords at pointer + B, and log them with
// their GPU-written state (first 16 dispatches, then those holding NaN or infinity).
// KYTY_PROBE_PATHS_ALWAYS=1 logs every dispatch. KYTY_PROBE_PATHS_SYNC=1 uploads those dwords again
// before each dispatch: if that changes the picture, the GPU copy of CPU-written memory is stale.
static void ProbePaths(RenderContext& context, const HW::UserSgprInfo& sgpr, uint64_t hash) {
	struct Path {
		uint64_t table_offset = 0;
		uint64_t offset       = 0;
		uint32_t count        = 0;
	};
	static uint64_t           target = 0;
	static std::vector<Path>  paths;
	static const bool parsed = [] {
		const char* text = std::getenv("KYTY_PROBE_PATHS");
		if (text == nullptr) return true;
		std::string spec(text);
		const auto bar = spec.find('|');
		if (bar == std::string::npos) return true;
		target = std::strtoull(spec.substr(0, bar).c_str(), nullptr, 16);
		for (size_t start = bar + 1; start < spec.size();) {
			auto end = spec.find(',', start);
			if (end == std::string::npos) end = spec.size();
			const auto entry = spec.substr(start, end - start);
			start = end + 1;
			Path path;
			char* cursor = nullptr;
			path.table_offset = std::strtoull(entry.c_str(), &cursor, 0);
			if (*cursor == '+') path.offset = std::strtoull(cursor + 1, &cursor, 0);
			if (*cursor == ':') path.count = static_cast<uint32_t>(std::strtoul(cursor + 1, &cursor, 0));
			path.count = std::clamp(path.count, 1u, 16u);
			paths.push_back(path);
		}
		return true;
	}();
	(void)parsed;
	if (target == 0 || hash != target) return;
	const auto enabled = [](const char* name) {
		const char* text = std::getenv(name);
		return text != nullptr && *text != '\0' && *text != '0';
	};
	static const bool always   = enabled("KYTY_PROBE_PATHS_ALWAYS");
	static const bool resync   = enabled("KYTY_PROBE_PATHS_SYNC");
	static uint32_t dispatches = 0;
	static uint32_t logged     = 0;
	dispatches++;
	const uint64_t table = sgpr.value[0] | (uint64_t {sgpr.value[1]} << 32u);
	std::string text = fmt::format(" s0:s1={:#x}", table);
	bool special = false;
	for (const auto& path: paths) {
		uint64_t pointer = 0;
		if (!LibKernel::Memory::TryReadBacking(table + path.table_offset, &pointer, 8)) {
			text += fmt::format(" [{:#x}]=unreadable", path.table_offset);
			continue;
		}
		pointer &= 0xffffffffffffull;
		std::array<uint32_t, 16> words {};
		const auto address = pointer + path.offset;
		if (!LibKernel::Memory::TryReadBacking(address, words.data(), path.count * 4u)) {
			text += fmt::format(" [{:#x}]+{:#x}=@{:#x}:unreadable", path.table_offset, path.offset, address);
			continue;
		}
		auto&      buffers = context.GetBufferCache();
		const bool gpu     = buffers.IsRegionGpuModified(address, path.count * 4u);
		const bool backed  = buffers.IsRegionRegistered(address, path.count * 4u);
		if (resync) buffers.ForceCpuResync(address, path.count * 4u);
		text += fmt::format(" [{:#x}]+{:#x}=@{:#x}{}{}:", path.table_offset, path.offset, address,
		                    gpu ? "(gpu)" : "", backed ? "" : "(unregistered)");
		for (uint32_t i = 0; i < path.count; i++) {
			const float value = std::bit_cast<float>(words[i]);
			special = special || std::isnan(value) || std::isinf(value);
			text += fmt::format(" {:08x}({:g})", words[i], value);
		}
	}
	if (always || dispatches <= 16 || (special && logged++ < 400)) {
		LOGF("ProbePaths: shader %016" PRIx64 " dispatch=%u frame=%u special=%d%s\n", hash, dispatches,
		     static_cast<uint32_t>(context.GetGpu().GetFrameNum()), special ? 1 : 0, text.c_str());
	}
}

// KYTY_COPY_TRACE=<hash> logs each job of a table-driven dword copy kernel (PPSA31246
// 6b1cfd24c806893b: s[0:1] -> {job table, source}, s[2:3] -> destination V#; job y copies
// limit dwords from source + src_off to destination + dst_off) with the source as the CPU sees
// it. KYTY_COPY_RESYNC=1 uploads that source again before the dispatch.
static void TraceCopyKernel(RenderContext& context, const HW::UserSgprInfo& sgpr) {
	static const bool resync = [] {
		const char* text = std::getenv("KYTY_COPY_RESYNC");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	static uint32_t logged = 0;
	const uint64_t  s01    = sgpr.value[0] | (uint64_t {sgpr.value[1]} << 32u);
	const uint64_t  s23    = sgpr.value[2] | (uint64_t {sgpr.value[3]} << 32u);
	uint64_t        table  = 0;
	uint64_t        source = 0;
	uint32_t        vsharp[4] {};
	if (!LibKernel::Memory::TryReadBacking(s01, &table, 8) ||
	    !LibKernel::Memory::TryReadBacking(s01 + 8u, &source, 8) ||
	    !LibKernel::Memory::TryReadBacking(s23, vsharp, 16)) {
		return;
	}
	table &= 0xffffffffffffull;
	source &= 0xffffffffffffull;
	const uint64_t destination = vsharp[0] | (uint64_t {vsharp[1] & 0xffffu} << 32u);
	auto&          buffers     = context.GetBufferCache();
	for (uint32_t job = 0; job < 4u; job++) {
		uint32_t entry[3] {};
		if (!LibKernel::Memory::TryReadBacking(table + job * 16u, entry, 12)) break;
		const auto count = std::min(entry[1], sgpr.value[4]);
		if (count == 0u || count > 0x100000u) break;
		const auto address = source + uint64_t {entry[0]} * 4u;
		const bool gpu     = buffers.IsRegionGpuModified(address, uint64_t {count} * 4u);
		if (resync) buffers.ForceCpuResync(address, uint64_t {count} * 4u);
		if (logged >= 20000u) continue;
		logged++;
		std::array<uint32_t, 8> words {};
		(void)LibKernel::Memory::TryReadBacking(address, words.data(), std::min(count, 8u) * 4u);
		std::string text;
		for (uint32_t i = 0; i < std::min(count, 8u); i++) text += fmt::format(" {:08x}", words[i]);
		LOGF("CopyTrace: frame=%u job=%u n=%u src=0x%" PRIx64 "%s dst=0x%" PRIx64 "+%u:%s\n",
		     static_cast<uint32_t>(context.GetGpu().GetFrameNum()), job, count, address,
		     gpu ? "(gpu)" : "", destination, entry[2], text.c_str());
	}
}

static void ProbeComputeData(RenderContext& context, const HW::CsStageRegisters& unused,
                             const HW::UserSgprInfo& sgpr, uint64_t hash) {
	(void)unused;
	// KYTY_TRACE_ON_SHADER=<hex hash>[,<frames>]: arm one trace (default four frames) at that
	// shader's first dispatch, for passes that run only for a moment at an unpredictable time.
	static uint32_t       trace_frames = 4;
	static const uint64_t trace_on     = [] {
		const char* text = std::getenv("KYTY_TRACE_ON_SHADER");
		if (text == nullptr) return 0ull;
		char*      end   = nullptr;
		const auto value = std::strtoull(text, &end, 16);
		if (end != nullptr && *end == ',') {
			trace_frames = std::clamp(static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10)), 1u, 100000u);
		}
		return value;
	}();
	// KYTY_LOG_DISPATCH=<hex hash>[,<max>]: log every dispatch of that shader (first 3000 or max)
	// with its user SGPRs, the 8 dwords at the pointer in s12:s13 and 12 dwords at s8:s9.
	static uint32_t       log_dispatch_max = 3000;
	static const uint64_t log_dispatch     = [] {
		const char* text = std::getenv("KYTY_LOG_DISPATCH");
		if (text == nullptr) return 0ull;
		char*      end   = nullptr;
		const auto value = std::strtoull(text, &end, 16);
		if (end != nullptr && *end == ',') {
			log_dispatch_max = static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10));
		}
		return value;
	}();
	static std::atomic_uint32_t log_dispatch_count = 0;
	if (log_dispatch != 0 && hash == log_dispatch &&
	    log_dispatch_count.fetch_add(1) < log_dispatch_max) {
		std::string text;
		for (uint32_t i = 0; i < 16; i++) text += fmt::format(" {:08x}", sgpr.value[i]);
		std::array<uint32_t, 8>  table {};
		std::array<uint32_t, 12> cb {};
		const uint64_t table_addr = sgpr.value[12] | (uint64_t {sgpr.value[13] & 0xffffu} << 32u);
		const uint64_t cb_addr    = sgpr.value[8] | (uint64_t {sgpr.value[9] & 0xffffu} << 32u);
		(void)LibKernel::Memory::TryReadBacking(table_addr, table.data(), sizeof(table));
		(void)LibKernel::Memory::TryReadBacking(cb_addr, cb.data(), sizeof(cb));
		text += " |";
		for (const auto word: table) text += fmt::format(" {:08x}", word);
		text += " |";
		for (const auto word: cb) text += fmt::format(" {:08x}", word);
		LOGF("DispatchLog: frame=%u shader=%016" PRIx64 "%s\n",
		     static_cast<uint32_t>(context.GetGpu().GetFrameNum()), hash, text.c_str());
	}
	static std::atomic_bool trace_armed = false;
	if (trace_on != 0 && hash == trace_on && !trace_armed.exchange(true)) {
		LOGF("Trace: arming %u frames at the first dispatch of %016" PRIx64 "\n", trace_frames, hash);
		TextureCacheTraceFrames(trace_frames);
	}
	static const uint64_t copy_target = [] {
		const char* text = std::getenv("KYTY_COPY_TRACE");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : 0ull;
	}();
	if (copy_target != 0 && hash == copy_target) TraceCopyKernel(context, sgpr);
	ProbePaths(context, sgpr, hash);
	static const uint64_t target = [] {
		const char* text = std::getenv("KYTY_PROBE_CS");
		return text != nullptr ? std::strtoull(text, nullptr, 16) : 0ull;
	}();
	if (target == 0 || hash != target) {
		return;
	}
	const auto read64 = [](uint64_t address, uint64_t& value) {
		return address != 0 && LibKernel::Memory::TryReadBacking(address, &value, 8);
	};
	const auto read_floats = [](uint64_t address, uint32_t count, std::array<uint32_t, 8>& out) {
		return address != 0 && LibKernel::Memory::TryReadBacking(address, out.data(), count * 4u);
	};
	const uint64_t s01 = sgpr.value[0] | (uint64_t {sgpr.value[1]} << 32u);
	const uint64_t s23 = sgpr.value[2] | (uint64_t {sgpr.value[3]} << 32u);
	struct Field {
		const char* name;
		uint64_t    address;
		uint32_t    count;
	};
	uint64_t p20 = 0, p12 = 0, p32 = 0;
	std::array<uint32_t, 4> vsharp {};
	(void)read64(s01 + 0x10, p20);
	(void)read64(s01 + 0x00, p12);
	(void)read64(s01 + 0x18, p32);
	(void)LibKernel::Memory::TryReadBacking(s23 + 0x70, vsharp.data(), 16);
	const uint64_t cb = (vsharp[0] | (uint64_t {vsharp[1]} << 32u)) & 0xffffffffffffull;
	std::array<uint32_t, 4> vsharp0 {};
	(void)LibKernel::Memory::TryReadBacking(s23 + 0x00, vsharp0.data(), 16);
	const uint64_t cb0 = (vsharp0[0] | (uint64_t {vsharp0[1]} << 32u)) & 0xffffffffffffull;
	const Field fields[] = {{"s20+2d0", p20 + 0x2d0, 2}, {"s12+70", p12 + 0x70, 8},
	                        {"s12+9c", p12 + 0x9c, 1},  {"s32+18", p32 + 0x18, 1},
	                        {"cb+3c", cb + 0x3c, 2},    {"cb0+0", cb0, 8}};
	WatchAddressLog("read", cb0, 32, hash);
	static uint32_t dispatches = 0;
	static uint32_t logged     = 0;
	dispatches++;
	std::string text;
	bool        nan = false;
	for (const auto& field: fields) {
		std::array<uint32_t, 8> bits {};
		if (!read_floats(field.address, field.count, bits)) {
			text += fmt::format(" {}=@{:#x}:unreadable", field.name, field.address);
			continue;
		}
		const bool gpu = context.GetBufferCache().IsRegionGpuModified(field.address, field.count * 4u);
		const bool reg = context.GetBufferCache().IsRegionRegistered(field.address, field.count * 4u);
		text += fmt::format(" {}=@{:#x}{}{}:", field.name, field.address, gpu ? "(gpu)" : "",
		                    reg ? "" : "(unregistered)");
		for (uint32_t i = 0; i < field.count; i++) {
			float value = 0;
			std::memcpy(&value, &bits[i], 4);
			nan = nan || std::isnan(value) || bits[i] == 0xffffffffu;
			text += fmt::format(" {:08x}", bits[i]);
		}
	}
	// KYTY_PROBE_CS_SYNC=1 re-uploads the memory the shader reads before each dispatch: if that
	// removes the NaN, the GPU copy of CPU-written memory goes stale.
	static const bool resync = [] {
		const char* text = std::getenv("KYTY_PROBE_CS_SYNC");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	if (resync) {
		auto& buffers = context.GetBufferCache();
		buffers.ForceCpuResync(s01, 0x40);
		buffers.ForceCpuResync(s23, 0xa0);
		for (const auto& field: fields) {
			if (field.address != 0) {
				buffers.ForceCpuResync(field.address, field.count * 4u);
			}
		}
	}
	if ((nan && logged < 400) || dispatches <= 8) {
		logged += nan ? 1 : 0;
		LOGF("ProbeCS: dispatch=%u frame=%u nan=%d%s\n", dispatches,
		     static_cast<uint32_t>(context.GetGpu().GetFrameNum()), nan ? 1 : 0, text.c_str());
	}
}

// Recognized traversals trace the mirror of the TLAS whose header address the shader loads from
// scalar data.
static void PrepareRayQuery(RenderContext& context, const ShaderStageRuntime& stage,
                            PreparedBindings& bindings) {
	const auto& program = stage.module->info;
	const auto  dword   = program.bindings.ray_query_dword;
	if (dword == ShaderRecompiler::IR::PushData::NoStart) return;
	const auto& flat       = stage.resources->flattened_srt;
	const auto [low, high] = program.info.ray_query_tlas;
	const auto address = context.GetRayTracing()->Prepare(flat[low] | uint64_t {flat[high]} << 32u);
	bindings.shader_data[dword]     = static_cast<uint32_t>(address);
	bindings.shader_data[dword + 1] = static_cast<uint32_t>(address >> 32u);
}

// KYTY_DUMP_ISA=<hex hash>[,...]: writes what the driver made of those compute shaders to
// _isa_<hash>.txt, where it offers VK_AMD_shader_info.
static void DumpComputeIsa(const GraphicContext& graphics, vk::Pipeline pipeline, uint64_t hash) {
	static const std::string wanted = [] {
		const char* text = std::getenv("KYTY_DUMP_ISA");
		return std::string {text != nullptr ? text : ""};
	}();
	const auto name = fmt::format("{:016x}", hash);
	if (wanted.find(name) == std::string::npos) return;
	const auto query = reinterpret_cast<PFN_vkGetShaderInfoAMD>(
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(static_cast<VkDevice>(graphics.device),
	                                                      "vkGetShaderInfoAMD"));
	size_t      size = 0;
	std::string text;
	const auto  read = [&](void* data) {
		return query(static_cast<VkDevice>(graphics.device), static_cast<VkPipeline>(pipeline),
		             VK_SHADER_STAGE_COMPUTE_BIT, VK_SHADER_INFO_TYPE_DISASSEMBLY_AMD, &size, data);
	};
	if (query == nullptr || read(nullptr) != VK_SUCCESS) {
		LOGF("DumpIsa: the driver has no text of %s\n", name.c_str());
		return;
	}
	text.resize(size);
	if (read(text.data()) == VK_SUCCESS) std::ofstream("_isa_" + name + ".txt") << text.c_str();
}

// KYTY_NEW_COMPUTE=<sum>, to find why the first use of a compute pipeline can fail: 1 waits 5 ms
// after creating one, 2 lets the GPU finish everything before that, 4 after it.
static PipelineCache::Pipeline& FindComputePipeline(RenderContext&                context,
                                                    const ShaderComputeInputInfo& input) {
	static const uint32_t tests = [] {
		const char* text = std::getenv("KYTY_NEW_COMPUTE");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 0u;
	}();
	auto&      cache  = context.GetPipelineCache();
	const bool is_new = !cache.HasComputePipeline(input);
	if (is_new && (tests & 2u) != 0) context.GetCommandScheduler().Finish();
	auto& pipeline = cache.GetComputePipeline(input);
	if (is_new) {
		if ((tests & 1u) != 0) std::this_thread::sleep_for(std::chrono::milliseconds {5});
		if ((tests & 4u) != 0) context.GetCommandScheduler().Finish();
		DumpComputeIsa(context.GetGraphics(), pipeline.pipeline, input.stage.module->info.shader_hash);
	}
	context.GetCommandScheduler().WaitForNewPipeline(pipeline.pipeline,
	                                                 CommandScheduler::NewPipeline::Dispatch);
	return pipeline;
}

static void BindSharedMemory(RenderContext& context, ShaderComputeInputInfo& input,
                             PreparedBindings& bindings, uint64_t indirect_args = 0) {
	if (input.stage.module->info.bindings.descriptor_counts[
	        static_cast<size_t>(ShaderRecompiler::IR::DescriptorBindingKind::SharedMemory)] == 0) {
		return;
	}
	auto& cache = context.GetBufferCache();
	if (indirect_args != 0) {
		cache.ReadMemory(indirect_args, sizeof(vk::DispatchIndirectCommand), false, "indirect-args");
		std::memcpy(input.workgroup_counts, reinterpret_cast<const void*>(indirect_args),
		            sizeof(input.workgroup_counts));
	}
	// LDS has no contents to preserve between dispatches. The existing shader hazard
	// barriers also order other users of this GPU-only utility buffer.
	auto& storage = cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
	const auto limit = std::min<uint64_t>(storage.Size(),
	    context.GetGraphics().GetPhysicalDeviceProperties().limits.maxStorageBufferRange);
	uint64_t size = sizeof(uint32_t);
	if (std::ranges::find(input.workgroup_counts, 0u) == std::end(input.workgroup_counts)) {
		size = uint64_t {input.lds_size_dwords} * sizeof(uint32_t);
		EXIT_IF(size == 0 || size > limit);
		for (const auto count: input.workgroup_counts) {
			EXIT_IF(size > limit / count);
			size *= count;
		}
	}
	bindings.shared_memory = {storage.Handle(), 0, size};
}

static bool HasStorageWrites(const ShaderComputeInputInfo& input_info,
                             const PreparedBindings&       bindings) {
	const auto& images = input_info.stage.module->info.info.images;
	return bindings.shared_memory.buffer != nullptr || HasShaderBufferWrites(input_info.stage) ||
	       std::ranges::any_of(images, [](const auto& image) {
		       return image.written &&
			          image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Storage;
	       });
}

void RenderExecutor::DispatchDirect(CommandBuffer& buffer, uint32_t thread_group_x,
                                    uint32_t thread_group_y, uint32_t thread_group_z, uint32_t mode,
                                    bool async_compute) {
	if (auto* spec_guard = m_context.GetBufferCache().GetSpecGuard(); spec_guard != nullptr) {
		spec_guard->BeginWork();
	}
	KYTY_HOST_SCOPE("dispatch");
	m_context.GetCommandScheduler().BeginGuestWork();
	auto& sh_ctx = buffer.GetShaders();

	if (thread_group_x == 0 || thread_group_y == 0 || thread_group_z == 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: skipping zero-sized dispatch groups=%ux%ux%u "
			     "mode=0x%08" PRIx32 " shader=0x%016" PRIx64 "\n",
			     thread_group_x, thread_group_y, thread_group_z, mode,
			     sh_ctx.GetCs().cs_regs.data_addr);
		}
		return;
	}

	Common::LockGuard lock(m_context.GetMutex());
	if (sh_ctx.GetCs().cs_regs.data_addr == 0) {
		LOGF("GraphicsRenderDispatchDirect: temporary: ignoring dispatch with null CS shader, "
		     "groups=%ux%ux%u mode=%u\n",
		     thread_group_x, thread_group_y, thread_group_z, mode);
		return;
	}

	constexpr uint32_t DISPATCH_INITIATOR_BASE_BITS     = 0x41u;
	constexpr uint32_t DISPATCH_INITIATOR_MODIFIER_BITS = 0xa038u;
	constexpr uint32_t DISPATCH_INITIATOR_KNOWN_MASK =
	    DISPATCH_INITIATOR_BASE_BITS | DISPATCH_INITIATOR_MODIFIER_BITS;

	const uint32_t unknown_mode_bits = mode & ~DISPATCH_INITIATOR_KNOWN_MASK;
	if (unknown_mode_bits != 0) {
		static std::atomic<uint32_t> log_count {0};
		if (log_count.fetch_add(1, std::memory_order_relaxed) < 32) {
			LOGF("GraphicsRenderDispatchDirect: unknown dispatch initiator bits "
			     "mode=0x%08" PRIx32 " unknown=0x%08" PRIx32 " shader=0x%016" PRIx64
			     " groups=%ux%ux%u\n",
			     mode, unknown_mode_bits, sh_ctx.GetCs().cs_regs.data_addr, thread_group_x,
			     thread_group_y, thread_group_z);
		}
	}

	const auto& cs_regs = sh_ctx.GetCs();

	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	const bool use_thread_dimensions =
	    (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0;
	input_info.dispatch_thread_dimensions = use_thread_dimensions;
	input_info.workgroup_counts[0]        = thread_group_x;
	input_info.workgroup_counts[1]        = thread_group_y;
	input_info.workgroup_counts[2]        = thread_group_z;
	if (use_thread_dimensions) {
		const uint32_t group_sizes[] = {cs_regs.cs_regs.num_thread_x, cs_regs.cs_regs.num_thread_y,
		                                cs_regs.cs_regs.num_thread_z};
		for (uint32_t axis = 0; axis < 3u; ++axis) {
			const auto size = std::max(group_sizes[axis], 1u);
			const auto threads = input_info.workgroup_counts[axis];
			input_info.workgroup_counts[axis] = threads / size + (threads % size != 0u);
		}
	}
	m_context.GetImageHeap().BeginDraw();
	bool program_found = false;
	{
		KYTY_HOST_SCOPE("dispatch.program");
		program_found = m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info);
	}
	if (!program_found) {
		::Common::FlightRecorder::Note("dropped-dispatch", cs_regs.cs_regs.data_addr, 4);
		return;
	}
	if (SkippingWork(input_info.stage.module->info.shader_hash)) return;
	if (InspectingShader(input_info.stage.module->info.shader_hash)) {
		LOGF("Inspect: dispatch shader=%016" PRIx64 " groups=%ux%ux%u indirect=0x%012" PRIx64 "\n",
		     input_info.stage.module->info.shader_hash, input_info.workgroup_counts[0],
		     input_info.workgroup_counts[1], input_info.workgroup_counts[2],
		     static_cast<uint64_t>(input_info.indirect_args_address));
	}
	ProbeComputeData(m_context, cs_regs.cs_regs, cs_regs.cs_user_sgpr,
	                 input_info.stage.module->info.shader_hash);
	m_context.GetBufferCache().NoteWork(input_info.stage.module->info.shader_hash);
	::Common::FlightRecorder::SetWork(input_info.stage.module->info.shader_hash, true);
	if (TextureCacheTraceActive()) {
		TraceCapture::SetWorkShaders(input_info.stage.module->info.shader_hash, 0);
	}
	if (use_thread_dimensions) {
		input_info.dispatch_threads_num[0]    = thread_group_x;
		input_info.dispatch_threads_num[1]    = thread_group_y;
		input_info.dispatch_threads_num[2]    = thread_group_z;
	}

	const auto& program   = input_info.stage.module->info;
	const auto& resources = *input_info.stage.resources;
	if (resources.specialization_reads.empty() &&
	    (TryConsumeComputeMetaClear(input_info, buffer, cs_regs.cs_user_sgpr.value) ||
	     TryConsumeComputeFill(input_info, buffer, thread_group_x, thread_group_y,
	                           thread_group_z, mode))) {
		::Common::FlightRecorder::Note("replaced-dispatch", cs_regs.cs_regs.data_addr, 4);
		ResetBindings();
		return;
	}

	if (use_thread_dimensions) {
		thread_group_x = input_info.workgroup_counts[0];
		thread_group_y = input_info.workgroup_counts[1];
		thread_group_z = input_info.workgroup_counts[2];
	}

	BuildHtileFromDepth(buffer, input_info.stage);
	buffer.EndRendering();
	KYTY_HOST_SCOPE("dispatch.bind");
	// The steps of dispatch.bind, one after another.
	std::optional<::Common::HostProfile::Scope> step;
	const auto begin_step = [&step](::Common::HostProfile::Slot* slot) {
		step.reset();
		step.emplace(slot);
	};
	static auto* const pipeline_step = ::Common::HostProfile::Register("dispatch.bind.pipeline");
	static auto* const prepare_step  = ::Common::HostProfile::Register("dispatch.bind.prepare");
	static auto* const find_step     = ::Common::HostProfile::Register("dispatch.bind.find-buffers");
	static auto* const images_step   = ::Common::HostProfile::Register("dispatch.bind.images");
	static auto* const buffers_step  = ::Common::HostProfile::Register("dispatch.bind.buffers");
	static auto* const commit_step   = ::Common::HostProfile::Register("dispatch.bind.commit");
	begin_step(pipeline_step);
	auto& pipeline = FindComputePipeline(m_context, input_info);
	auto& bindings = m_compute_bindings;
	begin_step(prepare_step);
	const bool trace_prepare = ::Common::FreezeTrace::Enabled();
	const auto prepare_start = trace_prepare ? std::chrono::steady_clock::now()
	                                         : std::chrono::steady_clock::time_point {};
	PrepareBindings(input_info.stage, bindings);
	if (trace_prepare) {
		const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
		                    std::chrono::steady_clock::now() - prepare_start)
		                    .count();
		if (ns >= 1000000) {
			::Common::FreezeTrace::NoteEvent("compute-prepare", static_cast<uint64_t>(ns), 0,
			                                 program.shader_hash);
		}
	}
	if (program.bindings.dispatch_thread_dword != ShaderRecompiler::IR::PushData::NoStart) {
		std::copy(std::begin(input_info.dispatch_threads_num), std::end(input_info.dispatch_threads_num),
		          bindings.shader_data.begin() + program.bindings.dispatch_thread_dword);
	}
	PreparedBindings* descriptor_stage = &bindings;
	begin_step(find_step);
	{
		KYTY_HOST_SCOPE("find.dma-bases");
		CacheDmaBases(m_context, input_info.stage);
	}
	{
		KYTY_HOST_SCOPE("find.bindings");
		FindBuffers(std::span {&descriptor_stage, 1u});
	}
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	{
		KYTY_HOST_SCOPE("find.ray-query");
		PrepareRayQuery(m_context, input_info.stage, bindings);
	}
	begin_step(images_step);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	begin_step(buffers_step);
	BindSharedMemory(m_context, input_info, bindings);
	RebindBuffers(bindings);
	begin_step(commit_step);

	auto* spec_guard = m_context.GetBufferCache().GetSpecGuard();
	if (spec_guard != nullptr && spec_guard->HasGuard()) {
		spec_guard->EmitGuard(buffer, m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream));
	}
	if (PipelineFirstEnabled(PipelineFirstDispatch)) {
		// Bound again below: committing the bindings may move to another command buffer.
		buffer.Stream().bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const auto vk_buffer  = buffer.Stream();
	const bool guest_sync = GuestBarriers() && !async_compute;
	if (guest_sync) {
		if (TakeGuestBarrier()) {
			m_context.GetCommandScheduler().ProfileMark("guest-barrier");
			DebugFullBarrier(vk_buffer);
		}
	} else if (HasStorageWrites(input_info, bindings)) {
		// A host fence used to serialize every dispatch. Preserve its read-before-write ordering
		// while allowing the queue to execute asynchronously.
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (Config::GraphicsDebugDumpEnabled()) {
		const auto sampled_images = std::count_if(
		    program.info.images.begin(), program.info.images.end(), [](const auto& image) {
			    return image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled;
		    });
		const uint32_t frame_num = static_cast<uint32_t>(m_context.GetGpu().GetFrameNum());
		LOGF("GraphicsRenderDispatchDirect: frame=%u shader=0x%016" PRIx64
		     " hash=0x%016" PRIx64 " tick=%" PRIu64 " completed_tick=%" PRIu64
		     " groups=%ux%ux%u mode=0x%08" PRIx32 " local=%ux%ux%u "
		     "buffers=%zu textures=%zu sampled=%zu storage=%zu samplers=%zu push=%u\n",
		     frame_num, sh_ctx.GetCs().cs_regs.data_addr, program.shader_hash,
		     m_context.GetCommandScheduler().CurrentTick(),
		     m_context.GetCommandScheduler().GetMasterSemaphore().KnownGpuTick(),
		     thread_group_x, thread_group_y, thread_group_z, mode,
		     input_info.threads_num[0], input_info.threads_num[1],
		     input_info.threads_num[2], program.info.buffers.size(), program.info.images.size(),
		     sampled_images, program.info.images.size() - sampled_images,
		     program.info.samplers.size(),
		     program.bindings.UsesPushData()
		         ? static_cast<uint32_t>(sizeof(ShaderRecompiler::IR::PushData))
		         : 0u);
		for (uint32_t i = 0; i < program.info.buffers.size(); i++) {
			const auto& buffer = program.info.buffers[i];
			const auto  r      = DecodeNativeDescriptor<ShaderBufferResource>(resources.buffers[i]);
			LOGF("  CS buffer[%u]: source=%u usage=%s addr=0x%012" PRIx64
			     " stride=%u records=%u format=%u\n",
			     i, buffer.source, buffer.written ? "read-write" : "read-only", r.Base48(),
			     r.Stride(), r.NumRecords(), r.RawFormat());
		}
		for (uint32_t i = 0; i < program.info.images.size(); i++) {
			const auto& image = program.info.images[i];
			const auto  r     = DecodeNativeDescriptor<ShaderTextureResource>(resources.images[i]);
			const auto  max_mip = image.r128 ? r.LastLevel() : r.MaxMip();
			LOGF("  CS texture[%u]: source=%u usage=%s sampled=%s addr=0x%010" PRIx64
			     " type=%u fmt=%u extent=%ux%u depth=%u levels=%u tile=%u\n",
			     i, image.source, image.written ? "read-write" : "read-only",
			     image.resource_class == ShaderRecompiler::IR::ImageResourceClass::Sampled
			         ? "true"
			         : "false",
			     r.Base40(), static_cast<uint32_t>(r.Type()), static_cast<uint32_t>(r.Format()),
			     static_cast<uint32_t>(r.Width5()) + 1u, static_cast<uint32_t>(r.Height5()) + 1u,
			     static_cast<uint32_t>(r.Depth()) + 1u,
			     r.Type() == Prospero::ImageType::kColor2DMsaa ||
			             r.Type() == Prospero::ImageType::kColor2DMsaaArray
			         ? 1u
			         : static_cast<uint32_t>(max_mip) + 1u,
			     static_cast<uint32_t>(r.TileMode()));
		}
		for (uint32_t i = 0; i < program.info.samplers.size(); i++) {
			const auto r = DecodeNativeDescriptor<ShaderSamplerResource>(
			    resources.samplers[program.info.samplers[i].snapshot_index]);
			LOGF("  CS sampler[%u]: source=%u clamp=%u/%u/%u filter=%u/%u/%u mip=%u "
			     "lod=%u-%u bias=%d\n",
			     i, program.info.samplers[i].source, static_cast<uint32_t>(r.ClampX()),
			     static_cast<uint32_t>(r.ClampY()), static_cast<uint32_t>(r.ClampZ()),
			     static_cast<uint32_t>(r.XyMagFilter()), static_cast<uint32_t>(r.XyMinFilter()),
			     static_cast<uint32_t>(r.ZFilter()), static_cast<uint32_t>(r.MipFilter()),
			     static_cast<uint32_t>(r.MinLod()), static_cast<uint32_t>(r.MaxLod()),
			     static_cast<int32_t>(r.LodBias()));
		}
	}

	m_context.GetCommandScheduler().NoteGpuPipeline(pipeline.pipeline, pipeline.joined,
	                                                pipeline.uses_push_descriptors);
	m_context.GetCommandScheduler().TraceGpuWork("dispatch", program.shader_hash, mode,
	                                             thread_group_x, thread_group_y, thread_group_z);
	if (DebugFullBarriers()) {
		DebugFullBarrier(vk_buffer);
	}
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	constexpr uint32_t DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE = 1u << 3u;
	const uint64_t     group_threads = uint64_t {std::max(input_info.threads_num[0], 1u)} *
	                                   std::max(input_info.threads_num[1], 1u) *
	                                   std::max(input_info.threads_num[2], 1u);
	if (spec_guard != nullptr) {
		spec_guard->BeginCondition(vk_buffer);
	}
	m_table_check.Work(m_context.GetCommandScheduler(), vk_buffer.Target(), pipeline.pipeline,
	                   "a dispatch");
	if ((mode & DISPATCH_INITIATOR_ORDERED_APPEND_ENABLE) != 0 && program.info.uses_gds &&
	    group_threads <= input_info.wave_size && !input_info.lds_storage) {
		// A single guest wave per group can run in launch order without a device-wide
		// spinlock. Keep the guest workgroup IDs when splitting the dispatch.
		for (uint32_t z = 0; z < thread_group_z; ++z) {
			for (uint32_t y = 0; y < thread_group_y; ++y) {
				for (uint32_t x = 0; x < thread_group_x; ++x) {
					if ((x | y | z) != 0u) {
						ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
					}
					vk_buffer.dispatchBase(x, y, z, 1, 1, 1);
				}
			}
		}
	} else {
		vk_buffer.dispatch(thread_group_x, thread_group_y, thread_group_z);
	}
	if (spec_guard != nullptr) {
		spec_guard->EndCondition(vk_buffer);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);

	// The removed host fence also ordered read-only dispatches before later writers.
	if (!guest_sync) {
		ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	ResetBindings();
	m_context.GetBufferCache().FlightDispatched();
	NoteHtileTileClears(buffer, input_info.stage);
	if (m_context.GetBufferCache().TakeEagerFlush()) {
		m_context.GetCommandScheduler().Flush();
	}
}

void RenderExecutor::DispatchIndirect(CommandBuffer& buffer, uint64_t args_addr, uint32_t mode,
                                      bool async_compute) {
	if (auto* spec_guard = m_context.GetBufferCache().GetSpecGuard(); spec_guard != nullptr) {
		spec_guard->BeginWork();
	}
	EXIT_IF(args_addr == 0 || (args_addr & 3u) != 0 ||
	        (mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0);
	m_context.GetCommandScheduler().BeginGuestWork();
	Common::LockGuard lock(m_context.GetMutex());
	vk::DispatchIndirectCommand args {};
	// KYTY_INDIRECT_SKIP=0: never skip an indirect dispatch from the CPU copy of its arguments.
	static const bool indirect_skip = [] {
		const char* text = std::getenv("KYTY_INDIRECT_SKIP");
		return text == nullptr || *text != '0';
	}();
	if (indirect_skip && !m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(args)) &&
	    LibKernel::Memory::TryReadBacking(args_addr, &args, sizeof(args)) &&
	    (args.x == 0 || args.y == 0 || args.z == 0)) {
		::Common::FlightRecorder::Note("empty-dispatch", args_addr, sizeof(args),
		                               buffer.GetShaders().GetCs().cs_regs.data_addr);
		return;
	}
	const auto& cs_regs = buffer.GetShaders().GetCs();
	if (cs_regs.cs_regs.data_addr == 0) {
		return;
	}
	ShaderComputeInputInfo input_info {};
	input_info.async_compute = async_compute;
	input_info.indirect_args_address = args_addr;
	m_context.GetImageHeap().BeginDraw();
	bool program_found = false;
	{
		KYTY_HOST_SCOPE("dispatch.program");
		program_found = m_context.GetPipelineCache().GetComputeProgram(cs_regs, input_info);
	}
	if (!program_found) {
		::Common::FlightRecorder::Note("dropped-dispatch", cs_regs.cs_regs.data_addr, 4);
		return;
	}
	if (SkippingWork(input_info.stage.module->info.shader_hash)) return;
	if (InspectingShader(input_info.stage.module->info.shader_hash)) {
		LOGF("Inspect: dispatch shader=%016" PRIx64 " groups=%ux%ux%u indirect=0x%012" PRIx64 "\n",
		     input_info.stage.module->info.shader_hash, input_info.workgroup_counts[0],
		     input_info.workgroup_counts[1], input_info.workgroup_counts[2],
		     static_cast<uint64_t>(input_info.indirect_args_address));
	}
	ProbeComputeData(m_context, cs_regs.cs_regs, cs_regs.cs_user_sgpr,
	                 input_info.stage.module->info.shader_hash);
	m_context.GetBufferCache().NoteWork(input_info.stage.module->info.shader_hash);
	::Common::FlightRecorder::SetWork(input_info.stage.module->info.shader_hash, true);
	if (TextureCacheTraceActive()) {
		TraceCapture::SetWorkShaders(input_info.stage.module->info.shader_hash, 0);
	}
	BuildHtileFromDepth(buffer, input_info.stage);
	buffer.EndRendering();
	auto& pipeline = FindComputePipeline(m_context, input_info);
	auto& bindings = m_compute_bindings;
	PrepareBindings(input_info.stage, bindings);
	PreparedBindings* descriptor_stage = &bindings;
	CacheDmaBases(m_context, input_info.stage);
	FindBuffers(std::span {&descriptor_stage, 1u});
	const auto& program = input_info.stage.module->info;
	if (program.info.uses_dma) {
		m_context.PrepareBda();
	}
	PrepareRayQuery(m_context, input_info.stage, bindings);
	BindSharedMemory(m_context, input_info, bindings, args_addr);
	if (program.info.uses_image_heap) {
		m_context.GetImageHeap().Rebind(*this);
	}
	RebindImages(bindings);
	// Acquiring arguments can merge cache buffers; finalize shader bindings afterward.
	const auto [args_buffer, args_offset] = m_context.GetBufferCache().ObtainBuffer(
	    args_addr, sizeof(vk::DispatchIndirectCommand), false);
	EXIT_IF((args_offset & 3u) != 0);
	RebindBuffers(bindings);
	auto* spec_guard = m_context.GetBufferCache().GetSpecGuard();
	if (spec_guard != nullptr && spec_guard->HasGuard()) {
		spec_guard->EmitGuard(buffer, m_context.GetBufferCache().GetUtilityBuffer(MemoryUsage::Stream));
	}
	if (PipelineFirstEnabled(PipelineFirstDispatch)) {
		// Bound again below: committing the bindings may move to another command buffer.
		buffer.Stream().bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	}
	CommitBindings(buffer, vk::PipelineBindPoint::eCompute, pipeline,
	               std::span {&descriptor_stage, 1u});
	const auto vk_buffer  = buffer.Stream();
	const bool guest_sync = GuestBarriers() && !async_compute;
	if (guest_sync) {
		if (TakeGuestBarrier()) {
			m_context.GetCommandScheduler().ProfileMark("guest-barrier");
			DebugFullBarrier(vk_buffer);
		}
	} else if (HasStorageWrites(input_info, bindings)) {
		ShaderWriteHazardBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	if (DebugFullBarriers()) {
		DebugFullBarrier(vk_buffer);
	}
	{
		// The arguments are read at the draw-indirect stage, which the shader-write hazard
		// barrier above does not reach: earlier GPU writes of them (a compute pass counting the
		// work) must be visible to the indirect read, or the dispatch uses a stale group count.
		const vk::MemoryBarrier args_barrier {
		    .srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
		    .dstAccessMask = vk::AccessFlagBits::eIndirectCommandRead};
		vk_buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                          vk::PipelineStageFlagBits::eDrawIndirect, vk::DependencyFlags {}, 1,
		                          &args_barrier, 0, nullptr, 0, nullptr);
	}
	vk_buffer.bindPipeline(vk::PipelineBindPoint::eCompute, pipeline.pipeline);
	// With KYTY_INDIRECT_ARGS_TRACE: b = 1 when the arguments hold GPU writes not yet in guest
	// memory, | 2 when the guest copy was read, z << 32; c = the guest copy's x | y << 32.
	uint64_t trace_b = 0;
	uint64_t trace_c = 0;
	if (CommandScheduler::IndirectArgsTraceEnabled()) {
		vk::DispatchIndirectCommand guest {};
		trace_b = m_context.GetBufferCache().HasGpuDirtyBytes(args_addr, sizeof(guest)) ? 1u : 0u;
		if (LibKernel::Memory::TryReadBacking(args_addr, &guest, sizeof(guest))) {
			trace_b |= 2u | (uint64_t {guest.z} << 32u);
			trace_c = guest.x | (uint64_t {guest.y} << 32u);
		}
		// With KYTY_WATCH_ADDR over the arguments: the tracker state of their page (bit 0 CPU-dirty,
		// bit 1 GPU-dirty), bits 2-4 = x, y, z recorded as GPU-written, and the buffer holding them.
		if (WatchAddressHit(args_addr, sizeof(guest))) {
			auto&      cache = m_context.GetBufferCache();
			uint64_t   state = (cache.IsRegionCpuModified(args_addr, sizeof(guest)) ? 1u : 0u) |
			                 (cache.IsRegionGpuModified(args_addr, sizeof(guest)) ? 2u : 0u);
			for (uint32_t i = 0; i < 3; i++) {
				state |= cache.HasGpuDirtyBytes(args_addr + i * 4u, 4u) ? (4u << i) : 0u;
			}
			WatchAddressLog("args-state", args_addr, sizeof(guest), state);
			WatchAddressLog("args-buffer", args_buffer->CpuAddress(), args_buffer->Size(), args_offset);
		}
	}
	m_context.GetCommandScheduler().NoteGpuPipeline(pipeline.pipeline, pipeline.joined,
	                                                pipeline.uses_push_descriptors);
	m_context.GetCommandScheduler().TraceGpuWork("dispatch-indirect", program.shader_hash, mode,
	                                             args_addr, trace_b, trace_c);
	if (CommandScheduler::IndirectArgsTraceEnabled()) {
		m_context.GetCommandScheduler().TraceIndirectArgs(buffer.Handle(), args_buffer->Handle(),
		                                                  args_offset);
	}
	if (spec_guard != nullptr) {
		spec_guard->BeginCondition(vk_buffer);
	}
	m_table_check.Work(m_context.GetCommandScheduler(), vk_buffer.Target(), pipeline.pipeline,
	                   "a dispatch");
	vk_buffer.dispatchIndirect(args_buffer->Handle(), args_offset);
	if (spec_guard != nullptr) {
		spec_guard->EndCondition(vk_buffer);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::Dispatches);
	if (!guest_sync) {
		ShaderAccessBarrier(vk_buffer, vk::PipelineStageFlagBits::eComputeShader);
	}
	ResetBindings();
	m_context.GetBufferCache().FlightDispatched();
	if (m_context.GetBufferCache().TakeEagerFlush()) {
		m_context.GetCommandScheduler().Flush();
	}
}

} // namespace Libs::Graphics
