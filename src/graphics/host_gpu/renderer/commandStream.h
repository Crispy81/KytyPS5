#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSTREAM_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSTREAM_H_

#include "common/assert.h"
#include "graphics/host_gpu/renderer/commandRecorder.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace Libs::Graphics {

// Takes the commands of draws and dispatches under their Vulkan names. Without a recorder they go
// straight to the command buffer; with one they are queued for its thread, with a copy of
// everything they point to. pNext chains are not copied and must be null.
class CommandStream {
public:
	// Implicit: a helper that takes a stream also takes a command buffer its caller owns.
	CommandStream(vk::CommandBuffer buffer): m_buffer(buffer) {} // NOLINT
	CommandStream(vk::CommandBuffer buffer, CommandRecorder* recorder)
	    : m_buffer(buffer), m_recorder(recorder) {}

	// The command buffer the commands end up in, to compare with; nothing is drained.
	[[nodiscard]] vk::CommandBuffer Target() const noexcept { return m_buffer; }

	void bindPipeline(vk::PipelineBindPoint point, vk::Pipeline pipeline) const {
		Do([=](vk::CommandBuffer to) { to.bindPipeline(point, pipeline); });
	}
	void bindIndexBuffer(vk::Buffer buffer, vk::DeviceSize offset, vk::IndexType type) const {
		Do([=](vk::CommandBuffer to) { to.bindIndexBuffer(buffer, offset, type); });
	}
	void bindVertexBuffers2(uint32_t first, uint32_t count, const vk::Buffer* buffers,
	                        const vk::DeviceSize* offsets, const vk::DeviceSize* sizes,
	                        const vk::DeviceSize* strides) const {
		buffers = Keep(buffers, count);
		offsets = Keep(offsets, count);
		sizes   = Keep(sizes, count);
		strides = Keep(strides, count);
		Do([=](vk::CommandBuffer to) {
			to.bindVertexBuffers2(first, count, buffers, offsets, sizes, strides);
		});
	}
	void bindDescriptorSets(vk::PipelineBindPoint point, vk::PipelineLayout layout, uint32_t first,
	                        uint32_t count, const vk::DescriptorSet* sets, uint32_t offset_count,
	                        const uint32_t* offsets) const {
		sets    = Keep(sets, count);
		offsets = Keep(offsets, offset_count);
		Do([=](vk::CommandBuffer to) {
			to.bindDescriptorSets(point, layout, first, count, sets, offset_count, offsets);
		});
	}
	void pushConstants(vk::PipelineLayout layout, vk::ShaderStageFlags stages, uint32_t offset,
	                   uint32_t size, const void* values) const {
		const void* const kept = Keep(static_cast<const std::byte*>(values), size);
		Do([=](vk::CommandBuffer to) { to.pushConstants(layout, stages, offset, size, kept); });
	}
	void pushDescriptorSetKHR(vk::PipelineBindPoint point, vk::PipelineLayout layout, uint32_t set,
	                          uint32_t count, const vk::WriteDescriptorSet* writes) const {
		if (m_recorder == nullptr) {
			m_buffer.pushDescriptorSetKHR(point, layout, set, count, writes);
			return;
		}
		// The copy is still this thread's until the command that uses it is pushed.
		const vk::WriteDescriptorSet* const kept = Keep(writes, count);
		for (uint32_t i = 0; i < count; i++) {
			auto& write = const_cast<vk::WriteDescriptorSet&>(kept[i]);
			EXIT_IF(write.pNext != nullptr);
			write.pImageInfo       = Keep(write.pImageInfo, write.descriptorCount);
			write.pBufferInfo      = Keep(write.pBufferInfo, write.descriptorCount);
			write.pTexelBufferView = Keep(write.pTexelBufferView, write.descriptorCount);
		}
		Do([=](vk::CommandBuffer to) {
			to.pushDescriptorSetKHR(point, layout, set, count, kept);
		});
	}

	void pipelineBarrier(vk::PipelineStageFlags source, vk::PipelineStageFlags destination,
	                     vk::DependencyFlags flags, uint32_t memory_count,
	                     const vk::MemoryBarrier* memory, uint32_t buffer_count,
	                     const vk::BufferMemoryBarrier* buffers, uint32_t image_count,
	                     const vk::ImageMemoryBarrier* images) const {
		memory  = Keep(memory, memory_count);
		buffers = Keep(buffers, buffer_count);
		images  = Keep(images, image_count);
		Do([=](vk::CommandBuffer to) {
			to.pipelineBarrier(source, destination, flags, memory_count, memory, buffer_count,
			                   buffers, image_count, images);
		});
	}
	void pipelineBarrier2(const vk::DependencyInfo& dependency) const {
		vk::DependencyInfo info       = dependency;
		info.pMemoryBarriers          = Keep(info.pMemoryBarriers, info.memoryBarrierCount);
		info.pBufferMemoryBarriers    = Keep(info.pBufferMemoryBarriers,
		                                     info.bufferMemoryBarrierCount);
		info.pImageMemoryBarriers     = Keep(info.pImageMemoryBarriers, info.imageMemoryBarrierCount);
		Do([=](vk::CommandBuffer to) { to.pipelineBarrier2(info); });
	}

	void beginRendering(const vk::RenderingInfo& rendering) const {
		vk::RenderingInfo info  = rendering;
		info.pColorAttachments  = Keep(info.pColorAttachments, info.colorAttachmentCount);
		info.pDepthAttachment   = Keep(info.pDepthAttachment, 1);
		info.pStencilAttachment = Keep(info.pStencilAttachment, 1);
		Do([=](vk::CommandBuffer to) { to.beginRendering(info); });
	}
	void endRendering() const {
		Do([](vk::CommandBuffer to) { to.endRendering(); });
	}

	void draw(uint32_t vertices, uint32_t instances, uint32_t first_vertex,
	          uint32_t first_instance) const {
		Do([=](vk::CommandBuffer to) {
			to.draw(vertices, instances, first_vertex, first_instance);
		});
	}
	void drawIndexed(uint32_t indices, uint32_t instances, uint32_t first_index,
	                 int32_t vertex_offset, uint32_t first_instance) const {
		Do([=](vk::CommandBuffer to) {
			to.drawIndexed(indices, instances, first_index, vertex_offset, first_instance);
		});
	}
	void drawIndirect(vk::Buffer buffer, vk::DeviceSize offset, uint32_t count,
	                  uint32_t stride) const {
		Do([=](vk::CommandBuffer to) { to.drawIndirect(buffer, offset, count, stride); });
	}
	void drawIndexedIndirect(vk::Buffer buffer, vk::DeviceSize offset, uint32_t count,
	                         uint32_t stride) const {
		Do([=](vk::CommandBuffer to) { to.drawIndexedIndirect(buffer, offset, count, stride); });
	}
	void drawMeshTasksEXT(uint32_t x, uint32_t y, uint32_t z) const {
		Do([=](vk::CommandBuffer to) { to.drawMeshTasksEXT(x, y, z); });
	}
	void dispatch(uint32_t x, uint32_t y, uint32_t z) const {
		Do([=](vk::CommandBuffer to) { to.dispatch(x, y, z); });
	}
	void dispatchBase(uint32_t base_x, uint32_t base_y, uint32_t base_z, uint32_t x, uint32_t y,
	                  uint32_t z) const {
		Do([=](vk::CommandBuffer to) { to.dispatchBase(base_x, base_y, base_z, x, y, z); });
	}
	void dispatchIndirect(vk::Buffer buffer, vk::DeviceSize offset) const {
		Do([=](vk::CommandBuffer to) { to.dispatchIndirect(buffer, offset); });
	}

	void copyBuffer(vk::Buffer source, vk::Buffer destination, uint32_t count,
	                const vk::BufferCopy* regions) const {
		// In parts, so that a long list fits in the ring. The regions do not overlap, so neither
		// the parts nor their order matter.
		const uint32_t most = m_recorder != nullptr ? 4096u : count;
		for (uint32_t first = 0; first < count; first += most) {
			const auto        part = std::min(most, count - first);
			const auto* const kept = Keep(regions + first, part);
			Do([=](vk::CommandBuffer to) { to.copyBuffer(source, destination, part, kept); });
		}
	}
	void fillBuffer(vk::Buffer buffer, vk::DeviceSize offset, vk::DeviceSize size,
	                uint32_t value) const {
		Do([=](vk::CommandBuffer to) { to.fillBuffer(buffer, offset, size, value); });
	}
	void clearColorImage(vk::Image image, vk::ImageLayout layout, const vk::ClearColorValue* color,
	                     uint32_t count, const vk::ImageSubresourceRange* ranges) const {
		color  = Keep(color, 1);
		ranges = Keep(ranges, count);
		Do([=](vk::CommandBuffer to) { to.clearColorImage(image, layout, color, count, ranges); });
	}
	void clearDepthStencilImage(vk::Image image, vk::ImageLayout layout,
	                            const vk::ClearDepthStencilValue* value, uint32_t count,
	                            const vk::ImageSubresourceRange* ranges) const {
		value  = Keep(value, 1);
		ranges = Keep(ranges, count);
		Do([=](vk::CommandBuffer to) {
			to.clearDepthStencilImage(image, layout, value, count, ranges);
		});
	}
	void clearAttachments(uint32_t count, const vk::ClearAttachment* attachments,
	                      uint32_t rect_count, const vk::ClearRect* rects) const {
		attachments = Keep(attachments, count);
		rects       = Keep(rects, rect_count);
		Do([=](vk::CommandBuffer to) {
			to.clearAttachments(count, attachments, rect_count, rects);
		});
	}

	void resetQueryPool(vk::QueryPool pool, uint32_t first, uint32_t count) const {
		Do([=](vk::CommandBuffer to) { to.resetQueryPool(pool, first, count); });
	}
	void writeTimestamp(vk::PipelineStageFlagBits stage, vk::QueryPool pool, uint32_t query) const {
		Do([=](vk::CommandBuffer to) { to.writeTimestamp(stage, pool, query); });
	}
	void beginQuery(vk::QueryPool pool, uint32_t query, vk::QueryControlFlags flags) const {
		Do([=](vk::CommandBuffer to) { to.beginQuery(pool, query, flags); });
	}
	void endQuery(vk::QueryPool pool, uint32_t query) const {
		Do([=](vk::CommandBuffer to) { to.endQuery(pool, query); });
	}
	void beginConditionalRenderingEXT(const vk::ConditionalRenderingBeginInfoEXT& info) const {
		Do([info](vk::CommandBuffer to) { to.beginConditionalRenderingEXT(info); });
	}
	void endConditionalRenderingEXT() const {
		Do([](vk::CommandBuffer to) { to.endConditionalRenderingEXT(); });
	}

	void setViewport(uint32_t first, uint32_t count, const vk::Viewport* viewports) const {
		viewports = Keep(viewports, count);
		Do([=](vk::CommandBuffer to) { to.setViewport(first, count, viewports); });
	}
	void setScissor(uint32_t first, uint32_t count, const vk::Rect2D* scissors) const {
		scissors = Keep(scissors, count);
		Do([=](vk::CommandBuffer to) { to.setScissor(first, count, scissors); });
	}
	void setViewportWithCount(uint32_t count, const vk::Viewport* viewports) const {
		viewports = Keep(viewports, count);
		Do([=](vk::CommandBuffer to) { to.setViewportWithCount(count, viewports); });
	}
	void setScissorWithCount(uint32_t count, const vk::Rect2D* scissors) const {
		scissors = Keep(scissors, count);
		Do([=](vk::CommandBuffer to) { to.setScissorWithCount(count, scissors); });
	}
	void setDepthTestEnable(vk::Bool32 enable) const {
		Do([=](vk::CommandBuffer to) { to.setDepthTestEnable(enable); });
	}
	void setDepthWriteEnable(vk::Bool32 enable) const {
		Do([=](vk::CommandBuffer to) { to.setDepthWriteEnable(enable); });
	}
	void setDepthCompareOp(vk::CompareOp op) const {
		Do([=](vk::CommandBuffer to) { to.setDepthCompareOp(op); });
	}
	void setDepthBoundsTestEnable(vk::Bool32 enable) const {
		Do([=](vk::CommandBuffer to) { to.setDepthBoundsTestEnable(enable); });
	}
	void setDepthBounds(float min, float max) const {
		Do([=](vk::CommandBuffer to) { to.setDepthBounds(min, max); });
	}
	void setDepthBiasEnable(vk::Bool32 enable) const {
		Do([=](vk::CommandBuffer to) { to.setDepthBiasEnable(enable); });
	}
	void setDepthBias(float constant, float clamp, float slope) const {
		Do([=](vk::CommandBuffer to) { to.setDepthBias(constant, clamp, slope); });
	}
	void setStencilTestEnable(vk::Bool32 enable) const {
		Do([=](vk::CommandBuffer to) { to.setStencilTestEnable(enable); });
	}
	void setStencilOp(vk::StencilFaceFlags faces, vk::StencilOp fail, vk::StencilOp pass,
	                  vk::StencilOp depth_fail, vk::CompareOp compare) const {
		Do([=](vk::CommandBuffer to) { to.setStencilOp(faces, fail, pass, depth_fail, compare); });
	}
	void setStencilReference(vk::StencilFaceFlags faces, uint32_t reference) const {
		Do([=](vk::CommandBuffer to) { to.setStencilReference(faces, reference); });
	}
	void setStencilWriteMask(vk::StencilFaceFlags faces, uint32_t mask) const {
		Do([=](vk::CommandBuffer to) { to.setStencilWriteMask(faces, mask); });
	}
	void setStencilCompareMask(vk::StencilFaceFlags faces, uint32_t mask) const {
		Do([=](vk::CommandBuffer to) { to.setStencilCompareMask(faces, mask); });
	}
	void setCullMode(vk::CullModeFlags mode) const {
		Do([=](vk::CommandBuffer to) { to.setCullMode(mode); });
	}
	void setFrontFace(vk::FrontFace face) const {
		Do([=](vk::CommandBuffer to) { to.setFrontFace(face); });
	}
	void setBlendConstants(const float* constants) const {
		const float* const kept = Keep(constants, 4);
		Do([=](vk::CommandBuffer to) { to.setBlendConstants(kept); });
	}
	void setLineWidth(float width) const {
		Do([=](vk::CommandBuffer to) { to.setLineWidth(width); });
	}
	void setAttachmentFeedbackLoopEnableEXT(vk::ImageAspectFlags aspects) const {
		Do([=](vk::CommandBuffer to) { to.setAttachmentFeedbackLoopEnableEXT(aspects); });
	}

private:
	template <typename Function>
	void Do(const Function& function) const {
		if (m_recorder != nullptr) {
			m_recorder->Push(function);
		} else {
			function(m_buffer);
		}
	}
	// The items, where they can be read until the next Do has run.
	template <typename T>
	[[nodiscard]] const T* Keep(const T* items, size_t count) const {
		return m_recorder != nullptr ? m_recorder->Copy(items, count) : items;
	}

	vk::CommandBuffer m_buffer;
	CommandRecorder*  m_recorder = nullptr;
};

// The barriers of shaderResourceBarrier.h for a stream.
void ShaderAccessBarrier(const CommandStream& stream, vk::PipelineStageFlags source_stages);
void ShaderWriteHazardBarrier(const CommandStream& stream, vk::PipelineStageFlags destination_stages);
void ShaderWriteBarrier(const CommandStream& stream, vk::PipelineStageFlags source_stages);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSTREAM_H_
