#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_

#include "common/common.h"
#include "graphics/host_gpu/renderer/commandStream.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <compare>
#include <span>
#include <vector>

namespace Libs::Graphics {

class CommandScheduler;
class Image;
struct GraphicContext;

class BlitHelper final {
public:
	inline static constexpr auto ColorToMsDepthLayout =
	    vk::ImageLayout::eDepthStencilAttachmentOptimal;

	BlitHelper(GraphicContext& graphics, CommandScheduler& scheduler);
	~BlitHelper();
	KYTY_CLASS_NO_COPY(BlitHelper);

	void ReinterpretColorAsMsDepth(Image& source, Image& destination);

	// Whether ClearColorSlices can clear views of this format: it writes float colors.
	[[nodiscard]] static bool CanClearColorSlices(vk::Format format);
	// Inside a rendering of `slices` layers of one color target: clears each slice whose dword
	// slice * colors.size() + slot in `predicates` is set to colors[slot], in one draw.
	void ClearColorSlices(const CommandStream& command, vk::Format format, uint32_t samples,
	                      vk::Rect2D area, uint32_t slices, vk::Buffer predicates,
	                      std::span<const vk::ClearColorValue> colors);

private:
	struct PipelineKey {
		uint32_t   samples = 1;
		vk::Format format  = vk::Format::eUndefined;

		auto operator<=>(const PipelineKey&) const = default;
	};

	struct Pipeline {
		PipelineKey  key;
		vk::Pipeline handle = nullptr;
	};

	[[nodiscard]] vk::Pipeline GetPipeline(PipelineKey key);
	[[nodiscard]] vk::Pipeline GetClearPipeline(PipelineKey key);

	GraphicContext&         m_graphics;
	CommandScheduler&       m_scheduler;
	vk::DescriptorSetLayout m_descriptor_layout = nullptr;
	vk::PipelineLayout      m_pipeline_layout   = nullptr;
	vk::ShaderModule        m_vertex_shader     = nullptr;
	vk::ShaderModule        m_fragment_shader   = nullptr;
	std::vector<Pipeline>   m_pipelines;
	// ClearColorSlices, made at first use.
	vk::DescriptorSetLayout m_clear_descriptor_layout = nullptr;
	vk::PipelineLayout      m_clear_pipeline_layout   = nullptr;
	std::vector<Pipeline>   m_clear_pipelines;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BLITHELPER_H_
