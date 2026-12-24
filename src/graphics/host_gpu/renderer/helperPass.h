#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HELPERPASS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HELPERPASS_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

// KYTY_PIPELINE_FIRST=<sum>, off by default. Vulkan allows descriptors to be pushed before their
// pipeline is bound, but the texture unpacking pass was seen reading them from a wrong place.
enum PipelineFirst : uint32_t {
	PipelineFirstHelpers  = 1, // the emulator's own passes bind their pipeline, then push
	PipelineFirstTiler    = 2, // the tiler's pipelines are created at startup, not at first use
	PipelineFirstDispatch = 4, // guest dispatches bind their pipeline before the descriptors too
	PipelineFirstDraw     = 8, // guest draws too
};

inline bool PipelineFirstEnabled(PipelineFirst part) {
	static const uint32_t parts = [] {
		const char* text = std::getenv("KYTY_PIPELINE_FIRST");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 0u;
	}();
	return (parts & part) != 0;
}

// Binds the pipeline of one of the emulator's own passes and pushes the descriptors of its set 0.
inline void BindHelperPass(vk::CommandBuffer command, vk::PipelineBindPoint point,
                           vk::Pipeline pipeline, vk::PipelineLayout layout, uint32_t count,
                           const vk::WriteDescriptorSet* writes) {
	const bool pipeline_first = PipelineFirstEnabled(PipelineFirstHelpers);
	if (pipeline_first) {
		command.bindPipeline(point, pipeline);
	}
	command.pushDescriptorSetKHR(point, layout, 0, count, writes);
	if (!pipeline_first) {
		command.bindPipeline(point, pipeline);
	}
}

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HELPERPASS_H_
