#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HELPERPASS_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HELPERPASS_H_

#include "graphics/host_gpu/renderer/commandStream.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <cstdlib>

namespace Libs::Graphics {

class CommandScheduler;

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

// KYTY_BOUND_TABLES=1, off by default: descriptors come from sets of the emulator's own pools, never
// from the driver's push descriptors, for guest work and the emulator's own passes alike.
bool BoundTablesEnabled();

// The flags of the set layout of one of the emulator's own passes.
inline vk::DescriptorSetLayoutCreateFlags HelperSetFlags() {
	return BoundTablesEnabled() ? vk::DescriptorSetLayoutCreateFlags {}
	                            : vk::DescriptorSetLayoutCreateFlagBits::ePushDescriptorKHR;
}

// Gives one of the emulator's own passes the descriptors of its set 0. The command buffer is the
// scheduler's current one, and set_layout was created with HelperSetFlags.
void SetHelperDescriptors(CommandScheduler& scheduler, const CommandStream& command,
                          vk::PipelineBindPoint point, vk::DescriptorSetLayout set_layout,
                          vk::PipelineLayout layout, uint32_t count,
                          const vk::WriteDescriptorSet* writes);

// The same, and binds the pass's pipeline.
void BindHelperPass(CommandScheduler& scheduler, const CommandStream& command,
                    vk::PipelineBindPoint point, vk::Pipeline pipeline,
                    vk::DescriptorSetLayout set_layout, vk::PipelineLayout layout, uint32_t count,
                    const vk::WriteDescriptorSet* writes);

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_HELPERPASS_H_
