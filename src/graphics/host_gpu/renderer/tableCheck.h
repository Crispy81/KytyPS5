#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TABLECHECK_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TABLECHECK_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>

namespace Libs::Graphics {

class CommandScheduler;

// KYTY_TABLE_CHECK=0 turns this off, it is on by default. Before guest work goes to the GPU: its
// descriptors, pipeline and command are in one command buffer, no descriptor set is null or still
// in use by earlier work, and what was written is what the pipeline's layout declares. A mistake
// ends the process with a report instead of losing the device.
class TableCheck {
public:
	[[nodiscard]] static bool Enabled();

	// What a pipeline's descriptor set layout declares. Any thread.
	static void NoteLayout(vk::DescriptorSetLayout                         layout,
	                       std::span<const vk::DescriptorSetLayoutBinding> bindings);
	static void ForgetLayout(vk::DescriptorSetLayout layout);

	// The work's shaders, for the reports.
	void Begin(uint64_t shader, uint64_t secondary) {
		m_shader    = shader;
		m_secondary = secondary;
	}
	// A set about to be written for work of the current command buffer. The first use of each
	// layout is logged.
	void Set(CommandScheduler& scheduler, vk::DescriptorSet set, vk::DescriptorSetLayout layout,
	         vk::PipelineBindPoint point, std::span<const vk::WriteDescriptorSet> writes);
	// The same for descriptors pushed into the command buffer; checked at each layout's first use.
	void Pushed(vk::DescriptorSetLayout layout, std::span<const vk::WriteDescriptorSet> writes);
	// Work whose layout declares descriptors has none.
	void None(vk::DescriptorSetLayout layout);
	// The descriptors are bound in this command buffer.
	void Bound(CommandScheduler& scheduler, vk::CommandBuffer command, vk::Pipeline pipeline);
	// The command itself comes next, in this command buffer.
	void Work(CommandScheduler& scheduler, vk::CommandBuffer command, vk::Pipeline pipeline,
	          const char* kind) const;

private:
	void Compare(vk::DescriptorSetLayout                 layout,
	             std::span<const vk::WriteDescriptorSet> writes) const;

	uint64_t                                      m_shader    = 0;
	uint64_t                                      m_secondary = 0;
	uint64_t                                      m_tick      = 0;
	vk::CommandBuffer                             m_command   = nullptr;
	vk::Pipeline                                  m_pipeline  = nullptr;
	std::unordered_map<vk::DescriptorSet, uint64_t> m_set_ticks; // The last use of each set.
	std::unordered_map<vk::DescriptorSetLayout, bool> m_layouts; // Used before.
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TABLECHECK_H_
