#include "graphics/host_gpu/renderer/helperPass.h"

#include "common/assert.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/tableCheck.h"

#include <algorithm>
#include <array>
#include <cstdlib>

namespace Libs::Graphics {

bool BoundTablesEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BOUND_TABLES");
		return text != nullptr && *text == '1';
	}();
	return enabled;
}

void SetHelperDescriptors(CommandScheduler& scheduler, const CommandStream& command,
                          vk::PipelineBindPoint point, vk::DescriptorSetLayout set_layout,
                          vk::PipelineLayout layout, uint32_t count,
                          const vk::WriteDescriptorSet* writes) {
	if (TableCheck::Enabled() && command.Target() != scheduler.Current().Stream().Target()) {
		EXIT("TableCheck: one of the emulator's own passes records in an earlier command buffer\n");
	}
	if (!BoundTablesEnabled()) {
		command.pushDescriptorSetKHR(point, layout, 0, count, writes);
		return;
	}
	std::array<vk::WriteDescriptorSet, 4> set_writes {};
	EXIT_IF(count > set_writes.size());
	const auto set = scheduler.CommitHelperSet(set_layout);
	std::copy_n(writes, count, set_writes.begin());
	for (auto& write: set_writes) {
		write.dstSet = set;
	}
	scheduler.Graphics().device.updateDescriptorSets(count, set_writes.data(), 0, nullptr);
	command.bindDescriptorSets(point, layout, 0, 1, &set, 0, nullptr);
}

void BindHelperPass(CommandScheduler& scheduler, const CommandStream& command,
                    vk::PipelineBindPoint point, vk::Pipeline pipeline,
                    vk::DescriptorSetLayout set_layout, vk::PipelineLayout layout, uint32_t count,
                    const vk::WriteDescriptorSet* writes) {
	const bool pipeline_first = PipelineFirstEnabled(PipelineFirstHelpers);
	if (pipeline_first) {
		command.bindPipeline(point, pipeline);
	}
	SetHelperDescriptors(scheduler, command, point, set_layout, layout, count, writes);
	if (!pipeline_first) {
		command.bindPipeline(point, pipeline);
	}
}

} // namespace Libs::Graphics
