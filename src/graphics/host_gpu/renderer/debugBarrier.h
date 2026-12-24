#pragma once

#include <cstdlib>
#include "graphics/host_gpu/renderer/commandStream.h"
#include "graphics/host_gpu/vulkanCommon.h"

namespace Libs::Graphics {

// KYTY_FULL_BARRIERS=1 makes every draw and dispatch wait for all earlier GPU work and its memory
// writes. A diagnostic: a problem it removes is a missing synchronization barrier.
[[nodiscard]] inline bool DebugFullBarriers() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_FULL_BARRIERS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

inline void DebugFullBarrier(const CommandStream& buffer) {
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead;
	barrier.dstAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eMemoryRead;
	buffer.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eAllCommands, {}, 1, &barrier, 0, nullptr, 0,
	                       nullptr);
}

} // namespace Libs::Graphics
