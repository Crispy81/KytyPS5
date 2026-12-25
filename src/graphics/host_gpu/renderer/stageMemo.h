#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STAGEMEMO_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STAGEMEMO_H_

#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/pipeline/descriptors.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "graphics/shader/recompiler/ir/ShaderIR.h"

#include <cstdint>
#include <vector>

namespace Libs::Graphics {

// What the last draw or dispatch bound at a shader stage, by the resource's index in the shader.
// The module id fixes the resource; 0 marks an empty slot.
struct StageMemo {
	struct BufferSlot {
		uint64_t                              module = 0;
		ShaderRecompiler::IR::DescriptorValue value;
		PreparedBindings::BufferSource        source;
		uint64_t                              found = ~uint64_t {0}; // BufferChanges at the lookup.
		// The binding, while `bound`.
		bool                     bound = false;
		BindingMemo::ReadStamp   stamp;
		BindingMemo::ReadAnswer  answer;
		vk::DescriptorBufferInfo info;
		uint32_t                 offset = 0;
	};
	struct SamplerSlot {
		uint64_t                              module = 0;
		ShaderRecompiler::IR::DescriptorValue value;
		vk::Sampler                           sampler = nullptr;
	};
	struct ViewSlot {
		uint64_t      serial = 0; // Image::serial, never reused.
		vk::ImageView view   = nullptr;
	};
	std::vector<BufferSlot>  buffers;
	std::vector<SamplerSlot> samplers;
	std::vector<ViewSlot>    views;

	template <typename Slot>
	[[nodiscard]] static Slot& At(std::vector<Slot>& slots, size_t index) {
		if (index >= slots.size()) {
			slots.resize(index + 1);
		}
		return slots[index];
	}
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STAGEMEMO_H_
