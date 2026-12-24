#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMPUTEPIPELINE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMPUTEPIPELINE_H_

#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

namespace Libs::Graphics {

// What a compute pipeline is made from besides its layout. The shader module must outlive its use.
struct ComputePipelineSource {
	explicit ComputePipelineSource(const ShaderModule& shader);

	vk::ShaderModule module    = nullptr;
	uint32_t         wave_size = 0;
	bool             uses_gds  = false;
};

// Fills in everything of `pipeline` but the pipeline itself.
void CreateComputeLayouts(GraphicContext& graphics, PipelineCache::Pipeline& pipeline,
                          const ShaderModule& module);

// Any thread.
[[nodiscard]] vk::Pipeline CreateComputePipeline(const GraphicContext&        graphics,
                                                 vk::PipelineLayout           layout,
                                                 const ComputePipelineSource& source,
                                                 vk::PipelineCache            driver_cache,
                                                 vk::PipelineCreateFlags      flags = {});

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMPUTEPIPELINE_H_
