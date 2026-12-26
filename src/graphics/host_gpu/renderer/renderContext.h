#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "common/threads.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/samplerCache.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/occlusionQueries.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/pipeline/imageHeap.h"
#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"
#include "graphics/host_gpu/renderer/rayTracing.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "kernel/eventQueue.h"

#include <array>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

namespace Libs::VideoOut {
class VideoOutDriver;
}

namespace Libs::Graphics {

class GuestGpu;

class RenderContext {
public:
	explicit RenderContext(GraphicContext&              graphics,
	                       const std::filesystem::path& shader_store = ShaderStorePath());
	~RenderContext();
	KYTY_CLASS_NO_COPY(RenderContext);

	[[nodiscard]] GraphicContext&           GetGraphics() const noexcept { return m_graphics; }
	void                                    InitializeGpu(VideoOut::VideoOutDriver* video_out);
	void                                    ShutdownGpu();
	[[nodiscard]] GuestGpu&                 GetGpu() const;
	[[nodiscard]] VideoOut::VideoOutDriver& GetVideoOut() const;

	Common::Mutex&      GetMutex() { return m_mutex; }
	CommandScheduler&   GetCommandScheduler() { return m_command_scheduler; }
	PipelineCache&      GetPipelineCache() { return m_pipeline_cache; }
	DescriptorHeap&     GetDescriptorHeap() { return m_descriptor_heap; }
	ImageHeap&          GetImageHeap() { return m_image_heap; }
	SamplerCache&       GetSamplerCache() { return m_sampler_cache; }
	BufferCache&        GetBufferCache() { return m_buffer_cache; }
	TextureCache&       GetTextureCache() { return m_texture_cache; }
	ResolveCache&       GetResolveCache() { return m_resolve_cache; }
	RenderExecutor&     GetRenderExecutor() { return m_render_executor; }
	OcclusionQueries&   GetOcclusionQueries() { return m_occlusion_queries; }
	RayTracing*         GetRayTracing() { return m_ray_tracing.get(); } // With ray queries only.

	[[nodiscard]] bool HandleFault(PageFaultAccess access, uint64_t fault_vaddr,
	                               void* native_context = nullptr) noexcept;
	// Completes a precise access the calling thread's fault opened. False when none is open.
	[[nodiscard]] bool HandleStep(void* native_context) noexcept;
	[[nodiscard]] bool InvalidateMemory(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsMapped(uint64_t vaddr, uint64_t size) const noexcept;
	[[nodiscard]] bool IsAnyMapped(uint64_t vaddr, uint64_t size) const noexcept;
	void               MapMemory(uint64_t vaddr, uint64_t size);
	void               UnmapMemory(uint64_t vaddr, uint64_t size);
	// Before memory is mapped where none was: drops what the caches hold there. UnmapMemory, or
	// with KYTY_MAP_LIGHT=1 without the GPU thread when they hold nothing. Any thread.
	void               PrepareMap(uint64_t vaddr, uint64_t size);
	// KYTY_UNMAP_LIGHT=1: an unmap waits for the work that touches the guest's own bytes in its
	// range, not for everything the card has been given.
	[[nodiscard]] static bool UnmapLight();
	// After a guest protection change over the range: the page watches go back on.
	void               RewatchMemory(uint64_t vaddr, uint64_t size);
	void               PrepareBda();
	void               RunGarbageCollector();
	void               ReportNanTrace();
	void               ReportPixelProbe();
	// KYTY_BDA_PREBACK=1: backs host-written (file read) ranges with pinned buffers each frame.
	void               PrebackBda();
	void               ReportExportWatch();

	void AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id);
	void TriggerInterrupt(int event_id, uint32_t context_id);

	// Waits for the image write-backs over the range's pages; returns whether any overlapped.
	bool WaitWriteBacks(uint64_t vaddr, uint64_t size);

private:
	struct InterruptEqRegistration {
		LibKernel::EventQueue::KernelEqueue eq       = LibKernel::EventQueue::KERNEL_EQUEUE_INVALID;
		int                                 event_id = 0;
	};

	GraphicContext&           m_graphics;
	Common::Mutex             m_mutex;
	RenderExecutor            m_render_executor;
	CommandScheduler          m_command_scheduler;
	DescriptorHeap            m_descriptor_heap;
	SamplerCache              m_sampler_cache;
	PageManager               m_page_manager;
	BufferCache               m_buffer_cache;
	ResolveCache              m_resolve_cache;
	TextureCache              m_texture_cache;
	ImageHeap                 m_image_heap;
	PipelineCache             m_pipeline_cache; // Warm-up needs the image heap's descriptor layout.
	OcclusionQueries          m_occlusion_queries;
	mutable std::shared_mutex m_mapped_ranges_mutex;
	RangeSet                  m_mapped_ranges;
	std::unique_ptr<GuestGpu> m_gpu;
	VideoOut::VideoOutDriver* m_video_out = nullptr;
	bool                      m_fault_process_pending = false;
	std::mutex                m_preback_mutex;
	RangeSet                  m_preback;
	uint64_t                  m_preback_bytes  = 0;
	uint64_t                  m_preback_ranges = 0;
	uint64_t                  m_preback_logged = 0;
	uint32_t                  m_preback_tick   = 0;

	std::unique_ptr<RayTracing> m_ray_tracing;
	// NaN trace (diagnostics): device-address buffer the instrumented shaders write, per target.
	std::unique_ptr<Buffer>                      m_nan_trace_buffer;
	std::array<uint64_t, 8>                      m_nan_trace_targets {};
	std::array<std::pair<uint32_t, uint32_t>, 8> m_nan_trace_reported {};
	std::array<uint32_t, 8>                      m_nan_trace_exports_logged {};
	uint32_t                                     m_nan_trace_count = 0;
	std::unique_ptr<Buffer>                      m_export_watch_buffer;
	std::vector<uint32_t>                        m_export_watch_reported;
	uint32_t                                     m_export_watch_tick = 0;
	std::unique_ptr<Buffer>                      m_pixel_probe_buffer;
	uint32_t                                     m_pixel_probe_reported = 0;
	uint32_t                                     m_pixel_probe_tick     = 0;

	Common::Mutex                        m_interrupt_mutex;
	std::vector<InterruptEqRegistration> m_interrupt_eqs;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_RENDERCONTEXT_H_
