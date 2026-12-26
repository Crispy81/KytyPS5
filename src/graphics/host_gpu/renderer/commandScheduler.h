#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_

#include "common/common.h"
#include "common/uniqueFunction.h"
#include "graphics/host_gpu/regionDefinitions.h"
#include "graphics/host_gpu/renderer/dynamicState.h"
#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/render.h"

#include <array>
#include <source_location>
#include <memory>
#include <atomic>
#include <string>
#include <string_view>
#include <tuple>
#include <map>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <queue>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class DescriptorHeap;

// KYTY_FRAME_DIFF: called at every frame boundary on the GPU thread.
void FrameDiffBoundary();
// KYTY_FRAME_DIFF: true inside the logging window; the number FrameDiff lines give the frame now
// being recorded.
[[nodiscard]] bool     FrameDiffActive();
[[nodiscard]] uint64_t FrameDiffFrame();

// Names a pipeline rebuilt from the shader store at startup in the device-loss dump
// (KYTY_GPU_MARKERS=1). Called before the GPU thread draws.
void NoteStoredPipeline(vk::Pipeline pipeline);
// Any thread: the driver just made this pipeline. The same dump tells how old it was when used and,
// with an origin, where its code came from.
void NotePipelineMade(vk::Pipeline pipeline, std::string origin = {});

// Asks the driver whether it compiled a pipeline or took it from the pipeline cache it was given
// (KYTY_GPU_MARKERS=1; otherwise it changes nothing). Must outlive the creation call.
class PipelineFeedback {
public:
	PipelineFeedback() = default;
	KYTY_CLASS_NO_COPY(PipelineFeedback);

	// The pNext chain to create the pipeline with. `stages` is its stage count.
	[[nodiscard]] const void* Chain(const void* next, uint32_t stages);
	// Empty when not asked. "not-from-cache" with a very short time points at the driver's own
	// disk cache, which it does not report.
	[[nodiscard]] std::string Origin() const;

private:
	static constexpr uint32_t MaxStages = 8;

	bool                                                m_asked = false;
	vk::PipelineCreationFeedback                        m_whole {};
	std::array<vk::PipelineCreationFeedback, MaxStages> m_stages {};
	vk::PipelineCreationFeedbackCreateInfo              m_info {};
};

// The guest memory a priority operation writes or whose mapping it needs. An unmap waits for the
// operations that touch its range (KYTY_UNMAP_LIGHT).
struct GuestTouch {
	bool                    everything = true; // Not known: every unmap waits.
	std::vector<GuestRange> ranges;

	[[nodiscard]] static GuestTouch None() { return {false, {}}; }
	[[nodiscard]] static GuestTouch Only(std::vector<GuestRange> ranges) {
		return {false, std::move(ranges)};
	}
	[[nodiscard]] bool Overlaps(uint64_t begin, uint64_t end) const {
		if (everything) {
			return true;
		}
		for (const auto& range: ranges) {
			if (range.address < end && begin < range.End()) {
				return true;
			}
		}
		return false;
	}
};

// GPU thread: the submission being processed came from a guest compute queue (KYTY_GPU_PROFILE).
inline bool g_guest_compute_queue = false;

class CommandScheduler {
public:
	// rendering: the scheduler of the GPU thread, whose submissions the recording thread may make
	// (KYTY_SUBMIT_THREAD).
	CommandScheduler(RenderContext& context, GraphicContext& graphics, bool rendering = false);
	~CommandScheduler();
	KYTY_CLASS_NO_COPY(CommandScheduler);

	void           Begin(HW::Context& registers, HW::UserConfig& user_config, HW::Shader& shaders);
	void           EndRendering() { m_command.EndRendering(); }
	void           Flush();
	void           Flush(SubmitInfo& submit);
	void           Finish();
	CommandBuffer& BeginCommand();
	uint64_t       Submit(SubmitInfo submit = {});
	// CPU-side breadcrumbs, tagged with the command buffer's submission tick.
	// Charges the GPU time from here to the next mark to `kind` (KYTY_GPU_PROFILE=1).
	void ProfileMark(const char* kind, uint64_t shader = 0, uint64_t secondary = 0,
	                 uint64_t groups = 0);
	// KYTY_GPU_PROFILE=2: before the mark of a draw to these targets, which it replaces.
	void ProfilePass(uint64_t color, uint64_t depth);
	void TraceGpuWork(const char* kind, uint64_t shader, uint64_t secondary,
	                  uint64_t a, uint64_t b, uint64_t c);
	// Records work for the device-loss dump. The emulator's own passes call it directly, guest
	// draws and dispatches through TraceGpuWork. KYTY_GPU_MARKERS=1: the GPU also notes which
	// record it reached and which it finished (VK_AMD_buffer_marker), and the dump prints both.
	void MarkGpuWork(const char* kind, uint64_t shader, uint64_t secondary = 0, uint64_t a = 0,
	                 uint64_t b = 0, uint64_t c = 0);
	// Describes the pipeline of the work marked next, for the same dump; needs KYTY_GPU_MARKERS=1.
	void NoteGpuPipeline(vk::Pipeline pipeline, bool joined, bool pushed);
	// KYTY_NEW_PIPELINE_WAIT=<sum>, off by default, to find why the first use of a pipeline can
	// fail: before a pipeline is used for the first time, submit the work recorded so far and wait
	// until the GPU has finished it. 1 draws, 2 dispatches. The current command buffer changes.
	enum class NewPipeline : uint32_t { Draw = 1, Dispatch = 2 };
	void WaitForNewPipeline(vk::Pipeline pipeline, NewPipeline use);
	// KYTY_INDIRECT_ARGS_TRACE=1: copies the group counts of the last traced indirect dispatch
	// into host memory on the GPU, so a device-loss dump can print what the GPU launched.
	void TraceIndirectArgs(vk::CommandBuffer command, vk::Buffer source, uint64_t offset);
	[[nodiscard]] static bool IndirectArgsTraceEnabled();
	// Deferred callbacks can observe an externally owned drain, but cannot initiate shutdown:
	// the priority runner cannot join itself.
	void                      Shutdown();
	void                      Wait(uint64_t             tick,
	                               std::source_location where = std::source_location::current());
	void                      PopPendingOperations();
	// A guest draw or dispatch starts: nothing prepared for earlier ones is held any more.
	void BeginGuestWork() {
		m_guest_work++;
		PopPendingOperations();
	}
	[[nodiscard]] uint64_t    GuestWork() const noexcept { return m_guest_work; }
	void                      DrainPriorityOperations();
	void                      WaitPriorityOperations(uint64_t tick);
	// Guest-memory completions use the priority queue; normal callbacks maintain GPU resources.
	void                      DeferOperation(Common::UniqueFunction<void>&& operation);
	void                      DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
	                                                 GuestTouch                     touch = {});
	[[nodiscard]] bool        HasPendingPriorityOperations();
	// The tick of the last priority operation not done yet that touches the range, 0 without one.
	[[nodiscard]] uint64_t    LastPriorityTick(uint64_t vaddr, uint64_t size);
	[[nodiscard]] static bool InDeferredOperation() noexcept;

	[[nodiscard]] bool Active() const noexcept { return m_command.m_registers != nullptr; }
	void                           CheckActive() const;
	CommandBuffer&                 Current();
	[[nodiscard]] uint64_t         CurrentTick() const noexcept { return m_master.CurrentTick(); }
	[[nodiscard]] bool             IsFree(uint64_t tick);
	[[nodiscard]] MasterSemaphore& GetMasterSemaphore() noexcept { return m_master; }
	// A descriptor set for work in the current command buffer (helperPass.h, KYTY_BOUND_TABLES).
	[[nodiscard]] vk::DescriptorSet CommitHelperSet(vk::DescriptorSetLayout layout);
	[[nodiscard]] DynamicState&    GetDynamicState() noexcept { return m_dynamic_state; }
	[[nodiscard]] RenderContext&   Context() const noexcept { return m_context; }
	[[nodiscard]] GraphicContext&  Graphics() const noexcept { return m_graphics; }

private:
	class CommandPool {
	public:
		CommandPool(GraphicContext& graphics, MasterSemaphore& master);
		~CommandPool();
		KYTY_CLASS_NO_COPY(CommandPool);

		// recorder: may still record into command buffers of the pool; null without one.
		vk::CommandBuffer Commit(CommandRecorder* recorder);

	private:
		static constexpr size_t GrowStep = 4;

		size_t Grow(CommandRecorder* recorder);

		GraphicContext&                m_graphics;
		MasterSemaphore&               m_master;
		vk::CommandPool                m_pool = nullptr;
		std::vector<vk::CommandBuffer> m_buffers;
		std::vector<uint64_t>          m_ticks;
		size_t                         m_hint = 0;
	};

	enum class OperationState { Open, Draining, Closed };

	struct PendingOperation {
		Common::UniqueFunction<void> callback;
		uint64_t                     tick = 0;
		GuestTouch                   touch; // Of a priority operation.
	};

	struct GpuTracePipeline {
		uint64_t handle    = 0; // 0: not noted.
		uint64_t first_use = 0; // The first record that used it.
		bool     joined    = false;
		bool     pushed    = false;
		bool     stored    = false; // Rebuilt from the shader store at startup.
		int64_t  age_us    = -1;    // Since the driver made it; -1 unknown.
	};
	struct GpuTraceFirstUse {
		uint64_t record  = 0;
		int64_t  made_us = -1;
	};
	struct GpuTraceEntry {
		uint64_t tick, shader, secondary, a, b, c;
		const char* kind;
		GpuTracePipeline pipeline;
	};
	static constexpr size_t GpuTraceCapacity = 32768;
	void DumpGpuWork(uint64_t failed_tick, uint64_t completed_tick) const;
	// Any thread can be the first to notice a lost device: the fatal error it raises comes here
	// (Common::SetExitReporter), and the first one writes the dump of every scheduler.
	static void ReportDeviceLost(std::string_view error);

	void BeginNext();
	// Submissions go through the recording thread.
	[[nodiscard]] bool QueuesSubmissions() const;
	// Where the scheduler's own commands go.
	[[nodiscard]] CommandStream OwnStream() const {
		return QueuesSubmissions() ? m_command.Stream() : CommandStream(m_command.Handle());
	}
	// Under queue_mutex.
	[[nodiscard]] vk::Result SubmitToQueue(vk::CommandBuffer buffer, const SubmitInfo& submit) const;
	void PriorityOperationsThread(std::stop_token stop);
	void QueueOperation(Common::UniqueFunction<void>&& operation, bool priority, GuestTouch touch);
	void RunOperation(Common::UniqueFunction<void>&& operation);

	uint64_t                     m_guest_work = 1;
	MasterSemaphore              m_master;
	RenderContext&               m_context;
	GraphicContext&              m_graphics;
	const bool                   m_rendering_thread;
	CommandPool                  m_command_pool;
	std::unique_ptr<DescriptorHeap> m_helper_sets; // Made at first use; its sets live by m_master.
	CommandBuffer                m_command;
	DynamicState                 m_dynamic_state;
	std::queue<PendingOperation> m_pending_operations;
	std::deque<PendingOperation> m_priority_operations;
	std::mutex                   m_operation_mutex;
	std::condition_variable      m_operation_available;
	std::vector<GpuTraceEntry>    m_gpu_trace = std::vector<GpuTraceEntry>(GpuTraceCapacity);
	std::atomic<uint64_t>        m_gpu_trace_count {0}; // The dump can come from another thread.
	GpuTracePipeline             m_gpu_trace_pipeline; // For the next record.
	std::unordered_map<uint64_t, GpuTraceFirstUse> m_gpu_trace_first_use; // By pipeline handle.
	std::unordered_set<uint64_t> m_waited_pipelines; // WaitForNewPipeline: used before.
	std::unique_ptr<Buffer>      m_indirect_args_ring;
	std::unique_ptr<Buffer>      m_gpu_markers; // Records reached, records finished.
	// GPU busy time from per-command-buffer timestamps, logged every five seconds.
	static constexpr uint32_t    GpuTimeSlots = 1024;
	void                         GpuTimeBegin();
	void                         GpuTimeEnd(uint64_t tick);
	void                         GpuTimeCollect();
	// KYTY_GPU_PROFILE=1: a bottom-of-pipe timestamp at each mark charges the GPU time since the
	// previous mark to the previous mark's label.
	struct ProfileLabel {
		const char* kind      = nullptr;
		uint64_t    shader    = 0;
		uint64_t    secondary = 0;
		uint64_t    groups    = 0; // Of a direct dispatch.
		bool        compute_queue = false;
	};
	struct ProfileBlock {
		uint64_t                  tick = 0;
		uint32_t                  used = 0;
		std::vector<ProfileLabel> labels;
	};
	void                      ProfileBegin();
	void                      ProfileEnd();
	void                      ProfileSubmitted(uint64_t tick);
	void                      ProfileCollect(uint64_t known);
	vk::QueryPool             m_profile_pool    = nullptr;
	int32_t                   m_profile_current = -1;
	bool                      m_profile_skip    = false; // The next mark belongs to a pass.
	uint32_t                  m_profile_next    = 0;
	std::vector<ProfileBlock> m_profile_blocks;
	struct ProfileTotal {
		uint64_t ns            = 0;
		uint64_t count         = 0;
		uint64_t groups        = 0;
		uint64_t max_groups    = 0;
		uint64_t compute_queue = 0; // Marks made for guest compute queues.
	};
	std::map<std::tuple<std::string_view, uint64_t, uint64_t>, ProfileTotal> m_profile_totals;
	std::chrono::steady_clock::time_point m_profile_start = std::chrono::steady_clock::now();
	vk::QueryPool                m_gpu_time_pool = nullptr;
	uint32_t                     m_gpu_time_slot = 0;
	std::vector<uint64_t>        m_gpu_time_ticks = std::vector<uint64_t>(GpuTimeSlots, 0);
	std::array<bool, GpuTimeSlots> m_gpu_time_joined {}; // HalvesCompare::Joined at the start.
	uint64_t                     m_gpu_time_busy_ns = 0;
	uint64_t                     m_gpu_time_buffers = 0;
	std::chrono::steady_clock::time_point m_gpu_time_start = std::chrono::steady_clock::now();
	std::jthread                 m_priority_thread;
	uint64_t                     m_priority_active_tick = 0; // 0 while none runs
	GuestTouch                   m_priority_active_touch;
	OperationState               m_operation_state      = OperationState::Open;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDSCHEDULER_H_
