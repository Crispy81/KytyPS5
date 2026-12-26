#include "graphics/host_gpu/renderer/guestSync.h"
#include "common/faultProfile.h"
#include "common/hostProfile.h"
#include "common/sleepStats.h"
#include "common/threadUsage.h"
#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawFeatures.h"
#include "graphics/host_gpu/renderer/drawReuse.h"
#include "graphics/host_gpu/renderer/pipelineParts.h"
#include "graphics/host_gpu/renderer/slowDraws.h"
#include "graphics/host_gpu/renderer/slowTargets.h"

#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/pipeline/srtAhead.h"
#include "graphics/host_gpu/renderer/pipeline/descriptorHeap.h"
#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/frameTiming.h"
#include "graphics/host_gpu/graphicContext.h"

#include <array>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fmt/format.h>
#include <functional>
#include <thread>
#include <memory>
#include <string>
#include <mutex>
#include <cinttypes>
#include <vector>
#include <iterator>
#include <tuple>
#include <utility>
#include <chrono>
#include <map>
#include <atomic>
#include <string_view>
#include <unordered_set>
#include <cstdlib>
#include <algorithm>
#include <optional>

namespace Libs::Graphics {

static thread_local CommandScheduler* g_deferred_callback_scheduler = nullptr;

namespace {
std::mutex                     g_schedulers_mutex;
std::vector<CommandScheduler*> g_schedulers;       // For ReportDeviceLost.
std::unordered_set<uint64_t>   g_stored_pipelines; // By handle, filled at startup.

struct PipelineMade {
	int64_t     time_us = 0; // SteadyMicroseconds.
	std::string origin;
};
std::mutex                                 g_made_mutex;
std::unordered_map<uint64_t, PipelineMade> g_pipelines_made; // By handle.

int64_t SteadyMicroseconds() {
	return std::chrono::duration_cast<std::chrono::microseconds>(
	           std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t PipelineHandle(vk::Pipeline pipeline) {
	return reinterpret_cast<uint64_t>(static_cast<VkPipeline>(pipeline));
}
} // namespace

CommandScheduler::CommandPool::CommandPool(GraphicContext& graphics, MasterSemaphore& master)
    : m_graphics(graphics), m_master(master) {
	EXIT_IF(graphics.queue_family == static_cast<uint32_t>(-1));
	vk::CommandPoolCreateInfo create {};
	create.queueFamilyIndex = graphics.queue_family;
	create.flags            = vk::CommandPoolCreateFlagBits::eTransient |
	                          vk::CommandPoolCreateFlagBits::eResetCommandBuffer;
	const auto result       = graphics.device.createCommandPool(&create, nullptr, &m_pool);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_pool == nullptr);
}

CommandScheduler::CommandPool::~CommandPool() {
	m_graphics.device.destroyCommandPool(m_pool, nullptr);
}

size_t CommandScheduler::CommandPool::Grow(CommandRecorder* recorder) {
	// Recording into any command buffer of the pool counts as using the pool.
	if (recorder != nullptr) {
		recorder->Drain();
	}
	const auto first = m_ticks.size();
	m_ticks.resize(first + GrowStep);
	m_buffers.resize(first + GrowStep);

	vk::CommandBufferAllocateInfo allocate {};
	allocate.commandPool        = m_pool;
	allocate.level              = vk::CommandBufferLevel::ePrimary;
	allocate.commandBufferCount = static_cast<uint32_t>(GrowStep);
	EXIT_IF(m_graphics.device.allocateCommandBuffers(&allocate, m_buffers.data() + first) !=
	        vk::Result::eSuccess);
	return first;
}

vk::CommandBuffer CommandScheduler::CommandPool::Commit(CommandRecorder* recorder) {
	auto       gpu_tick = m_master.KnownGpuTick();
	const auto search   = [this, &gpu_tick](size_t begin, size_t end) -> std::optional<size_t> {
		for (size_t index = begin; index < end; ++index) {
			if (gpu_tick >= m_ticks[index] &&
			    (m_ticks[index] == 0 || !KeepsFreed(Freed::CommandBuffers))) {
				m_ticks[index] = m_master.CurrentTick();
				return index;
			}
		}
		return std::nullopt;
	};

	auto found = search(m_hint, m_ticks.size());
	if (!found) {
		m_master.Refresh();
		gpu_tick = m_master.KnownGpuTick();
		found    = search(m_hint, m_ticks.size());
	}
	if (!found) {
		found = search(0, m_hint);
	}
	if (!found) {
		found           = Grow(recorder);
		m_ticks[*found] = m_master.CurrentTick();
	}

	m_hint = (*found + 1) % m_ticks.size();
	return m_buffers[*found];
}

bool CommandScheduler::InDeferredOperation() noexcept {
	return g_deferred_callback_scheduler != nullptr;
}

CommandScheduler::CommandScheduler(RenderContext& context, GraphicContext& graphics, bool rendering)
    : m_master(graphics), m_context(context), m_graphics(graphics), m_rendering_thread(rendering),
      m_command_pool(graphics, m_master), m_command(*this),
      m_priority_thread([this](std::stop_token stop) { PriorityOperationsThread(stop); }) {
	std::scoped_lock lock(g_schedulers_mutex);
	g_schedulers.push_back(this);
	Common::SetExitReporter(&CommandScheduler::ReportDeviceLost);
}

CommandScheduler::~CommandScheduler() {
	Shutdown();
	std::scoped_lock lock(g_schedulers_mutex);
	std::erase(g_schedulers, this);
}

void CommandScheduler::Shutdown() {
	{
		std::unique_lock lock(m_operation_mutex);
		if (m_operation_state == OperationState::Closed) {
			return;
		}
		if (g_deferred_callback_scheduler == this) {
			EXIT_IF(m_operation_state == OperationState::Open);
			// A priority callback cannot join its own runner, while a normal callback can be
			// executing inside the shutdown owner's final PopPendingOperations. The owning
			// thread will finish shutdown after this callback returns.
			return;
		}
		if (m_operation_state == OperationState::Draining) {
			m_operation_available.wait(
			    lock, [this] { return m_operation_state == OperationState::Closed; });
			return;
		}
		m_operation_state = OperationState::Draining;
	}
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	PopPendingOperations();
	DrainPriorityOperations();
	m_priority_thread.request_stop();
	m_operation_available.notify_all();
	if (m_priority_thread.joinable()) {
		m_priority_thread.join();
	}
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(!m_pending_operations.empty() || !m_priority_operations.empty() ||
		        m_priority_active_tick != 0);
		m_operation_state = OperationState::Closed;
	}
	m_operation_available.notify_all();
}

void CommandScheduler::Begin(HW::Context& registers, HW::UserConfig& user_config,
                             HW::Shader& shaders) {
	{
		std::lock_guard lock(m_operation_mutex);
		EXIT_IF(m_operation_state != OperationState::Open);
	}
	m_command.Bind(registers, user_config, shaders);

	if (m_command.IsInvalid()) {
		BeginNext();
	}
}

void CommandScheduler::Flush() {
	SubmitInfo submit;
	Flush(submit);
}

void CommandScheduler::Flush(SubmitInfo& submit) {
	KYTY_HOST_SCOPE("sched.submit");
	Submit(submit);
	BeginNext();
}

void CommandScheduler::Finish() {
	CheckActive();
	if (!m_command.IsInvalid()) {
		Submit();
	}
	m_master.Wait(CurrentTick() - 1);
	BeginNext();
	PopPendingOperations();
}

void CommandScheduler::Wait(uint64_t tick, std::source_location where) {
	KYTY_HOST_SCOPE("sched.wait");
	EXIT_IF(tick > CurrentTick());
	if (tick == CurrentTick()) {
		CheckActive();
		// A stream-buffer wrap can wait while a draw is being prepared through a reference to
		// Current(). The wrapper stays stable while its pooled Vulkan buffer is retired. Deferred
		// resources are released only at the next GPU operation boundary.
		const auto submitted_tick = Submit();
		EXIT_IF(submitted_tick != tick);
		m_master.Wait(tick, where);
		BeginNext();
	} else {
		m_master.Wait(tick, where);
	}
}

void CommandScheduler::PopPendingOperations() {
	for (;;) {
		PendingOperation operation;
		{
			std::lock_guard lock(m_operation_mutex);
			if (m_pending_operations.empty() || !IsFree(m_pending_operations.front().tick)) {
				return;
			}
			operation = std::move(m_pending_operations.front());
			m_pending_operations.pop();
		}
		WaitPriorityOperations(operation.tick);
		RunOperation(std::move(operation.callback));
	}
}

void CommandScheduler::DeferOperation(Common::UniqueFunction<void>&& operation) {
	QueueOperation(std::move(operation), false, GuestTouch::None());
}

void CommandScheduler::DeferPriorityOperation(Common::UniqueFunction<void>&& operation,
                                              GuestTouch                     touch) {
	QueueOperation(std::move(operation), true, std::move(touch));
}

void CommandScheduler::QueueOperation(Common::UniqueFunction<void>&& operation, bool priority,
                                      GuestTouch touch) {
	CheckActive();
	EXIT_IF(!operation);
	std::unique_lock lock(m_operation_mutex);
	if (m_operation_state == OperationState::Open) {
		if (priority) {
			m_priority_operations.push_back({std::move(operation), CurrentTick(), std::move(touch)});
		} else {
			m_pending_operations.push({std::move(operation), CurrentTick(), std::move(touch)});
		}
		lock.unlock();
		if (priority) {
			m_operation_available.notify_one();
		}
		return;
	}
	if (g_deferred_callback_scheduler != this) {
		m_operation_available.wait(lock,
		                           [this] { return m_operation_state == OperationState::Closed; });
	}
	lock.unlock();
	operation();
}

bool CommandScheduler::HasPendingPriorityOperations() {
	std::lock_guard lock(m_operation_mutex);
	return !m_priority_operations.empty() || m_priority_active_tick != 0;
}

uint64_t CommandScheduler::LastPriorityTick(uint64_t vaddr, uint64_t size) {
	// Whole 64 KiB blocks: some operations open the pages around their bytes again.
	const auto      begin = Common::AlignDown(vaddr, uint64_t {0x10000});
	const auto      end   = Common::AlignUp(vaddr + size, uint64_t {0x10000});
	std::lock_guard lock(m_operation_mutex);
	for (auto it = m_priority_operations.rbegin(); it != m_priority_operations.rend(); ++it) {
		if (it->touch.Overlaps(begin, end)) {
			return it->tick;
		}
	}
	return m_priority_active_tick != 0 && m_priority_active_touch.Overlaps(begin, end)
	           ? m_priority_active_tick
	           : 0;
}

void CommandScheduler::PriorityOperationsThread(std::stop_token stop) {
	while (!stop.stop_requested()) {
		PendingOperation operation;
		{
			std::unique_lock lock(m_operation_mutex);
			m_operation_available.wait(lock, [this, &stop] {
				return stop.stop_requested() || !m_priority_operations.empty();
			});
			if (stop.stop_requested()) {
				return;
			}
			operation = std::move(m_priority_operations.front());
			m_priority_operations.pop_front();
			m_priority_active_tick  = operation.tick;
			m_priority_active_touch = std::move(operation.touch);
		}
		m_master.Wait(operation.tick);
		if (!stop.stop_requested()) {
			RunOperation(std::move(operation.callback));
		}
		{
			std::lock_guard lock(m_operation_mutex);
			m_priority_active_tick = 0;
		}
		m_operation_available.notify_all();
	}
}

void CommandScheduler::DrainPriorityOperations() {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(
	    lock, [this] { return m_priority_operations.empty() && m_priority_active_tick == 0; });
}

void CommandScheduler::WaitPriorityOperations(uint64_t tick) {
	EXIT_IF(g_deferred_callback_scheduler == this);
	std::unique_lock lock(m_operation_mutex);
	m_operation_available.wait(lock, [this, tick] {
		const bool active_before_or_at =
		    m_priority_active_tick != 0 && m_priority_active_tick <= tick;
		const bool queued_before_or_at =
		    !m_priority_operations.empty() && m_priority_operations.front().tick <= tick;
		return !active_before_or_at && !queued_before_or_at;
	});
}

void CommandScheduler::RunOperation(Common::UniqueFunction<void>&& operation) {
	auto* previous                = g_deferred_callback_scheduler;
	g_deferred_callback_scheduler = this;
	operation();
	g_deferred_callback_scheduler = previous;
}

bool CommandScheduler::IsFree(uint64_t tick) {
	if (m_master.IsFree(tick)) {
		return true;
	}
	m_master.Refresh();
	return m_master.IsFree(tick);
}

void CommandScheduler::CheckActive() const {
	EXIT_IF(!Active());
}

CommandBuffer& CommandScheduler::Current() {
	EXIT_IF(m_command.IsInvalid());
	return m_command;
}

vk::DescriptorSet CommandScheduler::CommitHelperSet(vk::DescriptorSetLayout layout) {
	if (m_helper_sets == nullptr) {
		m_helper_sets = std::make_unique<DescriptorHeap>(m_graphics, m_master);
	}
	return m_helper_sets->Commit(layout);
}

CommandBuffer& CommandScheduler::BeginCommand() {
	EXIT_IF(!m_command.IsInvalid());
	m_command.m_buffer = m_command_pool.Commit(m_command.Recorder());
	m_command.Begin(QueuesSubmissions());
	m_dynamic_state.Invalidate();
	GpuTimeBegin();
	ProfileBegin();
	RequestGuestBarrier();
	return m_command;
}

void CommandScheduler::GpuTimeBegin() {
	if (m_gpu_time_pool == nullptr) {
		vk::QueryPoolCreateInfo info {};
		info.queryType  = vk::QueryType::eTimestamp;
		info.queryCount = GpuTimeSlots * 2u;
		if (m_graphics.device.createQueryPool(&info, nullptr, &m_gpu_time_pool) !=
		    vk::Result::eSuccess) {
			m_gpu_time_pool = nullptr;
			return;
		}
	}
	const auto slot = m_gpu_time_slot % GpuTimeSlots;
	if (m_gpu_time_ticks[slot] != 0) {
		// The ring is full of unread results; drop this command buffer's timing.
		return;
	}
	const auto stream = OwnStream();
	stream.resetQueryPool(m_gpu_time_pool, slot * 2u, 2u);
	stream.writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_gpu_time_pool, slot * 2u);
	m_gpu_time_ticks[slot]  = UINT64_MAX;
	m_gpu_time_joined[slot] = HalvesCompare::Joined();
}

void CommandScheduler::GpuTimeEnd(uint64_t tick) {
	if (m_gpu_time_pool == nullptr) {
		return;
	}
	const auto slot = m_gpu_time_slot % GpuTimeSlots;
	if (m_gpu_time_ticks[slot] == UINT64_MAX) {
		m_gpu_time_ticks[slot] = tick;
		m_gpu_time_slot++;
	}
}

namespace {
double MillisecondsSince(std::chrono::steady_clock::time_point start) {
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

struct ReportPart {
	const char*           name = nullptr;
	std::function<void()> write;
};

// KYTY_REPORT_THREAD=1: writes the reports, which took the GPU thread some 20 ms every five
// seconds. Never destroyed: the thread may outlive static destruction when the process just exits.
class ReportThread {
public:
	static ReportThread& Get() {
		static auto* const thread = new ReportThread;
		return *thread;
	}
	void Post(std::function<void()> job) {
		{
			std::scoped_lock lock(m_mutex);
			m_jobs.push_back(std::move(job));
		}
		m_ready.notify_one();
	}

private:
	ReportThread() {
		std::thread([this] { Run(); }).detach();
	}
	void Run() {
		::Common::HostProfile::g_muted = true;
		::Common::ThreadUsage::NameCurrentThread("kyty-report");
		for (;;) {
			std::function<void()> job;
			{
				std::unique_lock lock(m_mutex);
				m_ready.wait(lock, [this] { return !m_jobs.empty(); });
				job = std::move(m_jobs.front());
				m_jobs.pop_front();
			}
			job();
		}
	}

	std::mutex                        m_mutex;
	std::condition_variable           m_ready;
	std::deque<std::function<void()>> m_jobs;
};

// KYTY_PERF_LOG=1: logs the emulator's frame counters every five seconds.
void PerfLog(CommandRecorder* recorder, RenderContext& context) {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_PERF_LOG");
		const bool  on   = text != nullptr && *text != '\0' && *text != '0';
		if (on) {
			Common::DebugCounters::SetPerfLogEnabled(true);
		}
		return on;
	}();
	if (!enabled) {
		return;
	}
	using Common::DebugCounters::Counter;
	static auto                                                    last = std::chrono::steady_clock::now();
	static std::array<uint64_t, static_cast<size_t>(Counter::Count)> previous {};
	const auto now = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - last).count();
	if (seconds < 5.0) {
		return;
	}
	last = now;
	std::array<double, static_cast<size_t>(Counter::Count)> rate {};
	for (size_t i = 0; i < previous.size(); i++) {
		const auto value = Common::DebugCounters::Get(static_cast<Counter>(i));
		rate[i]          = static_cast<double>(value - previous[i]) / seconds;
		previous[i]      = value;
	}
	// The counters only this thread may touch are taken here; writing the lines, and listing every
	// thread of the machine for ThreadUsage, can happen anywhere.
	const auto              collect_start = std::chrono::steady_clock::now();
	std::vector<ReportPart> parts;
	const auto              part = [&](const char* name, std::function<void()> write) {
		parts.push_back({name, std::move(write)});
	};
	part("threads", [seconds] { ::Common::ThreadUsage::Log(seconds); });
	part("tables", [seconds] { SrtAhead::Report(seconds); });
	if (recorder != nullptr) {
		part("recorder", recorder->TakeReport(seconds));
	}
	const auto per_second = [seconds](uint64_t count) {
		return static_cast<double>(count) / seconds;
	};
	if (DrawReuse::Enabled()) {
		part("reuse", [per_second, stats = std::exchange(DrawReuse::g_stats, {})] {
			const auto log = [&](const char* name, const DrawReuse::Outcome& outcome) {
				LOGF("DrawReuse: %-8s reused %.0f/s, in full: first this frame %.0f/s, changed "
				     "%.0f/s, after buffer writes %.0f/s\n",
				     name, per_second(outcome.reused), per_second(outcome.first),
				     per_second(outcome.changed), per_second(outcome.buffers));
			};
			log("textures", stats.textures);
			log("colors", stats.colors);
			log("depths", stats.depths);
			LOGF("DrawReuse: pipelines kept %.0f/s, bound %.0f/s\n",
			     per_second(stats.pipelines_kept), per_second(stats.pipelines_bound));
		});
	}
	if (DrawReuse::ObtainMemoLevel() != 0) {
		part("obtain", [rate = per_second, stats = std::exchange(DrawReuse::g_obtain, {})] {
			LOGF("ObtainMemo: reused %.0f/s, in full: new %.0f/s, other window %.0f/s, submitted "
			     "%.0f/s, buffers changed %.0f/s, written %.0f/s, image range %.0f/s, wrong %.0f/s, "
			     "reused image range %.0f/s, reused later %.0f/s\n",
			     rate(stats.reused), rate(stats.fresh), rate(stats.window), rate(stats.submit),
			     rate(stats.buffers), rate(stats.written), rate(stats.images), rate(stats.wrong),
			     rate(stats.reused_images), rate(stats.reused_later));
		});
	}
	part("targets",
	     [rate = per_second, stats = std::exchange(context.GetResolveCache().color_stats, {})] {
		     LOGF("TargetMemo: last %.0f/s, earlier %.0f/s, only metadata %.0f/s, in full: new "
		          "%.0f/s, other window %.0f/s, images changed %.0f/s\n",
		          rate(stats.last), rate(stats.earlier), rate(stats.clears), rate(stats.fresh),
		          rate(stats.window), rate(stats.range));
	     });
	if (DrawReuse::BindReuseEnabled()) {
		part("binds", [rate = per_second, stats = std::exchange(DrawReuse::g_binds, {})] {
			LOGF("BindReuse: vertex kept %.0f/s bound %.0f/s, index kept %.0f/s bound %.0f/s, "
			     "constants kept %.0f/s uploaded %.0f/s\n",
			     rate(stats.vertex_kept), rate(stats.vertex_bound), rate(stats.index_kept),
			     rate(stats.index_bound), rate(stats.uploads_kept), rate(stats.uploads));
		});
	}
	if (BindingMemo::BufferLevel() != 0 || BindingMemo::BindLevel() != 0 ||
	    BindingMemo::MatchLevel() != 0) {
		part("memos", [rate = per_second, stats = std::exchange(BindingMemo::g_stats, {})] {
			LOGF("BufferOnce: ranges kept %.0f/s, in full %.0f/s, lookups left out %.0f/s, made "
			     "%.0f/s | bindings kept %.0f/s, in full %.0f/s, copied again %.0f/s, wrong %" PRIu64
			     "\n",
			     rate(stats.ranges_kept), rate(stats.ranges_full), rate(stats.finds_kept),
			     rate(stats.finds_full), rate(stats.buffers_kept), rate(stats.buffers_full),
			     rate(stats.copied_again), stats.buffers_wrong);
			LOGF("BindMemo: views kept %.0f/s, in full %.0f/s, samplers kept %.0f/s, in full "
			     "%.0f/s, wrong %" PRIu64 "\n",
			     rate(stats.views_kept), rate(stats.views_full), rate(stats.samplers_kept),
			     rate(stats.samplers_full), stats.binds_wrong);
			LOGF("MatchMemo: kept %.0f/s, in full: new %.0f/s, no fingerprint %.0f/s, wrong "
			     "%" PRIu64 "\n",
			     rate(stats.matches_kept), rate(stats.matches_full), rate(stats.matches_unmarked),
			     stats.matches_wrong);
		});
	}
	SlowDraws::g_logged = 0;
	if (::Common::HostProfile::Enabled()) {
		part("scopes", [seconds] {
			::Common::HostProfile::Report(seconds, [](const char* name, double ms, double count,
			                                          double slow_ms, double slow) {
				LOGF("HostProfile: %-28s %8.1f ms/s %9.0f/s, 20 us and over %8.1f ms/s %7.0f/s\n",
				     name, ms, count, slow_ms, slow);
			});
		});
		part("slow-targets", [seconds, entries = SlowTargets::Take()] {
			SlowTargets::Report(entries, seconds);
		});
		part("draws", [seconds, draws = ::Common::HostProfile::TakeDraws()] {
			::Common::HostProfile::ReportDraws(
			    draws, [seconds](const char* kind, uint64_t count, double us,
			                     const std::string& shares) {
				    LOGF("DrawShares: %s draws, timed %.0f/s, %.1f us each:%s\n", kind,
				         static_cast<double>(count) / seconds, us, shares.c_str());
			    });
		});
		part("sleeps", [seconds] {
			::Common::SleepStats::Report(
			    seconds,
			    [](const char* name, double count, double asked, double slept) {
				    LOGF("SleepStats: %-9s %9.0f/s asked %8.1f ms/s slept %8.1f ms/s\n", name,
				         count, asked, slept);
			    },
			    [](uint64_t address, double count, double zero) {
				    LOGF("SleepStats: caller 0x%012" PRIx64 " %.0f/s, %.0f/s of zero length\n",
				         address, count, zero);
			    });
			LOGF("SleepStats: yields %.0f/s, rests %.0f/s\n",
			     static_cast<double>(::Common::SleepStats::g_yields.exchange(0)) / seconds,
			     static_cast<double>(::Common::SleepStats::g_rests.exchange(0)) / seconds);
		});
	}
	part("faults", [seconds] { ::Common::FaultProfile::Report(seconds); });
	const auto frames = ::Common::FrameTiming::Take();
	// kdiag reads this line and takes everything since the one before as its period, so it is last.
	auto summary = [rate, frames] {
		const auto at = [&](Counter counter) { return rate[static_cast<size_t>(counter)]; };
		LOGF("PerfLog: flips %.1f/s, GPU thread busy %.0f ms/s, GPU waits %.0f ms/s (%.0f/s), "
		     "present %.0f ms/s, submits %.0f/s, draws %.0f/s, dispatches %.0f/s, faults %.0f/s, "
		     "compile %.0f ms/s, worst frame %.0f ms, hitches %u over 50 ms, %u over 100 ms, "
		     "late %u over 17.5 ms, %u over 25 ms, %u over 33 ms\n",
		     at(Counter::FlipsRequested), at(Counter::GpuThreadBusyNs) / 1e6,
		     at(Counter::GpuWaitNs) / 1e6, at(Counter::GpuWaits), at(Counter::PresentNs) / 1e6,
		     at(Counter::QueueSubmits), at(Counter::Draws), at(Counter::Dispatches),
		     at(Counter::GpuFaults),
		     (at(Counter::ShaderCompileNs) + at(Counter::PipelineCreateNs)) / 1e6,
		     static_cast<double>(frames.worst_ns) / 1e6, static_cast<unsigned>(frames.over_50ms),
		     static_cast<unsigned>(frames.over_100ms), static_cast<unsigned>(frames.over_17ms),
		     static_cast<unsigned>(frames.over_25ms), static_cast<unsigned>(frames.over_33ms));
	};
	static const bool own_thread = [] {
		const char* text = std::getenv("KYTY_REPORT_THREAD");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	const auto collect_ms = MillisecondsSince(collect_start);
	auto       write      = [parts = std::move(parts), summary = std::move(summary), collect_ms] {
		std::string times;
		for (const auto& [name, run]: parts) {
			const auto start = std::chrono::steady_clock::now();
			run();
			times += fmt::format(" {} {:.2f}", name, MillisecondsSince(start));
		}
		LOGF("PerfReport: collected in %.2f ms on the GPU thread, written %s it, ms:%s\n",
		     collect_ms, own_thread ? "beside" : "on", times.c_str());
		summary();
	};
	if (own_thread) {
		ReportThread::Get().Post(std::move(write));
	} else {
		write();
	}
}
} // namespace

void CommandScheduler::GpuTimeCollect() {
	PerfLog(m_command.Recorder(), m_context);
	if (m_gpu_time_pool == nullptr) {
		return;
	}
	const auto known = m_master.KnownGpuTick();
	ProfileCollect(known);
	for (uint32_t slot = 0; slot < GpuTimeSlots; slot++) {
		const auto tick = m_gpu_time_ticks[slot];
		if (tick == 0 || tick == UINT64_MAX || tick > known) {
			continue;
		}
		uint64_t stamps[2] {};
		if (m_graphics.device.getQueryPoolResults(m_gpu_time_pool, slot * 2u, 2u, sizeof(stamps),
		                                          stamps, sizeof(uint64_t),
		                                          vk::QueryResultFlagBits::e64) ==
		        vk::Result::eSuccess &&
		    stamps[1] >= stamps[0]) {
			const auto busy_ns = static_cast<uint64_t>(
			    static_cast<double>(stamps[1] - stamps[0]) *
			    m_graphics.physical_device_properties.limits.timestampPeriod);
			m_gpu_time_busy_ns += busy_ns;
			HalvesCompare::AddCardTime(m_gpu_time_joined[slot], busy_ns);
			m_gpu_time_buffers++;
		}
		m_gpu_time_ticks[slot] = 0;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - m_gpu_time_start >= std::chrono::seconds(5)) {
		const double seconds = std::chrono::duration<double>(now - m_gpu_time_start).count();
		LOGF("GpuTime: GPU busy %.1f ms/s over %.0f command buffers/s\n",
		     static_cast<double>(m_gpu_time_busy_ns) / 1e6 / seconds,
		     static_cast<double>(m_gpu_time_buffers) / seconds);
		// Video memory trend every 5 s (TLOU Part II runs out of device memory after 4-6 minutes).
		m_graphics.LogMemoryBudget();
		m_gpu_time_busy_ns = 0;
		m_gpu_time_buffers = 0;
		m_gpu_time_start   = now;
	}
}

namespace {
// 1 marks every draw. 2 marks a run of draws to the same targets once, as "pass" with the first
// color and the depth address in place of the shaders, so it costs little.
uint32_t GpuProfileLevel() {
	static const uint32_t level = [] {
		const char* text = std::getenv("KYTY_GPU_PROFILE");
		return text == nullptr || *text == '\0' || *text == '0' ? 0u : *text == '2' ? 2u : 1u;
	}();
	return level;
}
// The same number of queries in all; level 2 needs few per command buffer, of many of them.
uint32_t ProfileBlockCount() {
	return GpuProfileLevel() == 2 ? 512u : 64u;
}
uint32_t ProfileQueries() {
	return GpuProfileLevel() == 2 ? 512u : 4096u;
}
bool GpuProfileEnabled() {
	return GpuProfileLevel() != 0;
}
} // namespace

void CommandScheduler::ProfileBegin() {
	m_profile_current = -1;
	if (!GpuProfileEnabled()) {
		return;
	}
	if (m_profile_pool == nullptr) {
		vk::QueryPoolCreateInfo info {};
		info.queryType  = vk::QueryType::eTimestamp;
		info.queryCount = ProfileBlockCount() * ProfileQueries();
		if (m_graphics.device.createQueryPool(&info, nullptr, &m_profile_pool) !=
		    vk::Result::eSuccess) {
			m_profile_pool = nullptr;
			return;
		}
		m_profile_blocks.resize(ProfileBlockCount());
	}
	const auto index = m_profile_next % ProfileBlockCount();
	auto&      block = m_profile_blocks[index];
	if (block.tick != 0) {
		// Every block still waits for its results; leave this command buffer unprofiled.
		return;
	}
	m_command.Handle().resetQueryPool(m_profile_pool, index * ProfileQueries(),
	                                  ProfileQueries());
	block.labels.clear();
	block.used        = 0;
	block.tick        = UINT64_MAX;
	m_profile_current = static_cast<int32_t>(index);
	m_command.Handle().writeTimestamp(vk::PipelineStageFlagBits::eTopOfPipe, m_profile_pool,
	                                  index * ProfileQueries());
	block.labels.push_back({"(command start)", 0, 0});
	block.used = 1;
}

void CommandScheduler::ProfileMark(const char* kind, uint64_t shader, uint64_t secondary,
                                   uint64_t groups) {
	if (std::exchange(m_profile_skip, false)) {
		return;
	}
	if (m_profile_current < 0 || m_command.IsInvalid()) {
		return;
	}
	auto& block = m_profile_blocks[m_profile_current];
	if (block.used + 1 >= ProfileQueries()) {
		return;
	}
	m_command.Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_profile_pool,
	                                  m_profile_current * ProfileQueries() + block.used);
	block.labels.push_back({kind, shader, secondary, groups, g_guest_compute_queue});
	block.used++;
}

void CommandScheduler::ProfilePass(uint64_t color, uint64_t depth) {
	if (GpuProfileLevel() != 2) {
		return;
	}
	if (m_profile_current >= 0) {
		const auto& last = m_profile_blocks[m_profile_current].labels.back();
		if (std::string_view {last.kind} != "pass" || last.shader != color ||
		    last.secondary != depth) {
			ProfileMark("pass", color, depth);
		}
	}
	m_profile_skip = true;
}

void CommandScheduler::ProfileEnd() {
	if (m_profile_current < 0) {
		return;
	}
	auto& block = m_profile_blocks[m_profile_current];
	m_command.Handle().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_profile_pool,
	                                  m_profile_current * ProfileQueries() + block.used);
	block.used++;
}

void CommandScheduler::ProfileSubmitted(uint64_t tick) {
	if (m_profile_current < 0) {
		return;
	}
	m_profile_blocks[m_profile_current].tick = tick;
	m_profile_current                        = -1;
	m_profile_next++;
}

void CommandScheduler::ProfileCollect(uint64_t known) {
	if (m_profile_pool == nullptr) {
		return;
	}
	std::vector<uint64_t> stamps;
	const double          period = m_graphics.physical_device_properties.limits.timestampPeriod;
	for (uint32_t index = 0; index < ProfileBlockCount(); index++) {
		auto& block = m_profile_blocks[index];
		if (block.tick == 0 || block.tick == UINT64_MAX || block.tick > known) {
			continue;
		}
		stamps.assign(block.used, 0);
		if (block.used >= 2 &&
		    m_graphics.device.getQueryPoolResults(
		        m_profile_pool, index * ProfileQueries(), block.used,
		        stamps.size() * sizeof(uint64_t), stamps.data(), sizeof(uint64_t),
		        vk::QueryResultFlagBits::e64) == vk::Result::eSuccess) {
			for (uint32_t i = 0; i + 1 < block.used && i < block.labels.size(); i++) {
				if (stamps[i + 1] < stamps[i]) {
					continue;
				}
				const auto& label = block.labels[i];
				auto&       total = m_profile_totals[{std::string_view {label.kind}, label.shader,
				                                      label.secondary}];
				total.ns += static_cast<uint64_t>(static_cast<double>(stamps[i + 1] - stamps[i]) *
				                                  period);
				total.count++;
				total.groups += label.groups;
				total.max_groups = std::max(total.max_groups, label.groups);
				total.compute_queue += label.compute_queue ? 1u : 0u;
			}
		}
		block.tick = 0;
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - m_profile_start < std::chrono::seconds(5) || m_profile_totals.empty()) {
		return;
	}
	const double seconds = std::chrono::duration<double>(now - m_profile_start).count();
	m_profile_start      = now;
	std::map<std::string_view, ProfileTotal> by_kind;
	std::vector<std::pair<std::tuple<std::string_view, uint64_t, uint64_t>, ProfileTotal>> sorted(
	    m_profile_totals.begin(), m_profile_totals.end());
	uint64_t all_ns = 0;
	for (const auto& [key, total]: sorted) {
		auto& kind = by_kind[std::get<0>(key)];
		kind.ns += total.ns;
		kind.count += total.count;
		all_ns += total.ns;
	}
	LOGF("GpuProfile: %.1f ms/s attributed over %.1f s\n",
	     static_cast<double>(all_ns) / 1e6 / seconds, seconds);
	for (const auto& [kind, total]: by_kind) {
		LOGF("GpuProfile:   kind %-20.*s %8.2f ms/s %8.0f/s\n", static_cast<int>(kind.size()),
		     kind.data(), static_cast<double>(total.ns) / 1e6 / seconds,
		     static_cast<double>(total.count) / seconds);
	}
	std::sort(sorted.begin(), sorted.end(),
	          [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	for (size_t i = 0; i < std::min<size_t>(sorted.size(), 40); i++) {
		const auto& [key, total] = sorted[i];
		const auto& kind         = std::get<0>(key);
		LOGF("GpuProfile:   %8.2f ms/s %7.0f/s %6.1f us avg %-14.*s shader=0x%016" PRIx64
		     " ps=0x%016" PRIx64 " groups avg %.0f max %" PRIu64 " compute-queue %.0f%%\n",
		     static_cast<double>(total.ns) / 1e6 / seconds,
		     static_cast<double>(total.count) / seconds,
		     static_cast<double>(total.ns) / 1e3 / static_cast<double>(total.count),
		     static_cast<int>(kind.size()), kind.data(), std::get<1>(key), std::get<2>(key),
		     static_cast<double>(total.groups) / static_cast<double>(total.count), total.max_groups,
		     100.0 * static_cast<double>(total.compute_queue) / static_cast<double>(total.count));
	}
	m_profile_totals.clear();
}

namespace {

// KYTY_FRAME_DIFF=<from>-<to> (seconds after start-up): at full speed, logs each frame's work
// count and, against the frame before it, every draw or dispatch (kind, shaders, counts) that
// only one of the two has. Cheap enough to leave timing alone.
struct FrameDiff {
	struct Work {
		const char* kind;
		uint64_t    shader, secondary, a, b;
		auto operator<=>(const Work& other) const {
			return std::tie(shader, secondary, a, b) <=>
			       std::tie(other.shader, other.secondary, other.a, other.b);
		}
		bool operator==(const Work& other) const {
			return shader == other.shader && secondary == other.secondary && a == other.a &&
			       b == other.b;
		}
	};
	double                                from = -1.0, to = -1.0;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
	std::vector<Work>                     current, previous;
	// Every distinct work gets an id; each frame's order is logged as ids (FrameOrder lines).
	std::map<Work, uint32_t> ids;
	uint64_t                              frame = 0;
	std::mutex                            mutex;

	FrameDiff() {
		if (const char* text = std::getenv("KYTY_FRAME_DIFF"); text != nullptr && *text != '\0') {
			char* end = nullptr;
			from      = std::strtod(text, &end);
			to        = *end == '-' ? std::strtod(end + 1, nullptr) : from + 5.0;
		}
	}
	[[nodiscard]] bool Enabled() const { return to > 0.0; }
	[[nodiscard]] bool InWindow() const {
		const double t =
		    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		return t >= from && t <= to;
	}
};

FrameDiff& GetFrameDiff() {
	static FrameDiff diff;
	return diff;
}

} // namespace

bool FrameDiffActive() {
	auto& diff = GetFrameDiff();
	return diff.Enabled() && diff.InWindow();
}

uint64_t FrameDiffFrame() {
	auto&            diff = GetFrameDiff();
	std::scoped_lock lock {diff.mutex};
	return diff.frame + 1;
}

void FrameDiffBoundary() {
	auto& diff = GetFrameDiff();
	if (!diff.Enabled()) {
		return;
	}
	std::scoped_lock lock {diff.mutex};
	diff.frame++;
	if (!diff.InWindow()) {
		diff.current.clear();
		diff.previous.clear();
		return;
	}
	auto sorted = diff.current;
	std::sort(sorted.begin(), sorted.end());
	uint64_t hash = 1469598103934665603ull;
	for (const auto& work: diff.current) {
		for (const auto value: {work.shader, work.secondary, work.a, work.b}) {
			hash = (hash ^ value) * 1099511628211ull;
		}
	}
	const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - diff.start)
	                     .count();
	const double clock_ms = std::chrono::duration<double, std::milli>(
	                            std::chrono::steady_clock::now().time_since_epoch())
	                            .count();
	LOGF("FrameDiff frame=%" PRIu64 " t=%.3f clock_ms=%.1f works=%zu order_hash=%016" PRIx64 "\n",
	     diff.frame, t, clock_ms, diff.current.size(), hash);
	{
		std::string line;
		uint32_t    part = 0;
		for (size_t i = 0; i < diff.current.size(); i++) {
			const auto& work      = diff.current[i];
			const auto [it, made] = diff.ids.try_emplace(work, static_cast<uint32_t>(diff.ids.size()));
			if (made) {
				LOGF("FrameKey %u %s shader=%016" PRIx64 " ps=%016" PRIx64 " a=%" PRIu64
				     " b=%" PRIu64 "\n",
				     it->second, work.kind, work.shader, work.secondary, work.a, work.b);
			}
			line += std::to_string(it->second);
			line += ' ';
			if ((i + 1) % 250 == 0 || i + 1 == diff.current.size()) {
				LOGF("FrameOrder %" PRIu64 " %u: %s\n", diff.frame, part++, line.c_str());
				line.clear();
			}
		}
	}
	if (!diff.previous.empty()) {
		std::vector<FrameDiff::Work> only_now, only_before;
		std::set_difference(sorted.begin(), sorted.end(), diff.previous.begin(),
		                    diff.previous.end(), std::back_inserter(only_now));
		std::set_difference(diff.previous.begin(), diff.previous.end(), sorted.begin(),
		                    sorted.end(), std::back_inserter(only_before));
		size_t logged = 0;
		for (const auto& [list, sign]: {std::pair {&only_now, '+'}, std::pair {&only_before, '-'}}) {
			for (const auto& work: *list) {
				if (logged++ >= 60) {
					break;
				}
				LOGF("FrameDiff   %c %s shader=%016" PRIx64 " ps=%016" PRIx64 " a=%" PRIu64
				     " b=%" PRIu64 "\n",
				     sign, work.kind, work.shader, work.secondary, work.a, work.b);
			}
		}
		LOGF("FrameDiff   (+%zu -%zu vs previous frame)\n", only_now.size(), only_before.size());
	}
	diff.previous = std::move(sorted);
	diff.current.clear();
}

void CommandScheduler::TraceGpuWork(const char* kind, uint64_t shader, uint64_t secondary,
                                    uint64_t a, uint64_t b, uint64_t c) {
	if (auto& diff = GetFrameDiff(); diff.Enabled() && diff.InWindow()) {
		std::scoped_lock lock {diff.mutex};
		diff.current.push_back({kind, shader, secondary, a, b});
	}
	if (WatchAddressTakePending()) {
		// Names the draw or dispatch whose binding wrote the watched range.
		LOGF("AddrWatch: by work %s shader=0x%016" PRIx64 " ps=0x%016" PRIx64 "\n", kind, shader,
		     secondary);
	}
	if (TextureCacheTraceActive()) {
		const auto seq = TextureCacheTraceWork(kind, shader, secondary);
		LOGF("TextureTrace work #%06u %s shader=0x%016" PRIx64 " ps=0x%016" PRIx64 " a=%" PRIu64
		     " b=%" PRIu64 " c=0x%" PRIx64 "\n",
		     seq, kind, shader, secondary, a, b, c);
	}
	ProfileMark(kind, shader, secondary, std::string_view {kind} == "dispatch" ? a * b * c : 0u);
	Context().GetBufferCache().CommitWriteTicks(CurrentTick());
	MarkGpuWork(kind, shader, secondary, a, b, c);
}

static bool GpuMarkersRequested() {
	static const bool requested = [] {
		const char* text = std::getenv("KYTY_GPU_MARKERS");
		return text != nullptr && *text == '1';
	}();
	return requested;
}

void NoteStoredPipeline(vk::Pipeline pipeline) {
	if (GpuMarkersRequested()) g_stored_pipelines.insert(PipelineHandle(pipeline));
}

void NotePipelineMade(vk::Pipeline pipeline, std::string origin) {
	if (!GpuMarkersRequested()) return;
	const auto       now = SteadyMicroseconds();
	std::scoped_lock lock(g_made_mutex);
	g_pipelines_made[PipelineHandle(pipeline)] = {now, std::move(origin)};
}

const void* PipelineFeedback::Chain(const void* next, uint32_t stages) {
	if (!GpuMarkersRequested()) return next;
	m_asked                            = true;
	m_info.pNext                       = next;
	m_info.pPipelineCreationFeedback   = &m_whole;
	m_info.pipelineStageCreationFeedbackCount = stages <= MaxStages ? stages : 0u;
	m_info.pPipelineStageCreationFeedbacks    = m_stages.data();
	return &m_info;
}

std::string PipelineFeedback::Origin() const {
	if (!m_asked) return {};
	const auto name = [](const vk::PipelineCreationFeedback& feedback) {
		using Flag = vk::PipelineCreationFeedbackFlagBits;
		if (!(feedback.flags & Flag::eValid)) return "unknown";
		return feedback.flags & Flag::eApplicationPipelineCacheHit ? "from-cache" : "not-from-cache";
	};
	auto text = fmt::sprintf("%s took=%.2f-ms", name(m_whole),
	                         static_cast<double>(m_whole.duration) / 1'000'000.0);
	for (uint32_t i = 0; i < m_info.pipelineStageCreationFeedbackCount; i++) {
		text += fmt::sprintf("%s%s", i == 0 ? " stages=" : ",", name(m_stages[i]));
	}
	return text;
}

void CommandScheduler::NoteGpuPipeline(vk::Pipeline pipeline, bool joined, bool pushed) {
	if (!GpuMarkersRequested()) return;
	const auto handle        = PipelineHandle(pipeline);
	const auto [found, is_new] = m_gpu_trace_first_use.try_emplace(handle);
	auto& first              = found->second;
	if (is_new) {
		first.record = m_gpu_trace_count.load();
		std::scoped_lock lock(g_made_mutex);
		if (const auto made = g_pipelines_made.find(handle); made != g_pipelines_made.end()) {
			first.made_us = made->second.time_us;
		}
	}
	m_gpu_trace_pipeline = {handle, first.record, joined, pushed,
	                        g_stored_pipelines.contains(handle),
	                        first.made_us >= 0 ? SteadyMicroseconds() - first.made_us : -1};
}

void CommandScheduler::WaitForNewPipeline(vk::Pipeline pipeline, NewPipeline use) {
	static const uint32_t requested = [] {
		const char* text = std::getenv("KYTY_NEW_PIPELINE_WAIT");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 0u;
	}();
	if ((requested & static_cast<uint32_t>(use)) == 0 || !pipeline ||
	    !m_waited_pipelines.insert(PipelineHandle(pipeline)).second) {
		return;
	}
	const auto begin = SteadyMicroseconds();
	Wait(CurrentTick());
	const auto end = SteadyMicroseconds();

	static uint64_t waits     = 0;
	static int64_t  waited_us = 0, longest_us = 0, logged_us = 0;
	waits++;
	waited_us += end - begin;
	longest_us = std::max(longest_us, end - begin);
	if (end - logged_us >= 5'000'000) {
		logged_us = end;
		LOGF("NewPipelineWait: %" PRIu64 " waits so far, %.1f ms together, longest %.1f ms\n",
		     waits, static_cast<double>(waited_us) / 1000.0,
		     static_cast<double>(longest_us) / 1000.0);
	}
}

void CommandScheduler::MarkGpuWork(const char* kind, uint64_t shader, uint64_t secondary,
                                   uint64_t a, uint64_t b, uint64_t c) {
	m_gpu_trace[m_gpu_trace_count % GpuTraceCapacity] =
	    {CurrentTick(), shader, secondary, a, b, c, kind, std::exchange(m_gpu_trace_pipeline, {})};
	++m_gpu_trace_count;

	static const auto write = [this]() -> PFN_vkCmdWriteBufferMarkerAMD {
		if (!GpuMarkersRequested()) return nullptr;
		const auto found =
		    m_graphics.buffer_marker_enabled
		        ? reinterpret_cast<PFN_vkCmdWriteBufferMarkerAMD>(
		              VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(
		                  static_cast<VkDevice>(m_graphics.device), "vkCmdWriteBufferMarkerAMD"))
		        : nullptr;
		LOGF("GpuMarkers: %s\n", found != nullptr ? "on" : "not offered by the driver");
		return found;
	}();
	if (write == nullptr) return;
	if (m_gpu_markers == nullptr) {
		m_gpu_markers = std::make_unique<Buffer>(m_graphics, *this, MemoryUsage::Download, 0,
		                                         vk::BufferUsageFlagBits::eTransferDst, 8u);
		std::memset(m_gpu_markers->Mapped().data(), 0, 8u);
	}
	// Everything recorded before this is finished once the previous record is.
	const auto command = static_cast<VkCommandBuffer>(m_command.Handle());
	const auto buffer  = static_cast<VkBuffer>(m_gpu_markers->Handle());
	const auto count   = static_cast<uint32_t>(m_gpu_trace_count);
	write(command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, buffer, 4u, count - 1u);
	write(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buffer, 0u, count);
}

bool CommandScheduler::IndirectArgsTraceEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_INDIRECT_ARGS_TRACE");
		return text != nullptr && *text == '1';
	}();
	return enabled;
}

void CommandScheduler::TraceIndirectArgs(vk::CommandBuffer command, vk::Buffer source,
                                         uint64_t offset) {
	if (!IndirectArgsTraceEnabled() || m_gpu_trace_count == 0) return;
	if (m_indirect_args_ring == nullptr) {
		m_indirect_args_ring = std::make_unique<Buffer>(
		    m_graphics, *this, MemoryUsage::Download, 0, vk::BufferUsageFlagBits::eTransferDst,
		    uint64_t {GpuTraceCapacity} * 16u);
	}
	const uint64_t slot = ((m_gpu_trace_count - 1) % GpuTraceCapacity) * 16u;
	// Earlier GPU writes of the arguments must be visible to the copy.
	const vk::MemoryBarrier barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                 .dstAccessMask = vk::AccessFlagBits::eTransferRead |
	                                                  vk::AccessFlagBits::eTransferWrite};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlags {}, 1, &barrier,
	                        0, nullptr, 0, nullptr);
	const vk::BufferCopy copy {.srcOffset = offset, .dstOffset = slot, .size = 12u};
	command.copyBuffer(source, m_indirect_args_ring->Handle(), 1, &copy);
	command.fillBuffer(m_indirect_args_ring->Handle(), slot + 12u, 4u, 0x4b595459u);
	const vk::MemoryBarrier done {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                              .dstAccessMask = vk::AccessFlagBits::eMemoryRead};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eAllCommands, vk::DependencyFlags {}, 1, &done,
	                        0, nullptr, 0, nullptr);
}

// Asks the driver why the device was lost (VK_EXT_device_fault), when it offers that.
static void LogDeviceFault(const GraphicContext& graphics) {
	if (!graphics.device_fault_enabled) {
		Log::WriteToConsoleAndLog("DEVICE FAULT: VK_EXT_device_fault not available\n");
		return;
	}
	const auto get = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(
	    VULKAN_HPP_DEFAULT_DISPATCHER.vkGetDeviceProcAddr(static_cast<VkDevice>(graphics.device), "vkGetDeviceFaultInfoEXT"));
	if (get == nullptr) return;
	VkDeviceFaultCountsEXT counts {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
	const auto device = static_cast<VkDevice>(graphics.device);
	if (get(device, &counts, nullptr) != VK_SUCCESS && counts.addressInfoCount == 0) {
		Log::WriteToConsoleAndLog("DEVICE FAULT: vkGetDeviceFaultInfoEXT failed\n");
		return;
	}
	std::vector<VkDeviceFaultAddressInfoEXT> addresses(counts.addressInfoCount);
	std::vector<VkDeviceFaultVendorInfoEXT>  vendor(counts.vendorInfoCount);
	VkDeviceFaultInfoEXT info {.sType = VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
	info.pAddressInfos = addresses.data();
	info.pVendorInfos  = vendor.data();
	counts.vendorBinarySize = 0;
	get(device, &counts, &info);
	Log::WriteToConsoleAndLog(fmt::sprintf("DEVICE FAULT: %s (addresses=%u vendor=%u)\n",
	                                       info.description, counts.addressInfoCount,
	                                       counts.vendorInfoCount));
	static const char* kinds[] = {"none", "read-invalid", "write-invalid", "execute-invalid",
	                              "ip-unknown", "ip-invalid", "ip-valid"};
	for (const auto& a: addresses) {
		const auto mask = a.addressPrecision > 1 ? ~(a.addressPrecision - 1) : ~VkDeviceSize {0};
		Log::WriteToConsoleAndLog(fmt::sprintf(
		    "DEVICE FAULT: %s address=0x%016" PRIx64 " precision=0x%" PRIx64 "\n",
		    a.addressType < 7 ? kinds[a.addressType] : "?", a.reportedAddress & mask,
		    a.addressPrecision));
	}
	for (const auto& v: vendor) {
		Log::WriteToConsoleAndLog(fmt::sprintf("DEVICE FAULT: vendor %s code=0x%" PRIx64
		                                       " data=0x%" PRIx64 "\n",
		                                       v.description, v.vendorFaultCode,
		                                       v.vendorFaultData));
	}
}

void CommandScheduler::DumpGpuWork(uint64_t failed_tick, uint64_t completed_tick) const {
	const uint64_t recorded = m_gpu_trace_count;
	const uint64_t count    = std::min<uint64_t>(recorded, GpuTraceCapacity);
	const uint64_t begin    = recorded - count;
	// Markers hold the low 32 bits of a record count.
	uint32_t reached = 0, finished = 0;
	if (m_gpu_markers != nullptr) {
		m_gpu_markers->Invalidate(0, 8u);
		std::memcpy(&reached, m_gpu_markers->Mapped().data(), 4u);
		std::memcpy(&finished, m_gpu_markers->Mapped().data() + 4u, 4u);
		Log::WriteToConsoleAndLog(fmt::sprintf(
		    "GPU MARKERS: recorded=%" PRIu64 " reached=%u finished=%u\n", recorded, reached,
		    finished));
	}
	uint64_t pending = begin;
	while (pending < recorded &&
	       m_gpu_trace[pending % GpuTraceCapacity].tick <= completed_tick) {
		++pending;
	}
	Log::WriteToConsoleAndLog(fmt::sprintf(
	    "GPU TRACE: failed_tick=%" PRIu64 " last_known_completed=%" PRIu64
	    " retained=%" PRIu64 " pending_records=%" PRIu64 "\n",
	    failed_tick, completed_tick, count, recorded - pending));
	const auto emit = [&](uint64_t i) {
		const auto& e = m_gpu_trace[i % GpuTraceCapacity];
		std::string groups;
		if (m_indirect_args_ring != nullptr && std::strcmp(e.kind, "dispatch-indirect") == 0) {
			const uint64_t offset = (i % GpuTraceCapacity) * 16u;
			m_indirect_args_ring->Invalidate(offset, 16u);
			uint32_t v[4] {};
			std::memcpy(v, m_indirect_args_ring->Mapped().data() + offset, sizeof(v));
			groups = v[3] == 0x4b595459u ? fmt::sprintf(" groups=%ux%ux%u", v[0], v[1], v[2])
			                             : std::string(" groups=(not copied)");
			if ((e.b & 2u) != 0) {
				groups += fmt::sprintf(" guest=%ux%ux%u%s", static_cast<uint32_t>(e.c),
				                       static_cast<uint32_t>(e.c >> 32u),
				                       static_cast<uint32_t>(e.b >> 32u),
				                       (e.b & 1u) != 0 ? " gpu-dirty" : "");
			} else {
				groups += (e.b & 1u) != 0 ? " guest=? gpu-dirty" : " guest=?";
			}
		}
		if (reached != 0) {
			const auto record = static_cast<uint32_t>(i + 1u);
			groups += static_cast<int32_t>(record - finished) <= 0  ? " finished"
			          : static_cast<int32_t>(record - reached) <= 0 ? " RUNNING"
			                                                        : " not reached";
		}
		if (const auto& p = e.pipeline; p.handle != 0) {
			groups += fmt::sprintf(" pipeline=0x%" PRIx64 " %s %s", p.handle,
			                       p.joined ? "joined" : "whole", p.pushed ? "pushed" : "bound");
			groups += p.first_use == i
			              ? std::string(" NEW")
			              : fmt::sprintf(" first-used=%" PRIu64 "-jobs-ago", i - p.first_use);
			if (p.age_us >= 0) {
				groups += fmt::sprintf(" made=%.1f-ms-before", static_cast<double>(p.age_us) / 1000.0);
			}
			if (p.stored) groups += " from-store";
			std::scoped_lock lock(g_made_mutex);
			if (const auto made = g_pipelines_made.find(p.handle);
			    made != g_pipelines_made.end() && !made->second.origin.empty()) {
				groups += " code=" + made->second.origin;
			}
		}
		Log::WriteToConsoleAndLog(fmt::sprintf(
		    "GPU TRACE: tick=%" PRIu64 " %s shader=0x%016" PRIx64
		    " secondary=0x%016" PRIx64 " a=0x%" PRIx64 " b=0x%" PRIx64
		    " c=0x%" PRIx64 "%s\n",
		    e.tick, e.kind, e.shader, e.secondary, e.a, e.b, e.c, groups));
	};
	// Include context immediately before the last observed completion, then the first
	// outstanding commands and the newest commands. Never flood the crash log.
	const uint64_t first = pending - std::min<uint64_t>(pending - begin, 16);
	const uint64_t end = std::min<uint64_t>(recorded, pending + 256);
	for (uint64_t i = first; i < end; ++i) emit(i);
	const uint64_t tail = recorded - std::min<uint64_t>(count, 256);
	if (tail > end) {
		Log::WriteToConsoleAndLog("GPU TRACE: intervening records omitted\n");
	}
	for (uint64_t i = std::max(tail, end); i < recorded; ++i) emit(i);
	Log::WriteToConsoleAndLog("GPU TRACE: end (recorded commands, not proof of execution)\n");
}

void CommandScheduler::ReportDeviceLost(std::string_view error) {
	// Another thread's fatal error must not end the process while the dump is being written.
	static std::recursive_timed_mutex            mutex;
	static bool                                  reported = false;
	std::unique_lock<std::recursive_timed_mutex> lock(mutex, std::chrono::seconds {10});
	if (!lock || reported || error.find("DeviceLost") == std::string_view::npos) return;
	reported = true;
	Log::WriteToConsoleAndLog(fmt::format("GPU LOST: first noticed by: {}\n", error));
	std::scoped_lock schedulers(g_schedulers_mutex);
	for (const auto* scheduler: g_schedulers) {
		scheduler->DumpGpuWork(scheduler->CurrentTick() - 1, scheduler->m_master.KnownGpuTick());
	}
	if (!g_schedulers.empty()) LogDeviceFault(g_schedulers.front()->m_graphics);
}

uint64_t CommandScheduler::Submit(SubmitInfo submit) {
	EXIT_IF(m_command.IsInvalid());

	m_command.EndRendering();
	if (m_gpu_time_pool != nullptr &&
	    m_gpu_time_ticks[m_gpu_time_slot % GpuTimeSlots] == UINT64_MAX) {
		OwnStream().writeTimestamp(vk::PipelineStageFlagBits::eBottomOfPipe, m_gpu_time_pool,
		                           (m_gpu_time_slot % GpuTimeSlots) * 2u + 1u);
	}
	if (MappedGuestBuffers() || ZeroCopyRequested()) {
		// Device writes reach mapped VRAM and imported guest memory only through a host-domain
		// dependency.
		const vk::MemoryBarrier host_barrier {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
		                                      .dstAccessMask = vk::AccessFlagBits::eHostRead};
		OwnStream().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                            vk::PipelineStageFlagBits::eHost, {}, 1, &host_barrier, 0,
		                            nullptr, 0, nullptr);
	}
	ProfileEnd();
	const bool queued = QueuesSubmissions();
	m_command.End(queued);
	const auto buffer   = m_command.m_buffer;
	auto&      graphics = m_graphics;
	EXIT_IF(graphics.queue == nullptr);

	vk::Result result = vk::Result::eSuccess;
	uint64_t   tick;
	if (queued) {
		// The tick is given out here, so everything that waits for it can do so before the driver
		// has the command buffer. Other users of the queue wait for the submission itself first
		// (WaitForQueuedSubmissions).
		tick = m_master.NextTick();
		submit.AddSignal(m_master.Handle(), tick);
		graphics.submissions_queued.fetch_add(1, std::memory_order_release);
		auto* const recorder = m_command.Recorder();
		recorder->Push([this, recorder, buffer, submit, tick](vk::CommandBuffer /*target*/) {
			const auto start = std::chrono::steady_clock::now();
			vk::Result submitted;
			{
				Common::LockGuard lock(m_graphics.queue_mutex);
				submitted = SubmitToQueue(buffer, submit);
			}
			if (submitted != vk::Result::eSuccess) {
				EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(submitted).c_str(),
				     tick);
			}
			m_graphics.submissions_done.fetch_add(1, std::memory_order_release);
			recorder->NoteSubmission(static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(
			        std::chrono::steady_clock::now() - start)
			        .count()));
		});
		recorder->Publish();
	} else {
		graphics.WaitForQueuedSubmissions();
		Common::LockGuard lock(graphics.queue_mutex);
		tick = m_master.NextTick();
		submit.AddSignal(m_master.Handle(), tick);
		result = SubmitToQueue(buffer, submit);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::QueueSubmits);
	GpuTimeEnd(tick);
	ProfileSubmitted(tick);
	GpuTimeCollect();

	if (result != vk::Result::eSuccess) {
		EXIT("vkQueueSubmit failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}

	m_command.m_buffer = nullptr;
	return tick;
}

bool CommandScheduler::QueuesSubmissions() const {
	return m_rendering_thread && m_command.Recorder() != nullptr &&
	       DrawFeatures::On(DrawFeatures::SubmitThread);
}

vk::Result CommandScheduler::SubmitToQueue(vk::CommandBuffer buffer, const SubmitInfo& submit) const {
	vk::TimelineSemaphoreSubmitInfo timeline_info {};
	timeline_info.waitSemaphoreValueCount   = submit.num_wait_semaphores;
	timeline_info.pWaitSemaphoreValues      = submit.wait_ticks.data();
	timeline_info.signalSemaphoreValueCount = submit.num_signal_semaphores;
	timeline_info.pSignalSemaphoreValues    = submit.signal_ticks.data();

	vk::SubmitInfo submit_info {};
	submit_info.pNext                = &timeline_info;
	submit_info.waitSemaphoreCount   = submit.num_wait_semaphores;
	submit_info.pWaitSemaphores      = submit.wait_semaphores.data();
	submit_info.pWaitDstStageMask    = submit.wait_stages.data();
	submit_info.commandBufferCount   = 1;
	submit_info.pCommandBuffers      = &buffer;
	submit_info.signalSemaphoreCount = submit.num_signal_semaphores;
	submit_info.pSignalSemaphores    = submit.signal_semaphores.data();

	return m_graphics.queue.submit(1, &submit_info, nullptr);
}

void CommandScheduler::BeginNext() {
	CheckActive();
	BeginCommand();
}

} // namespace Libs::Graphics
