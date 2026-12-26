#include "graphics/host_gpu/renderer/guestSync.h"
#include "common/busyThreadSampler.h"
#include "common/hostProfile.h"
#include "common/liveSwitches.h"
#include "common/threadSampler.h"
#include "common/threadUsage.h"
#include "common/writeWatch.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/guest_gpu/graphicsRun.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/stringUtils.h"
#include "common/threads.h"
#include "graphics/guest_gpu/command_processor/commandProcessor.h"
#include "graphics/guest_gpu/command_processor/pm4Dispatch.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/guest_gpu/pm4.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/pipeline/srtAhead.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/sync.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/presentation/window.h"
#include "graphics/shader/shader.h"
#include "kernel/memory.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <memory>
#include <mutex>
#include <semaphore>
#include <span>
#include <thread>
#include <chrono>
#include <vector>

namespace Libs::Graphics {

static thread_local Pm4Execution* g_current_execution = nullptr;
static thread_local GuestGpu*     g_gpu_state         = nullptr;

GuestGpu::GuestGpu(RenderContext& renderer): m_renderer(renderer) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	m_gfx_cp = std::make_unique<CommandProcessor>(renderer, 0);
	m_thread = std::jthread(ThreadRun, this);
}

GuestGpu::~GuestGpu() {
	Shutdown();
}

void GuestGpu::Shutdown() {
	std::lock_guard shutdown_lock(m_shutdown_mutex);
	if (m_shutdown_complete) {
		return;
	}
	{
		Common::LockGuard lock(m_queue_mutex);
		m_accepting = false;
		m_stopping  = true;
		m_work_available.SignalAll();
	}
	if (m_thread.joinable()) {
		m_thread.join();
	}
	SrtAhead::Stop(); // Its threads read guest memory.
	m_shutdown_complete = true;
}

bool GuestGpu::IsStopping() {
	Common::LockGuard lock(m_queue_mutex);
	return m_stopping;
}

void GuestGpu::SendCommand(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	m_commands.push_back(std::move(command));
	m_pending_commands.fetch_add(1, std::memory_order_release);
	m_work_available.Signal();
}

void GuestGpu::ProcessCommands() {
	while (m_pending_commands.load(std::memory_order_acquire) != 0) {
		Common::UniqueFunction<void> command;
		{
			Common::LockGuard lock(m_queue_mutex);
			EXIT_IF(m_commands.empty());
			command = std::move(m_commands.front());
			m_commands.pop_front();
			EXIT_IF(m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
		}
		command();
	}
}

void GuestGpu::SendCommandSync(Common::UniqueFunction<void>&& command) {
	EXIT_IF(!command);
	if (IsGpuThread()) {
		command();
		return;
	}
	const Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GuestSyncs,
	                                               Common::DebugCounters::Counter::GuestSyncNs);
	std::binary_semaphore done {0};
	SendCommand([operation = std::move(command), &done]() mutable {
		operation();
		done.release();
	});
	done.acquire();
}

void GuestGpu::Submit(std::span<const uint32_t> commands) {
	if (commands.empty()) {
		return;
	}
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 0;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitCompute(uint32_t queue, std::span<const uint32_t> commands) {
	EXIT_IF(commands.empty());

	EXIT_NOT_IMPLEMENTED(queue < ComputeQueueBase || queue >= ComputeQueueBase + ComputeQueueCount);

	const auto compute_queue = queue - ComputeQueueBase;
	Submission submission;
	submission.type     = SubmissionType::Commands;
	submission.queue_id = 1 + compute_queue;
	submission.commands = commands;
	Enqueue(std::move(submission));
}

void GuestGpu::SubmitFlipPreparation(uint64_t request_id) {
	Submission submission;
	submission.type            = SubmissionType::FlipPreparation;
	submission.queue_id        = 0;
	submission.flip_request_id = request_id;
	Enqueue(std::move(submission));
}

void GuestGpu::SuspendPoint() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	// Do not hold a queue lock while waiting: asynchronous work may be needed to
	// process the preceding graphics frame. The first point returns immediately.
	m_suspend_point_ready.acquire();
	Submission submission;
	submission.type = SubmissionType::SuspendPoint;
	Enqueue(std::move(submission));
	m_done_num++;
}

int GuestGpu::GetFrameNum() const {
	return m_done_num;
}

CommandProcessor& GuestGpu::GetProcessor(uint32_t queue_id) {
	if (queue_id == 0) {
		return *m_gfx_cp;
	}
	auto& processor = m_compute_cp[queue_id - 1];
	if (processor == nullptr) {
		processor = std::make_unique<CommandProcessor>(m_renderer, ComputeQueueBase + queue_id - 1);
	}
	return *processor;
}

void CommandProcessor::Reset() {
	m_sh_ctx.Reset();
	m_ucfg.Reset();
	m_ctx.Reset();
	m_saved_ctx.reset();
	m_index_type_and_size              = 0;
	m_index_buffer_size                = 0;
	m_index_base_addr                  = 0;
	m_num_instances                    = 1;
	m_num_instances_addr               = 0;
	m_predicate_skip                   = false;
	m_draw_indirect_args_base_addr     = 0;
	m_dispatch_indirect_args_base_addr = 0;
}

// Pops a pushed context, then resets the register state the operation bits name.
void CommandProcessor::ResetQueue(uint32_t op) {
	if ((op & Pm4::ResetQueueOp::PopContext) != 0 && m_saved_ctx.has_value()) {
		ApplyContextStateOperation(ContextStateOperation::Pop);
	}
	if ((op & Pm4::ResetQueueOp::CxState) != 0) {
		m_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::ShState) != 0) {
		m_sh_ctx.Reset();
	}
	if ((op & Pm4::ResetQueueOp::UcState) != 0) {
		m_ucfg.Reset();
	}
}

void CommandProcessor::ApplyContextStateOperation(ContextStateOperation operation) {
	switch (operation) {
		case ContextStateOperation::Clear: m_ctx.Reset(); break;
		case ContextStateOperation::Push:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			break;
		case ContextStateOperation::Pop:
			EXIT_IF(!m_saved_ctx.has_value());
			m_ctx = *m_saved_ctx;
			m_saved_ctx.reset();
			break;
		case ContextStateOperation::PushClear:
			EXIT_IF(m_saved_ctx.has_value());
			m_saved_ctx.emplace(m_ctx);
			m_ctx.Reset();
			break;
	}
}

void CommandProcessor::BufferInit() {
	m_draws = 0;
	GetScheduler().Begin(m_ctx, m_ucfg, m_sh_ctx);
}

void CommandProcessor::BufferFlush() {
	m_renderer.GetBufferCache().StartPredictedReadbacks();
	// The occlusion counters reach a guest that polls them without waiting for a later fence.
	if (OcclusionQueries::DeferEnabled()) {
		// Before the submission their operation waits for.
		PublishOcclusion();
		GetScheduler().Flush();
		return;
	}
	GetScheduler().Flush();
	PublishOcclusion();
}

namespace {
// KYTY_OCCLUSION_DEFER, every five seconds: what was left to the priority thread, and what made
// the GPU thread wait for it after all.
struct DeferStats {
	static constexpr size_t Reasons = static_cast<size_t>(CommandProcessor::GuestAccess::Count);

	uint64_t                              dumps = 0, labels = 0, batches = 0, flushes = 0;
	uint64_t                              direct = 0, patched = 0, most_left = 0;
	std::array<uint64_t, Reasons>         waits {};
	std::array<uint64_t, Reasons>         wait_ns {};
	uint64_t                              passed = 0, resets = 0;
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();

	void Log() {
		const auto   now     = std::chrono::steady_clock::now();
		const double seconds = std::chrono::duration<double>(now - last).count();
		if (seconds < 5.0) {
			return;
		}
		static constexpr std::array<const char*, Reasons> names {
		    "wait-memory", "write-data", "dma", "predication",
		    "condition",   "semaphore",  "gds", "gpu-bytes"};
		std::string text;
		for (size_t i = 0; i < Reasons; i++) {
			if (waits[i] != 0) {
				text += fmt::format(" {} {:.0f}/s {:.1f} ms/s", names[i],
				                    static_cast<double>(waits[i]) / seconds,
				                    static_cast<double>(wait_ns[i]) / 1e6 / seconds);
			}
		}
		const auto rate = [seconds](uint64_t count) { return static_cast<double>(count) / seconds; };
		LOGF("OcclusionDefer: dumps %.0f/s, labels %.0f/s in %.0f batches/s, most left %" PRIu64
		     ", early submits %.0f/s, patched %.0f/s, written at once %.0f/s | waited for:%s\n",
		     rate(dumps), rate(labels), rate(batches), most_left, rate(flushes), rate(patched),
		     rate(direct), text.empty() ? " nothing" : text.c_str());
		LOGF("LabelPass: waits passed on a queued label %.0f/s, label resets queued %.0f/s, buffer "
		     "reads over counters still queued %.0f/s\n",
		     rate(passed), rate(resets), rate(std::exchange(g_queued_counter_reads, 0)));
		*this = {};
	}
};
DeferStats g_defer_stats; // GPU thread.

// KYTY_LABEL_PASS=1, with KYTY_OCCLUSION_DEFER: a WAIT_REG_MEM on a label that this command
// processor already queued goes on when the queued value satisfies it. The work before the label
// is ahead of all later work on the host queue, and the wait's guest barrier orders the two, so
// only the guest's own reads need the store itself. A small WRITE_DATA over a queued label, which
// readies it for its next use, is queued behind it. Off by default; follows the switches file.
bool LabelPassEnabled() {
	static thread_local LiveSwitches::Flag enabled("KYTY_LABEL_PASS");
	return enabled.Value();
}

// The first waits per label, to name what the game waits for.
void LogLabelWait(uint64_t vaddr, uint32_t func, uint64_t ref, uint64_t mask, bool known,
                  uint64_t queued, bool passed, uint64_t batches) {
	static std::array<uint32_t, 2> logged {}; // GPU thread.
	if (auto& count = logged[passed ? 1 : 0]; count < 128) {
		count++;
		LOGF("LabelWait: 0x%010" PRIx64 " func %u ref 0x%" PRIx64 " mask 0x%" PRIx64
		     " queued %s 0x%" PRIx64 ", %s, batches left %" PRIu64 "\n",
		     vaddr, func, ref, mask, known ? "label" : "other", queued,
		     passed ? "passed" : "waited", batches);
	}
}
} // namespace

void CommandProcessor::PublishOcclusion() {
	if (OcclusionQueries::DeferEnabled()) {
		(void)DeferGuestWrites(nullptr);
	} else {
		m_renderer.GetOcclusionQueries().Publish();
	}
}

bool CommandProcessor::DeferGuestWrites(const GuestLabel* label) {
	auto& queries = m_renderer.GetOcclusionQueries();
	auto& writes  = queries.Writes();
	auto& buffers = m_renderer.GetBufferCache();
	ApplyGuestWrites();
	if (!queries.HasDumps() && (label == nullptr || !writes.Outstanding())) {
		return label == nullptr;
	}

	// The priority thread stores through the writable alias, which takes no faults. The alias
	// stays while the range is mapped, and an unmap waits for the operation.
	const auto alias = [&](uint64_t vaddr, uint64_t size) -> uint64_t {
		if (!m_renderer.IsMapped(vaddr, size)) {
			return 0;
		}
		// Bytes a readback copy is still to deliver would land over the store.
		buffers.SettleCopies(vaddr, size);
		return buffers.HasGpuDirtyBytes(vaddr, size)
		           ? 0
		           : LibKernel::Memory::ContiguousBackingAlias(vaddr, size);
	};
	const uint64_t label_target = label != nullptr ? alias(label->address, label->size) : 0;
	bool           deferrable   = label == nullptr || label_target != 0;
	for (auto& dump: queries.Dumps()) {
		dump.target = alias(dump.address, dump.Size());
		deferrable &= dump.target != 0;
	}
	if (!deferrable) {
		// Through the guest mapping, whose faults fetch the GPU's bytes first; in order.
		g_defer_stats.direct++;
		WaitGuestWrites(GuestAccess::GpuBytes);
		if (queries.HasDumps()) {
			for (auto& dump: queries.Dumps()) {
				dump.target = dump.address;
			}
			queries.Publish();
			buffers.AdvanceGuestEpoch();
		}
		return label == nullptr;
	}

	auto                                    dumps = queries.TakeDumps();
	std::vector<DeferredGuestWrites::Write> batch;
	batch.reserve(dumps.size() + 1);
	for (const auto& dump: dumps) {
		batch.push_back({.address = dump.address, .size = dump.Size()});
	}
	if (label != nullptr) {
		batch.push_back({label->address, label->size, label->value, true});
	}
	auto&      scheduler = GetScheduler();
	const auto number    = writes.Issue(batch, scheduler.CurrentTick());
	std::vector<GuestRange> touched;
	touched.reserve(batch.size());
	for (const auto& write: batch) {
		touched.push_back({write.address, write.size});
	}
	auto&      stats     = g_defer_stats;
	stats.batches++;
	stats.dumps += dumps.size();
	stats.labels += label != nullptr ? 1u : 0u;
	stats.most_left = std::max(stats.most_left, writes.BatchesLeft());
	scheduler.DeferPriorityOperation(
	    [&queries, dumps = std::move(dumps), number, label_target,
	     label = label != nullptr ? *label : GuestLabel {}] {
		    const auto note = [&] {
			    for (const auto& dump: dumps) {
				    Common::WriteWatch::Note(dump.address, dump.Size());
			    }
			    if (label_target != 0) {
				    Common::WriteWatch::Note(label.address, label.size);
			    }
		    };
		    note();
		    queries.WriteDumps(dumps);
		    // The label last: the guest reads the counters once it sees it.
		    std::atomic_thread_fence(std::memory_order_release);
		    if (label_target != 0) {
			    if (label.size == sizeof(uint32_t)) {
				    *reinterpret_cast<volatile uint32_t*>(label_target) =
				        static_cast<uint32_t>(label.value);
			    } else {
				    *reinterpret_cast<volatile uint64_t*>(label_target) = label.value;
			    }
		    }
		    note();
		    queries.Writes().Complete(number);
	    },
	    GuestTouch::Only(std::move(touched)));

	// The waits used to submit the work before each label. Within a long command list, submit when
	// the host GPU has run out, or it idles until the list ends and the labels come late.
	if (label != nullptr) {
		static std::chrono::steady_clock::time_point last_submit;
		const auto                                   now = std::chrono::steady_clock::now();
		if (now - last_submit >= std::chrono::milliseconds(1) &&
		    scheduler.IsFree(scheduler.CurrentTick() - 1)) {
			last_submit = now;
			stats.flushes++;
			scheduler.Flush();
		}
	}
	stats.Log();
	return true;
}

void CommandProcessor::WaitGuestWrites(GuestAccess access) {
	auto& writes = m_renderer.GetOcclusionQueries().Writes();
	if (writes.Outstanding()) {
		KYTY_HOST_SCOPE("occlusion.settle");
		const auto start = std::chrono::steady_clock::now();
		if (writes.Tick() == GetScheduler().CurrentTick()) {
			GetScheduler().Flush();
		}
		writes.Wait();
		const auto reason = static_cast<size_t>(access);
		g_defer_stats.waits[reason]++;
		g_defer_stats.wait_ns[reason] += static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
		                                                         start)
		        .count());
	}
	ApplyGuestWrites();
}

// Only this thread uploads guest memory, so the caches learn of the stores here, after them: what
// a write through the guest mapping would have told them by its fault.
void CommandProcessor::ApplyGuestWrites() {
	auto& writes = m_renderer.GetOcclusionQueries().Writes();
	if (writes.Empty()) {
		return;
	}
	auto& buffers  = m_renderer.GetBufferCache();
	bool  counters = false;
	writes.Apply([&](const DeferredGuestWrites::Write& write) {
		if (!m_renderer.IsMapped(write.address, write.size)) {
			return;
		}
		if (!buffers.IsRegionGpuModified(write.address, write.size)) {
			(void)m_renderer.InvalidateMemory(write.address, write.size);
		} else if (!write.label && !buffers.HasGpuDirtyBytes(write.address, write.size)) {
			g_defer_stats.patched++;
			buffers.PatchGpuPage(write.address, write.size);
		}
		buffers.NoteCommandWrite(write.address, write.size, write.label ? &write.value : nullptr);
		counters |= !write.label;
	});
	if (counters) {
		buffers.AdvanceGuestEpoch();
	}
}

void CommandProcessor::SyncGuestWrites(uint64_t vaddr, uint64_t size, GuestAccess access) {
	if (!OcclusionQueries::DeferEnabled()) {
		return;
	}
	auto& queries = m_renderer.GetOcclusionQueries();
	auto& writes  = queries.Writes();
	if (writes.Empty() && !queries.HasDumps()) {
		return;
	}
	ApplyGuestWrites();
	if (std::ranges::any_of(queries.Dumps(), [&](const auto& dump) {
		    return dump.address < vaddr + size && vaddr < dump.address + dump.Size();
	    })) {
		(void)DeferGuestWrites(nullptr);
	}
	if (writes.Overlaps(vaddr, size)) {
		WaitGuestWrites(access);
	}
}

void CommandProcessor::BufferWait() {
	BufferInit();
	GetScheduler().Finish();
}

void CommandProcessor::WaitForRewind(bool valid) {
	if (!valid) {
		SuspendPm4();
	}
}

bool TestWaitRegMemValue(uint64_t value, uint64_t ref, uint64_t mask, uint32_t func) {
	switch (func) {
		case 0: return true;
		case 1: return (value & mask) < ref;
		case 2: return (value & mask) <= ref;
		case 3: return (value & mask) == ref;
		case 4: return (value & mask) != ref;
		case 5: return (value & mask) >= ref;
		case 6: return (value & mask) > ref;
		default: EXIT("unknown wait compare function: %" PRIu32 "\n", func);
	}

	return false;
}

template <typename T>
void CommandProcessor::WaitRegMem(uint32_t func, const T* addr, T ref, T mask, uint32_t wait_op) {
	EXIT_IF(addr == nullptr);
	if ((wait_op & ~1u) != 0) {
		EXIT("unsupported wait_reg_mem operation: 0x%08" PRIx32 "\n", wait_op);
	}

	const auto vaddr = reinterpret_cast<uint64_t>(addr);
	if (OcclusionQueries::DeferEnabled()) {
		ApplyGuestWrites();
		auto& queries = m_renderer.GetOcclusionQueries();
		auto& writes  = queries.Writes();
		if (writes.Overlaps(vaddr, sizeof(T))) {
			// Dumps not queued yet would come after the label.
			const bool dumped = std::ranges::any_of(queries.Dumps(), [&](const auto& dump) {
				return dump.address < vaddr + sizeof(T) && vaddr < dump.address + dump.Size();
			});
			uint64_t   queued = 0;
			const bool known  = !dumped && writes.NewestLabel(vaddr, sizeof(T), &queued);
			const bool pass   = known && LabelPassEnabled() &&
			                    TestWaitRegMemValue(queued, ref, mask, func);
			LogLabelWait(vaddr, func, ref, mask, known, queued, pass, writes.BatchesLeft());
			if (pass) {
				g_defer_stats.passed++;
				return;
			}
		}
	}
	SyncGuestWrites(vaddr, sizeof(T), GuestAccess::WaitMemory);
	const T value = *addr;
	if (!TestWaitRegMemValue(value, ref, mask, func)) {
		SuspendPm4();
		return;
	}
	// Only a value the CPU stored can order CPU writes made since the last synchronization.
	m_renderer.GetBufferCache().NotePassedWait(reinterpret_cast<uint64_t>(addr),
	                                           static_cast<uint32_t>(value));
}

template void CommandProcessor::WaitRegMem<uint32_t>(uint32_t, const uint32_t*, uint32_t, uint32_t,
                                                     uint32_t);
template void CommandProcessor::WaitRegMem<uint64_t>(uint32_t, const uint64_t*, uint64_t, uint64_t,
                                                     uint32_t);

void CommandProcessor::MemSemaphore(uint64_t* counter, bool signal, bool write) {
	SyncGuestWrites(reinterpret_cast<uint64_t>(counter), sizeof(*counter), GuestAccess::Semaphore);
	if (signal) {
		*counter = write ? 1u : *counter + 1u;
	} else if (*counter == 0) {
		SuspendPm4();
	} else {
		(*counter)--;
	}
}

void CommandProcessor::WriteData(uint64_t dst, const uint32_t* src, uint32_t dw_num,
                                 uint32_t write_control) {
	const uint32_t dst_sel = ((write_control >> 30u) & 0x1u) | ((write_control >> 7u) & 0x1eu);
	const bool     write_one_address = ((write_control >> 16u) & 0x1u) != 0;

	switch (dst_sel) {
		case 0:
		case 2:
		case 4:
		case 5:
		case 6: break;
		default: EXIT("unsupported writeData destination selector 0x%02" PRIx32 "\n", dst_sel);
	}

	// A GDS destination is a 16-bit DWORD offset.
	if (dst_sel == 6) {
		for (uint32_t i = 0; i < dw_num; i++, dst += !write_one_address) {
			m_renderer.GetBufferCache().FillBuffer((dst & 0xffffu) * 4u, 4u, src[i], true);
		}
		return;
	}

	const auto write_size = uint64_t {dw_num} * sizeof(uint32_t);
	if (!write_one_address && (write_size == 4 || write_size == 8) && dst % write_size == 0 &&
	    OcclusionQueries::DeferEnabled() && LabelPassEnabled()) {
		ApplyGuestWrites();
		uint64_t queued = 0;
		if (m_renderer.GetOcclusionQueries().Writes().NewestLabel(dst, write_size, &queued)) {
			GuestLabel label {.address = dst, .size = write_size};
			std::memcpy(&label.value, src, write_size);
			if (DeferGuestWrites(&label)) {
				g_defer_stats.resets++;
				return;
			}
		}
	}
	SyncGuestWrites(dst, write_one_address ? sizeof(uint32_t) : uint64_t {dw_num} * sizeof(uint32_t),
	                GuestAccess::WriteData);
	WatchAddressLog("cp-write-data", dst, uint64_t {dw_num} * 4u, src[0]);
	// Completion labels can be reused immediately; memcpy may write a destination twice.
	auto* output = reinterpret_cast<volatile uint32_t*>(dst);
	for (uint32_t i = 0; i < dw_num; i++) {
		*output = src[i];
		output += !write_one_address;
	}
	m_renderer.GetBufferCache().NoteCommandWrite(
	    dst, write_one_address ? sizeof(uint32_t) : uint64_t {dw_num} * sizeof(uint32_t),
	    write_one_address ? &src[dw_num - 1u] : src);
}

void CommandProcessor::WriteReferenceClock(uint64_t dst_address, uint32_t num_bytes) {
	if (dst_address == 0 || (num_bytes != sizeof(uint32_t) && num_bytes != sizeof(uint64_t)) ||
	    (dst_address & (num_bytes - 1u)) != 0) {
		EXIT("invalid reference-clock copy, dst=0x%016" PRIx64 " size=%u\n", dst_address,
		     num_bytes);
	}
	SyncGuestWrites(dst_address, num_bytes, GuestAccess::WriteData);
	const auto value = Sync::ReadReferenceClock();
	std::memcpy(reinterpret_cast<void*>(dst_address), &value, num_bytes);
	static std::atomic<uint32_t> clock_log_count {0};
	if (clock_log_count.fetch_add(1) < 64) {
		LOGF("\t copy_data reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64
		     " size=%u\n",
		     dst_address, value, num_bytes);
	}
}

void CommandProcessor::GetLodStats(volatile uint32_t* dst, uint32_t size, bool reset) {
	auto& counters = m_renderer.GetRenderExecutor().m_mip_stats;
	// Each of up to 256 2-dword slots after the 16-dword header holds the clamped sample count
	// (dword 0 bits 0-23), the slot id (bits 24-31), the unclamped sample count (dword 1 bits 0-23)
	// and the finest mip sampled (bits 24-27, 15 for none). A non-zero header dword 0 then marks
	// the report complete.
	if (dst != nullptr && size >= 64) {
		const auto slots = std::min((size - 64) / 8, 256u);
		for (uint32_t slot = 0; slot < slots; slot++) {
			const auto& counter = counters[slot];
			dst[16 + slot * 2]  = (slot << 24u) | uint32_t {counter.clamped};
			dst[16 + slot * 2 + 1] =
			    (uint32_t {counter.finest_level} << 24u) | uint32_t {counter.unclamped};
		}
		dst[0] = 1;
	}
	if (reset) {
		counters = {};
	}
}

void CommandProcessor::DmaData(uint8_t dst_sel, uint64_t dst_address_or_offset, uint8_t src_sel,
                               uint64_t src_address_or_offset_or_immediate, uint32_t num_bytes) {
	if (num_bytes == 0) {
		return;
	}
	auto decode_gds = [](uint8_t selector, bool& is_gds) {
		switch (selector) {
			case 0:
			case 3: is_gds = false; return true;
			case 1: is_gds = true; return true;
			default: return false;
		}
	};
	if (dst_sel == 2) {
		// kNowhere discards the GL2 prefetch destination without a guest-visible write.
		if (src_sel != 3) {
			EXIT("unsupported dmaData nowhere source selector 0x%02" PRIx8 "\n", src_sel);
		}
		return;
	}
	bool dst_gds = false;
	if (!decode_gds(dst_sel, dst_gds)) {
		EXIT("unsupported dmaData destination selector 0x%02" PRIx8 "\n", dst_sel);
	}
	if (!dst_gds) {
		SyncGuestWrites(dst_address_or_offset, num_bytes, GuestAccess::Dma);
	}
	auto& buffer_cache = m_renderer.GetBufferCache();
	if (src_sel == 2) {
		buffer_cache.FillBuffer(
		    dst_address_or_offset, num_bytes,
		    static_cast<uint32_t>(src_address_or_offset_or_immediate & 0xffffffffu), dst_gds);
		return;
	}
	bool src_gds = false;
	if (!decode_gds(src_sel, src_gds)) {
		EXIT("unsupported dmaData source selector 0x%02" PRIx8 "\n", src_sel);
	}
	if (src_gds && dst_gds) {
		EXIT("unsupported dmaData GDS-to-GDS copy\n");
	}
	if (!src_gds) {
		SyncGuestWrites(src_address_or_offset_or_immediate, num_bytes, GuestAccess::Dma);
	}
	buffer_cache.CopyBuffer(dst_address_or_offset, src_address_or_offset_or_immediate, num_bytes,
	                        dst_gds, src_gds);
}

namespace {
// KYTY_COMPUTE_FIRST=1: run ready compute-queue submissions before graphics ones, so draws are
// recorded after the async compute work submitted for them.
bool ComputeFirst() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COMPUTE_FIRST");
		return text != nullptr && *text == '1';
	}();
	return enabled;
}

bool QueueStatsEveryFlip() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_QUEUE_STATS");
		return text != nullptr && *text == '1';
	}();
	return enabled;
}

// Per-frame queue counts, touched only by the GPU thread.
struct QueueStats {
	uint64_t gfx              = 0; // graphics submissions taken
	uint64_t compute          = 0; // compute submissions taken
	uint64_t compute_suspend  = 0; // compute submissions that stopped on a wait
	uint64_t gfx_over_compute = 0; // graphics taken while a compute submission was ready
	uint32_t queues           = 0; // bit per compute queue used
	uint64_t flips            = 0;
};
QueueStats g_queue_frame;
QueueStats g_queue_total;

void NoteQueueFlip() {
	auto& f = g_queue_frame;
	auto& t = g_queue_total;
	t.gfx += f.gfx;
	t.compute += f.compute;
	t.compute_suspend += f.compute_suspend;
	t.gfx_over_compute += f.gfx_over_compute;
	t.queues |= f.queues;
	t.flips++;
	if (QueueStatsEveryFlip() || FrameDiffActive()) {
		LOGF("QueueStat frame=%" PRIu64 " gfx=%" PRIu64 " compute=%" PRIu64 " suspended=%" PRIu64
		     " gfx_over_compute=%" PRIu64 " queues=0x%x\n",
		     FrameDiffFrame(), f.gfx, f.compute, f.compute_suspend, f.gfx_over_compute, f.queues);
	}
	if (t.flips % 600 == 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "QueueStat total flips={} gfx={} compute={} suspended={} gfx_over_compute={} "
		    "queues=0x{:x} compute_first={}\n",
		    t.flips, t.gfx, t.compute, t.compute_suspend, t.gfx_over_compute, t.queues,
		    ComputeFirst() ? 1 : 0));
	}
	f = QueueStats {};
}
} // namespace

namespace {
std::atomic<uint64_t> g_enqueue_seq {0};
std::atomic<uint64_t> g_processing_seq {0};
std::atomic<uint64_t> g_enqueued_flips {0};
std::atomic<uint64_t> g_completed_seq {0};
// Bumped whenever the command processor finds no submission it can run (all wait on something).
std::atomic<uint64_t> g_stall_epoch {0};
// KYTY_SYNC_SUBMIT=1: a guest thread that hands commands to the GPU waits until the command
// processor has taken them (or it stalls, or 100 ms pass, for work that waits on the CPU), so CPU reads made
// after a submission see its GPU writes. A/B test for CPU-ahead-of-GPU timing; slow.
bool SyncSubmit() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SYNC_SUBMIT");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
void WaitSubmissionTaken(uint64_t seq, uint64_t epoch) {
	if (!SyncSubmit() || GuestGpu::IsGpuThread() || CommandScheduler::InDeferredOperation()) return;
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
	while (g_completed_seq.load(std::memory_order_acquire) < seq) {
		if (g_stall_epoch.load(std::memory_order_acquire) != epoch) return;
		if (std::chrono::steady_clock::now() > deadline) {
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1) < 50u) {
				LOGF("SyncSubmit: submission %" PRIu64 " not taken after 100 ms (taken %" PRIu64 ")\n",
				     seq, g_completed_seq.load());
			}
			return;
		}
		std::this_thread::yield();
	}
}
// KYTY_LATE_WRITE=1 also logs `QueueLag:` when a flip is processed while a compute queue still
// holds a submission handed over two or more flips earlier (first 500).
bool QueueLagEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_LATE_WRITE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
} // namespace

uint64_t GuestGpu::EnqueuedSequence() noexcept {
	return g_enqueue_seq.load(std::memory_order_acquire);
}

uint64_t GuestGpu::ProcessingSequence() noexcept {
	return g_processing_seq.load(std::memory_order_acquire);
}

void GuestGpu::Enqueue(Submission submission) {
	uint64_t seq   = 0;
	uint64_t epoch = 0;
	{
	Common::LockGuard lock(m_queue_mutex);
	EXIT_IF(!m_accepting);
	submission.enqueue_seq = g_enqueue_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
	if (submission.type == SubmissionType::FlipPreparation) {
		g_enqueued_flips.fetch_add(1, std::memory_order_acq_rel);
	}
	submission.enqueue_flip = g_enqueued_flips.load(std::memory_order_acquire);
	seq   = submission.enqueue_seq;
	epoch = g_stall_epoch.load(std::memory_order_acquire);
	SrtAhead::Enqueued(seq, submission.queue_id,
	                   submission.type == SubmissionType::Commands ? submission.commands
	                                                               : std::span<const uint32_t> {},
	                   submission.type == SubmissionType::SuspendPoint);
	m_queues[submission.queue_id].push_back(std::move(submission));
	m_submission_count++;
	m_work_available.Signal();
	}
	WaitSubmissionTaken(seq, epoch);
}

void GuestGpu::WaitForIdle() {
	EXIT_IF(IsGpuThread() || CommandScheduler::InDeferredOperation());
	Common::LockGuard lock(m_queue_mutex);
	while (m_processing || !m_commands.empty() || m_submission_count != 0) {
		m_idle.Wait(&m_queue_mutex);
	}
}

void GuestGpu::ThreadRun(void* data) {
	auto* gpu = static_cast<GuestGpu*>(data);
	EXIT_IF(gpu == nullptr);
	KYTY_PROFILER_THREAD("Thread_Gpu");
	Common::ThreadSampler::StartForCurrentThread("gpu");
	Common::BusyThreadSampler::Start();
	Common::ThreadUsage::NameCurrentThread("kyty-gpu");
	g_gpu_state = gpu;
	if (const auto processor = Common::Thread::ReserveCoreForCurrentThread(); processor >= 0) {
		Log::WriteToConsoleAndLog(fmt::format(
		    "GPU: command processor assigned to the core of logical processor {}.\n", processor));
	}

	for (;;) {
		Submission                   submission;
		Common::UniqueFunction<void> command;
		bool                         should_stop = false;
		{
			Common::LockGuard lock(gpu->m_queue_mutex);
			while (gpu->m_commands.empty() && gpu->m_submission_count == 0 && !gpu->m_stopping) {
				gpu->m_processing = false;
				gpu->m_idle.Signal();
				gpu->m_work_available.Wait(&gpu->m_queue_mutex);
			}
			if (gpu->m_stopping && gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_processing = false;
				gpu->m_idle.SignalAll();
				should_stop = true;
			} else if (!gpu->m_commands.empty()) {
				command = std::move(gpu->m_commands.front());
				gpu->m_commands.pop_front();
				EXIT_IF(gpu->m_pending_commands.fetch_sub(1, std::memory_order_acq_rel) == 0);
				gpu->m_processing = true;
			} else {
				const auto ready = [&](uint32_t id) {
					return !gpu->m_queues[id].empty() && !gpu->m_queues[id].front().blocked;
				};
				int selected_queue = -1;
				if (ComputeFirst()) {
					// Compute queues round-robin among themselves, graphics only when none is ready.
					for (uint32_t offset = 0; offset < ComputeQueueCount; offset++) {
						const auto id =
						    1 + (gpu->m_next_queue + ComputeQueueCount - 1 + offset) % ComputeQueueCount;
						if (ready(id)) {
							selected_queue = static_cast<int>(id);
							break;
						}
					}
					if (selected_queue < 0 && ready(0)) {
						selected_queue = 0;
					}
				} else {
					for (uint32_t offset = 0; offset < QueueCount; offset++) {
						const auto id = (gpu->m_next_queue + offset) % QueueCount;
						if (ready(id)) {
							selected_queue = static_cast<int>(id);
							break;
						}
					}
				}
				if (selected_queue == 0) {
					g_queue_frame.gfx++;
					for (uint32_t id = 1; id < QueueCount; id++) {
						if (ready(id)) {
							g_queue_frame.gfx_over_compute++;
							break;
						}
					}
				} else if (selected_queue > 0) {
					g_queue_frame.compute++;
					g_queue_frame.queues |= 1u << ((selected_queue - 1) % 32);
				}
				if (selected_queue < 0) {
					g_stall_epoch.fetch_add(1, std::memory_order_acq_rel);
					gpu->m_processing = false;
					gpu->m_work_available.WaitFor(&gpu->m_queue_mutex, 100);
					for (auto& queue: gpu->m_queues) {
						if (!queue.empty()) {
							queue.front().blocked = false;
						}
					}
					continue;
				}
				auto& queue = gpu->m_queues[static_cast<uint32_t>(selected_queue)];
				submission  = std::move(queue.front());
				queue.pop_front();
				if (QueueLagEnabled() && submission.type == SubmissionType::FlipPreparation) {
					static uint32_t logged = 0;
					for (uint32_t id = 1; id < QueueCount && logged < 500u; id++) {
						const auto& pending = gpu->m_queues[id];
						if (!pending.empty() && pending.front().enqueue_flip + 2u <= submission.enqueue_flip) {
							logged++;
							LOGF("QueueLag: flip=%" PRIu64 " compute queue %u front from flip %" PRIu64
							     " (%" PRIu64 " flips behind) depth=%zu blocked=%d\n",
							     submission.enqueue_flip, id - 1u, pending.front().enqueue_flip,
							     submission.enqueue_flip - pending.front().enqueue_flip,
							     pending.size(), pending.front().blocked ? 1 : 0);
						}
					}
				}
				gpu->m_submission_count--;
				gpu->m_next_queue = (static_cast<uint32_t>(selected_queue) + 1) % QueueCount;
				gpu->m_processing = true;
			}
		}
		if (should_stop) {
			gpu->m_gfx_cp->BufferWait();
			g_gpu_state = nullptr;
			return;
		}

		if (command) {
			{
				Common::DebugCounters::ScopedTimer busy(
				    Common::DebugCounters::Counter::GpuThreadBusyNs);
				command();
			}

			Common::LockGuard lock(gpu->m_queue_mutex);
			gpu->m_processing = false;
			if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
				gpu->m_idle.SignalAll();
			}
			continue;
		}

		g_processing_seq.store(submission.enqueue_seq, std::memory_order_release);
		const bool complete = [&] {
			KYTY_HOST_SCOPE("gpu.process");
			Common::DebugCounters::ScopedTimer busy(
			    Common::DebugCounters::Counter::GpuThreadBusyNs);
			return gpu->Process(submission);
		}();

		if (complete) {
			SrtAhead::Completed(submission.enqueue_seq, submission.queue_id);
			auto done = g_completed_seq.load(std::memory_order_relaxed);
			while (done < submission.enqueue_seq &&
			       !g_completed_seq.compare_exchange_weak(done, submission.enqueue_seq)) {
			}
		}
		Common::LockGuard lock(gpu->m_queue_mutex);
		if (!complete) {
			if (submission.queue_id != 0) {
				g_queue_frame.compute_suspend++;
			}
			submission.blocked = true;
			gpu->m_queues[submission.queue_id].push_front(std::move(submission));
			gpu->m_submission_count++;
		} else {
			for (auto& queue: gpu->m_queues) {
				if (!queue.empty()) {
					queue.front().blocked = false;
				}
			}
		}
		gpu->m_processing = false;
		if (gpu->m_commands.empty() && gpu->m_submission_count == 0) {
			gpu->m_idle.SignalAll();
		}
	}
}

bool GuestGpu::Process(Submission& submission) {
	auto& cp = GetProcessor(submission.queue_id);

	cp.BufferInit();
	bool complete         = true;
	g_guest_compute_queue = submission.queue_id != 0;

	switch (submission.type) {
		case SubmissionType::Commands: {
			// Per-queue split of gpu.process, to size a per-queue command processor thread.
			static auto* const gfx_slot     = Common::HostProfile::Register("gpu.queue.gfx");
			static auto* const compute_slot = Common::HostProfile::Register("gpu.queue.compute");
			const Common::HostProfile::Scope queue_scope(submission.queue_id == 0 ? gfx_slot
			                                                                      : compute_slot);
			complete =
			    cp.Process(submission.execution, submission.commands) == Pm4ProcessResult::Complete;
			if (submission.execution.MadeProgress()) {
				cp.BufferFlush();
			}
			break;
		}
		case SubmissionType::FlipPreparation:
			cp.PrepareCpuFlip(submission.flip_request_id);
			break;
		case SubmissionType::SuspendPoint:
			// Age caches at the frame boundary, not once per command list.
			m_renderer.RunGarbageCollector();
			cp.BufferFlush();
			cp.Reset();
			// Like completion labels, the point has executed once the CP has submitted every
			// packet before it, without waiting for the host GPU.
			m_suspend_point_ready.release();
			break;
	}

	return complete;
}

Pm4ProcessResult CommandProcessor::Process(Pm4Execution&             execution,
                                           std::span<const uint32_t> commands) {
	KYTY_PROFILER_BLOCK("CommandProcessor::Process");
	EXIT_IF(g_current_execution != nullptr);
	EXIT_IF(commands.size() > UINT32_MAX);
	if (execution.m_buffer_stack.empty() && !commands.empty()) {
		execution.m_buffer_stack.push_back({commands});
	}
	execution.m_suspended     = false;
	execution.m_made_progress = false;

	struct ExecutionScope {
		explicit ExecutionScope(Pm4Execution& execution) { g_current_execution = &execution; }
		~ExecutionScope() { g_current_execution = nullptr; }
	} execution_scope(execution);

	ApplyGuestWrites();
	// Everything the CPU wrote before it submitted this, or before it let it resume, is due.
	m_renderer.GetBufferCache().AdvanceGuestEpoch();
	ProcessPm4(execution);
	return execution.m_buffer_stack.empty() ? Pm4ProcessResult::Complete
	                                        : Pm4ProcessResult::Blocked;
}

void CommandProcessor::ProcessIndirectBuffer(std::span<const uint32_t> commands, bool chain) {
	EXIT_IF(g_current_execution == nullptr);
	EXIT_IF(!g_current_execution->m_next_buffer.empty());
	g_current_execution->m_next_buffer = commands;
	g_current_execution->m_chain       = chain;
}

void CommandProcessor::SuspendPm4() {
	EXIT_IF(g_current_execution == nullptr);
	g_current_execution->m_suspended = true;
}

namespace {
// KYTY_PACKET_PROFILE=1 (with KYTY_PERF_LOG): GPU thread time per packet type, every 5 s, to place
// what no scope covers. Two clock reads a packet, so only for a measuring run.
class PacketProfile {
public:
	[[nodiscard]] static bool Enabled() {
		static const bool enabled = [] {
			const char* text = std::getenv("KYTY_PACKET_PROFILE");
			return text != nullptr && *text != '\0' && *text != '0';
		}();
		return enabled;
	}
	// KYTY_HOST_PROFILE=2 times one packet in SampleEvery, which stands for the others.
	[[nodiscard]] static bool Sample() {
		static uint32_t packets = 0; // GPU thread.
		return ::Common::HostProfile::Level() == 2 &&
		       !::Common::HostProfile::g_lean.load(std::memory_order_relaxed) &&
		       ++packets % ::Common::HostProfile::SampleEvery == 0;
	}
	// loop: when the turn of the packet loop began, for what it does outside the handlers.
	void Add(uint32_t opcode, std::chrono::steady_clock::time_point loop,
	         std::chrono::steady_clock::time_point start, uint32_t weight) {
		const auto now  = std::chrono::steady_clock::now();
		const auto note = [this, weight](uint32_t index, auto time) {
			m_ns[index] += static_cast<uint64_t>(
			                   std::chrono::duration_cast<std::chrono::nanoseconds>(time).count()) *
			               weight;
			m_count[index] += weight;
		};
		note(opcode, now - start);
		note(LoopIndex, start - loop);
		const auto seconds = std::chrono::duration<double>(now - m_start).count();
		if (seconds < 5.0) {
			return;
		}
		std::array<uint32_t, Entries> order {};
		for (uint32_t i = 0; i < order.size(); i++) {
			order[i] = i;
		}
		std::sort(order.begin(), order.end(), [this](uint32_t a, uint32_t b) { return m_ns[a] > m_ns[b]; });
		for (uint32_t i = 0; i < 16u && m_ns[order[i]] != 0; i++) {
			LOGF("PacketProfile: %s 0x%02" PRIx32 " %8.1f ms/s %9.0f/s\n",
			     order[i] == LoopIndex ? "between packets" : "op", order[i],
			     static_cast<double>(m_ns[order[i]]) / 1e6 / seconds,
			     static_cast<double>(m_count[order[i]]) / seconds);
		}
		m_ns    = {};
		m_count = {};
		m_start = now;
	}

private:
	static constexpr uint32_t LoopIndex = 256;
	static constexpr size_t   Entries   = 257;

	std::array<uint64_t, Entries>         m_ns {};
	std::array<uint64_t, Entries>         m_count {};
	std::chrono::steady_clock::time_point m_start = std::chrono::steady_clock::now();
};
PacketProfile g_packet_profile; // GPU thread.
} // namespace

void CommandProcessor::ProcessPm4(Pm4Execution& execution) {
	const bool profile_all = PacketProfile::Enabled();
	const bool debug_dump = graphics_debug_dump_enabled();
	while (!execution.m_buffer_stack.empty()) {
		const bool profile = profile_all || PacketProfile::Sample();
		const auto turn    = profile ? std::chrono::steady_clock::now()
		                             : std::chrono::steady_clock::time_point {};
		if (g_gpu_state != nullptr) {
			g_gpu_state->ProcessCommands();
		}
		m_renderer.GetBufferCache().ReleaseZeroCopyWrites();
		auto& cursor = execution.m_buffer_stack.back();
		if (cursor.offset_dw == cursor.commands.size()) {
			execution.m_buffer_stack.pop_back();
			continue;
		}

		const auto* const packet        = cursor.commands.data() + cursor.offset_dw;
		const auto        total_dw      = static_cast<uint32_t>(cursor.commands.size());
		const auto        remaining_dw  = total_dw - cursor.offset_dw;
		const auto        packet_header = packet[0];
		const auto        opcode        = (packet_header >> 8u) & 0xffu;

		if (packet_header == 0x80000000u || Pm4::PacketSizeDw(packet_header) == 1u) {
			cursor.offset_dw++;
			execution.m_made_progress = true;
			continue;
		}

		EXIT_NOT_IMPLEMENTED(remaining_dw < 2);

		if (debug_dump) {
			LOGF("CP packet: offset=0x%05" PRIx32 " cmd_id=0x%08" PRIx32 " op=0x%02" PRIx32
			     " len=%" PRIu32 "\n",
			     cursor.offset_dw, packet_header, opcode, KYTY_PM4_LEN(packet_header));
		}

		if ((packet_header & 1u) != 0 && ShouldSkipPredicatedPackets()) {
			auto packet_dw = KYTY_PM4_LEN(packet_header);
			EXIT_NOT_IMPLEMENTED(packet_dw > remaining_dw);
			cursor.offset_dw += packet_dw;
			execution.m_made_progress = true;
			continue;
		}

		auto handler = g_cp_op_func[opcode];

		if (handler == nullptr) {
			const auto offset = cursor.offset_dw;
			LOGF("unknown PM4 packet: data=0x%016" PRIx64 ", num_dw=%" PRIu32
			     ", offset=0x%05" PRIx32 ", current=0x%016" PRIx64 "\n",
			     reinterpret_cast<uint64_t>(packet - offset), total_dw, offset,
			     reinterpret_cast<uint64_t>(packet));
			const auto  dump_begin = (offset > 8 ? offset - 8 : 0);
			const auto  dump_end   = std::min<uint32_t>(total_dw, offset + 16);
			auto* const base       = packet - offset;
			for (uint32_t i = dump_begin; i < dump_end; i++) {
				LOGF("\t%05" PRIx32 "%s %08" PRIx32 "\n", i, (i == offset ? ":" : " "), base[i]);
			}
			EXIT("unknown op\n\t%05" PRIx32 ":\n\tcmd_id = %08" PRIx32 "\n", offset, packet_header);
		}

		if (!g_cp_op_keeps_draw_window[opcode]) {
			m_renderer.GetBufferCache().EndDrawWindow();
		}
		const auto started = profile ? std::chrono::steady_clock::now()
		                             : std::chrono::steady_clock::time_point {};
		const auto packet_dw =
		    handler(*this, packet_header & ~1u, packet + 1, remaining_dw, total_dw) + 1;
		if (profile) {
			g_packet_profile.Add(opcode, turn, started,
			                     profile_all ? 1u : ::Common::HostProfile::SampleEvery);
		}
		EXIT_IF(packet_dw > remaining_dw);
		if (execution.m_suspended) {
			return;
		}
		switch (opcode) {
			// These store to guest memory from this thread, or act on what the CPU stored there.
			case Pm4::IT_COND_EXEC:
			case Pm4::IT_SET_PREDICATION:
			case Pm4::IT_COPY_DATA:
			case Pm4::IT_GET_LOD_STATS:
			case Pm4::IT_MEM_SEMAPHORE:
			case Pm4::IT_REWIND: m_renderer.GetBufferCache().AdvanceGuestEpoch(); break;
			case Pm4::IT_INDIRECT_BUFFER:
				if (packet_dw == 14u) { // A conditional branch.
					m_renderer.GetBufferCache().AdvanceGuestEpoch();
				}
				break;
			default: break;
		}
		cursor.offset_dw += packet_dw;
		execution.m_made_progress = true;
		if (!execution.m_next_buffer.empty()) {
			// Chains and taken branches reuse the fetcher; only calls retain a return cursor.
			if (execution.m_chain) {
				cursor = {execution.m_next_buffer};
			} else {
				execution.m_buffer_stack.push_back({execution.m_next_buffer});
			}
			execution.m_next_buffer = {};
		}
	}
}

void CommandProcessor::SetIndexType(uint32_t index_type_and_size) {
	m_index_type_and_size = index_type_and_size & 0x3u;
}

void CommandProcessor::SetIndexBaseAddress(uint64_t index_base_addr) {
	m_index_base_addr = index_base_addr;
}

void CommandProcessor::SetIndexBufferSize(uint32_t index_buffer_size) {
	m_index_buffer_size = index_buffer_size;
}

void CommandProcessor::SetDrawIndirectArgsBaseAddress(uint64_t draw_indirect_args_base_addr) {
	m_draw_indirect_args_base_addr = draw_indirect_args_base_addr;
}

void CommandProcessor::SetDispatchIndirectArgsBaseAddress(
    uint64_t dispatch_indirect_args_base_addr) {
	m_dispatch_indirect_args_base_addr = dispatch_indirect_args_base_addr;
}

void CommandProcessor::SetNumInstances(uint32_t num_instances) {
	if (num_instances == 0) {
		num_instances = 1;
	}

	m_num_instances      = num_instances;
	m_num_instances_addr = 0;
}

uint32_t CommandProcessor::NumInstances() {
	if (m_num_instances_addr != 0) {
		SyncGuestWrites(m_num_instances_addr, sizeof(uint32_t), GuestAccess::Condition);
		m_num_instances      = *reinterpret_cast<const uint32_t*>(m_num_instances_addr);
		m_num_instances_addr = 0;
	}
	return m_num_instances;
}

void CommandProcessor::SetPredication(uint32_t condition, uint32_t op, uint32_t wait_op,
                                      const volatile void* address) {
	uint64_t value = 0;

	switch (op) {
		case 0x00:
			m_predicate_skip = false;
			return;
		case 0x01: {
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			if (OcclusionQueries::DeferEnabled()) {
				SyncGuestWrites(reinterpret_cast<uint64_t>(address),
				                OCCLUSION_QUERY_DBS * 2u * sizeof(uint64_t),
				                GuestAccess::Predication);
			} else {
				PublishOcclusion();
			}
			// One begin/end pair per DB; bit 63 marks each counter ready.
			constexpr uint64_t ready_bit = 1ull << 63u;
			const auto* results = reinterpret_cast<const volatile uint64_t*>(address);
			for (uint32_t db = 0; db < 16u; db++) {
				const auto begin = results[db * 2u];
				const auto end   = results[db * 2u + 1u];
				if ((begin & end & ready_bit) == 0) {
					if (wait_op == 0) {
						SuspendPm4();
					} else {
						m_predicate_skip = false;
					}
					return;
				}
				value += end - begin;
			}
		} break;
		case 0x03:
			// The wait selector applies only to Z-pass query readiness.
			EXIT_NOT_IMPLEMENTED(address == nullptr);
			SyncGuestWrites(reinterpret_cast<uint64_t>(address), sizeof(uint64_t),
			                GuestAccess::Predication);
			value = *reinterpret_cast<const volatile uint64_t*>(address);
			break;
		default: EXIT("unknown predication op: 0x%08" PRIx32 "\n", op);
	}
	switch (condition) {
		case 0x00: m_predicate_skip = (value != 0); break;
		case 0x01: m_predicate_skip = (value == 0); break;
		default: EXIT("unknown predication condition: 0x%08" PRIx32 "\n", condition);
	}
}

// Submits the recorded work every N draws so the host GPU starts before a long buffer ends.
void CommandProcessor::CountDraw() {
	if (m_flush_draws == 0) {
		return;
	}
	if (m_draws == m_flush_draws) {
		GetScheduler().Flush();
		m_draws = 0;
	}
	m_draws++;
}

void CommandProcessor::DrawIndex(DrawIndexArgs args) {
	CountDraw();
	args.index_type_and_size = m_index_type_and_size;
	if (args.instance_count == 0) {
		args.instance_count = NumInstances();
	}
	m_renderer.GetRenderExecutor().DrawIndex(CurrentBuffer(), args);
}

const void* CommandProcessor::IndexAddress(uint32_t first_index) const {
	uint64_t index_size = 0;
	switch (m_index_type_and_size) {
		case 0: index_size = 2; break;
		case 1: index_size = 4; break;
		case 2: index_size = 1; break;
		default: EXIT("unknown index_type_and_size: %u\n", m_index_type_and_size);
	}
	return reinterpret_cast<const void*>(m_index_base_addr + first_index * index_size);
}

void CommandProcessor::DrawIndexOffset(uint32_t index_offset, uint32_t index_count) {
	DrawIndex({.index_count = index_count, .index_addr = IndexAddress(index_offset)});
}

static void PatchIndirectDrawOffsets(CommandProcessor& cp, IndirectDrawRegisters registers,
                                     uint32_t vertex_offset, uint32_t instance_offset,
                                     uint32_t first_index, uint32_t draw_index) {
	const auto write = [&](uint32_t location, uint32_t value) {
		if (location == Pm4::SH_NOP) {
			return;
		}
		EXIT_NOT_IMPLEMENTED(location >= Pm4::SH_NUM ||
		                     g_hw_sh_indirect_func[location] == nullptr);
		g_hw_sh_indirect_func[location](cp, location, value);
	};
	write(registers.vertex_offset, vertex_offset);
	write(registers.instance_offset, instance_offset);
	write(registers.index_offset, first_index);
	write(registers.draw_index, draw_index);
}

// Writes the GS user-data slots the packet patches; false when the shaders cannot read the
// offsets from GPU records: a first-index or subdraw-index destination, or another stage's
// user data.
static bool IndirectDrawOffsets(IndirectDrawRegisters registers, ShaderIndirectOffsets& offsets) {
	if (registers.index_offset != Pm4::SH_NOP || registers.draw_index != Pm4::SH_NOP) {
		return false;
	}
	for (const auto [location, slot]: {std::pair {registers.vertex_offset, &offsets.vertex},
	                                   std::pair {registers.instance_offset, &offsets.instance}}) {
		if (location == Pm4::SH_NOP) {
			continue;
		}
		const uint32_t index = location - Pm4::SPI_SHADER_USER_DATA_GS_0;
		if (index >= HW::UserSgprInfo::SGPRS_MAX) {
			return false;
		}
		*slot = static_cast<uint8_t>(index);
	}
	return true;
}

void CommandProcessor::DrawIndirectMulti(uint32_t data_offset, uint32_t max_count_or_count,
                                         const volatile uint32_t* count_addr,
                                         uint32_t stride_in_bytes, IndirectDrawRegisters registers,
                                         uint32_t draw_initiator, bool indexed) {
	CountDraw();
	EXIT_NOT_IMPLEMENTED((draw_initiator & ~0x20u) != (indexed ? 0u : 2u));
	EXIT_NOT_IMPLEMENTED(m_draw_indirect_args_base_addr == 0);
	// The guest records match Vulkan's indirect commands byte for byte.
	EXIT_NOT_IMPLEMENTED((stride_in_bytes & 3u) != 0 ||
	                     stride_in_bytes < (indexed ? sizeof(vk::DrawIndexedIndirectCommand)
	                                                : sizeof(vk::DrawIndirectCommand)));

	uint32_t draw_count = max_count_or_count;
	if (count_addr != nullptr) {
		KYTY_HOST_SCOPE("mdi.read-count");
		SyncGuestWrites(reinterpret_cast<uint64_t>(count_addr), sizeof(uint32_t),
		                GuestAccess::Condition);
		draw_count = std::min(uint32_t {*count_addr}, max_count_or_count);
	}
	if (draw_count == 0) {
		return;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::IndirectDraws, draw_count);

	auto&      executor  = m_renderer.GetRenderExecutor();
	const auto args_addr = m_draw_indirect_args_base_addr + data_offset;
	// NUM_INSTANCES keeps the last draw's instance count.
	m_num_instances_addr = args_addr + static_cast<uint64_t>(draw_count - 1) * stride_in_bytes +
	                       offsetof(vk::DrawIndirectCommand, instanceCount);
	// The GPU reads the records if the shaders allow; the VS prolog removes Vulkan's bases
	// from the index VGPRs and copies them only to the user SGPRs the packet patches.
	DrawIndirectArgs records {args_addr, draw_count, stride_in_bytes};
	if (IndirectDrawOffsets(registers, records.offsets)) {
		KYTY_HOST_SCOPE("mdi.gpu-path");
		if (!indexed && executor.DrawAuto(CurrentBuffer(), {.indirect = records})) {
			return;
		}
		if (indexed && m_index_buffer_size != 0 &&
		    executor.DrawIndex(CurrentBuffer(), {.index_count         = m_index_buffer_size,
		                                         .index_addr          = IndexAddress(0),
		                                         .index_type_and_size = m_index_type_and_size,
		                                         .indirect            = records})) {
			return;
		}
	}

	KYTY_HOST_SCOPE("mdi.cpu-expand");
	const uint32_t max_indices = m_index_buffer_size != 0 ? m_index_buffer_size : UINT32_MAX;
	for (uint32_t i = 0; i < draw_count; i++) {
		const auto addr = args_addr + static_cast<uint64_t>(i) * stride_in_bytes;
		if (!indexed) {
			const auto& args = *reinterpret_cast<const vk::DrawIndirectCommand*>(addr);
			PatchIndirectDrawOffsets(*this, registers, args.firstVertex, args.firstInstance, 0, i);
			executor.DrawAuto(CurrentBuffer(), {.vertex_count   = args.vertexCount,
			                                    .instance_count = args.instanceCount,
			                                    .first_vertex   = args.firstVertex,
			                                    .first_instance = args.firstInstance,
			                                    .offset_source  = DrawOffsetSource::IndirectArgs});
			continue;
		}

		const auto& args = *reinterpret_cast<const vk::DrawIndexedIndirectCommand*>(addr);
		PatchIndirectDrawOffsets(*this, registers, static_cast<uint32_t>(args.vertexOffset),
		                         args.firstInstance, args.firstIndex, i);
		executor.DrawIndex(CurrentBuffer(), {.index_count = std::min(args.indexCount, max_indices),
		                                     .index_addr  = IndexAddress(args.firstIndex),
		                                     .instance_count      = args.instanceCount,
		                                     .index_type_and_size = m_index_type_and_size,
		                                     .base_vertex         = args.vertexOffset,
		                                     .first_instance      = args.firstInstance,
		                                     .offset_source = DrawOffsetSource::IndirectArgs});
	}
}

void CommandProcessor::DispatchDirect(uint32_t thread_group_x, uint32_t thread_group_y,
                                      uint32_t thread_group_z, uint32_t mode) {
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchDirect(CurrentBuffer(), thread_group_x, thread_group_y,
	                                              thread_group_z, mode, IsAsyncComputeQueue());
}

void CommandProcessor::ProcessPssr(const Pssr::Request& request) {
	EXIT_NOT_IMPLEMENTED(IsAsyncComputeQueue());
	m_renderer.GetRenderExecutor().ProcessPssr(CurrentBuffer(), request);
}

void CommandProcessor::DispatchIndirect(uint64_t args_addr, uint32_t mode) {
	EXIT_NOT_IMPLEMENTED(args_addr == 0 || (args_addr & 3u) != 0);
	if ((mode & Pm4::COMPUTE_DISPATCH_INITIATOR_USE_THREAD_DIMENSIONS) != 0) {
		SyncGuestWrites(args_addr, sizeof(vk::DispatchIndirectCommand), GuestAccess::Condition);
		vk::DispatchIndirectCommand args;
		LibKernel::Memory::ReadGuestMemory(args_addr, &args, sizeof(args));
		DispatchDirect(args.x, args.y, args.z, mode);
		return;
	}
	m_sh_ctx.SetCsWaveSize(Pm4::ComputeWaveSize(mode));
	m_renderer.GetRenderExecutor().DispatchIndirect(CurrentBuffer(), args_addr, mode,
	                                                IsAsyncComputeQueue());
}

void CommandProcessor::DrawIndexAuto(DrawAutoArgs args) {
	CountDraw();
	if (args.instance_count == 0) {
		args.instance_count = NumInstances();
	}
	m_renderer.GetRenderExecutor().DrawAuto(CurrentBuffer(), args);
}

void CommandProcessor::WaitFlipDone(const uint64_t* label) {
	BufferFlush();

	m_renderer.GetVideoOut().WaitFlipDone(label);
	m_renderer.GetBufferCache().AdvanceGuestEpoch();
}

void CommandProcessor::ReleaseMem(uint32_t data_sel, uint32_t interrupt_selector, void* address,
                                  uint64_t data, uint32_t interrupt_context_id,
                                  bool gl2_writeback) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::ReleaseMem()\n"
		     "\t data_sel           = %" PRIu32 "\n"
		     "\t interrupt_selector = %" PRIu32 "\n"
		     "\t address            = 0x%016" PRIx64 "\n"
		     "\t data               = 0x%016" PRIx64 "\n"
		     "\t interrupt_context  = 0x%08" PRIx32 "\n",
		     data_sel, interrupt_selector, reinterpret_cast<uint64_t>(address), data,
		     interrupt_context_id);
	}

	// QueuedInterrupt: kNone, kOnly, kAfterWriteConfirm, kDataAfterWriteConfirm, kSendIntCtx.
	EXIT_NOT_IMPLEMENTED(interrupt_selector > 4);
	const bool interrupt = (interrupt_selector != 0 && interrupt_selector != 3);
	// kSendIntCtx has no label, and kOnly writes none on graphics queues.
	if (address == nullptr || interrupt_selector == 4 ||
	    (interrupt_selector == 1 && !IsAsyncComputeQueue())) {
		data_sel = 0;
	}
	// A GL2 writeback makes GPU writes CPU-visible even without a signal.
	if (gl2_writeback) {
		WriteBackImages();
	}
	if (data_sel == 0 && !interrupt) {
		return;
	}

	// Dumped occlusion counters are written before any end-of-pipe signal reaches the guest.
	// Deferred, they go with the label below, and an interrupt is a later priority operation.
	if (OcclusionQueries::DeferEnabled()) {
		if (data_sel == 0 || data_sel == 5) {
			PublishOcclusion();
		}
		if (data_sel == 5) {
			WaitGuestWrites(GuestAccess::Gds);
		}
	} else if (auto& queries = m_renderer.GetOcclusionQueries(); queries.HasDumps()) {
		queries.Publish();
		m_renderer.GetBufferCache().AdvanceGuestEpoch();
	}

	// A label beside GPU-written bytes goes to the backing store, so they are not downloaded.
	// Other labels go through the guest mapping: its fault keeps a clean cached copy current and
	// downloads GPU-written bytes under the label before the store.
	const auto write_label = [this, address](const void* value, uint64_t size) {
		const auto vaddr   = reinterpret_cast<uint64_t>(address);
		auto&      buffers = m_renderer.GetBufferCache();
		if (OcclusionQueries::DeferEnabled()) {
			GuestLabel label {.address = vaddr, .size = size};
			std::memcpy(&label.value, value, size);
			if (DeferGuestWrites(&label)) {
				return;
			}
		}
		// A label over bytes a readback copy just delivered must go through the guest mapping.
		buffers.SettleCopies(vaddr, size);
		if (!GuestRange {vaddr, size}.Valid() || !buffers.IsRegionGpuModified(vaddr, size) ||
		    buffers.HasGpuDirtyBytes(vaddr, size) ||
		    !LibKernel::Memory::TryWriteBacking(vaddr, value, size)) {
			std::memcpy(address, value, size);
		}
		buffers.NoteCommandWrite(vaddr, size, value);
	};
	// EndOfPipeData: kNone, kImmediate32b, kImmediate64b, kRefClk; 5 reads GDS.
	switch (data_sel) {
		case 0: break;
		case 1: {
			const auto value = static_cast<uint32_t>(data);
			write_label(&value, sizeof(value));
			break;
		}
		case 3: {
			data = Sync::ReadReferenceClock();
			static std::atomic<uint32_t> timestamp_log_count {0};
			if (timestamp_log_count.fetch_add(1) < 64) {
				LOGF("\t release_mem reference clock: dst=0x%016" PRIx64 " value=0x%016" PRIx64 "\n",
				     reinterpret_cast<uint64_t>(address), data);
			}
			write_label(&data, sizeof(data));
			break;
		}
		case 2: write_label(&data, sizeof(data)); break;
		case 5: {
			GetScheduler().Finish();
			const auto gds = static_cast<uint32_t>(data);
			Sync::ReadGds(*m_renderer.GetBufferCache().GetGdsBuffer(),
			              static_cast<uint32_t*>(address), gds & 0xffffu, gds >> 16u);
			m_renderer.GetBufferCache().AdvanceGuestEpoch();
			break;
		}
		default: EXIT("unknown release_mem data selector: %" PRIu32 "\n", data_sel);
	}

	// GuestGpu::Process's end-of-slice flush submits the work this interrupt waits on.
	if (interrupt) {
		GetScheduler().DeferPriorityOperation(
		    [&renderer = m_renderer, event_id = m_interrupt_event_id, interrupt_context_id] {
			    renderer.TriggerInterrupt(event_id, interrupt_context_id);
		    },
		    GuestTouch::None());
	}
}

void CommandProcessor::WriteBackImages() {
	// GPU-written images are copied back without holding any signal: a held signal exposes the host
	// GPU's speed. Guest accesses to them wait for the copies.
	if (m_renderer.GetTextureCache().WriteBackImages()) {
		GetScheduler().Flush();
	}
}

void CommandProcessor::TriggerEvent(uint32_t event_type, uint32_t event_index,
                                    uint64_t event_address) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::TriggerEvent()\n"
		     "\t event_type  = 0x%08" PRIx32 "\n"
		     "\t event_index = 0x%08" PRIx32 "\n"
		     "\t address     = 0x%016" PRIx64 "\n",
		     event_type, event_index, event_address);
	}

	const auto valid_cache_event_index = event_index == 0x00000000 || event_index == 0x00000007;
	// Partial flushes and cache writebacks only order GPU work, which the renderer's resource
	// barriers already order.
	switch (event_type) {
		// CsPartialFlush, GsPartialFlush, PsPartialFlush.
		case 0x00000007:
		case 0x0000000f:
		case 0x00000010: RequestGuestBarrier(); break;
		// CbDbDataWritebackInvalidate, CbDataWritebackInvalidate, DbDataWritebackInvalidate,
		// DbMetadataWritebackInvalidate, CbMetadataWritebackInvalidate.
		case 0x00000016:
		case 0x00000031:
		case 0x0000002a:
		case 0x0000002c:
		case 0x0000002e:
			if (!valid_cache_event_index) {
				EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type,
				     event_index);
			}
			RequestGuestBarrier();
			break;
		case 0x0000000d:
		case 0x0000000e:
		case 0x00000012:
		case 0x00000017:
		case 0x00000018:
		case 0x00000019:
		case 0x0000001a:
		case 0x0000001b:
		case 0x00000038:
		case 0x0000003a:
			LOGF("\t temporary: ignoring unsupported event_write type 0x%08" PRIx32
			     ", index 0x%08" PRIx32 "\n",
			     event_type, event_index);
			break;
		case 0x00000039: {
			if (event_index != 0x00000001 || event_address == 0 || (event_address & 0x7u) != 0) {
				EXIT("invalid occlusion-counter dump: index=0x%08" PRIx32 ", address=0x%016" PRIx64
				     "\n",
				     event_index, event_address);
			}
			if (auto& queries = m_renderer.GetOcclusionQueries(); queries.Enabled()) {
				queries.Dump(event_address);
				break;
			}
			static std::once_flag warning_once;
			std::call_once(warning_once, [] {
				std::printf("Warning: game uses occlusion queries, which are treated as always "
				            "visible without --occlusion-queries; GPU usage may be higher and FPS "
				            "may be lower.\n");
			});

			// Without host occlusion queries, publish an always-visible result. The PS5 layout
			// contains one interleaved begin/end pair per DB, and bit 63 marks a result ready.
			constexpr uint64_t ready_bit    = 1ull << 63u;
			constexpr uint64_t counter_mask = ready_bit - 1u;
			auto*              results      = reinterpret_cast<volatile uint64_t*>(event_address);
			const auto         value        = ready_bit | m_synthetic_occlusion_counter;
			for (uint32_t db = 0; db < 16u; db++) {
				results[db * 2u] = value;
			}
			m_renderer.GetBufferCache().AdvanceGuestEpoch();
			m_synthetic_occlusion_counter = (m_synthetic_occlusion_counter + 1u) & counter_mask;
			break;
		}
		default:
			EXIT("unknown event type: 0x%08" PRIx32 ", 0x%08" PRIx32 "\n", event_type, event_index);
	}
}

void CommandProcessor::Flip(int handle, int index, int flip_mode, int64_t flip_arg) {
	if (graphics_debug_dump_enabled()) {
		LOGF("CommandProcessor::Flip()\n");
	}
	PublishOcclusion();
	// The flip ends the frame in GPU order; the suspend point can fall a little before or after.
	NoteQueueFlip();
	FrameDiffBoundary();

	auto& command = CurrentBuffer();
	auto  request = Sync::PrepareVideoOutFlip(command, handle, index, flip_mode, flip_arg);
	GetScheduler().DeferPriorityOperation(
	    [&renderer = m_renderer, request] { renderer.GetVideoOut().CompleteFlip(request); },
	    GuestTouch::None());
	GetScheduler().Flush();
}

void CommandProcessor::PrepareCpuFlip(uint64_t request_id) {
	NoteQueueFlip();
	FrameDiffBoundary();
	auto& command = CurrentBuffer();
	m_renderer.GetVideoOut().PrepareFlip(request_id, command);
	GetScheduler().DeferPriorityOperation(
	    [this, request_id] { m_renderer.GetVideoOut().CompleteFlip(request_id); },
	    GuestTouch::None());
	GetScheduler().Flush();
}

bool GuestGpu::IsGpuThread() noexcept {
	return g_gpu_state != nullptr;
}

} // namespace Libs::Graphics
