#include "graphics/host_gpu/renderer/masterSemaphore.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"

#include <cinttypes>

namespace Libs::Graphics {

MasterSemaphore::MasterSemaphore(GraphicContext& graphics, CommandScheduler* owner)
    : m_graphics(graphics), m_owner(owner) {
	vk::SemaphoreTypeCreateInfo type_info {};
	type_info.semaphoreType = vk::SemaphoreType::eTimeline;
	type_info.initialValue  = 0;

	vk::SemaphoreCreateInfo create_info {};
	create_info.pNext = &type_info;

	const auto result = m_graphics.device.createSemaphore(&create_info, nullptr, &m_semaphore);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess || m_semaphore == nullptr);
}

MasterSemaphore::~MasterSemaphore() {
	m_graphics.device.destroySemaphore(m_semaphore, nullptr);
}

void MasterSemaphore::Refresh() {
	uint64_t   counter = 0;
	const auto result  = m_graphics.device.getSemaphoreCounterValue(m_semaphore, &counter);
	if (result != vk::Result::eSuccess && m_owner) {
		m_owner->ReportFailedSubmission(CurrentTick() - 1);
	}
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);

	// Only values reserved by NextTick can ever be signalled by this semaphore.
	// A removed device may report an impossible value (notably UINT64_MAX).
	// Never publish that value to the resource retirement or command-pool paths.
	const auto next = CurrentTick();
	if (counter >= next) {
		static std::atomic<bool> reported {false};
		if (!reported.exchange(true, std::memory_order_relaxed)) {
			LOGF("GPU timeline: rejected counter=%" PRIu64
			     " next_tick=%" PRIu64 " retained_completion=%" PRIu64 "\n",
			     counter, next, KnownGpuTick());
			if (m_owner) m_owner->ReportFailedSubmission(next - 1);
		}
		return;
	}

	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::Wait(uint64_t tick) {
	if (IsFree(tick)) {
		return;
	}
	Refresh();
	if (IsFree(tick)) {
		return;
	}

	vk::SemaphoreWaitInfo wait_info {};
	wait_info.semaphoreCount = 1;
	wait_info.pSemaphores    = &m_semaphore;
	wait_info.pValues        = &tick;

	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::GpuWaits,
	                                         Common::DebugCounters::Counter::GpuWaitNs);
	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
	if (result != vk::Result::eSuccess && m_owner) m_owner->ReportFailedSubmission(tick);
	EXIT_NOT_IMPLEMENTED(result != vk::Result::eSuccess);
	Refresh();
	// Do not release deferred operations on an unverified completion after a bad
	// counter query. Wait's callers assume the requested tick really completed.
	if (!IsFree(tick)) {
		if (m_owner) m_owner->ReportFailedSubmission(tick);
		EXIT("GPU timeline: wait returned without verified completion: requested=%" PRIu64
		     " known=%" PRIu64 "\n", tick, KnownGpuTick());
	}
}

} // namespace Libs::Graphics
