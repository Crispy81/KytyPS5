#include "graphics/host_gpu/renderer/masterSemaphore.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/freezeTrace.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <map>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

namespace Libs::Graphics {

namespace {
// Who waits for the GPU: blocking time by calling line, GPU thread apart from the others.
struct WaitProfile {
	struct Key {
		std::string_view file;
		uint32_t         line       = 0;
		bool             gpu_thread = false;
		auto operator<=>(const Key&) const = default;
	};
	std::mutex                                   mutex;
	std::map<Key, std::pair<uint64_t, uint64_t>> callers; // ns, count
	std::chrono::steady_clock::time_point        last = std::chrono::steady_clock::now();

	void Add(const std::source_location& where, uint64_t ns) {
		std::string_view file {where.file_name()};
		if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
			file.remove_prefix(slash + 1);
		}
		std::scoped_lock lock {mutex};
		auto& entry = callers[{file, static_cast<uint32_t>(where.line()), GuestGpu::IsGpuThread()}];
		entry.first += ns;
		entry.second++;
		const auto   now     = std::chrono::steady_clock::now();
		const double seconds = std::chrono::duration<double>(now - last).count();
		if (seconds < 5.0) {
			return;
		}
		last = now;
		std::vector<std::pair<Key, std::pair<uint64_t, uint64_t>>> sorted(callers.begin(), callers.end());
		callers.clear();
		std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
		for (size_t i = 0; i < std::min<size_t>(sorted.size(), 12); i++) {
			const auto& [key, sum] = sorted[i];
			LOGF("GpuWaitBy: %-10s %7.1f ms/s %6.0f/s %.*s:%u\n", key.gpu_thread ? "gpu-thread" : "other",
			     static_cast<double>(sum.first) / 1e6 / seconds, static_cast<double>(sum.second) / seconds,
			     static_cast<int>(key.file.size()), key.file.data(), key.line);
		}
	}
};
WaitProfile g_wait_profile;
} // namespace

MasterSemaphore::MasterSemaphore(GraphicContext& graphics): m_graphics(graphics) {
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
	if (result != vk::Result::eSuccess) {
		EXIT("vkGetSemaphoreCounterValue failed: %s\n", vk::to_string(result).c_str());
	}

	// Device loss can return UINT64_MAX even with eSuccess. It cannot be a completed
	// tick: do not retire all outstanding resources or destroy diagnostic evidence.
	if (counter >= CurrentTick()) {
		return;
	}
	auto known = m_gpu_tick.load(std::memory_order_acquire);
	while (known < counter &&
	       !m_gpu_tick.compare_exchange_weak(known, counter, std::memory_order_release,
	                                         std::memory_order_relaxed)) {
	}
}

void MasterSemaphore::Wait(uint64_t tick, std::source_location where) {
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
	const auto start  = std::chrono::steady_clock::now();
	const auto result = m_graphics.device.waitSemaphores(&wait_info, UINT64_MAX);
	if (result != vk::Result::eSuccess) {
		EXIT("vkWaitSemaphores failed: %s, tick=%" PRIu64 "\n", vk::to_string(result).c_str(), tick);
	}
	if (Common::HostProfile::Enabled()) {
		const auto ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
		                                          std::chrono::steady_clock::now() - start)
		                                          .count());
		g_wait_profile.Add(where, ns);
		Common::FreezeTrace::NoteWait(where, GuestGpu::IsGpuThread(), ns);
	}
	Refresh();
}

} // namespace Libs::Graphics
