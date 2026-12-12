#pragma once

#include <atomic>
#include <cstdlib>

namespace Libs::Graphics {

// KYTY_GUEST_BARRIERS=1 (experimental): draws and dispatches stop waiting on each other by
// default. A full memory barrier goes in only where the guest itself synchronizes (partial flushes,
// cache actions, ReleaseMem, AcquireMem, WaitRegMem) and at each new host command buffer. Async
// compute dispatches keep the conservative barriers.
[[nodiscard]] inline bool GuestBarriers() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_GUEST_BARRIERS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

inline std::atomic<bool>& GuestBarrierPending() {
	static std::atomic<bool> pending {true};
	return pending;
}

inline void RequestGuestBarrier() {
	GuestBarrierPending().store(true, std::memory_order_relaxed);
}

// True when the next draw or dispatch must wait for all earlier GPU work.
[[nodiscard]] inline bool TakeGuestBarrier() {
	return GuestBarrierPending().exchange(false, std::memory_order_relaxed);
}

} // namespace Libs::Graphics
