#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <mutex>

// KYTY_HOST_PROFILE=1: wall time spent inside named scopes, summed per name and logged by
// Common::HostProfile::Report. Scopes nest; each reports its inclusive time.
namespace Common::HostProfile {

struct Slot {
	const char*           name = nullptr;
	std::atomic<uint64_t> ns {0};
	std::atomic<uint64_t> count {0};
};

inline constexpr size_t MaxSlots = 128;

namespace Detail {
inline std::array<Slot, MaxSlots> g_slots {};
inline std::atomic<size_t>        g_slot_count {0};
inline std::mutex                 g_mutex;
} // namespace Detail

[[nodiscard]] inline bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_HOST_PROFILE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

[[nodiscard]] inline Slot* Register(const char* name) {
	std::scoped_lock lock(Detail::g_mutex);
	const auto       index = Detail::g_slot_count.load(std::memory_order_relaxed);
	if (index >= MaxSlots) {
		return nullptr;
	}
	Detail::g_slots[index].name = name;
	Detail::g_slot_count.store(index + 1, std::memory_order_release);
	return &Detail::g_slots[index];
}

// Set on helper threads, whose time must not be added to the scopes the GPU thread reports.
inline thread_local bool g_muted = false;

class Scope {
public:
	explicit Scope(Slot* slot): m_slot(Enabled() && !g_muted ? slot : nullptr) {
		if (m_slot != nullptr) {
			m_start = std::chrono::steady_clock::now();
		}
	}
	~Scope() {
		if (m_slot != nullptr) {
			m_slot->ns.fetch_add(static_cast<uint64_t>(
			                         std::chrono::duration_cast<std::chrono::nanoseconds>(
			                             std::chrono::steady_clock::now() - m_start)
			                             .count()),
			                     std::memory_order_relaxed);
			m_slot->count.fetch_add(1, std::memory_order_relaxed);
		}
	}
	Scope(const Scope&)            = delete;
	Scope& operator=(const Scope&) = delete;

private:
	Slot*                                 m_slot;
	std::chrono::steady_clock::time_point m_start {};
};

// Calls log(name, ms_per_s, count_per_s) for each slot and resets the sums.
template <typename Log>
void Report(double seconds, Log&& log) {
	const auto count = Detail::g_slot_count.load(std::memory_order_acquire);
	for (size_t i = 0; i < count; i++) {
		auto&      slot = Detail::g_slots[i];
		const auto ns   = slot.ns.exchange(0, std::memory_order_relaxed);
		const auto n    = slot.count.exchange(0, std::memory_order_relaxed);
		log(slot.name, static_cast<double>(ns) / 1e6 / seconds, static_cast<double>(n) / seconds);
	}
}

} // namespace Common::HostProfile

#define KYTY_HOST_SCOPE_CAT2(a, b) a##b
#define KYTY_HOST_SCOPE_CAT(a, b)  KYTY_HOST_SCOPE_CAT2(a, b)
#define KYTY_HOST_SCOPE(name)                                                                      \
	static ::Common::HostProfile::Slot* const KYTY_HOST_SCOPE_CAT(kyty_host_slot_, __LINE__) =    \
	    ::Common::HostProfile::Register(name);                                                     \
	const ::Common::HostProfile::Scope KYTY_HOST_SCOPE_CAT(kyty_host_scope_, __LINE__)(           \
	    KYTY_HOST_SCOPE_CAT(kyty_host_slot_, __LINE__))
