#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDRECORDER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDRECORDER_H_

#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <new>
#include <source_location>
#include <span>
#include <thread>
#include <type_traits>
#include <utility>

namespace Libs::Graphics {

// KYTY_RECORD_THREAD=1: the Vulkan calls of draws and dispatches are made by a second thread. The
// GPU thread writes them to a ring; whoever needs the command buffer itself drains the ring first
// (CommandBuffer::Handle), so the calls keep their order and never overlap.
//
// Push, Copy, Publish and Drain are for one thread at a time, like the command buffer itself.
class CommandRecorder {
public:
	explicit CommandRecorder(uint64_t capacity = uint64_t {8} << 20u); // A power of two.
	~CommandRecorder();
	KYTY_CLASS_NO_COPY(CommandRecorder);

	[[nodiscard]] static bool Enabled();

	// The command buffer later commands go to. Nothing may be queued.
	void SetTarget(vk::CommandBuffer target);
	// The same in the queue: the commands pushed after this go to it.
	void PushTarget(vk::CommandBuffer target) {
		Push([this, target](vk::CommandBuffer /*before*/) { m_target = target; });
	}
	// For a pushed command that submitted a command buffer: how long that took.
	void NoteSubmission(uint64_t ns) {
		m_submissions.fetch_add(1, std::memory_order_relaxed);
		m_submit_ns.fetch_add(ns, std::memory_order_relaxed);
	}

	// Queues function(command buffer). It is copied as bytes; what it points to must come from Copy
	// or outlive the command.
	template <typename Function>
	void Push(const Function& function) {
		static_assert(std::is_trivially_copyable_v<Function> &&
		              std::is_trivially_destructible_v<Function> && alignof(Function) <= Alignment);
		auto* const place = Reserve(sizeof(Function), [](vk::CommandBuffer target, const std::byte* data) {
			(*std::launder(reinterpret_cast<const Function*>(data)))(target);
		});
		::new (static_cast<void*>(place)) Function(function);
		m_commands++;
		if (m_write_local - m_published >= PublishBytes) {
			Publish();
		}
	}

	// Copies items for the next pushed command, which must follow; they live until it has run.
	template <typename T>
	[[nodiscard]] const T* Copy(std::span<const T> items) {
		static_assert(std::is_trivially_copyable_v<T> && alignof(T) <= Alignment);
		if (items.empty()) {
			return nullptr;
		}
		auto* const place = Reserve(items.size_bytes(), nullptr);
		std::memcpy(place, items.data(), items.size_bytes());
		return std::launder(reinterpret_cast<const T*>(place));
	}
	template <typename T>
	[[nodiscard]] const T* Copy(const T* items, size_t count) {
		return items == nullptr ? nullptr : Copy(std::span<const T>(items, count));
	}

	// Commands were pushed since the last drain, so the command buffer is not the caller's.
	[[nodiscard]] bool Recording() const { return m_write_local != m_drained; }

	// Lets the thread see everything pushed so far.
	void Publish();
	// Returns once every pushed command has run.
	void Drain(const std::source_location& where = std::source_location::current()) {
		if (Recording()) {
			DrainQueued(where);
		}
	}

	// Takes what happened since the last call; the returned function logs it, on any thread.
	[[nodiscard]] std::function<void()> TakeReport(double seconds);

private:
	using Run = void (*)(vk::CommandBuffer, const std::byte*);

	static constexpr size_t   Alignment    = 16;
	static constexpr uint64_t PublishBytes = 2048;

	// Null `run`: bytes to step over. Their space is freed with the next command.
	struct alignas(Alignment) Header {
		Run      run;
		uint64_t size;
	};
	static_assert(sizeof(Header) == Alignment);

	struct Waits {
		uint64_t count = 0;
		uint64_t ns    = 0;
	};

	std::byte* Reserve(size_t bytes, Run run);
	void       WaitForSpace(uint64_t bytes);
	void       DrainQueued(const std::source_location& where);
	void       ThreadRun();

	const uint64_t               m_capacity;
	std::unique_ptr<std::byte[]> m_storage;
	std::byte*                   m_ring = nullptr;

	// The pushing thread's.
	uint64_t m_write_local = 0;
	uint64_t m_published   = 0;
	uint64_t m_drained     = 0;
	uint64_t m_read_seen   = 0;
	uint64_t m_commands    = 0;
	uint64_t m_full        = 0;
	std::map<std::pair<const char*, uint32_t>, Waits> m_waits;

	// Set while nothing is queued, where the release of m_write makes it visible to the thread, or
	// by the thread itself.
	vk::CommandBuffer m_target = nullptr;

	alignas(64) std::atomic<uint64_t> m_write {0};
	alignas(64) std::atomic<uint64_t> m_read {0};
	alignas(64) std::atomic<bool>     m_sleeping {false};
	std::atomic<uint32_t>             m_wake {0};
	std::atomic<bool>                 m_stop {false};
	std::atomic<uint64_t>             m_busy_ns {0};
	std::atomic<uint64_t>             m_sleeps {0};
	std::atomic<uint64_t>             m_submissions {0};
	std::atomic<uint64_t>             m_submit_ns {0};
	std::thread                       m_thread;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_COMMANDRECORDER_H_
