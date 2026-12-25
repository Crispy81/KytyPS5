#include "graphics/host_gpu/spareMemory.h"

#include "common/freezeTrace.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"

#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>

namespace Libs::Graphics::SpareMemory {

namespace {

// What two allocations must have in common to stand for each other.
struct Shape {
	VkDeviceSize          size  = 0;
	uint32_t              type  = 0;
	VkMemoryAllocateFlags flags = 0;

	bool operator==(const Shape&) const = default;
};

// False for an allocation with anything else attached, such as the image it is dedicated to.
bool Describe(const VkMemoryAllocateInfo& info, Shape& shape) {
	shape = {info.allocationSize, info.memoryTypeIndex, 0};
	if (info.pNext == nullptr) {
		return true;
	}
	const auto* flags = static_cast<const VkMemoryAllocateFlagsInfo*>(info.pNext);
	if (flags->sType != VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO || flags->pNext != nullptr ||
	    flags->deviceMask != 0) {
		return false;
	}
	shape.flags = flags->flags;
	return true;
}

struct State {
	PFN_vkAllocateMemory allocate = nullptr;
	PFN_vkFreeMemory     free     = nullptr;
	uint64_t             block_size = 0;
	uint32_t             type_mask  = 0;

	std::mutex              mutex; // Everything below.
	std::condition_variable wake;
	VkDevice                device = VK_NULL_HANDLE;
	bool                    wants  = false; // A block was asked for.
	Shape                   wanted;
	bool                    failed   = false; // The driver refused; wait for the next request.
	bool                    room     = false;
	bool                    stopping = false;
	VkDeviceMemory          spare    = VK_NULL_HANDLE;
	Shape                   spare_shape;
	std::thread             helper;
	uint64_t                taken  = 0;
	uint64_t                missed = 0;
	uint32_t                logged = 0;
};

// Never destroyed: an exit without Stop leaves the helper waiting.
State& GetState() {
	static auto* state = new State;
	return *state;
}

double Milliseconds(std::chrono::steady_clock::time_point start) {
	return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
	    .count();
}

void Help() {
	::Common::HostProfile::g_muted = true;
	auto&      state = GetState();
	const auto stale = [&state] {
		return state.spare != VK_NULL_HANDLE && (!state.room || !(state.spare_shape == state.wanted));
	};
	const auto missing = [&state] {
		return state.spare == VK_NULL_HANDLE && state.room && state.wants && !state.failed;
	};
	std::unique_lock lock(state.mutex);
	for (;;) {
		state.wake.wait(lock, [&] { return state.stopping || stale() || missing(); });
		if (state.stopping) {
			return;
		}
		const auto device = state.device;
		if (stale()) {
			const auto memory = std::exchange(state.spare, VK_NULL_HANDLE);
			lock.unlock();
			state.free(device, memory, nullptr);
			lock.lock();
			continue;
		}
		const auto shape = state.wanted;
		lock.unlock();
		VkMemoryAllocateFlagsInfo flags {};
		flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
		flags.flags = shape.flags;
		VkMemoryAllocateInfo info {};
		info.sType               = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
		info.pNext               = shape.flags != 0 ? &flags : nullptr;
		info.allocationSize      = shape.size;
		info.memoryTypeIndex     = shape.type;
		VkDeviceMemory memory    = VK_NULL_HANDLE;
		const auto     start     = std::chrono::steady_clock::now();
		const auto     result    = state.allocate(device, &info, nullptr, &memory);
		const auto     ms        = Milliseconds(start);
		lock.lock();
		if (result == VK_SUCCESS) {
			state.spare       = memory;
			state.spare_shape = shape;
		} else {
			state.failed = true;
		}
		if (state.logged < 400) {
			state.logged++;
			LOGF("SpareBlock: helper: %" PRIu64 " MiB of type %u, %.1f ms, result %d\n",
			     static_cast<uint64_t>(shape.size) >> 20u, shape.type, ms, static_cast<int>(result));
		}
	}
}

// The allocator's vkAllocateMemory.
VKAPI_ATTR VkResult VKAPI_CALL Allocate(VkDevice device, const VkMemoryAllocateInfo* info,
                                        const VkAllocationCallbacks* callbacks,
                                        VkDeviceMemory*              memory) {
	auto&      state = GetState();
	Shape      shape;
	const bool block = state.block_size != 0 && callbacks == nullptr && Describe(*info, shape) &&
	                   shape.size >= state.block_size && shape.type < 32u &&
	                   (state.type_mask & (1u << shape.type)) != 0;
	if (block) {
		std::unique_lock lock(state.mutex);
		state.device = device;
		state.wanted = shape;
		state.wants  = true;
		state.failed = false;
		if (state.spare != VK_NULL_HANDLE && state.spare_shape == shape) {
			*memory = std::exchange(state.spare, VK_NULL_HANDLE);
			state.taken++;
			if (state.logged < 400) {
				state.logged++;
				LOGF("SpareBlock: %" PRIu64 " MiB taken from the spare (%" PRIu64 " taken, %" PRIu64
				     " not)\n",
				     static_cast<uint64_t>(shape.size) >> 20u, state.taken, state.missed);
			}
			lock.unlock();
			state.wake.notify_one();
			return VK_SUCCESS;
		}
		state.missed++;
	}
	const auto start  = std::chrono::steady_clock::now();
	const auto result = state.allocate(device, info, callbacks, memory);
	const auto ms     = Milliseconds(start);
	if (ms >= 1.0) {
		::Common::FreezeTrace::NoteEvent(block ? "card-block" : "card-memory",
		                                 static_cast<uint64_t>(ms * 1e6), info->allocationSize,
		                                 info->memoryTypeIndex);
	}
	if (block) {
		// Only now: next to this call the helper's would slow it down.
		state.wake.notify_one();
	}
	return result;
}

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SPARE_BLOCK");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

PFN_vkAllocateMemory Start(uint64_t block_size, uint32_t type_mask) {
	auto& state    = GetState();
	state.allocate = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory;
	state.free     = VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory;
	if (state.allocate == nullptr || state.free == nullptr) {
		return nullptr;
	}
	const bool spares = Enabled() && block_size != 0 && type_mask != 0;
	state.block_size  = spares ? block_size : 0;
	state.type_mask   = spares ? type_mask : 0;
	if (spares && !state.helper.joinable()) {
		state.stopping = false;
		state.helper   = std::thread(Help);
		LOGF("SpareBlock: on, blocks of %" PRIu64 " MiB or more, memory types 0x%x\n",
		     block_size >> 20u, type_mask);
	}
	return Allocate;
}

void Stop() {
	auto& state = GetState();
	if (!state.helper.joinable()) {
		return;
	}
	{
		std::scoped_lock lock(state.mutex);
		state.stopping = true;
	}
	state.wake.notify_one();
	state.helper.join();
	(void)Release();
	state.block_size = 0;
}

void Update(uint64_t room) {
	auto& state = GetState();
	if (state.block_size == 0) {
		return;
	}
	{
		std::scoped_lock lock(state.mutex);
		// Kept down to half of what it takes to get one, so that it does not come and go.
		const bool held = state.spare != VK_NULL_HANDLE;
		const bool now  = room >= (held ? uint64_t {512} << 20u
		                                : (uint64_t {1} << 30u) + state.block_size);
		if (now == state.room) {
			return;
		}
		state.room = now;
	}
	state.wake.notify_one();
}

bool Release() {
	auto&          state  = GetState();
	VkDeviceMemory memory = VK_NULL_HANDLE;
	VkDevice       device = VK_NULL_HANDLE;
	{
		std::scoped_lock lock(state.mutex);
		memory     = std::exchange(state.spare, VK_NULL_HANDLE);
		device     = state.device;
		state.room = false; // Until the next Update.
	}
	if (memory == VK_NULL_HANDLE) {
		return false;
	}
	state.free(device, memory, nullptr);
	return true;
}

uint64_t Bytes() {
	auto& state = GetState();
	if (state.block_size == 0) {
		return 0;
	}
	std::scoped_lock lock(state.mutex);
	return state.spare != VK_NULL_HANDLE ? state.spare_shape.size : 0;
}

} // namespace Libs::Graphics::SpareMemory
