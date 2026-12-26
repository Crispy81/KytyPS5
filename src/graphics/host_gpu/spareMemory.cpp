#include "graphics/host_gpu/spareMemory.h"

#include "common/freezeTrace.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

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

// One memory type's spare block.
struct Kind {
	bool           wants  = false; // A block was asked for.
	bool           failed = false; // The driver refused; wait for the next request.
	Shape          wanted;
	VkDeviceMemory spare   = VK_NULL_HANDLE;
	void*          pointer = nullptr; // Where it is mapped, for a type the CPU can write.
	Shape          spare_shape;
};

struct State {
	PFN_vkAllocateMemory allocate = nullptr;
	PFN_vkFreeMemory     free     = nullptr;
	PFN_vkMapMemory      map      = nullptr;
	PFN_vkUnmapMemory    unmap    = nullptr;
	uint64_t             block_size  = 0;
	uint32_t             type_mask   = 0;
	uint32_t             mapped_mask = 0; // Those of type_mask whose blocks are mapped ahead.

	std::mutex              mutex; // Everything below.
	std::condition_variable wake;
	VkDevice                device = VK_NULL_HANDLE;
	std::array<Kind, 32>    kinds {};
	uint32_t                limit    = 0; // How many spares there is room for.
	std::chrono::steady_clock::time_point short_since {}; // Zero while there is room for `limit`.
	std::chrono::steady_clock::time_point dropped {};     // Zero until the first time.
	std::chrono::seconds                  pause {0};      // From then until more are made.
	std::chrono::steady_clock::time_point reported {};
	uint64_t                              made   = 0;
	uint64_t                              drops  = 0;
	uint64_t                              lines  = 0; // `taken` + `missed` + `made` + `drops` reported.
	bool                    stopping = false;
	std::thread             helper;
	// Blocks handed out that are mapped already, until the allocator maps or frees them.
	std::vector<std::pair<VkDeviceMemory, void*>> ready;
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

// Under the state's mutex: the first type whose spare has to go (`stale`) or to be made, or null.
Kind* FindWork(State& state, bool stale) {
	uint32_t rank = 0; // With room for some of them only, the lower types keep theirs.
	for (auto& kind: state.kinds) {
		if (!kind.wants) {
			continue;
		}
		const bool allowed = rank++ < state.limit;
		const bool held    = kind.spare != VK_NULL_HANDLE;
		if (stale ? held && (!allowed || !(kind.spare_shape == kind.wanted))
		          : !held && allowed && !kind.failed) {
			return &kind;
		}
	}
	return nullptr;
}

// The pointer to a block that was handed out mapped, once.
void* TakeReady(VkDeviceMemory memory) {
	auto&            state = GetState();
	std::scoped_lock lock(state.mutex);
	const auto       found = std::ranges::find(state.ready, memory,
	                                           &std::pair<VkDeviceMemory, void*>::first);
	if (found == state.ready.end()) {
		return nullptr;
	}
	auto* const pointer = found->second;
	state.ready.erase(found);
	return pointer;
}

void Help() {
	::Common::HostProfile::g_muted = true;
	auto&            state = GetState();
	std::unique_lock lock(state.mutex);
	for (;;) {
		state.wake.wait(lock, [&state] {
			return state.stopping || FindWork(state, true) != nullptr ||
			       FindWork(state, false) != nullptr;
		});
		if (state.stopping) {
			return;
		}
		const auto device = state.device;
		if (auto* const old = FindWork(state, true); old != nullptr) {
			const auto memory = std::exchange(old->spare, VK_NULL_HANDLE);
			old->pointer      = nullptr;
			lock.unlock();
			state.free(device, memory, nullptr); // Also ends its mapping.
			lock.lock();
			continue;
		}
		auto&      kind  = *FindWork(state, false); // Only this thread fills it.
		const auto shape = kind.wanted;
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
		auto           result    = state.allocate(device, &info, nullptr, &memory);
		const auto     ms        = Milliseconds(start);
		void*          pointer   = nullptr;
		double         map_ms    = 0.0;
		if (result == VK_SUCCESS && (state.mapped_mask & (1u << shape.type)) != 0) {
			const auto map_start = std::chrono::steady_clock::now();
			result = state.map(device, memory, 0, VK_WHOLE_SIZE, 0, &pointer);
			map_ms = Milliseconds(map_start);
			if (result != VK_SUCCESS) {
				state.free(device, memory, nullptr);
				pointer = nullptr;
			}
		}
		lock.lock();
		if (result == VK_SUCCESS) {
			state.made++;
			kind.spare       = memory;
			kind.pointer     = pointer;
			kind.spare_shape = shape;
		} else {
			kind.failed = true;
		}
		if (state.logged < 400) {
			state.logged++;
			LOGF("SpareBlock: helper: %" PRIu64 " MiB of type %u, %.1f ms, mapping %.1f ms, result %d\n",
			     static_cast<uint64_t>(shape.size) >> 20u, shape.type, ms, map_ms,
			     static_cast<int>(result));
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
		auto& kind   = state.kinds[shape.type];
		state.device = device;
		kind.wanted  = shape;
		kind.wants   = true;
		kind.failed  = false;
		if (kind.spare != VK_NULL_HANDLE && kind.spare_shape == shape) {
			*memory = std::exchange(kind.spare, VK_NULL_HANDLE);
			if (auto* const pointer = std::exchange(kind.pointer, nullptr); pointer != nullptr) {
				state.ready.emplace_back(*memory, pointer);
			}
			state.taken++;
			if (state.logged < 400) {
				state.logged++;
				LOGF("SpareBlock: %" PRIu64 " MiB of type %u taken from the spare (%" PRIu64
				     " taken, %" PRIu64 " not)\n",
				     static_cast<uint64_t>(shape.size) >> 20u, shape.type, state.taken, state.missed);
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

// The allocator's vkMapMemory.
VKAPI_ATTR VkResult VKAPI_CALL Map(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset,
                                   VkDeviceSize size, VkMemoryMapFlags flags, void** data) {
	auto& state = GetState();
	if (auto* const pointer = TakeReady(memory); pointer != nullptr) {
		if (offset == 0 && size == VK_WHOLE_SIZE && flags == 0) {
			*data = pointer;
			return VK_SUCCESS;
		}
		state.unmap(device, memory); // Another view is wanted; memory is mapped once at a time.
	}
	const auto start  = std::chrono::steady_clock::now();
	const auto result = state.map(device, memory, offset, size, flags, data);
	if (const auto ms = Milliseconds(start); ms >= 1.0) {
		::Common::FreezeTrace::NoteEvent("map-memory", static_cast<uint64_t>(ms * 1e6),
		                                 size == VK_WHOLE_SIZE ? 0 : size);
	}
	return result;
}

// The allocator's vkFreeMemory.
VKAPI_ATTR void VKAPI_CALL Free(VkDevice device, VkDeviceMemory memory,
                                const VkAllocationCallbacks* callbacks) {
	(void)TakeReady(memory); // Freeing ends the mapping; the handle can come back.
	const auto start = std::chrono::steady_clock::now();
	GetState().free(device, memory, callbacks);
	if (const auto ms = Milliseconds(start); ms >= 1.0) {
		::Common::FreezeTrace::NoteEvent("free-memory", static_cast<uint64_t>(ms * 1e6));
	}
}

} // namespace

bool Enabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SPARE_BLOCK");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

Functions Start(uint64_t block_size, uint32_t type_mask, uint32_t mapped_mask) {
	auto& state    = GetState();
	state.allocate = VULKAN_HPP_DEFAULT_DISPATCHER.vkAllocateMemory;
	state.free     = VULKAN_HPP_DEFAULT_DISPATCHER.vkFreeMemory;
	state.map      = VULKAN_HPP_DEFAULT_DISPATCHER.vkMapMemory;
	state.unmap    = VULKAN_HPP_DEFAULT_DISPATCHER.vkUnmapMemory;
	if (state.allocate == nullptr || state.free == nullptr || state.map == nullptr ||
	    state.unmap == nullptr) {
		return {};
	}
	type_mask |= mapped_mask;
	const bool spares = Enabled() && block_size != 0 && type_mask != 0;
	state.block_size  = spares ? block_size : 0;
	state.type_mask   = spares ? type_mask : 0;
	state.mapped_mask = spares ? mapped_mask : 0;
	if (spares && !state.helper.joinable()) {
		state.stopping = false;
		state.helper   = std::thread(Help);
		LOGF("SpareBlock: on, blocks of %" PRIu64 " MiB or more, memory types 0x%x, mapped ahead 0x%x\n",
		     block_size >> 20u, type_mask, mapped_mask);
	}
	return {Allocate, Free, Map};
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

namespace {
// Under the state's mutex: fewer spares from now on, and longer until there are more each time they
// did not last a minute.
void Drop(State& state, uint32_t limit, std::chrono::steady_clock::time_point now) {
	using namespace std::chrono_literals;
	if (limit >= state.limit) {
		return;
	}
	const bool again  = state.dropped != std::chrono::steady_clock::time_point {} &&
	                    now - state.dropped < state.pause + 60s;
	state.pause       = again ? std::min<std::chrono::seconds>(state.pause * 2, 160s) : 10s;
	state.dropped     = now;
	state.short_since = {};
	state.limit       = limit;
	state.drops++;
}
} // namespace

void Update(uint64_t room, uint64_t free) {
	auto& state = GetState();
	if (state.block_size == 0) {
		return;
	}
	{
		std::scoped_lock lock(state.mutex);
		using namespace std::chrono_literals;
		const auto now   = std::chrono::steady_clock::now();
		const auto none  = std::chrono::steady_clock::time_point {};
		const auto most  = static_cast<uint32_t>(std::popcount(state.type_mask));
		const auto old   = state.limit;
		auto       limit = old;
		if (state.dropped == none || now - state.dropped >= state.pause) {
			while (limit < most && free >= (uint64_t {1} << 30u) + state.block_size * (limit + 1)) {
				limit++;
			}
		}
		if (limit > old) {
			state.limit       = limit;
			state.short_since = none;
		} else {
			// Kept down to far less than what it takes to get one, so that they do not come and go.
			while (limit > 0 && room < (uint64_t {128} << 20u) + state.block_size * limit) {
				limit--;
			}
			if (limit == old) {
				state.short_since = none;
			} else if (state.short_since == none) {
				state.short_since = now;
			} else if (now - state.short_since >= 2s) {
				Drop(state, limit, now);
			}
		}
		if (state.limit != old && state.logged < 400) {
			state.logged++;
			LOGF("SpareBlock: room for %u, was %u: %" PRIu64 " MiB of room, %" PRIu64
			     " MiB of it free, pause %d s\n",
			     state.limit, old, room >> 20u, free >> 20u, static_cast<int>(state.pause.count()));
		}
		const auto lines = state.taken + state.missed + state.made + state.drops;
		if (now - state.reported >= 5s && lines != state.lines) {
			state.reported = now;
			state.lines    = lines;
			LOGF("SpareBlock: so far %" PRIu64 " made, %" PRIu64 " taken, %" PRIu64
			     " asked for without one, given up %" PRIu64 " times | room for %u, %" PRIu64
			     " MiB of room, %" PRIu64 " MiB of it free\n",
			     state.made, state.taken, state.missed, state.drops, state.limit, room >> 20u,
			     free >> 20u);
		}
		if (state.limit == old) {
			return;
		}
	}
	state.wake.notify_one();
}

bool Release() {
	auto&                       state  = GetState();
	VkDevice                    device = VK_NULL_HANDLE;
	std::vector<VkDeviceMemory> spares;
	{
		std::scoped_lock lock(state.mutex);
		for (auto& kind: state.kinds) {
			if (kind.spare != VK_NULL_HANDLE) {
				spares.push_back(std::exchange(kind.spare, VK_NULL_HANDLE));
				kind.pointer = nullptr;
			}
		}
		device      = state.device;
		Drop(state, 0, std::chrono::steady_clock::now());
	}
	for (const auto memory: spares) {
		state.free(device, memory, nullptr);
	}
	return !spares.empty();
}

uint64_t Bytes() {
	auto& state = GetState();
	if (state.block_size == 0) {
		return 0;
	}
	std::scoped_lock lock(state.mutex);
	uint64_t         bytes = 0;
	for (const auto& kind: state.kinds) {
		bytes += kind.spare != VK_NULL_HANDLE ? kind.spare_shape.size : 0;
	}
	return bytes;
}

} // namespace Libs::Graphics::SpareMemory
