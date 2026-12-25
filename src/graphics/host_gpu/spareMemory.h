#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_SPAREMEMORY_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_SPAREMEMORY_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

// KYTY_SPARE_BLOCK=1: a helper thread keeps one block of video memory ready for each memory type in
// use, of the size the allocator asked for last, so that the thread that draws does not wait for the
// driver (25-30 ms for 256 MiB). A block the CPU writes is mapped ahead as well. The allocator's
// vkAllocateMemory, vkMapMemory and vkFreeMemory calls come through here: one that matches a spare
// block gets it, every other goes to the driver as before.
namespace Libs::Graphics::SpareMemory {

[[nodiscard]] bool Enabled();
// The functions to give the allocator, null when the driver's cannot be found.
struct Functions {
	PFN_vkAllocateMemory allocate = nullptr;
	PFN_vkFreeMemory     free     = nullptr;
	PFN_vkMapMemory      map      = nullptr;
};
// Before the allocator is created. Blocks of `block_size` or more in the memory types of
// `type_mask` and `mapped_mask` get a spare, those of `mapped_mask` a mapped one; no types only
// times the calls.
[[nodiscard]] Functions Start(uint64_t block_size, uint32_t type_mask, uint32_t mapped_mask);
// Before the allocator is destroyed: ends the helper and frees the spare blocks.
void Stop();
// Each frame, with the bytes left before the caches start to free memory, `free` of them in use for
// nothing else. The spare blocks are made while `free` is ample and kept until `room` has been
// short for a while: the driver reports a smaller budget for moments at a time.
void Update(uint64_t room, uint64_t free);
// Gives the spare blocks back to the driver at once. False when there were none.
bool Release();
// Bytes of the spare blocks, which the allocator does not know of.
[[nodiscard]] uint64_t Bytes();

} // namespace Libs::Graphics::SpareMemory

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_SPAREMEMORY_H_
