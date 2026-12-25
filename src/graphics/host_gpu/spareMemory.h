#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_SPAREMEMORY_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_SPAREMEMORY_H_

#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>

// KYTY_SPARE_BLOCK=1: a helper thread keeps one block of video memory ready, of the size and kind
// the allocator asked for last, so that the thread that draws does not wait for the driver (25-30
// ms for 256 MiB). The allocator's vkAllocateMemory calls come through here: one that matches the
// spare block gets it, every other goes to the driver as before.
namespace Libs::Graphics::SpareMemory {

[[nodiscard]] bool Enabled();
// Before the allocator is created. Blocks of `block_size` or more in the memory types of
// `type_mask` get a spare; 0 only times the allocations. The function to give the allocator, null
// when the driver's cannot be found.
[[nodiscard]] PFN_vkAllocateMemory Start(uint64_t block_size, uint32_t type_mask);
// Before the allocator is destroyed: ends the helper and frees the spare block.
void Stop();
// Each frame, with the bytes left before the caches start to free memory. The spare block is given
// up while there is little.
void Update(uint64_t room);
// Gives the spare block back to the driver at once. False when there was none.
bool Release();
// Bytes of the spare block, which the allocator does not know of.
[[nodiscard]] uint64_t Bytes();

} // namespace Libs::Graphics::SpareMemory

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_SPAREMEMORY_H_
