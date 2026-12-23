#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_

#include "common/abi.h"
#include "common/assert.h"
#include "common/common.h"
#include "graphics/host_gpu/vulkanCommon.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

VK_DEFINE_HANDLE(VmaAllocation)

namespace Libs::Graphics {

class CommandBuffer;
class CommandScheduler;
struct StreamBufferTestAccess;
struct GraphicContext;

enum class MemoryUsage : uint8_t {
	DeviceLocal,
	Upload,
	Download,
	Stream,
};

// KYTY_BAR_READBACK=1 (experimental): guest buffers live in CPU-mappable VRAM where the device
// offers it (resizable BAR), so a readback of GPU-written bytes waits only for the work that wrote
// them and reads the mapping, rather than draining the queue behind a copy.
[[nodiscard]] bool BarReadbackEnabled();
// KYTY_DIRECT_READ: the GPU thread's own reads of GPU-written guest memory come from mapped video
// memory, waiting only for the work that last wrote those bytes, not for a copy at the end of the
// queue. 0 (default): off. 1: on. 2: off, but each read it would make is compared with the copied
// bytes. Without mappable video memory (resizable BAR) the copy stays.
[[nodiscard]] int  DirectReadLevel();
// KYTY_BDA_READS: 0 uploads every page the game wrote before a shader that reads raw addresses; 1
// leaves out the pages such shaders have not read for a while (needs VK_EXT_external_memory_host);
// 2 uploads all and measures how many are read.
[[nodiscard]] int  BdaReadsLevel();
// Guest buffers go to mapped video memory where the device has it, and submissions make their
// writes visible there.
[[nodiscard]] bool MappedGuestBuffers();
// KYTY_HOT_SYSMEM=1 (with KYTY_BAR_READBACK): guest buffers read back often move to CPU-cached
// system memory, where the CPU reads them fast.
[[nodiscard]] bool HotSysmemEnabled();
// KYTY_ZERO_COPY=1 (needs VK_EXT_external_memory_host): guest buffers import guest memory.
[[nodiscard]] bool ZeroCopyRequested();
// KYTY_BDA_FALLBACK=1 (needs VK_EXT_external_memory_host): BDA pages that no buffer backs read the
// guest's bytes through imported backing-store memory instead of zeros.
[[nodiscard]] bool BdaFallbackRequested();

// Whether a guest buffer of `size` bytes fits in video memory now, past the budget if need be.
// Near the limit it makes one to find out: only the driver knows.
[[nodiscard]] bool GuestBufferFits(GraphicContext& graphics, uint64_t size);
// KYTY_BDA_FALLBACK: the device address of the guest bytes at host alias `alias`, or zero.
[[nodiscard]] vk::DeviceAddress BackingDeviceAddress(GraphicContext& graphics, uint64_t alias);

inline constexpr vk::BufferUsageFlags ReadFlags =
    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eUniformBuffer |
    vk::BufferUsageFlagBits::eIndexBuffer | vk::BufferUsageFlagBits::eVertexBuffer |
    vk::BufferUsageFlagBits::eIndirectBuffer;

inline constexpr vk::BufferUsageFlags AllFlags =
    ReadFlags | vk::BufferUsageFlagBits::eTransferDst | vk::BufferUsageFlagBits::eStorageBuffer;

class Buffer {
public:
	// host_cached: a guest buffer the CPU reads back often lives in CPU-cached system memory.
	// zero_copy_alias: the host alias of the guest bytes; the buffer imports that memory, so the
	// GPU reads and writes the guest's bytes in place (KYTY_ZERO_COPY). Falls back to a copy when
	// the import fails.
	Buffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
	       uint64_t cpu_address, vk::BufferUsageFlags flags, uint64_t size,
	       bool host_cached = false, uint64_t zero_copy_alias = 0);
	~Buffer();
	KYTY_CLASS_NO_COPY(Buffer);

	[[nodiscard]] vk::Buffer         Handle() const noexcept { return m_buffer; }
	[[nodiscard]] uint64_t           Size() const noexcept { return m_size; }
	[[nodiscard]] std::span<uint8_t> Mapped() const noexcept { return m_mapped; }
	[[nodiscard]] bool               IsCoherent() const noexcept { return m_coherent; }
	[[nodiscard]] bool               IsHostCached() const noexcept { return m_host_cached; }
	[[nodiscard]] bool               IsZeroCopy() const noexcept { return m_import_memory != nullptr; }
	[[nodiscard]] MemoryUsage        Usage() const noexcept { return m_usage; }
	[[nodiscard]] uint64_t           CpuAddress() const noexcept { return m_cpu_address; }
	[[nodiscard]] vk::DeviceAddress  BufferDeviceAddress() const noexcept {
		EXIT_IF(m_device_address == 0);
		return m_device_address;
	}
	[[nodiscard]] uint64_t           Offset(uint64_t address) const noexcept {
		return address - m_cpu_address;
	}
	[[nodiscard]] bool IsInBounds(uint64_t address, uint64_t size) const noexcept {
		return address >= m_cpu_address && size <= Size() &&
		       address - m_cpu_address <= Size() - size;
	}
	void               IncreaseStreamScore(int score) noexcept { stream_score += score; }
	[[nodiscard]] int  StreamScore() const noexcept { return stream_score; }
	void               Flush(uint64_t offset, uint64_t size);
	void               Invalidate(uint64_t offset, uint64_t size);
	void CopyFrom(CommandBuffer& command, const Buffer& source, uint64_t source_offset,
	              uint64_t destination_offset, uint64_t size);
	void Fill(uint64_t offset, uint64_t size, uint32_t value);
	// Gives the memory back at once. The caller knows that no GPU work uses the buffer.
	void ReleaseMemory();

	// BufferCache state lives directly on the resource.
	bool   is_deleted   = false;
	// Shaders read it through the BDA page table, where the LRU never sees the use.
	bool   bda_pinned   = false;
	// Garbage-collection tick of its last refresh from guest memory (KYTY_BDA_PIN=2).
	uint64_t bda_refresh_tick = 0;
	int    stream_score = 0;
	size_t lru_id       = 0;
	// The last tick whose commands may write the buffer; write_pending until that work records.
	uint64_t gpu_write_tick = 0;
	bool     write_pending  = false;
	// KYTY_DIRECT_READ: when its contents were last copied from other buffers.
	uint64_t join_tick = 0;
	// The guest draw or dispatch that last obtained it (CommandScheduler::GuestWork).
	uint64_t guest_work = 0;
	// Readbacks since the last garbage collection (KYTY_HOT_SYSMEM).
	uint32_t readbacks = 0;

protected:
	[[nodiscard]] GraphicContext&   Graphics() const noexcept { return *m_graphics; }
	[[nodiscard]] CommandScheduler& Scheduler() const noexcept { return *m_scheduler; }

private:
	[[nodiscard]] vk::BufferMemoryBarrier Barrier(uint64_t offset, uint64_t size,
	                                              vk::AccessFlags source,
	                                              vk::AccessFlags destination) const;

	GraphicContext*               m_graphics    = nullptr;
	CommandScheduler*             m_scheduler   = nullptr;
	MemoryUsage                   m_usage       = MemoryUsage::DeviceLocal;
	uint64_t                      m_cpu_address = 0;
	vk::DeviceAddress             m_device_address = 0;
	vk::Buffer                    m_buffer     = nullptr;
	VmaAllocation                 m_allocation = nullptr;
	bool                          m_host_cached = false;
	vk::DeviceMemory              m_import_memory = nullptr; // Imported guest memory (zero copy).
	bool                          m_import_owned  = false;   // Its own import, not a shared chunk.

	bool ImportGuestMemory(const vk::BufferCreateInfo& buffer_info, uint64_t alias);
	uint64_t                      m_size;
	bool                          m_coherent = false;
	std::span<uint8_t>            m_mapped;
};

class StreamBuffer final: public Buffer {
public:
	// A committed download range, in a buffer of its own when the ring cannot hold it. `owner`
	// keeps that buffer alive until the host reads it.
	struct Download {
		Buffer*                 buffer;
		uint8_t*                mapped;
		uint64_t                offset;
		std::unique_ptr<Buffer> owner;
	};

	StreamBuffer(GraphicContext& graphics, CommandScheduler& scheduler, MemoryUsage usage,
	             uint64_t size);

	[[nodiscard]] std::pair<uint8_t*, uint64_t> Map(uint64_t size, uint64_t alignment = 0,
	                                                bool allow_wait = true);
	void                                        Commit();
	[[nodiscard]] Download                      MapDownload(uint64_t size, uint64_t alignment);
	[[nodiscard]] uint64_t Copy(const void* source, uint64_t size, uint64_t alignment = 0);
	// Bytes the ring has moved past; a wrap skips the rest of the lap.
	[[nodiscard]] uint64_t Position() const noexcept { return m_lap_start + m_offset; }

private:
	friend struct StreamBufferTestAccess;

	struct Watch {
		uint64_t tick        = 0;
		uint64_t upper_bound = 0;
	};

	[[nodiscard]] static bool NormalizeReservation(bool coherent, uint64_t atom, uint64_t& size,
	                                               uint64_t& alignment);
	[[nodiscard]] bool        WaitPendingOperations(const std::vector<Watch>& watches,
	                                                std::optional<size_t>     invalidation_mark,
	                                                uint64_t requested_upper_bound, bool allow_wait,
	                                                size_t& wait_cursor, uint64_t& wait_bound);

	uint64_t              m_lap_start   = 0;
	uint64_t              m_offset      = 0;
	uint64_t              m_mapped_size = 0;
	std::vector<Watch>    m_current_watches;
	size_t                m_current_watch_cursor = 0;
	std::optional<size_t> m_invalidation_mark;
	std::vector<Watch>    m_previous_watches;
	size_t                m_wait_cursor = 0;
	uint64_t              m_wait_bound  = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_STREAMBUFFER_H_
