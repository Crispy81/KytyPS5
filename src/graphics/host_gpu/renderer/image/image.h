#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_

#include "common/alignment.h"
#include "common/assert.h"
#include "common/slotVector.h"
#include "common/textureLoads.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandStream.h"
#include "graphics/host_gpu/renderer/image/imageInfo.h"

#include <algorithm>
#include <atomic>
#include <compare>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class Buffer;
class CommandScheduler;
class TileManager;
struct ImageTestAccess;

using ImageId = Common::SlotId;

struct CachedImageView {
	ImageViewInfo info;
	vk::ImageView view = nullptr;
};

struct ImageUsage {
	bool render_target = false;
	bool video_out     = false;
};

struct ImageBinding {
	vk::ImageLayout  attachment_layout = vk::ImageLayout::eUndefined;
	vk::AccessFlags2 attachment_access;
	bool             is_bound      = false;
	bool             is_target     = false;
	bool             needs_rebind  = false;
	bool             force_general = false;
	bool             shader_write  = false;
	// A freed image the current draw still samples: how often its erase may be put off.
	uint8_t          keep_replaced = 0;
};

class Image final {
public:
	Image(GraphicContext& graphics, CommandScheduler& scheduler, const ImageInfo& info);
	~Image();
	KYTY_CLASS_NO_COPY(Image);

	[[nodiscard]] vk::ImageView FindView(const ImageViewInfo& view_info);
	using Barriers = std::vector<vk::ImageMemoryBarrier2>;
	[[nodiscard]] Barriers GetBarriers(vk::ImageLayout                      destination_layout,
	                                   vk::AccessFlags2                     destination_access,
	                                   vk::PipelineStageFlags2              destination_stage,
	                                   std::optional<ImageSubresourceRange> range);
	void Transit(vk::ImageLayout destination_layout, vk::AccessFlags2 destination_access,
	             std::optional<ImageSubresourceRange> range, const CommandStream& command_buffer);
	void Upload(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	            uint64_t size);
	void Download(std::span<const vk::BufferImageCopy> copies, vk::Buffer buffer, uint64_t offset,
	              uint64_t size);
	void CopyImage(Image& source);
	void Resolve(Image& source, const ImageSubresourceRange& source_range,
	             const ImageSubresourceRange& destination_range);
	void CopyImageWithBuffer(Image& source, Buffer& buffer, TileManager& tiler);
	void CopyMip(Image& source, uint32_t mip, uint32_t layer);

	void MarkCpuDirty() {
		m_cpu_dirty       = true;
		m_maybe_cpu_dirty = false;
		m_cpu_dirty_begin = 0;
		m_cpu_dirty_end   = UINT64_MAX;
		NoteChange();
		HeapChanged();
	}
	// A CPU write to [address, address + size): uploads may skip layers it does not reach.
	void MarkCpuDirtyRange(uint64_t address, uint64_t size) {
		const bool was_dirty = IsCpuDirty();
		const auto begin     = m_cpu_dirty_begin;
		const auto end       = m_cpu_dirty_end;
		MarkCpuDirty();
		if (!was_dirty) {
			m_cpu_dirty_begin = address;
			m_cpu_dirty_end   = address + size;
		} else if (begin != 0 || end != UINT64_MAX) {
			m_cpu_dirty_begin = std::min(begin, address);
			m_cpu_dirty_end   = std::max(end, address + size);
		}
	}
	// The guest bytes CPU writes reached since the last upload; the whole range when unknown.
	[[nodiscard]] uint64_t CpuDirtyBegin() const noexcept { return m_cpu_dirty_begin; }
	[[nodiscard]] uint64_t CpuDirtyEnd() const noexcept { return m_cpu_dirty_end; }

	[[nodiscard]] bool IsCpuDirty() const { return m_cpu_dirty || m_maybe_cpu_dirty; }
	[[nodiscard]] bool IsDefinitelyCpuDirty() const { return m_cpu_dirty; }
	[[nodiscard]] bool IsMaybeCpuDirty() const { return m_maybe_cpu_dirty; }
	void               MarkMaybeCpuDirty() {
		m_cpu_dirty_begin = 0;
		m_cpu_dirty_end   = UINT64_MAX;
		if (!IsCpuDirty()) {
			m_maybe_cpu_hash  = HashGuestEdges();
			m_maybe_cpu_dirty = true;
			NoteChange();
			HeapChanged();
		}
	}
	void ResolveMaybeCpuHash(uint64_t hash) {
		m_maybe_cpu_dirty = false;
		m_cpu_dirty       = hash != m_maybe_cpu_hash;
	}

	void RefreshComplete() {
		m_cpu_dirty       = false;
		m_maybe_cpu_dirty = false;
		m_cpu_dirty_begin = 0;
		m_cpu_dirty_end   = UINT64_MAX;
	}

	[[nodiscard]] bool IsGpuModified() const noexcept { return m_gpu_modified; }
	void               MarkGpuModified() noexcept { m_gpu_modified = true; }
	void               ClearGpuModified() noexcept {
		m_gpu_modified = false;
		NoteChange();
	}

	[[nodiscard]] bool IsBufferModified() const noexcept { return m_buffer_modified; }
	void               MarkBufferModified() noexcept {
		m_buffer_modified = true;
		NoteChange();
		HeapChanged();
	}
	void               ClearBufferModified() noexcept { m_buffer_modified = false; }

	[[nodiscard]] bool Overlaps(uint64_t address, uint64_t size) const noexcept {
		return info.data.address < address + size && address < info.data.End();
	}
	[[nodiscard]] bool SafeToDownload() const noexcept {
		return IsGpuModified() && !IsBufferModified() && !IsCpuDirty();
	}
	[[nodiscard]] bool IsTracked() const noexcept { return track_addr != 0 && track_addr_end != 0; }
	[[nodiscard]] uint64_t AccountedSize() const noexcept {
		return backing.image == nullptr ? 0 : Common::AlignUp(info.data.size, 1024);
	}
	[[nodiscard]] uint64_t HashGuestEdges() const;
	[[nodiscard]] vk::ImageLayout ReadLayout() const noexcept {
		return info.IsDepth() ? vk::ImageLayout::eDepthStencilReadOnlyOptimal
		                      : vk::ImageLayout::eShaderReadOnlyOptimal;
	}
	// KYTY_DRAW_REUSE: the next acquisition must check the image again. Any thread, under
	// TextureCache::m_lock; the GPU thread compares the count without it.
	void NoteChange() noexcept { changes.fetch_add(1, std::memory_order_release); }

	struct HeapChange {
		GuestRange data;
		uint64_t   serial = 0;
	};

	// Resident image heaps sample an image without rediscovering it until it changes its
	// contents, tracking, identity or layout, which queues a heap change.
	void HeapChanged() const {
		if (heap_refs.load(std::memory_order_relaxed) != 0u) {
			std::scoped_lock lock {heap_mutex};
			heap_changes.push_back({info.data, serial});
		}
	}

	// KYTY_HELD_FILTER=1: registrations and unregistrations, so heaps retry only the held
	// elements whose address one of them overlaps.
	void HeapExtentChanged() const {
		if (heap_extent_log) {
			std::scoped_lock lock {heap_mutex};
			heap_extents.push_back(info.data);
		}
	}

	static inline std::mutex              heap_mutex; // After TextureCache::m_lock.
	static inline std::vector<HeapChange> heap_changes;
	static inline std::vector<GuestRange> heap_extents;
	static inline bool                    heap_extent_log = false; // Set once at heap creation.
	static inline std::atomic<uint64_t>   serials {0};

	// Unique per image, unlike ImageId: freed slots are reused.
	const uint64_t   serial = serials.fetch_add(1u, std::memory_order_relaxed) + 1u;
	ImageInfo        info;
	VulkanImage      backing;
	std::vector<CachedImageView> views;
	ImageUsage       usage;
	ImageBinding     binding;
	bool             registered     = false;
	uint64_t         track_addr     = 0;
	uint64_t         track_addr_end = 0;
	ImageId          depth_id {};
	// Stencil associations that refer to this depth image.
	std::vector<ImageId> stencil_ids;
	// The current stencil plane's mapping into the depth image, also retained by its association.
	ImageSubresourceRange stencil_subresources;
	// Layer that the first slice of info.metadata's HTile belongs to.
	uint32_t              metadata_layer = 0;
	uint64_t         tick_accessed_last = 0;
	// KYTY_REUPLOAD_TEXTURES test: the GC tick of the last forced upload.
	uint64_t         forced_upload_tick = ~uint64_t {0};
	// Guest bytes of each layer when the first CPU write faulted (track_array_layer_writes).
	std::vector<uint64_t> layer_hashes;
	// Start from zeros instead of the stale guest bytes (track_array_layer_writes).
	bool zero_init = false;
	size_t           lru_id             = 0;
	// Counts GPU write bindings; a raw buffer read already given the image's data at this count
	// skips the download.
	uint64_t         gpu_write_serial = 1;
	uint64_t         raw_sync_serial  = 0;
	// The garbage-collector frame of the last GPU write binding.
	uint64_t         tick_gpu_written = 0;
	// KYTY_DRAW_REUSE: what an acquisition left behind, valid while `changes` holds. GPU thread.
	struct Acquired {
		uint64_t tick    = ~uint64_t {0}; // The garbage-collector frame.
		uint32_t changes = 0;
	};
	struct AcquiredTarget: Acquired {
		uint64_t             dirty_generation = 0; // Buffer writes recorded by then.
		uint64_t             meta_changes     = 0;
		uint32_t             image_layer      = 0;
		vk::Format           format           = vk::Format::eUndefined;
		GuestRange           data;
		GuestRange           stencil;
		ImageMetadataInfo    metadata;
		ImageSubresources    resources;
		ImageId              plane {};
		uint64_t             plane_serial  = 0;
		uint32_t             plane_changes = 0;
		bool                 plane_written = false;
	};
	std::atomic<uint32_t> changes {0};
	Acquired              acquired;
	AcquiredTarget        acquired_target;
	// For TextureLoads: the last texture descriptor's levels, zero sizes when unknown.
	uint64_t                     full_size = 0;
	uint64_t                     used_size = 0;
	uint32_t                     used_base = 0;
	bool                         used_min_lod = false;
	Common::TextureLoads::Levels used_levels  = Common::TextureLoads::Levels::AllUsed;
	// Resident image heap elements that select this image.
	std::atomic<uint32_t> heap_refs {0};

private:
	friend struct ImageTestAccess;

	[[nodiscard]] static uint32_t             CopyRows(uint64_t row_size, uint32_t rows,
	                                                   uint64_t capacity) noexcept;
	[[nodiscard]] static std::pair<uint32_t, uint32_t>
	SanitizeCopyLayers(const Image& source, const Image& destination, uint32_t depth);

	GraphicContext&   m_graphics;
	CommandScheduler& m_scheduler;
	uint64_t          m_maybe_cpu_hash  = 0;
	uint64_t          m_cpu_dirty_begin = 0;
	uint64_t          m_cpu_dirty_end   = UINT64_MAX;
	bool              m_cpu_dirty       = false;
	bool              m_maybe_cpu_dirty = false;
	bool              m_gpu_modified    = false;
	bool              m_buffer_modified = false;
};

namespace ImageOps {

void                                 Validate(const ImageInfo& info);
[[nodiscard]] Prospero::BufferFormat RenderTargetTransferFormat(uint32_t bytes_per_element);

} // namespace ImageOps

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_IMAGE_H_
