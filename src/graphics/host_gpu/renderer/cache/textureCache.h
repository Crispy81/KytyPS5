#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "common/smallVector.h"
#include "common/textureLoads.h"
#include "common/writeWatch.h"
#include "graphics/host_gpu/pageManager.h"
#include "graphics/host_gpu/regionManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/resolveStamp.h"
#include "graphics/host_gpu/renderer/image/blitHelper.h"
#include "graphics/host_gpu/renderer/image/image.h"
#include "graphics/host_gpu/renderer/image/tiler.h"

#include <algorithm>
#include <atomic>
#include <bitset>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Libs::Graphics {

// Logs every texture-cache lookup, guest upload and free, and every draw and dispatch, for whole
// frames starting at the next frame boundary.
void TextureCacheTraceFrames(uint32_t frames) noexcept;
// True while the F9 trace is recording a frame.
bool TextureCacheTraceActive() noexcept;
// Marks the end of a traced draw or dispatch; the images it wrote are snapshotted next.
// Returns the work's sequence number in the trace (0 when no trace runs).
uint32_t TextureCacheTraceWork(const char* kind, uint64_t shader, uint64_t secondary);
// Adds an image the current draw writes to its snapshot even when the texture cache was not
// asked for it again (a depth target kept bound across draws).
void TextureCacheTraceNoteWritten(Common::SlotId id);


struct GraphicContext;
struct GcLevels;
class Buffer;
class BufferCache;
class CommandBuffer;
class CommandScheduler;
class RenderExecutor;
class ResolveCache;
class TextureCache;
struct TextureCacheTestAccess;

namespace BcAlias {
[[nodiscard]] bool Matches(const ImageInfo& requested, const ImageInfo& cached);
[[nodiscard]] bool Publish(TextureCache& cache, Image& image);
void Resolve(TextureCache& cache, ImageId cached, ImageId merged);
} // namespace BcAlias

class TextureCache {
public:
	// KYTY_PROBE_CUBE: the probed pixel's cube, every tick; files only when its blocks change.
	void ProbeCubeSnapshot(ImageId id, uint64_t tick);
	enum class BindingType : uint8_t { Texture, Storage, RenderTarget, DepthTarget, VideoOut };

	struct ImageDesc {
		ImageInfo     info;
		ImageViewInfo view_info;
		BindingType   type = BindingType::Texture;
		bool          heap = false; // PS5: resolved for a resident image heap.
		// Layer of the cached image that holds the descriptor's layer 0; set by FindImage with
		// Config::ArrayViewOffsetEnabled(). view_info.base_layer already includes it.
		uint32_t      image_layer = 0;
		// PS5: set by FindImage.
		ResolveStamp stamp;
		// For TextureLoads: guest bytes with every level and from BASE_LEVEL on, 0 when unknown.
		uint64_t                     full_size  = 0;
		uint64_t                     used_size  = 0;
		uint32_t                     guest_base = 0;
		Common::TextureLoads::Levels levels     = Common::TextureLoads::Levels::AllUsed;
	};

	TextureCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	             BufferCache& buffer_cache, ResolveCache& resolve_cache);
	~TextureCache();
	KYTY_CLASS_NO_COPY(TextureCache);

	[[nodiscard]] ImageId       FindImage(ImageDesc& desc, bool exact_format = false);
	// KYTY_RESIDENT_MIPS=1: a block-compressed texture's image holds only the levels its descriptor
	// can select. A game that streams textures reserves the address range of the whole texture,
	// fills the small levels and raises BASE_LEVEL past the rest (Jedi: Survivor loaded gigabytes
	// of unfilled levels in one frame, ran out of video memory and loaded them again and again).
	[[nodiscard]] static bool ResidentMipsEnabled();
	// How many levels of `full` the largest cached image of the same texture leaves out, when fewer
	// than `skip`; else `skip`. gpu_written: whether an unrelated image over it was GPU-written.
	[[nodiscard]] uint32_t FindLargerLevels(const ImageInfo& full, uint32_t skip, bool& gpu_written);
	void                   ReportMemory(uint64_t buffer_bytes);
	void                        UpdateImage(ImageId id);
	[[nodiscard]] ImageId       FindImageFromRange(uint64_t address, uint64_t size,
	                                               bool ensure_valid = true);
	// `known`: the view the image gave for this description before (KYTY_BIND_MEMO), or null.
	[[nodiscard]] vk::ImageView FindTexture(ImageId id, const ImageDesc& desc,
	                                        vk::ImageView known = nullptr);
	[[nodiscard]] vk::ImageView FindRenderTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] vk::ImageView FindDepthTarget(ImageId id, const ImageDesc& desc);
	[[nodiscard]] Image&        GetImage(ImageId id) {
		auto& image = m_slot_images[id];
		TouchImage(image);
		return image;
	}
	void MarkGpuWritten(ImageId id);

	[[nodiscard]] bool ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
	                                        uint32_t packed_clear);
	void               InvalidateMemory(uint64_t address, uint64_t size);
	// KYTY_COPY_IMAGE_RESTORE: a guest copy over a whole image. True when guest memory already
	// holds the copied bytes, and the image's next use takes their texels from the card instead of
	// uploading them. Otherwise the caller copies, and the next upload keeps its texels.
	[[nodiscard]] bool RestoreCopy(uint64_t address, uint64_t source, uint64_t size);
	void               ReportRestores(double seconds);
	// GPU commands write [address, address + size) in the buffer cache. exact: they write every
	// byte of it, as copies and fills do; a shader's range only bounds what it may write.
	void               InvalidateMemoryFromGPU(uint64_t address, uint64_t size, bool exact = false);
	// Writes a copy into whole levels of one layer of a GPU-written image straight into it, and
	// returns false for any other copy.
	[[nodiscard]] bool CopyToImage(uint64_t address, uint64_t source, uint64_t size);
	[[nodiscard]] bool IsRegionRegistered(uint64_t address, uint64_t size);
	// How many images were ever registered: while it stays the same, no range gained one.
	[[nodiscard]] uint64_t Registrations() const {
		return m_registrations.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool LockHeldByCurrentThread() const { return m_lock.HeldByCurrentThread(); }
	// Whether an image over the range may hold contents newer than guest memory. The other images
	// hold guest memory's bytes, or are marked to read them again. any_image: whether there is one.
	[[nodiscard]] bool HasGpuImageInRegion(uint64_t address, uint64_t size, bool* any_image);

	[[nodiscard]] bool IsMeta(uint64_t address);
	[[nodiscard]] bool IsMetaCleared(uint64_t address, uint32_t slice);
	[[nodiscard]] bool ClearMeta(uint64_t address);
	// Size of the HTile range registered at the address while its depth image still owns it;
	// 0 when no live image does.
	[[nodiscard]] uint64_t MetaRangeSize(uint64_t address);
	// Whether a live depth image uses exactly this HTile range; that image becomes its owner.
	[[nodiscard]] bool ClaimMetaRange(uint64_t address, uint64_t size);
	// The live depth image that uses exactly this HTile range, its owner first; null when none does.
	[[nodiscard]] ImageId HtileDepthImage(uint64_t address, uint64_t size);
	// Marks cleared (or, with is_clear false, not cleared) the array slices of a depth HTile range
	// that a write of [address, address + size) covers exactly; false when the write is not whole
	// slices of a known HTile range.
	[[nodiscard]] bool ClearMetaSlices(uint64_t address, uint64_t size, bool is_clear = true);
	[[nodiscard]] bool TouchMeta(uint64_t address, uint32_t slice, bool is_clear);
	// Remembers a uniform fill of memory no depth image uses as HTile. A depth target that takes
	// exactly this range as its HTile in this frame or the next starts cleared.
	void NoteMetaFill(uint64_t address, uint64_t size, uint32_t value);
	// Remembers a copy of a live depth image's whole HTile, none of it pending clear, to another
	// range. A depth target that takes exactly this range in this frame or the next keeps the depth
	// in memory. Returns false when the source is no such HTile.
	bool NoteMetaCopy(uint64_t source, uint64_t address, uint64_t size);
	// Remembers that a compute shader wrote the whole HTile of one depth slice, tile by tile. The
	// first draw to that slice in this frame or the next takes it and applies the cleared tiles.
	void               NoteTileClears(uint64_t address, uint64_t size);
	[[nodiscard]] bool TakeTileClears(uint64_t address, uint64_t size);
	// The up-to-date live depth image, and its layer, whose HTile slice is exactly this range.
	[[nodiscard]] std::pair<ImageId, uint32_t> HtileSliceImage(uint64_t address, uint64_t size);

	// Returns true when GPU-written image data was queued for write-back: the caller must finish
	// the GPU work and its priority operations before the range is unmapped.
	[[nodiscard]] bool UnmapMemory(uint64_t address, uint64_t size);
	// Whether UnmapMemory would find anything there. Any thread.
	[[nodiscard]] bool HoldsRange(uint64_t address, uint64_t size);
	void ProcessDownloadImages();
	// With storage readback, a GL2 writeback makes GPU-written images visible to the CPU; returns
	// whether a download was recorded.
	[[nodiscard]] bool WriteBackImages();
	// The tick of the latest write-back pending over the range's pages, or 0 when none is.
	[[nodiscard]] uint64_t WriteBackTick(uint64_t address, uint64_t size);
	void RunGarbageCollector();

private:
	void               CollectLate(uint64_t tick, const GcLevels& levels);
	[[nodiscard]] bool IsSuperseded(const Image& owner);
	struct MetaDataInfo {
		// PS5 DB_DEPTH_VIEW encodes 13-bit base and last array-slice indices.
		std::bitset<8192> clear_mask;
		// The depth image that last acquired this HTile range.
		ImageId owner;
		// Every live depth image whose HTile is this range. Shots alias one HTile range with
		// several depth images; freeing one must not drop the clear state of the others.
		std::vector<ImageId> users;
	};

	void ReleaseMeta(ImageId id, uint64_t address);

	struct OverlapResult {
		ImageId image;
		int32_t mip   = -1;
		int32_t layer = -1;
	};

	// A recorded image download whose guest pages stay inaccessible until it lands.
	struct WriteBack {
		GuestRange range;
		uint64_t   tick;
	};

	// An evicted image's copy on its way to guest memory. The image stays cached and its pages
	// watched until the copy is stored, so a guest write in between is seen and wins.
	struct Eviction {
		GuestRange           range;
		uint64_t             tick_accessed = 0;
		std::vector<uint8_t> data;
		std::atomic<bool>    ready {false};
	};

	// PS5: guest addresses span 44 bits, so an entry keeps the whole image address.
	struct BucketEntry {
		uint64_t address;
		uint32_t size;
		ImageId  id;

		[[nodiscard]] bool Overlaps(uint64_t addr, size_t size) const noexcept {
			return address < addr + size && addr < address + this->size;
		}
	};

	struct alignas(64) Bucket {
		Common::SmallVector<BucketEntry, 3, uint32_t> entries;
	};
	static_assert(sizeof(Bucket) == 64);

	using ImagePageTable = MultiLevelPageTable<Bucket, 20, 44, 14>;

	// Callers pass a nonempty, valid guest range.
	template <typename Func>
	static void ForEachPage(uint64_t address, size_t size, Func&& func) {
		static constexpr bool RETURNS_BOOL =
		    std::is_same_v<std::invoke_result_t<Func, uint64_t>, bool>;
		const uint64_t page_end = (address + size - 1) >> ImagePageTable::kPageBits;
		for (uint64_t page = address >> ImagePageTable::kPageBits; page <= page_end; ++page) {
			if constexpr (RETURNS_BOOL) {
				if (func(page)) {
					break;
				}
			} else {
				func(page);
			}
		}
	}

	// The walks below iterate the page entries in place: func must not insert, register,
	// unregister or free images. Caller holds m_lock.

	// Calls func once per image overlapping the region, from the first page both share; a func
	// returning true stops the walk.
	template <typename Func>
	void ForEachImageInRegion(uint64_t address, size_t size, Func&& func) {
		static constexpr bool BOOL_BREAK =
		    std::is_same_v<std::invoke_result_t<Func, ImageId, Image&>, bool>;
		ImagePageTable::PageRange pages {};
		if (!ImagePageTable::TryGetPageRange(address, size, pages)) {
			return;
		}
		const uint64_t first_page = address >> ImagePageTable::kPageBits;
		ForEachPage(address, size, [&](uint64_t page) {
			const auto* bucket = m_image_page_table.Find(page);
			if (bucket == nullptr) {
				if constexpr (BOOL_BREAK) {
					return false;
				} else {
					return;
				}
			}
			for (const auto& entry: bucket->entries) {
				const uint64_t base_page = entry.address >> ImagePageTable::kPageBits;
				if (page != std::max(first_page, base_page)) {
					continue;
				}
				if (!entry.Overlaps(address, size)) {
					continue;
				}
				Image& image = m_slot_images[entry.id];
				if constexpr (BOOL_BREAK) {
					if (func(entry.id, image)) {
						return true;
					}
				} else {
					func(entry.id, image);
				}
			}
			if constexpr (BOOL_BREAK) {
				return false;
			}
		});
	}

	// Calls func for each image registered at address.
	template <typename Func>
	void ForEachImageWithAddress(uint64_t address, Func&& func) {
		const auto* bucket = m_image_page_table.Find(address >> ImagePageTable::kPageBits);
		if (bucket == nullptr) {
			return;
		}
		for (const auto& entry: bucket->entries) {
			if (entry.address == address) {
				func(entry.id, m_slot_images[entry.id]);
			}
		}
	}

	// `overwritten`: the caller writes every texel next, so a pooled image needs no clear.
	[[nodiscard]] ImageId     InsertImage(const ImageInfo& info, const char* path = "other",
	                                      bool overwritten = false);
	// Diagnostics: the request behind the next image this thread creates.
	static void NoteImageOrigin(const char* kind, const uint32_t* words, uint32_t count) noexcept;
	void                      RegisterImage(ImageId id);
	void                      UnregisterImage(ImageId id);
	void                      DeleteImage(ImageId id);
	void                      EraseReplacedImage(ImageId id, uint64_t bytes);
	void                      FreeImage(ImageId id, const char* why = "other");
	void                      TouchImage(Image& image);
	void                      TrackImage(ImageId id);
	void                      TrackImageHead(ImageId id);
	void                      TrackImageTail(ImageId id);
	void                      UntrackImage(ImageId id);
	void                      UntrackImageHead(ImageId id);
	void                      UntrackImageTail(ImageId id);
	void                      MarkAsMaybeDirty(ImageId id, Image& image);
	// Whether the image is on the list of images written back at the next submission.
	bool                      TrackImageDownload(ImageId id, Image& image);
	// KYTY_DRAW_REUSE. Noted under m_lock, checked on the GPU thread without it.
	bool               NoteAcquired(Image& image);
	void               NoteAcquiredTarget(ImageId id, Image& image, const ImageDesc& desc, bool depth);
	[[nodiscard]] bool CanReuseTexture(const Image& image, const ImageDesc& desc) const;
	[[nodiscard]] bool ReuseTarget(ImageId id, const ImageDesc& desc, bool depth);
	// Whatever FindDepthTarget reads or updates for a metadata range changed.
	void NoteMetaChange() noexcept { m_meta_changes.fetch_add(1, std::memory_order_release); }
	// KYTY_COPY_IMAGE_RESTORE: the texels of an image a guest copy keeps restoring. m_lock.
	struct KeptTexels {
		uint64_t                         serial = 0; // The image.
		uint64_t                         size   = 0;
		uint64_t                         tick   = 0; // Its last guest copy.
		std::unique_ptr<Buffer>          texels;     // What the image's guest bytes hold, detiled.
		std::vector<vk::BufferImageCopy> copies;
		uint32_t                         changes  = 0; // Image::changes while they hold it.
		bool                             wanted   = false; // Keep the next upload.
		bool                             pending  = false; // The next upload takes them.
		uint32_t                         failures = 0;     // In a row.
		uint64_t                         source   = 0;     // Known to hold the same bytes.
		bool                             source_watched = false;
		Common::WriteWatch::Range        source_writes;
		Common::WriteWatch::Range        image_writes;
	};
	[[nodiscard]] KeptTexels* FindKeptTexels(const Image& image);
	void                      ReleaseKeptSource(KeptTexels& kept);
	void                      DropKeptTexels(KeptTexels& kept);
	void KeepTexels(KeptTexels& kept, vk::Buffer texels, uint64_t offset, uint64_t size,
	                std::span<const vk::BufferImageCopy> copies);
	void                      CollectKeptTexels();
	[[nodiscard]] static bool SameBacking(const ImageInfo& cached, const ImageInfo& requested,
	                                      bool exact_format);
	[[nodiscard]] static BindingType UploadBinding(const Image& image);

	[[nodiscard]] OverlapResult ResolveOverlap(const ImageInfo& requested, BindingType binding,
	                                           ImageId cached, ImageId merged, bool exact_format);
	[[nodiscard]] ImageId       ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
	                                                ImageId cached);
	[[nodiscard]] ImageId       ExpandImage(const ImageInfo& info, ImageId source);
	void                        RefreshImage(ImageId id);
	void                        MaterializeColorClear(ImageId id, const ImageDesc& desc,
	                                                uint32_t metadata_base_layer);
	void                        InitializeImage(ImageId id);
	// False when the whole image has to be loaded.
	[[nodiscard]] bool          UploadUnclearedLevels(ImageId                          id,
	                                                  const vk::ImageSubresourceRange& range);
	// Uploads only the layers CPU writes reached, keeping GPU-written layers.
	[[nodiscard]] bool          UploadCpuDirtyLayers(ImageId id);
	[[nodiscard]] bool          CanDownload(const Image& image) const;
	void UploadImage(Image& image, Buffer& source, uint64_t source_offset,
	                 KeptTexels* kept = nullptr);
	void DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
	                   uint64_t destination_size, uint32_t levels);
	void DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset);
	// Caller holds m_lock. Copies the drawn stencil over the buffer's bytes of its plane.
	[[nodiscard]] bool SyncStencilToBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// The plane's guest bytes are plain 8-bit stencil values the owner image can supply.
	[[nodiscard]] bool IsRawStencilPlane(const Image& plane) const;
	void CommitGpuWrite(Image& image);
	// Caller holds m_lock. Volume layer ranges select depth slices.
	void ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
	                const vk::ImageSubresourceRange& range, const vk::ClearValue& clear);
	// Caller holds m_lock and ends rendering. Begins rendering `layers` layers of one color mip
	// through a `format` view, clearing them or, when `clear` is null, loading them; returns the
	// render area.
	vk::Rect2D BeginColorRendering(Image& image, vk::Format format, uint32_t level,
	                               uint32_t layer, uint32_t layers, const vk::ClearValue* clear,
	                               const CommandStream& command);
	void RefreshCopySource(ImageId id);
	[[nodiscard]] bool CopyD16(Image& destination, Image& source);
	void               CopyImage(ImageId destination, ImageId source);
	// The depth image's stencil plane record covering exactly range, or none.
	[[nodiscard]] ImageId FindStencilPlane(const Image& depth, GuestRange range) const;
	[[nodiscard]] ImageId AssociateStencil(ImageId depth, GuestRange stencil);
	void CopyImageMip(ImageId destination, ImageId source, uint32_t mip, uint32_t layer);
	void ValidateImageDesc(const ImageDesc& desc) const;

	// With an eviction, the bytes go to it instead of guest memory.
	[[nodiscard]] bool DownloadImageMemory(ImageId id, std::shared_ptr<Eviction> eviction = {});
	// Caller holds m_lock. Stores the copies that arrived and frees their images.
	void FinishEvictions();
	// F9 trace: reads back the colour images written this frame and logs their statistics.
	void TraceImageStatistics(uint64_t frame);
	bool TraceSnapshotImage(ImageId id, uint64_t frame, const std::string& label, bool per_work);
	// KYTY_CAPTURE_MIPS=1: every level of each colour cube, as its texels or blocks are held.
	bool TraceSnapshotBlockMips(ImageId id, uint64_t frame, const std::string& label,
	                            bool changed_only = false);
	void TraceTakeSnapshots();
	[[nodiscard]] bool DownloadQueuedImages();

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	TrackingSpinLock                                  m_lock;
	PageManager&                                      m_page_manager;
	BlitHelper                                        m_blit_helper;
	TileManager                                       m_tiler;
	BufferCache&                                      m_buffer_cache;
	ResolveCache&                                     m_resolve_cache;
	Common::SlotVector<Image>                         m_slot_images;
	ImagePageTable                                    m_image_page_table;
	Common::LeastRecentlyUsedCache<ImageId, uint64_t> m_lru_cache;
	std::unordered_set<ImageId>                       m_download_images;
	std::mutex                                        m_write_back_mutex;
	std::vector<WriteBack>                            m_write_backs;
	std::unordered_map<ImageId, std::shared_ptr<Eviction>> m_evictions;
	uint64_t                                          m_eviction_bytes = 0;
	std::map<uint64_t, MetaDataInfo>                  m_surface_metas;
	std::atomic<uint64_t>                             m_meta_changes {0};
	std::map<uint64_t, KeptTexels>                    m_kept_texels; // By image address.
	uint64_t                                          m_kept_texel_bytes = 0;
	bool                                              m_kept_texels_full = false;
	// Every HTile range a depth target has used, kept while no depth image holds it (a game
	// can hold the surface as a storage image between its depth passes).
	struct HtileLayout {
		uint64_t size       = 0;
		uint64_t slice_size = 0;
		// Slices cleared while no depth image used the range; the next one to take it gets them.
		std::bitset<8192> pending_clears;
	};
	std::map<uint64_t, HtileLayout>                   m_htile_layouts;
	struct MetaFill {
		uint64_t size = 0;
		uint64_t tick = 0;
	};
	std::map<uint64_t, MetaFill>                      m_meta_fills;
	std::map<uint64_t, MetaFill>                      m_meta_copies;
	std::map<uint64_t, MetaFill>                      m_tile_clears;
	uint64_t                                          m_total_used_memory  = 0;
	std::atomic<uint64_t>                             m_registrations {0};
	uint64_t                                          m_trigger_gc_memory  = 0;
	uint64_t                                          m_pressure_gc_memory = 1536ull * 1024 * 1024;
	uint64_t m_critical_gc_memory      = 3ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick                 = 0;
	uint64_t m_pending_free_bytes      = 0; // Deleted images the GPU may still use.
	uint64_t m_superseded_frees        = 0;
	bool     m_readback_linear_images  = false;
	bool     m_track_layer_writes      = false;
	bool     m_readback_tiled_images   = false;
	bool     m_readback_storage_images = false;

	friend struct TextureCacheTestAccess;
	friend class BufferCache;
	friend class RenderExecutor;
	friend class ImageHeap;
	friend class ResolveCache;
	friend bool BcAlias::Matches(const ImageInfo&, const ImageInfo&);
	friend bool BcAlias::Publish(TextureCache&, Image&);
	friend void BcAlias::Resolve(TextureCache&, ImageId, ImageId);
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_TEXTURECACHE_H_
