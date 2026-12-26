#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_

#include "common/abi.h"
#include "common/common.h"
#include "common/flightRecorder.h"
#include "common/lruCache.h"
#include "common/slotVector.h"
#include "graphics/host_gpu/memoryTracker.h"
#include "graphics/host_gpu/rangeSet.h"
#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/cache/faultManager.h"
#include "graphics/host_gpu/renderer/cache/multiLevelPageTable.h"
#include "graphics/host_gpu/renderer/cache/streamBuffer.h"
#include "graphics/host_gpu/bdaReads.h"
#include "graphics/host_gpu/writeTimes.h"

#include <string_view>
#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <atomic>
#include <chrono>
#include <unordered_set>
#include <functional>
#include <unordered_map>
#include <future>
#include <memory>
#include <shared_mutex>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace Libs::Graphics {

class SpecGuard;

// KYTY_WATCH_ADDR=<hex address>[,<hex size>]: log GPU writes, fills, copies and CP writes that
// touch the range, with the guest frame, to see who writes it and in what order.
[[nodiscard]] bool WatchAddressHit(uint64_t vaddr, uint64_t size);
void               WatchAddressLog(const char* what, uint64_t vaddr, uint64_t size, uint64_t extra);
void               WatchAddressSet(uint64_t vaddr, uint64_t size);
[[nodiscard]] bool WatchAddressTakePending();

struct GraphicContext;
class CommandScheduler;
class TextureCache;

using BufferId = Common::SlotId;
inline constexpr BufferId NULL_BUFFER_ID {0};

class BufferCache {
public:
	static constexpr uint32_t CACHING_PAGEBITS  = 14;
	static constexpr uint64_t CACHING_PAGESIZE  = uint64_t {1} << CACHING_PAGEBITS;
	static constexpr uint64_t CACHING_NUMPAGES  = (LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemorySize) >> CACHING_PAGEBITS;
	static constexpr uint64_t BDA_PAGETABLE_SIZE =
	    CACHING_NUMPAGES * sizeof(vk::DeviceAddress);

	static constexpr uint64_t PageIndex(uint64_t address) {
		return (address < LOWER_ADDRESS_SIZE
		            ? address
		            : address - LibKernel::Memory::kExtendedMemoryBase + LOWER_ADDRESS_SIZE) >>
		       CACHING_PAGEBITS;
	}
	static constexpr uint64_t GuestAddress(uint64_t offset) {
		return offset < LOWER_ADDRESS_SIZE
		           ? offset
		           : offset - LOWER_ADDRESS_SIZE + LibKernel::Memory::kExtendedMemoryBase;
	}

	BufferCache(GraphicContext& graphics, CommandScheduler& scheduler, PageManager& page_manager,
	            TextureCache& texture_cache);
	~BufferCache();
	KYTY_CLASS_NO_COPY(BufferCache);

	void                   InvalidateMemory(uint64_t vaddr, uint64_t size);
	// Whether the card may use any guest bytes themselves instead of a buffer's copy. Bytes that
	// KYTY_BDA_READS=1 leaves out do not count: an unmap waits for them and a mapping points at the
	// new ones. Any thread.
	[[nodiscard]] bool     MayReadGuestMemory() const;
	void                   ReadMemory(uint64_t vaddr, uint64_t size, bool is_write = false,
	                                  const char* reason = "other");
	// Ends the draw window, whose draws share the stream copies of CPU-written ranges.
	void                   EndDrawWindow() noexcept { m_draw_window++; }
	[[nodiscard]] uint64_t DrawWindow() const noexcept { return m_draw_window; }
	[[nodiscard]] Buffer&  GetBuffer(BufferId id) { return m_slot_buffers[id]; }
	[[nodiscard]] BufferId FindBuffer(uint64_t vaddr, uint64_t size);
	// KYTY_BUFFER_ONCE. GPU thread.
	// Moves when a guest buffer is made or removed.
	[[nodiscard]] uint64_t BufferChanges() const noexcept { return m_buffer_changes; }
	// As FindBuffer, for a range ObtainBuffer is asked for next: no id when a buffer is known to
	// hold it.
	[[nodiscard]] BufferId EnsureBuffer(uint64_t vaddr, uint64_t size);
	// Whether a guest buffer holds the range.
	[[nodiscard]] bool HoldsRange(uint64_t vaddr, uint64_t size);
	// Applies the CPU bytes on their way to the buffers, as ObtainBuffer does first.
	[[nodiscard]] BindingMemo::ReadStamp CurrentReadStamp();
	// Right after ObtainBuffer read the range: its answer, if it holds while the stamp does.
	[[nodiscard]] BindingMemo::ReadAnswer RepeatableRead(uint64_t vaddr, uint64_t size,
	                                                     bool is_texel_buffer);
	// The stamp is the same: whether the answer holds. Marks its buffer as used.
	[[nodiscard]] bool RepeatRead(const BindingMemo::ReadAnswer& answer);
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBuffer(uint64_t vaddr, uint64_t size,
	                                                        bool     is_written,
	                                                        bool     is_texel_buffer = false,
	                                                        BufferId id              = {});
	[[nodiscard]] StreamBuffer&                GetUtilityBuffer(MemoryUsage usage) noexcept {
		switch (usage) {
			case MemoryUsage::Upload: return m_staging_buffer;
			case MemoryUsage::Stream: return m_stream_buffer;
			case MemoryUsage::Download: return m_download_buffer;
			case MemoryUsage::DeviceLocal: return m_device_buffer;
		}
		EXIT("BufferCache: invalid utility-buffer usage\n");
	}
	[[nodiscard]] const Buffer* GetGdsBuffer() const noexcept { return &m_gds_buffer; }
	[[nodiscard]] Buffer* GetBdaPageTableBuffer() noexcept { return &m_bda_pagetable_buffer; }
	[[nodiscard]] Buffer* GetFaultBuffer() noexcept { return m_fault_manager.GetFaultBuffer(); }
	[[nodiscard]] std::pair<Buffer*, uint64_t> ObtainBufferForImage(uint64_t vaddr, uint64_t size);
	void FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds);
	// KYTY_COPY_RANGE=1: a copy made on the CPU opens its whole destination first, as a fill does,
	// instead of taking a write fault on each protected page.
	// KYTY_COPY_ALIAS=1: copies and fills made on the CPU write through the unprotected alias. The
	// first write to a page after a protection change is slow; the alias has none.
	// KYTY_COPY_SKIP=1: large copies compare first and write only what differs.
	void CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
	                bool src_gds);
	// Cache-index and exact dirty-range queries require GPU-thread serialization.
	[[nodiscard]] bool IsRegionRegistered(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size);
	// A GPU write to an image over the range is newer than the buffer writes recorded before it:
	// their bytes stop counting as the range's newest data. GPU thread.
	void SupersedeGpuWrites(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionCpuModified(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool IsRegionGpuModified(uint64_t vaddr, uint64_t size);
	// Color metadata the GPU found free of the clear keys in `keys` (bits of code >> 5) stays so
	// until a GPU write or download.
	void               MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys);
	[[nodiscard]] bool IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const;
	// Color metadata an image heap applies clears from on each draw. Its generation moves when a
	// GPU write, download or write-back may have changed one of these ranges' clear state.
	void WatchColorMetadata(uint64_t vaddr, uint64_t size);
	[[nodiscard]] uint64_t WatchedColorMetadataGeneration() const {
		return m_watched_metadata_generation.load(std::memory_order_acquire);
	}
	void               ProcessFaultBuffer();
	// Uploads the CPU-dirty bytes of the queued ranges `mapped` covers behind one barrier pair.
	void SynchronizeBda(const RangeSet& mapped);
	// Queue after the range's state change becomes visible, or a drain could consume it first.
	void               QueueBdaSync(uint64_t vaddr, uint64_t size);
	// KYTY_BDA_EPOCH=1: a shader that reads any address sees the CPU writes ordered before its
	// commands: those made before their submission, or before a wait on a CPU-written value passed.
	// Game threads' later writes stay queued, and their pages open, until the next such point,
	// instead of being uploaded and protected again before every draw and dispatch. GPU thread.
	void AdvanceGuestEpoch() noexcept {
		m_guest_epoch++;
		m_bda_epoch_attempts = 0;
	}
	// A command-processor store, which its following commands see.
	void NoteCommandWrite(uint64_t vaddr, uint64_t size, const void* data);
	void NotePassedWait(uint64_t vaddr, uint32_t value);
	// A store already in guest memory, beside GPU-written bytes of its page: the cached buffers
	// take its bytes before their next use.
	void PatchGpuPage(uint64_t vaddr, uint64_t size);
	// KYTY_READ_ORIGIN=1: names the work whose write bindings are recorded next (a shader hash).
	void NoteWork(uint64_t work) noexcept {
		m_origin_work = work;
		::Common::FlightRecorder::SetWork(work);
	}
	// The shader whose resources this thread reads from guest memory next, for the same log.
	static void NoteReader(uint64_t shader) noexcept { t_reader = shader; }
	// KYTY_FLIGHT, GPU thread: a buffer the next dispatch uses, that dispatch being recorded, and
	// an image about to be loaded from `source`, which is checked against what was copied there.
	void FlightBind(uint64_t vaddr, uint64_t size, bool written);
	void FlightDispatched();
	void FlightImageLoad(uint64_t vaddr, uint64_t size, const Buffer& source);
	// Diagnostic: treat a range as CPU-written, so its next use uploads it again.
	void ForceCpuResync(uint64_t vaddr, uint64_t size);
	// GPU thread: the buffers over a range a shader faulted on through BDA stay out of garbage
	// collection, which only sees bound uses. KYTY_BDA_PIN: 0 evicts them as before; 1 keeps
	// them; 2 (default) keeps them and, where eviction would have run, uploads their guest bytes
	// again instead, as recreating them did.
	void PinForBda(uint64_t vaddr, uint64_t size);
	// KYTY_BDA_FALLBACK: pages of a mapped range that no buffer backs read guest memory in place
	// (tagged page-table entries) until a buffer takes over. Any thread queues; the GPU thread
	// writes the entries in SynchronizeBda.
	void QueueBdaFallback(uint64_t vaddr, uint64_t size);
	// GPU thread: an unmapped range's pages without a buffer read zero again.
	void ClearBdaFallback(uint64_t vaddr, uint64_t size);
	// GPU thread: work on the card can be reading the range's guest bytes themselves, not a copy.
	[[nodiscard]] bool ReadInPlace(uint64_t vaddr, uint64_t size) const;
	[[nodiscard]] static int BdaPinMode();
	// KYTY_BDA_READS. GPU thread. A shader reported reading the page through a raw address; false
	// when no buffer owns it.
	bool NoteBdaRead(uint64_t vaddr);
	// Pages left out of the uploads in the range are uploaded again: the GPU writes there, or other
	// memory may be mapped.
	void ReleaseSkippedPages(uint64_t vaddr, uint64_t size);
	// Experimental (KYTY_ASYNC_READBACKS=1): a guest CPU read of GPU-written memory starts
	// the download and returns at once with the bytes already in memory.
	void ReadMemoryAsync(uint64_t vaddr, uint64_t size);
	// KYTY_PRECISE_FAULTS=1: a guest access that faults on bytes the GPU did not write, in a page
	// it did, runs with the page opened for one instruction instead of a readback. The bytes it
	// changed reach the GPU copy before the next GPU use. Any thread; false falls back.
	// KYTY_BAR_READBACK: on the GPU thread, reads [vaddr, vaddr+size) with GPU-written bytes
	// taken from mapped VRAM, leaving all tracking as it is. False when the bytes are not in one
	// mapped buffer.
	[[nodiscard]] bool TryReadMappedBytes(uint64_t vaddr, void* data, uint64_t size);
	// `store_width` > 0: the faulting instruction only writes that many bytes at the fault, so it
	// may overwrite GPU-written bytes without a readback.
	[[nodiscard]] bool BeginPreciseAccess(uint64_t fault_vaddr, bool is_write,
	                                      uint32_t store_width = 0);
	// Ends this thread's precise access, if one is open. False when none is.
	[[nodiscard]] bool EndPreciseAccess();
	[[nodiscard]] static bool PreciseFaultsEnabled();
	// KYTY_SHARED_ACCESS: a game access that faults on a page with GPU-written bytes, but does not
	// need them, is made through the page's writable alias instead of waiting for the GPU. Unlike
	// KYTY_PRECISE_FAULTS the page never opens, so no other thread can see stale GPU bytes.
	// 1: accesses to bytes the GPU did not write. 2: also plain stores over bytes it did, which
	// replace them. 0 (default): off.
	[[nodiscard]] static int SharedAccessLevel();
	// Also true when the switch is off but KYTY_HOST_PROFILE reports what the waits were for.
	[[nodiscard]] static bool SharedAccessWatched();
	// Why a game access has to wait. Times the rest of the fault handler, by reason.
	struct SharedWait {
		int                                   reason = -1;
		std::chrono::steady_clock::time_point start;
		SharedWait() = default;
		~SharedWait();
		SharedWait(const SharedWait&)            = delete;
		SharedWait& operator=(const SharedWait&) = delete;
	};
	// Game threads. True when the access is done or armed to run as a single step; `invalidate`
	// marks the images over the bytes it writes. False: `wait` says why.
	[[nodiscard]] bool
	TrySharedAccess(uint64_t fault_vaddr, bool is_write, void* native_context, SharedWait& wait,
	                const std::function<void(uint64_t, uint64_t)>& invalidate);
	// Ends this thread's armed step, if any; `size` is then what it wrote, or 0.
	[[nodiscard]] bool EndSharedStep(void* native_context, uint64_t& vaddr, uint64_t& size);
	// KYTY_ZERO_COPY: buffers import guest memory, so the GPU reads and writes guest bytes in place.
	[[nodiscard]] bool ZeroCopyEnabled() const;
	void               UnmapZeroCopy(uint64_t vaddr, uint64_t size);
	// GPU thread, often: opens the pages of zero-copy writes that completed.
	void ReleaseZeroCopyWrites();
	// KYTY_SPEC_SRT: guarded speculation of SRT walker reads (null when off).
	[[nodiscard]] SpecGuard* GetSpecGuard() noexcept { return m_spec_guard.get(); }
	// Reads a GPU-pending zero-copy word without waiting, when speculation allows it.
	[[nodiscard]] bool TrySpeculateRead(uint64_t vaddr, uint32_t* value);
	// KYTY_SPEC_SRT=3: unchecked guesses are compared with the GPU copy about once a frame, and a
	// word whose GPU value differs from the guess stops being guessed (its reads wait again).
	// GPU thread.
	void QueueSpeculatedCheck(uint64_t vaddr);
	[[nodiscard]] uint64_t SpeculatedCheckEpoch() const noexcept { return m_spec_check_epoch; }
	void CheckSpeculatedWords();
	// Whether a GPU-thread read of the range must wait for the GPU (zero copy has no GPU-dirty bytes
	// to download, only pending pages).
	[[nodiscard]] bool NeedsGpuSync(uint64_t vaddr, uint64_t size) {
		return HasGpuDirtyBytes(vaddr, size) ||
		       (ZeroCopyEnabled() && m_memory_tracker.IsRegionGpuModified(vaddr, size));
	}
	// Waits until off-thread readbacks over the range have written their bytes to guest memory.
	void WaitReadbacksPublished(uint64_t vaddr, uint64_t size) { WaitInflightPublished(vaddr, size); }
	// The bytes of the range are on their way to guest memory by KYTY_OFFTHREAD_COPY.
	[[nodiscard]] bool CopyUnderWay(uint64_t vaddr, uint64_t size) const {
		return !m_copies.empty() && HasUnpublishedCopy(vaddr, size);
	}
	// Waits for the copies holding bytes of the range and opens their pages.
	void SettleCopies(uint64_t vaddr, uint64_t size);
	// KYTY_PREDICT_READBACK: copies out the blocks game threads read back every frame, where work
	// recorded since the last call wrote them. GPU thread, right before a submission.
	void StartPredictedReadbacks();
	// Changes whenever a range gains GPU-written bytes, so a range seen clean (no NeedsGpuSync, no
	// readback in flight) stays clean while it holds: readbacks only start over GPU-written
	// bytes, and their windows publish only those.
	[[nodiscard]] const std::atomic<uint64_t>& DirtyGenerationCounter() const { return m_dirty_generation; }
	[[nodiscard]] uint64_t DirtyGeneration() const {
		return m_dirty_generation.load(std::memory_order_acquire);
	}
	[[nodiscard]] bool HasReadbackInflight(uint64_t vaddr, uint64_t size);
	// KYTY_EAGER_FLUSH=1: ranges the GPU thread had to wait for are remembered; a dispatch that
	// writes one again submits right after it, so its result is ready sooner when read.
	[[nodiscard]] static bool EagerFlushEnabled();
	void NoteGpuThreadWait(uint64_t vaddr, uint64_t size);
	[[nodiscard]] bool TakeEagerFlush() { return std::exchange(m_eager_flush_pending, false); }
	// KYTY_WALKER_MEMO: 0 off; 1 page memo, any write binding or readback start moves the dirty
	// generation; 2 (default since speed item 3c) only new GPU-written bytes move it, and
	// speculated words are memoized too (with KYTY_WALKER_STICKY: Requiem lowest fps 10 -> 13).
	[[nodiscard]] static int WalkerMemoLevel() {
		static const int level = [] {
			const char* text = std::getenv("KYTY_WALKER_MEMO");
			return text == nullptr || *text == '\0' ? 2 : std::clamp(std::atoi(text), 0, 2);
		}();
		return level;
	}
	void               RunGarbageCollector();
	// Work recording now carries the writes of the buffers bound for writing since the last call.
	void CommitWriteTicks(uint64_t tick);

private:
	friend struct BufferCacheTestAccess;

	bool IsBufferInvalid(BufferId id) const { return !id || m_slot_buffers[id].is_deleted; }

	using BufferMap = std::map<uint64_t, BufferId>;
	struct OverlapResult {
		BufferMap::iterator first;
		BufferMap::iterator last;
		uint64_t            begin;
		uint64_t            end;
		bool                has_stream_leap;
	};

	// Copies [previous upload's end, end) go to `buffer`.
	struct BufferUpload {
		Buffer* buffer;
		size_t  end;
	};

	// The stream copy of a CPU-written range, in a slot picked by its address.
	struct StreamCopy {
		uint64_t vaddr    = 0;
		uint64_t size     = 0;
		uint64_t window   = 0;
		uint64_t tick     = 0;
		uint64_t offset   = 0;
		uint64_t position = 0;
	};
	static constexpr uint32_t STREAM_COPY_BITS = 10;

	// KYTY_OBTAIN_MEMO: the answer ObtainBuffer gave for a range that was read, and the state it
	// holds in. One cache line: the counters are the low halves of the real ones. Ranges and
	// offsets of 4 GiB and more are not remembered.
	struct alignas(64) Obtained {
		// Whether an image lay over the range when `registrations` images had been registered.
		enum class Images : uint8_t { Unknown, None, Some };
		uint64_t vaddr         = 0;
		Buffer*  buffer        = nullptr;
		uint64_t position      = 0; // For a stream copy.
		uint32_t size          = 0;
		uint32_t offset        = 0;
		uint32_t window        = 0;
		uint32_t guest_epoch   = 0;
		uint32_t tick          = 0;
		uint32_t buffers       = 0; // m_buffer_changes
		uint32_t writes        = 0; // For a stream copy: the dirty generation.
		uint32_t registrations = 0;
		uint32_t owned  = UINT32_MAX; // m_buffer_changes when a guest buffer held the range.
		Images   images = Images::Unknown;
	};
	static_assert(sizeof(Obtained) == 64);
	static constexpr uint32_t OBTAINED_BITS     = 12;
	static constexpr uint32_t BIG_OBTAINED_BITS = 16; // KYTY_BIG_TABLE
	[[nodiscard]] static uint32_t Low(uint64_t value) { return static_cast<uint32_t>(value); }
	[[nodiscard]] Obtained& ObtainedSlot(uint64_t vaddr, uint64_t size);
	[[nodiscard]] static uint64_t ImageReadMin();
	std::pair<Buffer*, uint64_t> ObtainBufferFull(uint64_t vaddr, uint64_t size, bool is_written,
	                                              bool is_texel_buffer, BufferId id);

	using PageTable = MultiLevelPageTable<BufferId, CACHING_PAGEBITS, 44, 20>;
	static_assert(CACHING_PAGESIZE == (uint64_t {1} << PageTable::kPageBits));
	void WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source, uint64_t size);
	void TouchBuffer(Buffer& buffer);
	[[nodiscard]] OverlapResult ResolveOverlaps(uint64_t vaddr, uint64_t size);
	void JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score);
	// Joining buffers holds the old and the new copy at once. When video memory has no room for
	// both, the old ones' GPU-written bytes go back to guest memory and their memory is freed
	// first. Does nothing while the work being prepared still uses one of them.
	void MakeRoomForJoin(const OverlapResult& overlap);
	[[nodiscard]] BufferId CreateBuffer(uint64_t vaddr, uint64_t size);
	void                   Register(BufferId id);
	void Unregister(BufferId id);
	template <bool insert>
	void ChangeRegister(BufferId id);
	void DeleteBuffer(BufferId id);
	[[nodiscard]] bool SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                     bool is_written, bool is_texel_buffer);
	void UploadCopies(std::span<const BufferUpload> uploads, std::span<vk::BufferCopy> copies,
	                  uint64_t total_size);
	[[nodiscard]] bool SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size,
	                                              bool raw);
	// Synchronous downloads publish before returning; asynchronous callers wait before reuse.
	template <bool async>
	[[nodiscard]] bool DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size);
	// KYTY_FLIGHT. A copy, or a dispatch's output, whose target is checked when an image is loaded
	// from it. The hash is 0 until the card has got there.
	using FlightHash = std::shared_ptr<std::atomic<uint64_t>>;
	struct FlightTarget {
		uint64_t   size   = 0;
		uint64_t   source = 0;
		FlightHash hash;
	};
	struct FlightBinding {
		uint64_t address = 0;
		uint64_t size    = 0;
		bool     written = false;
	};
	// The cached buffer that holds the whole range, or null.
	Buffer* FlightBuffer(uint64_t vaddr, uint64_t size);
	// Records the hash of the range's bytes on the card once the card gets there. `result` gets
	// it, and with `expected` the record says whether it is the same.
	void FlightCardHash(const char* what, Buffer& buffer, uint64_t vaddr, uint64_t size,
	                    uint64_t other, FlightHash result, FlightHash expected);
	void FlightRemember(uint64_t dst, uint64_t src, uint64_t size, FlightHash hash);
	void FlightCopy(const char* what, uint64_t dst, uint64_t src, uint64_t size);
	void TraceGpuBufferHash(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written);
	void               ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size);
	// Uploads the CPU bytes precise accesses changed. GPU thread.
	void ApplyCpuPatches();
	// GPU-written bytes a download took out of m_gpu_modified_ranges, until guest memory holds them.
	struct Unpublished {
		RangeSet          bytes; // Under m_gpu_modified_mutex.
		std::atomic<bool> done {false};
	};
	// GPU thread, for every download, before its first TakeGpuBytes.
	[[nodiscard]] std::shared_ptr<Unpublished> BeginUnpublished();
	// Moves the range's GPU-written bytes to `entry` and names each run. Bytes a game thread has
	// stored over since are the CPU's and stay out.
	template <typename Func>
	void TakeGpuBytes(uint64_t vaddr, uint64_t size, Unpublished& entry, Func&& func);
	// Under m_gpu_modified_mutex.
	[[nodiscard]] bool IsUnpublished(uint64_t vaddr, uint64_t size) const;
	void               RequestSharedCopy(uint64_t page);
	void               ReportShared();
	// KYTY_PAGE_BATCH, bits, 0 (default) off: 1 protects written pages again in merged spans,
	// 2 opens the pages of a block that are written together with one fault, 4 opens pages ahead of
	// ascending writes.
	[[nodiscard]] static uint32_t PageBatchMode();
	void MigrateHotBuffers();
	[[nodiscard]] static bool OffThreadReadbacks();
	bool ReadMemoryOffThread(uint64_t vaddr, uint64_t size, bool is_write, const char* reason,
	                         bool& profile_dirty);
	void WaitInflightPublished(uint64_t vaddr, uint64_t size);

	// KYTY_OFFTHREAD_COPY (speed item 4a, default on; 0 turns off 4b too): a readback a game thread asked for is a copy the GPU
	// thread records and submits; the game thread waits for it, not the GPU thread. The priority
	// thread publishes the bytes. The pages stay GPU-marked until FinishCopy, so nobody sees them
	// before that. Unlike KYTY_OFFTHREAD_READBACK it needs no mapped VRAM.
	// KYTY_PREDICT_READBACK (4b, default on): the same copy, started before anyone asks.
	struct CopyOut {
		uint64_t                 start = 0;
		uint64_t                 end   = 0;
		uint64_t                 size  = 0; // Bytes copied.
		RangeSet                 bytes;     // Which ones; no longer in m_gpu_modified_ranges.
		std::atomic<bool>        published {false};
		std::promise<void>       promise;
		std::shared_future<void> future;
		bool                     predicted = false;
		bool                     asked     = false; // A game thread wanted it before its release.
	};
	struct CopyWindow {
		BufferId id;
		uint64_t start = 0;
		uint64_t end   = 0;
	};
	// A block read back frame after frame.
	struct Predicted {
		uint64_t last_frame  = 0;
		uint64_t hot_until   = 0; // 0: not predicted.
		uint64_t cool_until  = 0;
		uint32_t streak      = 0;
		uint32_t overwritten = 0;
	};
	using CopyList = std::vector<std::shared_ptr<CopyOut>>;
	[[nodiscard]] static bool CopyReadbacks();
	[[nodiscard]] bool        PredictReadbacks() const;
	bool ReadMemoryByCopy(uint64_t vaddr, uint64_t size, bool is_write, const char* reason,
	                      bool& profile_dirty);
	// One entry per window with GPU-written bytes, already in m_copies. The caller submits.
	CopyList StartCopies(const std::vector<CopyWindow>& windows, bool predicted);
	// Opens a published copy's pages, but for those written again or still owed by another copy.
	void               FinishCopy(const std::shared_ptr<CopyOut>& copy);
	void               PollCopies();
	[[nodiscard]] bool HasUnpublishedCopy(uint64_t vaddr, uint64_t size) const;
	void WaitCopies(uint64_t vaddr, uint64_t size);
	void NotePredictable(uint64_t vaddr, uint64_t size);
	void AgePredictions();
	void ReportCopies();
	// All GPU thread only.
	CopyList                                m_copies;
	std::map<uint64_t, FlightTarget>        m_flight_targets; // By address.
	std::unordered_map<uint64_t, uint32_t>  m_flight_writes;  // Card hashes taken, by address.
	std::vector<FlightBinding>              m_flight_bindings;
	std::unordered_map<uint64_t, Predicted> m_predicted; // By block address.
	RangeSet                                m_hot_ranges;
	RangeSet                                m_predict_due;

	// KYTY_OFFTHREAD_READBACK: pages a game thread is reading back. Others wait for it to finish;
	// the GPU thread waits only until its bytes are published.
	struct Inflight {
		uint64_t                 start = 0;
		uint64_t                 end   = 0;
		std::shared_future<void> published;
		std::shared_future<void> finished;
	};
	std::unique_ptr<SpecGuard> m_spec_guard;
	std::vector<uint64_t>                 m_spec_check;
	std::unordered_set<uint64_t>          m_spec_check_seen;
	uint64_t                              m_spec_check_epoch = 1;
	std::chrono::steady_clock::time_point m_spec_check_time {};
	std::chrono::steady_clock::time_point m_spec_check_log {};
	uint64_t                              m_spec_checked = 0;
	uint64_t                              m_spec_stopped = 0;
	std::mutex                            m_spec_changed_mutex;
	std::vector<uint64_t>                 m_spec_changed;
	void ReleaseZeroCopyBuffer(BufferId id);
	void WaitZeroCopyBuffer(BufferId id);
	std::unordered_map<uint32_t, RangeSet> m_zc_written; // Buffer slot index -> pending writes.
	uint64_t                               m_zc_known_tick = 0;
	std::mutex            m_inflight_mutex;
	std::vector<Inflight> m_inflight;
	std::atomic<uint64_t> m_dirty_generation {1};
	RangeSet              m_eager_flush_ranges;
	bool                  m_eager_flush_pending = false;
	// Held shared while a game thread copies out of a buffer's mapping; erasing a buffer takes it.
	std::shared_mutex m_readback_lifetime_mutex;
	void ReportPreciseStats();

	GraphicContext&                                   m_graphics;
	CommandScheduler&                                 m_scheduler;
	FaultManager                                      m_fault_manager;
	Buffer                                            m_gds_buffer;
	Buffer                                            m_bda_pagetable_buffer;
	Common::SlotVector<Buffer>                        m_slot_buffers;
	Common::LeastRecentlyUsedCache<BufferId, uint64_t> m_lru_cache;
	BufferMap                                         m_buffers;
	PageTable                                         m_page_table;
	void       WriteBdaFallback(uint64_t vaddr, uint64_t size, bool clear);
	// The device address of the guest's own bytes of a page, or zero.
	[[nodiscard]] vk::DeviceAddress GuestPageAddress(uint64_t vaddr);
	BdaReads   m_bda_reads;
	std::mutex m_bda_remapped_mutex;
	RangeSet   m_bda_remapped; // Mapped or unmapped since the last synchronization; any thread.
	void       QueueBdaRemap(uint64_t vaddr, uint64_t size);
	// KYTY_BDA_READS=2, every 16th frame: pages that would be left out, and all ranges bound.
	RangeSet   m_bda_sample_unread;
	RangeSet   m_bda_sample_bound;
	bool       m_bda_sampling = false;
	void               CollectBda(const RangeSet& mapped);
	[[nodiscard]] bool SkipBdaPage(uint64_t page);
	void               KeepBdaPages(uint64_t vaddr, uint64_t size, bool forever);
	void               WriteChangedBdaEntries();
	void               MeasureBdaRun(uint64_t vaddr, uint64_t size);
	void               SampleBdaBindings();
	void               ReportBdaReads(double seconds);
	[[nodiscard]] uint32_t BdaFrame() const { return static_cast<uint32_t>(m_gc_tick); }
	std::mutex m_bda_fallback_mutex;
	RangeSet   m_bda_fallback;
	uint64_t   m_bda_fallback_pages  = 0;
	uint64_t   m_bda_fallback_logged = 0;
	RangeSet                                          m_gpu_modified_ranges;
	// The GPU thread writes m_gpu_modified_ranges under the exclusive lock and reads it without;
	// other threads read under the shared lock.
	mutable std::shared_mutex                         m_gpu_modified_mutex;
	std::vector<std::shared_ptr<Unpublished>>         m_unpublished; // Under the same mutex.
	std::mutex                                        m_cpu_patch_mutex;
	RangeSet                                          m_cpu_patches;
	std::atomic_bool                                  m_cpu_patches_pending {false};
	std::vector<BufferId>                             m_pending_write_buffers;
	std::mutex                                        m_precise_budget_mutex;
	std::unordered_map<uint64_t, uint32_t>            m_precise_budget;
	uint64_t                                          m_precise_budget_epoch = 0;
	// KYTY_HOT_SYSMEM: buffers read back since the last garbage collection, and whether
	// CreateBuffer places the next buffer in cached system memory.
	std::vector<BufferId>                             m_readback_buffers;
	bool                                              m_create_host_cached = false;
	std::unordered_map<uint64_t, uint32_t>            m_precise_store_budget; // Under the mutex.
	uint64_t                                          m_precise_store_epoch = 0;
	// Diagnostics: GPU write bindings by start address (end, count, last shader-bound tick).
	struct BindWrite {
		uint64_t end   = 0;
		uint64_t count = 0;
		uint64_t tick  = 0;
		std::array<uint64_t, 4> works {}; // KYTY_READ_ORIGIN: the newest different writers.
	};
	std::map<uint64_t, BindWrite> m_bind_writes;
	// KYTY_READ_ORIGIN=1: per page game threads wait on, what the GPU wrote there and who did.
	struct ReadOrigin {
		uint32_t reads = 0, writes = 0; // Game accesses.
		uint32_t exact = 0;             // The accessed byte itself was GPU-written.
		std::vector<uint32_t>    offsets;
		std::vector<std::string> writers;
		std::string              dirty; // GPU-written ranges of the page, last time.
	};
	std::unordered_map<uint64_t, ReadOrigin> m_read_origins;
	std::chrono::steady_clock::time_point    m_read_origins_start = std::chrono::steady_clock::now();
	uint64_t                                 m_origin_work        = 0;
	void NoteReadOrigin(const char* reason, uint64_t vaddr, const RangeSet& gpu_bytes);
	// KYTY_READ_ORIGIN=1: the GPU thread's own waits for GPU-written bytes, per reading shader.
	struct GraphicsWait {
		uint64_t count = 0, ns = 0;
		uint64_t exact       = 0; // The byte read was GPU-written, not just its page.
		uint64_t same        = 0; // The first word read held its final value before the wait.
		uint64_t unsubmitted = 0; // The newest writer was not submitted yet.
		uint64_t finished    = 0; // The newest writer had completed; only the copy was missing.
		uint64_t address     = 0;
		std::unordered_set<uint64_t> pages;
		std::vector<std::string>     writers;
	};
	std::map<std::pair<uint64_t, std::string_view>, GraphicsWait> m_graphics_waits;
	bool          m_graphics_wait = false; // The GPU thread is inside its own ReadMemory.
	GraphicsWait* m_graphics_wait_entry = nullptr;
	inline static thread_local uint64_t t_reader = 0;
	void NoteGraphicsWait(const char* reason, uint64_t vaddr, const RangeSet& gpu_bytes);
	void ReportGraphicsWaits(double seconds);
	void ReportCopyBuffer(double seconds);
	// KYTY_DIRECT_READ. GPU thread only.
	WriteTimes m_write_times;
	size_t     m_write_times_limit = 16384; // Merged past this many.
	struct DirectSample {
		uint64_t             vaddr = 0;
		uint64_t             tick  = 0;
		std::vector<uint8_t> bytes;
	};
	// Brings the GPU-written bytes of the pages under the range to guest memory from the buffer's
	// mapping and opens the pages. While other bytes of the pages are still being written, only the
	// range's own bytes, and the pages stay closed (not for a fault, which needs the page open).
	// False: the copy has to be made. At level 2 it only takes `samples`, for CheckDirectRead.
	[[nodiscard]] bool TryDirectRead(Buffer& buffer, uint64_t vaddr, uint64_t size, bool fault,
	                                 std::vector<DirectSample>& samples);
	void CheckDirectRead(const std::vector<DirectSample>& samples, const char* reason);
	void ReportDirectRead(double seconds);
	// A GPU write to a guest buffer that ObtainBuffer does not see.
	void NoteUnboundWrite(uint64_t vaddr, uint64_t size) {
		if (DirectReadLevel() != 0) {
			m_write_times.Bind(vaddr, size);
		}
		// The buffer is newer than guest memory there, and nothing marks it.
		KeepBdaPages(vaddr, size, true);
	}
	void ReportReadOrigins();
	// KYTY_COPY_SKIP: false, with nothing written, when the plain copy has to do it. GPU thread.
	[[nodiscard]] bool CopyChangedParts(uint64_t dst, uint64_t src, uint64_t size);
	// KYTY_COPY_IMAGE_GUEST: puts the bytes of a copy that went into an image in guest memory too.
	void CopyImageBytesToGuest(uint64_t dst, uint64_t src, uint64_t size);
	void ReportBda();
	static bool                   DirtyOriginEnabled();
	void                          LogDirtyOrigin(const char* reason, uint64_t vaddr);
	void                          LogDirtyOriginAlways(const char* reason, uint64_t vaddr);
	// One per TileManager::ColorClearSlots key slot.
	std::array<RangeSet, 8>                           m_checked_color_metadata;
	std::mutex                                        m_watched_metadata_mutex;
	RangeSet                                          m_watched_metadata;
	std::atomic<uint64_t>                             m_watched_metadata_generation {1};
	MemoryTracker                                     m_memory_tracker;
	std::mutex                                        m_bda_sync_mutex;
	RangeSet                                          m_bda_sync;
	// KYTY_BDA_EPOCH: queued by game threads, due once m_guest_epoch moves. Under the same mutex.
	RangeSet                                          m_bda_sync_cpu;
	std::atomic<uint32_t>                             m_bda_cpu_writers {0};
	uint64_t                                          m_guest_epoch        = 1;
	uint64_t                                          m_bda_epoch          = 0; // Synchronized.
	uint32_t                                          m_bda_epoch_attempts = 0;
	// The newest value the command processor stored at an address, by address hash.
	struct CommandWrite {
		uint64_t vaddr = 0;
		uint32_t value = 0;
	};
	std::array<CommandWrite, 4096>                    m_command_writes {};
	StreamBuffer                                      m_staging_buffer;
	StreamBuffer                                      m_stream_buffer;
	StreamBuffer                                      m_download_buffer;
	StreamBuffer                                      m_device_buffer;
	std::array<StreamCopy, 1u << STREAM_COPY_BITS>    m_stream_copies {};
	uint64_t                                          m_draw_window = 0;
	std::vector<Obtained>                             m_obtained;
	uint64_t                                          m_buffer_changes = 0;
	TextureCache&                                     m_texture_cache;
	PageManager&                                      m_page_manager;
	uint64_t                                          m_total_used_memory  = 0;
	uint64_t m_trigger_gc_memory  = 1ull * 1024 * 1024 * 1024;
	uint64_t m_critical_gc_memory = 2ull * 1024 * 1024 * 1024;
	uint64_t m_gc_tick            = 0;
};

} // namespace Libs::Graphics

#endif // EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_BUFFERCACHE_H_
