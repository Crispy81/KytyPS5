#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/cache/specGuard.h"
#include "common/faultProfile.h"
#include "common/hostProfile.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/copyPool.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/flightRecorder.h"
#include "common/freezeTrace.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/traceCapture.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawFeatures.h"
#include "graphics/host_gpu/renderer/drawReuse.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/vulkanCommon.h"
#include "kernel/memory.h"
#include "loader/x64InstructionEmulator.h"
#include "common/hostException.h"

#include <algorithm>
#include <compare>
#include <functional>
#include <map>
#include <utility>
#include <vector>
#include <xxhash.h>
#include <immintrin.h>
#include <array>
#include <shared_mutex>
#include <string>
#include <unordered_set>
#include <string_view>
#include <cstdlib>
#include <unordered_map>
#include <mutex>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cinttypes>
#include <future>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace Libs::Graphics {
namespace {
// Reads write-combined or uncached VRAM through its BAR mapping. Plain loads cost a bus round trip
// each; streaming loads fetch whole lines.
void CopyFromMappedVram(uint8_t* destination, const uint8_t* source, uint64_t size) {
	while (size != 0 && (reinterpret_cast<uintptr_t>(source) & 15u) != 0) {
		*destination++ = *source++;
		size--;
	}
	while (size >= 64) {
		auto* line = const_cast<__m128i*>(reinterpret_cast<const __m128i*>(source));
		const __m128i a = _mm_stream_load_si128(line + 0);
		const __m128i b = _mm_stream_load_si128(line + 1);
		const __m128i c = _mm_stream_load_si128(line + 2);
		const __m128i d = _mm_stream_load_si128(line + 3);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(destination) + 0, a);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(destination) + 1, b);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(destination) + 2, c);
		_mm_storeu_si128(reinterpret_cast<__m128i*>(destination) + 3, d);
		source += 64;
		destination += 64;
		size -= 64;
	}
	while (size >= 16) {
		const __m128i v =
		    _mm_stream_load_si128(const_cast<__m128i*>(reinterpret_cast<const __m128i*>(source)));
		_mm_storeu_si128(reinterpret_cast<__m128i*>(destination), v);
		source += 16;
		destination += 16;
		size -= 16;
	}
	while (size != 0) {
		*destination++ = *source++;
		size--;
	}
}

std::atomic<uint64_t> g_bar_verify_reads {0};
std::atomic<uint64_t> g_bar_verify_mismatches {0};

bool BarVerifyEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BAR_VERIFY");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

void ReportBarVerify() {
	static auto last = std::chrono::steady_clock::now();
	const auto  now  = std::chrono::steady_clock::now();
	if (now - last < std::chrono::seconds(5)) {
		return;
	}
	last = now;
	LOGF("BarVerify: %" PRIu64 " reads checked, %" PRIu64 " stale so far\n",
	     g_bar_verify_reads.load(), g_bar_verify_mismatches.load());
}

// KYTY_HOT_SYSMEM: a buffer read back this often between garbage collections (about a frame)
// moves to cached system memory, if no larger than HotSysmemMaxSize.
constexpr uint32_t HotSysmemReadbacks = 8;
constexpr uint64_t HotSysmemMaxSize   = 16ull * 1024 * 1024;

// Download publishes per page (hashed), so a precise access can tell a download's bytes from its
// own. Each slot is odd while a publish writes one of its pages.
std::array<std::atomic<uint32_t>, 4096> g_publish_seq {};

std::atomic<uint32_t>& PublishSeq(uint64_t page) {
	return g_publish_seq[(page / TRACKER_PAGE_SIZE) % g_publish_seq.size()];
}

template <typename Fn>
void ForEachPublishSlot(uint64_t vaddr, uint64_t size, Fn&& fn) {
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto pages = std::min<uint64_t>(
	    (Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first) / TRACKER_PAGE_SIZE,
	    g_publish_seq.size()); // Consecutive pages take distinct slots, each once.
	for (uint64_t i = 0; i < pages; i++) fn(PublishSeq(first + i * TRACKER_PAGE_SIZE));
}

// KYTY_READBACK_CHANGE=1: how many downloaded bytes differ from what guest memory already held,
// by readback reason. Unchanged bytes were marked GPU-written but kept their CPU value: the
// write tracking was wider than the GPU's real writes.
thread_local const char* t_readback_reason = "async";

bool ReadbackChangeEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_READBACK_CHANGE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

struct ReadbackChange {
	struct Stat {
		uint64_t publishes = 0, unchanged_publishes = 0, bytes = 0, changed_bytes = 0;
	};
	std::mutex                                     mutex;
	std::unordered_map<std::string_view, Stat>     reasons;
	std::chrono::steady_clock::time_point          start = std::chrono::steady_clock::now();

	void Add(const char* reason, const uint8_t* old_bytes, const uint8_t* new_bytes, uint64_t size) {
		uint64_t changed = 0;
		for (uint64_t i = 0; i < size; i++) {
			changed += old_bytes[i] != new_bytes[i] ? 1 : 0;
		}
		std::scoped_lock lock {mutex};
		auto& stat = reasons[reason];
		stat.publishes++;
		stat.unchanged_publishes += changed == 0 ? 1 : 0;
		stat.bytes += size;
		stat.changed_bytes += changed;
		const auto now = std::chrono::steady_clock::now();
		if (now - start < std::chrono::seconds(5)) {
			return;
		}
		const double seconds = std::chrono::duration<double>(now - start).count();
		for (const auto& [name, st]: reasons) {
			LOGF("ReadbackChange: %-24.*s %7.0f publishes/s, %5.1f%% unchanged, %9.0f bytes/s, %5.1f%% "
			     "bytes changed\n",
			     static_cast<int>(name.size()), name.data(), static_cast<double>(st.publishes) / seconds,
			     st.publishes ? 100.0 * static_cast<double>(st.unchanged_publishes) / static_cast<double>(st.publishes) : 0.0,
			     static_cast<double>(st.bytes) / seconds,
			     st.bytes ? 100.0 * static_cast<double>(st.changed_bytes) / static_cast<double>(st.bytes) : 0.0);
		}
		reasons.clear();
		start = now;
	}
};
ReadbackChange g_readback_change;

// KYTY_READBACK_LOG=N: log up to N readbacks done for guest CPU access (by reason) that
// change guest memory: reason, range, how many bytes change, and the first changed 16 bytes before
// and after as floats and hex. At most 16 lines per 4 KiB page per second, so one hot page cannot
// use the whole budget. Shows which GPU results the game's CPU code consumes, and their values.
uint32_t ReadbackLogBudget() {
	static const uint32_t budget = [] {
		const char* text = std::getenv("KYTY_READBACK_LOG");
		return text == nullptr ? 0u : static_cast<uint32_t>(std::strtoul(text, nullptr, 10));
	}();
	return budget;
}

std::atomic<uint32_t> g_readbacks_logged {0};

void LogReadback(const char* reason, uint64_t vaddr, const uint8_t* old_bytes,
                 const uint8_t* new_bytes, uint64_t size) {
	uint64_t changed = 0, first = size;
	for (uint64_t i = 0; i < size; i++) {
		if (old_bytes[i] != new_bytes[i]) {
			changed++;
			first = std::min(first, i);
		}
	}
	if (changed == 0) return;
	static std::mutex                                              mutex;
	static std::unordered_map<uint64_t, std::pair<int64_t, uint32_t>> per_page;
	const auto at  = Common::AlignDown(vaddr + first, uint64_t {16});
	const auto sec = std::chrono::duration_cast<std::chrono::seconds>(
	                     std::chrono::steady_clock::now().time_since_epoch())
	                     .count();
	{
		std::scoped_lock lock {mutex};
		auto& [page_sec, count] = per_page[at >> 12u];
		if (page_sec != sec) {
			page_sec = sec;
			count    = 0;
		}
		if (++count > 16u) return;
	}
	if (g_readbacks_logged.fetch_add(1) >= ReadbackLogBudget()) return;
	float    before[4] {}, after[4] {};
	uint32_t before_u[4] {}, after_u[4] {};
	const auto offset = at - vaddr;
	const auto n      = std::min<uint64_t>(16, size - std::min<uint64_t>(offset, size));
	std::memcpy(before, old_bytes + offset, n);
	std::memcpy(after, new_bytes + offset, n);
	std::memcpy(before_u, old_bytes + offset, n);
	std::memcpy(after_u, new_bytes + offset, n);
	LOGF("ReadbackLog: %s range=0x%" PRIx64 "+0x%" PRIx64 " changed=%" PRIu64 " at=0x%" PRIx64
	     " old=[%g %g %g %g] new=[%g %g %g %g] oldx=%08x.%08x.%08x.%08x newx=%08x.%08x.%08x.%08x\n",
	     reason, vaddr, size, changed, at, before[0], before[1], before[2], before[3], after[0],
	     after[1], after[2], after[3], before_u[0], before_u[1], before_u[2], before_u[3], after_u[0],
	     after_u[1], after_u[2], after_u[3]);
}

// Writes bytes into guest memory where a precise access may have a page open.
void PublishBacking(uint64_t vaddr, const void* data, uint64_t size) {
	// Readbacks for a guest CPU access run on the GPU thread too (SendCommandSync); their reason
	// says who asked. GPU-thread reasons are the GPU's own reads.
	// Once the budget is used up, the bytes are no longer compared.
	if (g_readbacks_logged.load(std::memory_order_relaxed) < ReadbackLogBudget() &&
	    std::string_view {t_readback_reason}.substr(0, 10) != "gpu-thread") {
		std::vector<uint8_t> old_bytes(size);
		if (Libs::LibKernel::Memory::TryReadBacking(vaddr, old_bytes.data(), size)) {
			LogReadback(t_readback_reason, vaddr, old_bytes.data(),
			            static_cast<const uint8_t*>(data), size);
		}
	}
	if (ReadbackChangeEnabled()) {
		std::vector<uint8_t> old_bytes(size);
		if (Libs::LibKernel::Memory::TryReadBacking(vaddr, old_bytes.data(), size)) {
			g_readback_change.Add(t_readback_reason, old_bytes.data(),
			                      static_cast<const uint8_t*>(data), size);
		}
	}
	ForEachPublishSlot(vaddr, size, [](auto& seq) { seq.fetch_add(1, std::memory_order_acq_rel); });
	Libs::LibKernel::Memory::WriteBacking(vaddr, data, size);
	ForEachPublishSlot(vaddr, size, [](auto& seq) { seq.fetch_add(1, std::memory_order_release); });
}
} // namespace


namespace {

constexpr uint64_t MiB           = 1024 * 1024;
constexpr uint64_t GdsBufferSize = 64 * 1024;
// GPU-modified ranges come as many small scattered islands, so a readback widens to a window.
constexpr uint64_t DownloadWindowSize = 512 * 1024;

std::pair<Buffer*, uint64_t> UploadMemory(GraphicContext& graphics, CommandScheduler& scheduler,
                                        StreamBuffer& staging, uint64_t size, uint64_t alignment,
                                        vk::BufferUsageFlags usage, const auto& write) {
	const auto [mapped, offset] = staging.Map(size, alignment);
	if (mapped != nullptr) {
		write(mapped, offset);
		staging.Commit();
		return {&staging, offset};
	}

	// Large transfers use the same one-time host allocation as ordinary buffer uploads.
	auto temporary = std::make_unique<Buffer>(graphics, scheduler, MemoryUsage::Upload, 0,
	                                         usage, size);
	write(temporary->Mapped().data(), 0);
	temporary->Flush(0, size);
	auto* buffer = temporary.get();
	scheduler.DeferOperation([owner = std::move(temporary)]() mutable { owner.reset(); });
	return {buffer, 0};
}

} // namespace

void BufferCache::WriteDataBuffer(Buffer& buffer, uint64_t address, const void* source,
                                  uint64_t size) {
	auto* bytes = static_cast<const uint8_t*>(source);
	while (size != 0) {
		const auto chunk  = std::min(size, m_staging_buffer.Size());
		// Copy waits for ring reuse and flushes the fresh host data before submission.
		const auto offset = m_staging_buffer.Copy(bytes, chunk, 4);
		const auto destination_offset = buffer.Offset(address);
		EXIT_IF(destination_offset > buffer.Size() || chunk > buffer.Size() - destination_offset);
		m_scheduler.EndRendering();
		const auto command = m_scheduler.Current().Handle();
		vk::BufferMemoryBarrier2 before {};
		before.srcStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		before.srcAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		before.dstStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		before.dstAccessMask = vk::AccessFlagBits2::eTransferWrite;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer        = buffer.Handle();
		before.offset        = destination_offset;
		before.size          = chunk;
		vk::DependencyInfo dependency {};
		dependency.dependencyFlags          = vk::DependencyFlagBits::eByRegion;
		dependency.bufferMemoryBarrierCount = 1;
		dependency.pBufferMemoryBarriers    = &before;
		command.pipelineBarrier2(dependency);
		const vk::BufferCopy copy {offset, destination_offset, chunk};
		command.copyBuffer(m_staging_buffer.Handle(), buffer.Handle(), 1, &copy);
		auto after          = before;
		after.srcStageMask  = vk::PipelineStageFlagBits2::eTransfer;
		after.srcAccessMask = vk::AccessFlagBits2::eTransferWrite;
		after.dstStageMask  = vk::PipelineStageFlagBits2::eAllCommands;
		after.dstAccessMask = vk::AccessFlagBits2::eMemoryRead | vk::AccessFlagBits2::eMemoryWrite;
		dependency.pBufferMemoryBarriers = &after;
		command.pipelineBarrier2(dependency);
		bytes += chunk;
		address += chunk;
		size -= chunk;
	}
}

void BufferCache::Register(BufferId id) {
	ChangeRegister<true>(id);
}

void BufferCache::Unregister(BufferId id) {
	ChangeRegister<false>(id);
}

template <bool insert>
void BufferCache::ChangeRegister(BufferId id) {
	m_buffer_changes++;
	auto& buffer = m_slot_buffers[id];
	PageTable::PageRange pages {};
	EXIT_IF(!(GuestRange {buffer.CpuAddress(), buffer.Size()}.Valid()) ||
	        !PageTable::TryGetPageRange(buffer.CpuAddress(), buffer.Size(), pages));
	for (size_t page = pages.first; page < pages.last_exclusive; ++page) {
		if constexpr (insert) {
			m_page_table[page] = id;
		} else {
			m_page_table[page] = {};
		}
	}
	const auto size_pages = pages.last_exclusive - pages.first;
	const auto table_offset = PageIndex(buffer.CpuAddress()) * sizeof(vk::DeviceAddress);
	if constexpr (insert) {
		m_buffers.emplace(buffer.CpuAddress(), id);
		m_total_used_memory += buffer.Size();
		buffer.lru_id = m_lru_cache.Insert(id, m_gc_tick);
		std::vector<vk::DeviceAddress> addresses;
		addresses.reserve(size_pages);
		for (uint64_t i = 0; i < size_pages; ++i) {
			addresses.push_back(buffer.BufferDeviceAddress() + (i << CACHING_PAGEBITS));
		}
		if (BdaReadsLevel() != 0) {
			m_bda_reads.Own(pages.first, pages.last_exclusive, BdaFrame());
			for (uint64_t i = 0; i < size_pages; ++i) {
				if (BdaReads::Tagged(m_bda_reads.StateOf(pages.first + i))) {
					addresses[i] |= 1u; // Shaders report a read of the page.
				}
			}
		}
		WriteDataBuffer(m_bda_pagetable_buffer, table_offset,
		                addresses.data(), addresses.size() * sizeof(vk::DeviceAddress));
		QueueBdaSync(buffer.CpuAddress(), buffer.Size());
	} else {
		m_buffers.erase(m_buffers.find(buffer.CpuAddress()));
		m_total_used_memory -= buffer.Size();
		m_lru_cache.Free(buffer.lru_id);
		if (BdaReadsLevel() != 0) {
			m_bda_reads.Disown(pages.first, pages.last_exclusive);
		}
		m_bda_pagetable_buffer.Fill(table_offset,
		                            size_pages * sizeof(vk::DeviceAddress), 0);
		if (BdaFallbackRequested()) {
			WriteBdaFallback(buffer.CpuAddress(), buffer.Size(), false);
		}
		buffer.is_deleted = true;
	}
}

void BufferCache::TouchBuffer(Buffer& buffer) {
	m_lru_cache.Touch(buffer.lru_id, m_gc_tick);
	buffer.guest_work = m_scheduler.GuestWork();
}

void BufferCache::DeleteBuffer(BufferId id) {
	WatchAddressLog("buf-delete", m_slot_buffers[id].CpuAddress(), m_slot_buffers[id].Size(), id.index);
	if (m_zc_written.contains(id.index)) {
		// Its pending pages open once its writes complete.
		WaitZeroCopyBuffer(id);
	}
	Unregister(id);
	if (m_scheduler.Active()) {
		m_scheduler.DeferOperation([this, id] {
			std::unique_lock lifetime(m_readback_lifetime_mutex);
			m_slot_buffers.erase(id);
		});
	} else {
		std::unique_lock lifetime(m_readback_lifetime_mutex);
		m_slot_buffers.erase(id);
	}
}

template <bool async>
bool BufferCache::DownloadBufferMemory(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	// A download must not overwrite CPU bytes still on their way to the GPU copy.
	ApplyCpuPatches();
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size     = 0;
	const auto                  buffer_address = buffer.CpuAddress();
	const auto                  unpublished    = BeginUnpublished();
	struct Published {
		Unpublished* entry;
		~Published() {
			if (entry != nullptr) {
				entry->done.store(true, std::memory_order_release);
			}
		}
	} published {unpublished.get()};
	m_memory_tracker.ForEachDownloadRange<false>(
	    vaddr, size, [&](uint64_t address, uint64_t bytes) noexcept {
		    m_memory_tracker.ValidateGpuDirtyPages(m_gpu_modified_ranges, address, bytes,
		                                           "buffer download");
		    TakeGpuBytes(address, bytes, *unpublished, [&](uint64_t start, uint64_t end) {
			    copies.emplace_back(start - buffer_address, total_size, end - start);
			    // Start each packed range on its own 64-byte cache line.
			    total_size += Common::AlignUp(end - start, 64);
		    });
		    ForgetColorMetadataChecks(address, bytes);
	    });
	if (copies.empty()) {
		return false;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total_size);
	std::vector<std::vector<uint8_t>> bar_staging;
	uint64_t                          bar_tick        = 0;
	uint64_t                          bar_buffer_tick = 0;
	bool                              bar_pending     = false;
	if constexpr (!async) {
		if (BarReadbackEnabled() && !buffer.Mapped().empty() && buffer.IsCoherent()) {
			// Wait only for the work that wrote the buffer, then read its mapped VRAM.
			const auto tick = buffer.write_pending || buffer.gpu_write_tick == 0
			                      ? m_scheduler.CurrentTick()
			                      : buffer.gpu_write_tick;
			m_scheduler.Wait(tick);
			m_scheduler.WaitPriorityOperations(tick);
			std::vector<std::vector<uint8_t>> staging(copies.size());
			for (size_t i = 0; i < copies.size(); i++) {
				staging[i].resize(copies[i].size);
				if (buffer.IsHostCached()) {
					std::memcpy(staging[i].data(), buffer.Mapped().data() + copies[i].srcOffset,
					            copies[i].size);
				} else {
					CopyFromMappedVram(staging[i].data(),
					                   buffer.Mapped().data() + copies[i].srcOffset, copies[i].size);
				}
			}
			if (BarVerifyEnabled()) {
				// Compare with the copy path below, which reads through the GPU caches.
				bar_staging = std::move(staging);
				bar_tick    = tick;
				bar_pending = buffer.write_pending;
				bar_buffer_tick = buffer.gpu_write_tick;
			} else {
			for (size_t i = 0; i < copies.size(); i++) {
				PublishBacking(buffer_address + copies[i].srcOffset, staging[i].data(),
				               copies[i].size);
			}
			return true;
			}
		}
	}

	auto download = m_download_buffer.MapDownload(total_size, 64);
	for (auto& copy: copies) {
		copy.dstOffset += download.offset;
	}

	m_scheduler.ProfileMark("buffer-download");
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = 0;
	before.size                = buffer.Size();
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
	                  static_cast<uint32_t>(copies.size()), copies.data());

	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = total_size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	const std::vector<vk::BufferCopy> publish_view =
	    bar_staging.empty() ? std::vector<vk::BufferCopy> {} : copies;
	const uint8_t* publish_mapped = download.mapped;
	const uint64_t publish_offset = download.offset;
	std::vector<GuestRange> touched;
	if constexpr (async) {
		touched.reserve(copies.size());
		for (const auto& copy: copies) {
			touched.push_back({buffer_address + copy.srcOffset, copy.size});
		}
	}
	auto publish = [total_size, buffer_address, unpublished, copies = std::move(copies),
	                download = std::move(download)] {
		download.buffer->Invalidate(download.offset, total_size);
		for (const auto& copy: copies) {
			PublishBacking(buffer_address + copy.srcOffset,
			               download.mapped + (copy.dstOffset - download.offset), copy.size);
		}
		unpublished->done.store(true, std::memory_order_release);
	};
	if constexpr (async) {
		published.entry = nullptr;
		m_scheduler.DeferPriorityOperation(std::move(publish), GuestTouch::Only(std::move(touched)));
	} else {
		const auto tick = m_scheduler.CurrentTick();
		m_scheduler.Wait(tick);
		m_scheduler.WaitPriorityOperations(tick);
		if (!bar_staging.empty()) {
			// publish() still owns the copies; compare the mapped reads with the copied bytes.
			const auto* first = publish_view.data();
			for (size_t i = 0; i < publish_view.size(); i++) {
				const auto& copy = first[i];
				g_bar_verify_reads.fetch_add(1, std::memory_order_relaxed);
				const auto* copied = publish_mapped + (copy.dstOffset - publish_offset);
				for (uint64_t j = 0; j < copy.size; j++) {
					if (copied[j] != bar_staging[i][j]) {
						const auto count = g_bar_verify_mismatches.fetch_add(1);
						if (count < 64) {
							LOGF("BarVerify: stale mapped read addr=0x%016" PRIx64
							     " buffer=0x%016" PRIx64 " waited=%" PRIu64
							     " buffer_tick=%" PRIu64 " pending=%d now=%" PRIu64
							     " mapped=0x%02x copied=0x%02x\n",
							     buffer_address + copy.srcOffset + j, buffer_address, bar_tick,
							     bar_buffer_tick, bar_pending ? 1 : 0, tick, bar_staging[i][j],
							     copied[j]);
							LogDirtyOriginAlways("bar-verify", buffer_address + copy.srcOffset + j);
						}
						break;
					}
				}
			}
			ReportBarVerify();
		}
		publish();
	}
	return true;
}

BufferCache::BufferCache(GraphicContext& graphics, CommandScheduler& scheduler,
                         PageManager& page_manager, TextureCache& texture_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_fault_manager(graphics, scheduler, *this),
      m_gds_buffer(graphics, scheduler, MemoryUsage::Stream, 0, AllFlags, GdsBufferSize),
      m_bda_pagetable_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 0, AllFlags,
                             BDA_PAGETABLE_SIZE),
      m_memory_tracker(page_manager),
      m_staging_buffer(graphics, scheduler, MemoryUsage::Upload, 512 * MiB),
      m_stream_buffer(graphics, scheduler, MemoryUsage::Stream, 64 * MiB),
      m_download_buffer(graphics, scheduler, MemoryUsage::Download, 64 * MiB),
      m_device_buffer(graphics, scheduler, MemoryUsage::DeviceLocal, 128 * MiB),
      m_texture_cache(texture_cache), m_page_manager(page_manager) {
	std::memset(m_gds_buffer.Mapped().data(), 0, static_cast<size_t>(m_gds_buffer.Size()));
	m_gds_buffer.Flush(0, m_gds_buffer.Size());
	SetVulkanObjectNameF(m_graphics.device, m_bda_pagetable_buffer.Handle(),
	                     "BDA Page Table Buffer");
	m_scheduler.BeginCommand();
	for (auto* buffer: {&m_bda_pagetable_buffer, m_fault_manager.GetFaultBuffer()}) {
		buffer->Fill(0, buffer->Size(), 0);
	}
	const auto null_id =
	    m_slot_buffers.insert(m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0, AllFlags, 16);
	EXIT_IF(null_id != NULL_BUFFER_ID);
	SetVulkanObjectNameF(m_graphics.device, GetBuffer(null_id).Handle(), "Kyty.NullBuffer");
	if (SpecGuard::Requested()) {
		m_spec_guard = std::make_unique<SpecGuard>(m_graphics, m_scheduler);
	}
	if (!m_graphics.CanReportMemoryUsage()) {
		return;
	}
	constexpr int64_t GiB              = 1024ll * 1024 * 1024;
	constexpr int64_t target_threshold = 8 * GiB;
	const auto        budget =
	    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
	const auto threshold = std::min(budget, target_threshold);
	const auto expected  = std::min(budget - 6 * threshold / 10, budget - GiB);
	const auto critical  = std::min(budget - 2 * threshold / 10, budget - GiB / 2);
	m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
	m_critical_gc_memory = static_cast<uint64_t>(std::max<int64_t>(critical, 2 * GiB));
}

BufferCache::~BufferCache() {
	if (!m_gpu_modified_ranges.Empty()) {
		EXIT("BufferCache: destroyed with pending GPU-modified ranges\n");
	}
	for (const auto& [vaddr, id]: m_buffers) {
		(void)vaddr;
		const auto& buffer = m_slot_buffers[id];
		if (m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
			EXIT("BufferCache: destroyed with GPU-modified buffer\n");
		}
	}
}

uint32_t BufferCache::PageBatchMode() {
	static const uint32_t mode = [] {
		const char* text = std::getenv("KYTY_PAGE_BATCH");
		return text == nullptr ? 0u : static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) & 7u;
	}();
	return mode;
}

namespace {
struct PageBatchStats {
	std::atomic<uint64_t> faults {0}, repeated {0}, sequential {0}, early {0};
	uint64_t              ranges = 0, merged = 0; // GPU thread.

	void Add(const OpenedPages& opened) {
		faults.fetch_add(1, std::memory_order_relaxed);
		repeated.fetch_add(opened.repeated, std::memory_order_relaxed);
		sequential.fetch_add(opened.sequential, std::memory_order_relaxed);
		early.fetch_add(opened.early, std::memory_order_relaxed);
	}
};
PageBatchStats g_page_batch_stats;

bool CopyRangeEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COPY_RANGE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

bool CopyAliasEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COPY_ALIAS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// KYTY_COPY_SKIP=1: a large copy compares first and writes only the parts that differ. Unreal Engine
// copies the same tables every frame, and 95% of the bytes were already there (Jedi: Survivor,
// surv_alias0/1); an untouched page stays clean, so the GPU's copy of it is not uploaded again.
bool CopySkipEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COPY_SKIP");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// KYTY_COPY_IMAGE_RESTORE=1: a large copy that puts an image's guest bytes back over what the GPU
// drew leaves guest memory alone when it still holds them, and the card restores the image from
// texels it kept. Unreal Engine restores its shadow maps this way every frame.
bool CopyImageRestoreEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COPY_IMAGE_RESTORE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// KYTY_COPY_IMAGE_GUEST (default on; 0 for the old way): a copy into a GPU-written image also puts its
// bytes in guest memory. The image alone is not enough: when the game reuses its memory, the image is
// dropped and the next texture there loads from guest memory (Jedi: Fallen Order, jfo_flight1).
bool CopyImageGuestEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COPY_IMAGE_GUEST");
		return text == nullptr || *text == '\0' || *text != '0';
	}();
	return enabled;
}

// GPU thread: its own reads of GPU-written memory (KYTY_DIRECT_READ).
struct DirectReadStats {
	uint64_t pages = 0, exact = 0, bytes = 0, ns = 0; // Made (or, at level 2, possible).
	uint64_t waited = 0, wait_ns = 0;                 // The writer was submitted but not done.
	uint64_t unmapped = 0, large = 0, pending = 0, recording = 0, joined = 0, unknown = 0;
	uint64_t checked = 0, checked_bytes = 0;
	uint64_t different = 0; // Since the start.
};
DirectReadStats g_direct_read_stats;

uint64_t NsSince(std::chrono::steady_clock::time_point start);

// GPU thread: the guest's own memory copies (CopyBuffer).
struct CopyBufferStats {
	bool                    copying = false; // Inside a copy made on the CPU.
	uint64_t                to_image = 0, on_gpu = 0, gpu_bytes = 0;
	uint64_t                opened = 0, open_ns = 0, copy_ns = 0, pages = 0, faults = 0;
	std::array<uint64_t, 4> counts {}, bytes {}; // Up to a page, 64 KiB, 1 MiB, larger.
	uint64_t                alias = 0, alias_refused = 0;
	// KYTY_COPY_IMAGE_GUEST.
	uint64_t to_guest = 0, to_guest_bytes = 0, to_guest_ns = 0, to_guest_readbacks = 0;
	uint64_t                fills = 0, fill_bytes = 0, fill_ns = 0, fill_alias = 0;
	// Sampled copies are compared around the copy, which warms the caches: timed apart.
	uint64_t sampled = 0, sampled_ns = 0, sampled_bytes = 0, same_bytes = 0;
	// KYTY_COPY_SKIP.
	uint64_t compared = 0, compared_bytes = 0, compare_ns = 0, unchanged = 0, parts = 0,
	         part_bytes = 0, over_image = 0, not_backed = 0,
	         unmapped = 0, images = 0, image_bytes = 0;
};
CopyBufferStats g_copy_buffer_stats;

// GPU thread, KYTY_PERF_LOG: the large copies by destination, one report's worth.
struct CopyTarget {
	uint64_t src = 0, size = 0, count = 0, bytes = 0, repeats = 0;
	uint64_t sampled_bytes = 0, same_bytes = 0;
	bool     buffer = false, image = false; // Held by the caches when sampled.
};
std::unordered_map<uint64_t, CopyTarget> g_copy_targets;
uint64_t                                 g_copy_sample    = 0;
uint64_t                                 g_copy_different = 0; // Since the start.
constexpr uint64_t                       CopyTargetSize   = 65536;
constexpr uint64_t                       CopySampleEvery  = 17; // Not a divisor of copies a frame.

// How many pages to open after this thread's fault: more with every fault that goes on where the
// pages opened by the last one end, none for a fault elsewhere.
uint64_t NextSequentialPages(uint64_t page) {
	constexpr uint64_t MaxPages = 32;
	struct Run {
		uint64_t last = 0, end = 0, pages = 0;
	};
	thread_local Run run;
	if (page == run.last) {
		return 0;
	}
	if (page < run.last || page > run.end + 1) {
		run = {page, page, 0};
		return 0;
	}
	run.last = page;
	if (page <= run.end) {
		return 0; // Opened already; an image watches it too.
	}
	run.pages = run.pages == 0 ? 2 : std::min(run.pages * 2, MaxPages);
	run.end   = page + run.pages;
	return run.pages;
}
} // namespace

void BufferCache::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	// Between the two calls the pages are open but not queued, and another thread can write them.
	m_bda_cpu_writers.fetch_add(1, std::memory_order_acq_rel);
	const auto flush = [this, vaddr, size] { ReadMemory(vaddr, size, true, "cpu-write"); };
	if (size == 1 && GuestGpu::IsGpuThread() && g_copy_buffer_stats.copying) {
		g_copy_buffer_stats.faults++;
	}
	const auto batch = PageBatchMode();
	if ((batch & 6u) != 0 && size == 1 && !GuestGpu::IsGpuThread()) { // A write fault.
		const auto  sequential = (batch & 4u) != 0 ? NextSequentialPages(vaddr / TRACKER_PAGE_SIZE) : 0;
		OpenedPages opened;
		m_memory_tracker.InvalidatePage(
		    vaddr, (batch & 2u) != 0, sequential, opened,
		    [this](uint64_t begin, uint64_t bytes) { QueueBdaSync(begin, bytes); }, flush);
		g_page_batch_stats.Add(opened);
	} else {
		m_memory_tracker.InvalidateRegion(vaddr, size, flush);
	}
	QueueBdaSync(vaddr, size);
	m_bda_cpu_writers.fetch_sub(1, std::memory_order_acq_rel);
}

namespace {
struct AddressWatch {
	std::atomic<uint64_t> begin {0};
	std::atomic<uint64_t> end {0};
	AddressWatch() {
		if (const char* text = std::getenv("KYTY_WATCH_ADDR"); text != nullptr) {
			char*      next = nullptr;
			const auto addr = std::strtoull(text, &next, 16);
			uint64_t   size = 0x100;
			if (next != nullptr && *next == ',') {
				size = std::strtoull(next + 1, nullptr, 16);
			}
			begin = addr;
			end   = addr + size;
		}
	}
};
AddressWatch            g_address_watch;
std::atomic<uint32_t>   g_address_watch_logged {0};
thread_local bool       g_address_watch_pending = false;
} // namespace

namespace {
struct WatchReadBinding {
	uint64_t vaddr = 0;
	uint64_t size  = 0;
	bool     gpu   = false;
};
thread_local WatchReadBinding g_watch_last_read;
} // namespace

// The bytes a copy into the watched range reads: where they come from and what the CPU view holds.
static void WatchAddressLogSource() {
	const auto source = g_watch_last_read;
	if (source.size == 0) {
		return;
	}
	const auto           size = std::min<uint64_t>(source.size, 64u << 20u);
	std::vector<uint32_t> words(static_cast<size_t>(size / 4u));
	uint64_t             zero = 0;
	uint64_t             hash = 0;
	if (!words.empty() && LibKernel::Memory::CopySparseMemory(source.vaddr, words.data(), words.size() * 4u)) {
		zero = static_cast<uint64_t>(std::count(words.begin(), words.end(), 0u));
		hash = XXH3_64bits(words.data(), words.size() * 4u);
	}
	const auto at = [&](size_t i) { return i < words.size() ? words[i] : 0u; };
	LOGF("AddrWatch: source addr=0x%016" PRIx64 " size=0x%" PRIx64 " gpu=%d zero=%" PRIu64 "/%zu "
	     "hash=%016" PRIx64 " head=%08x %08x %08x %08x mid=%08x %08x\n",
	     source.vaddr, source.size, source.gpu ? 1 : 0, zero, words.size(), hash, at(0), at(1), at(2),
	     at(3), at(words.size() / 2), at(words.size() / 2 + 1));
}

bool WatchAddressTakePending() {
	return std::exchange(g_address_watch_pending, false);
}

bool WatchAddressHit(uint64_t vaddr, uint64_t size) {
	const auto end = g_address_watch.end.load(std::memory_order_relaxed);
	return end != 0 && vaddr < end &&
	       vaddr + size > g_address_watch.begin.load(std::memory_order_relaxed);
}

void WatchAddressSet(uint64_t vaddr, uint64_t size) {
	g_address_watch.end.store(0, std::memory_order_relaxed);
	g_address_watch.begin.store(vaddr, std::memory_order_relaxed);
	g_address_watch.end.store(vaddr + size, std::memory_order_relaxed);
}

void WatchAddressLog(const char* what, uint64_t vaddr, uint64_t size, uint64_t extra) {
	::Common::FlightRecorder::Note(what, vaddr, size, extra);
	// KYTY_WATCH_MAX=<n>: log lines kept (default 4000).
	static const uint32_t max_lines = [] {
		const char* text = std::getenv("KYTY_WATCH_MAX");
		return text != nullptr ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10)) : 4000u;
	}();
	if (!WatchAddressHit(vaddr, size) || g_address_watch_logged.fetch_add(1) >= max_lines) {
		return;
	}
	LOGF("AddrWatch: %s addr=0x%016" PRIx64 " size=0x%" PRIx64 " extra=0x%" PRIx64 "\n", what, vaddr,
	     size, extra);
	g_address_watch_pending = std::strcmp(what, "bind-write") == 0 || std::strcmp(what, "read") == 0 ||
	                          std::strncmp(what, "image-", 6) == 0;
}

namespace {
// Synchronous readbacks stall the guest CPU on the GPU. Tally them per 64 KiB window and log the
// costliest windows every five seconds.
struct ReadbackProfile {
	struct Entry {
		uint64_t count     = 0;
		uint64_t ns        = 0;
		uint64_t writes    = 0;
		uint64_t gpu_dirty = 0;
		uint64_t max_size  = 0;
	};
	std::mutex                             mutex;
	std::unordered_map<uint64_t, Entry>    windows;
	std::chrono::steady_clock::time_point  start = std::chrono::steady_clock::now();
	uint64_t                               total_ns = 0;
	uint64_t                               total    = 0;

	std::unordered_map<std::string_view, std::pair<uint64_t, uint64_t>> reasons;

	void Add(const char* reason, uint64_t vaddr, uint64_t size, bool is_write, bool gpu_dirty,
	         uint64_t ns) {
		std::scoped_lock lock {mutex};
		auto&            by_reason = reasons[reason];
		by_reason.first++;
		by_reason.second += ns;
		auto&            entry = windows[vaddr & ~uint64_t {0xffff}];
		entry.count++;
		entry.ns += ns;
		entry.writes += is_write ? 1 : 0;
		entry.gpu_dirty += gpu_dirty ? 1 : 0;
		entry.max_size = std::max(entry.max_size, size);
		total_ns += ns;
		total++;
		const auto now = std::chrono::steady_clock::now();
		if (now - start < std::chrono::seconds(5)) {
			return;
		}
		const double seconds = std::chrono::duration<double>(now - start).count();
		std::vector<std::pair<uint64_t, Entry>> sorted(windows.begin(), windows.end());
		std::sort(sorted.begin(), sorted.end(),
		          [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
		LOGF("ReadbackProfile: %.1f ms/s over %" PRIu64 " readbacks/s in %zu windows\n",
		     static_cast<double>(total_ns) / 1e6 / seconds,
		     static_cast<uint64_t>(static_cast<double>(total) / seconds), windows.size());
		for (const auto& [name, stat]: reasons) {
			LOGF("ReadbackProfile:   reason %.*s: %.1f ms/s %.0f/s\n",
			     static_cast<int>(name.size()), name.data(),
			     static_cast<double>(stat.second) / 1e6 / seconds,
			     static_cast<double>(stat.first) / seconds);
		}
		reasons.clear();
		for (size_t i = 0; i < std::min<size_t>(sorted.size(), 12); i++) {
			const auto& [window, e] = sorted[i];
			LOGF("ReadbackProfile:   0x%016" PRIx64 " %.1f ms/s %.0f/s writes=%" PRIu64
			     " gpu_dirty=%" PRIu64 " max_size=0x%" PRIx64 "\n",
			     window, static_cast<double>(e.ns) / 1e6 / seconds,
			     static_cast<double>(e.count) / seconds, e.writes, e.gpu_dirty, e.max_size);
		}
		windows.clear();
		total_ns = 0;
		total    = 0;
		start    = now;
	}
};
ReadbackProfile g_readback_profile;
} // namespace

// KYTY_DIRTY_ORIGIN=1: record write bindings and log which ones cover a readback.
bool BufferCache::DirtyOriginEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_DIRTY_ORIGIN");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

namespace {
bool ReadOriginEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_READ_ORIGIN");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
// Writers that are not shaders.
constexpr uint64_t OriginWorkFill = 1;
constexpr uint64_t OriginWorkCopy = 2;
} // namespace

namespace {
// KYTY_READ_ORIGIN: which instruction on which thread waits for a page.
struct ReadSite {
	uint64_t page = 0, instruction = 0, thread = 0;
	bool     write = false;
	auto     operator<=>(const ReadSite&) const = default;
};
struct ReadSiteCount {
	uint32_t count = 0;
	uint64_t ns    = 0;
};
std::mutex                        g_read_sites_mutex;
std::map<ReadSite, ReadSiteCount> g_read_sites;

struct ReadSiteScope {
	ReadSite                              site;
	bool                                  on = false;
	std::chrono::steady_clock::time_point start;
	ReadSiteScope(uint64_t vaddr, bool write) {
		if (!ReadOriginEnabled() || GuestGpu::IsGpuThread()) {
			return;
		}
		on    = true;
		site  = {Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), ::Common::FaultProfile::t_instruction,
		         static_cast<uint64_t>(::Common::Thread::GetThreadIdUnique()), write};
		start = std::chrono::steady_clock::now();
	}
	~ReadSiteScope() {
		if (!on) {
			return;
		}
		const auto       ns = NsSince(start);
		std::scoped_lock lock(g_read_sites_mutex);
		if (g_read_sites.size() < 20000 || g_read_sites.contains(site)) {
			auto& entry = g_read_sites[site];
			entry.count++;
			entry.ns += ns;
		}
	}
	ReadSiteScope(const ReadSiteScope&)            = delete;
	ReadSiteScope& operator=(const ReadSiteScope&) = delete;
};

// The readers of one page, slowest first.
std::string ReadSitesOf(const std::map<ReadSite, ReadSiteCount>& sites, uint64_t page) {
	std::vector<std::pair<ReadSite, ReadSiteCount>> found;
	for (auto it = sites.lower_bound(ReadSite {page}); it != sites.end() && it->first.page == page; ++it) {
		found.emplace_back(*it);
	}
	std::ranges::sort(found, [](const auto& a, const auto& b) { return a.second.ns > b.second.ns; });
	std::string text;
	for (size_t i = 0; i < std::min<size_t>(found.size(), 6); i++) {
		const auto& [site, entry] = found[i];
		text += fmt::format(" {}@0x{:x} thread {} x{} {:.1f}ms", site.write ? "write" : "read",
		                    site.instruction, site.thread, entry.count,
		                    static_cast<double>(entry.ns) / 1e6);
	}
	return text;
}
} // namespace

void BufferCache::NoteReadOrigin(const char* reason, uint64_t vaddr, const RangeSet& gpu_bytes) {
	if (!ReadOriginEnabled()) {
		return;
	}
	if (m_graphics_wait) {
		NoteGraphicsWait(reason, vaddr, gpu_bytes);
		return;
	}
	const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	if (m_read_origins.size() >= 4096 && !m_read_origins.contains(page)) {
		return;
	}
	auto& origin = m_read_origins[page];
	(std::string_view {reason} == "cpu-write" ? origin.writes : origin.reads)++;
	origin.exact += gpu_bytes.Contains(vaddr, 1) ? 1 : 0;
	const auto offset = static_cast<uint32_t>(vaddr - page);
	if (origin.offsets.size() < 12 && std::ranges::find(origin.offsets, offset) == origin.offsets.end()) {
		origin.offsets.push_back(offset);
	}
	origin.dirty.clear();
	uint32_t ranges = 0;
	gpu_bytes.ForEachInRange(page, TRACKER_PAGE_SIZE, [&](uint64_t begin, uint64_t end) {
		if (ranges++ < 6) {
			origin.dirty += fmt::format(" {:x}+{:x}", begin - page, end - begin);
		}
	});
	if (ranges > 6) {
		origin.dirty += fmt::format(" and {} more", ranges - 6);
	}
	auto it = m_bind_writes.lower_bound(page + TRACKER_PAGE_SIZE);
	for (uint32_t scanned = 0; it != m_bind_writes.begin() && scanned < 1024 && origin.writers.size() < 8;
	     scanned++) {
		--it;
		if (it->second.end <= page) {
			continue;
		}
		for (const auto work: it->second.works) {
			if (work == 0) {
				continue;
			}
			const auto name = work == OriginWorkFill   ? std::string {"fill"}
			                  : work == OriginWorkCopy ? std::string {"copy"}
			                                           : fmt::format("{:016x}", work);
			auto text = fmt::format(" {}@0x{:x}+0x{:x}", name, it->first, it->second.end - it->first);
			if (origin.writers.size() < 8 &&
			    std::ranges::find(origin.writers, text) == origin.writers.end()) {
				origin.writers.push_back(std::move(text));
			}
		}
	}
}

void BufferCache::NoteGraphicsWait(const char* reason, uint64_t vaddr, const RangeSet& gpu_bytes) {
	const auto page = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	auto&      wait = m_graphics_waits[{t_reader, std::string_view {reason}}];
	m_graphics_wait_entry = &wait;
	wait.address          = vaddr;
	wait.exact += gpu_bytes.Contains(vaddr, 1) ? 1 : 0;
	if (wait.pages.size() < 4096) {
		wait.pages.insert(page);
	}
	uint64_t newest = 0;
	auto     it     = m_bind_writes.lower_bound(page + TRACKER_PAGE_SIZE);
	for (uint32_t scanned = 0; it != m_bind_writes.begin() && scanned < 256; scanned++) {
		--it;
		if (it->second.end <= page) {
			continue;
		}
		newest = std::max(newest, it->second.tick);
		for (const auto work: it->second.works) {
			if (work == 0 || wait.writers.size() >= 6) {
				continue;
			}
			auto text = work == OriginWorkFill   ? std::string {" fill"}
			            : work == OriginWorkCopy ? std::string {" copy"}
			                                     : fmt::format(" {:016x}", work);
			if (std::ranges::find(wait.writers, text) == wait.writers.end()) {
				wait.writers.push_back(std::move(text));
			}
		}
	}
	if (newest == m_scheduler.CurrentTick()) {
		wait.unsubmitted++;
	} else if (newest != 0 && m_scheduler.IsFree(newest)) {
		wait.finished++;
	}
}

void BufferCache::ReportGraphicsWaits(double seconds) {
	std::vector<std::pair<std::pair<uint64_t, std::string_view>, const GraphicsWait*>> sorted;
	GraphicsWait total;
	for (const auto& [key, wait]: m_graphics_waits) {
		sorted.emplace_back(key, &wait);
		total.count += wait.count;
		total.ns += wait.ns;
		total.exact += wait.exact;
		total.same += wait.same;
		total.unsubmitted += wait.unsubmitted;
		total.finished += wait.finished;
	}
	std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second->ns > b.second->ns; });
	const auto rate = [seconds](uint64_t value) { return static_cast<double>(value) / seconds; };
	LOGF("GraphicsWait: %.1f ms/s %.0f/s by %zu shaders | on a GPU-written byte %.0f/s, value already "
	     "right %.0f/s, writer not submitted %.0f/s, writer finished %.0f/s\n",
	     rate(total.ns) / 1e6, rate(total.count), sorted.size(), rate(total.exact), rate(total.same),
	     rate(total.unsubmitted), rate(total.finished));
	for (size_t i = 0; i < std::min<size_t>(sorted.size(), 15); i++) {
		const auto& [key, wait] = sorted[i];
		std::string writers;
		for (const auto& writer: wait->writers) {
			writers += writer;
		}
		LOGF("GraphicsWait:   %016" PRIx64 " %.*s %.1f ms/s %.1f/s exact %.1f/s same %.1f/s unsubmitted "
		     "%.1f/s finished %.1f/s on %zu pages, last 0x%012" PRIx64 " | by%s\n",
		     key.first, static_cast<int>(key.second.size()), key.second.data(), rate(wait->ns) / 1e6,
		     rate(wait->count), rate(wait->exact), rate(wait->same), rate(wait->unsubmitted),
		     rate(wait->finished), wait->pages.size(), wait->address,
		     writers.empty() ? " unknown" : writers.c_str());
	}
	m_graphics_waits.clear();
}

void BufferCache::ReportReadOrigins() {
	if (!ReadOriginEnabled() || m_graphics_wait) {
		return;
	}
	const auto now     = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - m_read_origins_start).count();
	if (seconds < 10.0) {
		return;
	}
	m_read_origins_start = now;
	std::vector<std::pair<uint64_t, const ReadOrigin*>> sorted;
	sorted.reserve(m_read_origins.size());
	uint64_t accesses = 0, exact = 0;
	for (const auto& [page, origin]: m_read_origins) {
		sorted.emplace_back(page, &origin);
		accesses += origin.reads + origin.writes;
		exact += origin.exact;
	}
	std::ranges::sort(sorted, [](const auto& a, const auto& b) {
		return a.second->reads + a.second->writes > b.second->reads + b.second->writes;
	});
	LOGF("ReadOrigin: %.1f waits/s on %zu pages, %.1f/s on a byte the GPU wrote\n",
	     static_cast<double>(accesses) / seconds, sorted.size(), static_cast<double>(exact) / seconds);
	std::map<ReadSite, ReadSiteCount> sites;
	{
		std::scoped_lock lock(g_read_sites_mutex);
		sites.swap(g_read_sites);
	}
	for (size_t i = 0; i < std::min<size_t>(sorted.size(), 10); i++) {
		const auto& [page, origin] = sorted[i];
		LOGF("ReadSite:   0x%012" PRIx64 " by%s\n", page, ReadSitesOf(sites, page).c_str());
		std::string offsets, writers;
		for (const auto offset: origin->offsets) {
			offsets += fmt::format(" {:x}", offset);
		}
		for (const auto& writer: origin->writers) {
			writers += writer;
		}
		LOGF("ReadOrigin:   0x%012" PRIx64 " reads %u writes %u on GPU bytes %u at%s | GPU-written%s | "
		     "by%s\n",
		     page, origin->reads, origin->writes, origin->exact, offsets.c_str(), origin->dirty.c_str(),
		     writers.empty() ? " unknown" : writers.c_str());
	}
	m_read_origins.clear();
	ReportGraphicsWaits(seconds);
}

void BufferCache::LogDirtyOrigin(const char* reason, uint64_t vaddr) {
	NoteReadOrigin(reason, vaddr, m_gpu_modified_ranges);
	if (!DirtyOriginEnabled()) {
		return;
	}
	// Once per 4 KiB page: which dirty range and which write bindings cover a readback.
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> pages;
	{
		std::scoped_lock lock {mutex};
		if (pages.size() >= 400 || !pages.insert(vaddr >> 12u).second) {
			return;
		}
	}
	LogDirtyOriginAlways(reason, vaddr);
}

void BufferCache::LogDirtyOriginAlways(const char* reason, uint64_t vaddr) {
	uint64_t dirty_begin = 0, dirty_end = 0;
	(void)m_gpu_modified_ranges.Find(vaddr, dirty_begin, dirty_end);
	std::string covers;
	auto        it      = m_bind_writes.upper_bound(vaddr);
	uint32_t    scanned = 0;
	while (it != m_bind_writes.begin() && scanned++ < 4096) {
		--it;
		if (it->second.end > vaddr) {
			covers += fmt::format(" [0x{:x}+0x{:x} x{} tick {}]", it->first,
			                      it->second.end - it->first, it->second.count, it->second.tick);
			if (covers.size() > 400) {
				break;
			}
		}
	}
	LOGF("DirtyOrigin: %s addr=0x%016" PRIx64 " dirty=[0x%" PRIx64 "+0x%" PRIx64 "] now=%" PRIu64
	     " writes:%s\n",
	     reason, vaddr, dirty_begin, dirty_end - dirty_begin, m_scheduler.CurrentTick(),
	     covers.c_str());
}

// KYTY_WATCH_READ=<hex addr>,<hex size>: after each readback that touches the range, log what
// the guest now sees there: dwords that are 0, 0xffffffff, and up to 48 others as index:value.
namespace {
struct WatchRead {
	uint64_t begin = 0, end = 0;
	WatchRead() {
		const char* text = std::getenv("KYTY_WATCH_READ");
		if (text == nullptr) return;
		char* rest = nullptr;
		begin      = std::strtoull(text, &rest, 16);
		const auto size = rest != nullptr && *rest == ',' ? std::strtoull(rest + 1, nullptr, 16) : 0ull;
		end        = size != 0 && size <= 0x100000 ? begin + size : 0;
		if (end == 0) begin = 0;
	}
};
const WatchRead& GetWatchRead() {
	static const WatchRead watch;
	return watch;
}
void LogWatchRead(uint64_t vaddr, uint64_t size, const char* reason, uint64_t tick) {
	const auto& watch = GetWatchRead();
	if (watch.end == 0 || vaddr >= watch.end || vaddr + size <= watch.begin) return;
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1) >= 20000u) return;
	std::vector<uint32_t> words((watch.end - watch.begin) / 4u);
	if (!LibKernel::Memory::TryReadBacking(watch.begin, words.data(), words.size() * 4u)) {
		LOGF("WatchRead: tick=%" PRIu64 " %s at 0x%" PRIx64 " unreadable\n", tick, reason, vaddr);
		return;
	}
	uint32_t    zero = 0, ones = 0, other = 0;
	std::string text;
	for (size_t i = 0; i < words.size(); i++) {
		if (words[i] == 0u) {
			zero++;
		} else if (words[i] == 0xffffffffu) {
			ones++;
		} else if (other++ < 48u) {
			text += fmt::format(" {}:{:x}", i, words[i]);
		}
	}
	LOGF("WatchRead: tick=%" PRIu64 " %s at 0x%" PRIx64 "+0x%" PRIx64 " hash=%016" PRIx64
	     " zero=%u ones=%u other=%u:%s\n",
	     tick, reason, vaddr, size, XXH3_64bits(words.data(), words.size() * 4u), zero, ones, other,
	     text.c_str());
}
} // namespace

// KYTY_LATE_WRITE=1: guest CPU reads of GPU-tracked memory are stamped with the number of
// submissions handed to the GPU so far. A later write binding over the bytes read, made by a
// submission handed over before that read, means the CPU read the bytes before the commands that
// write them ran: the guest saw stale data that real hardware may already have replaced. Logs
// `LateWrite:` (first 400), then `AddrWatch: by work` names the writer.
namespace {
bool LateWriteEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_LATE_WRITE");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
struct LateRead {
	uint64_t addr = 0, size = 0, seq = 0, ms = 0;
};
std::mutex                                             g_late_mutex;
std::unordered_map<uint64_t, std::array<LateRead, 4>> g_late_reads;
std::atomic<uint64_t>                                  g_late_count {0};
uint64_t LateNowMs() {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
	                                 std::chrono::steady_clock::now().time_since_epoch())
	                                 .count());
}
void NoteLateRead(uint64_t vaddr, uint64_t size) {
	if (!LateWriteEnabled() || size == 0) return;
	const LateRead read {vaddr, size, Libs::Graphics::GuestGpu::EnqueuedSequence(), LateNowMs()};
	std::scoped_lock lock {g_late_mutex};
	if (g_late_reads.size() > 200000) g_late_reads.clear();
	for (uint64_t page = vaddr >> 12u; page <= (vaddr + size - 1u) >> 12u; page++) {
		auto& slots = g_late_reads[page];
		std::rotate(slots.rbegin(), slots.rbegin() + 1, slots.rend());
		slots[0] = read;
	}
}
void CheckLateWrite(uint64_t vaddr, uint64_t size, uint64_t tick) {
	if (!LateWriteEnabled() || size == 0) return;
	const auto processing = Libs::Graphics::GuestGpu::ProcessingSequence();
	const auto end        = vaddr + size;
	std::scoped_lock lock {g_late_mutex};
	const auto check = [&](const LateRead& read) {
		if (read.size == 0 || read.seq < processing || read.addr >= end ||
		    read.addr + read.size <= vaddr) {
			return;
		}
		const auto n = g_late_count.fetch_add(1);
		if (n < 400u) {
			LOGF("LateWrite: #%" PRIu64 " tick=%" PRIu64 " write 0x%" PRIx64 "+0x%" PRIx64
			     " cpu read 0x%" PRIx64 "+0x%" PRIx64 " %" PRIu64 " ms ago, %" PRIu64
			     " submissions after this one was handed over\n",
			     n, tick, vaddr, size, read.addr, read.size, LateNowMs() - read.ms,
			     read.seq - processing + 1u);
			g_address_watch_pending = true;
		}
	};
	const auto first = vaddr >> 12u;
	const auto last  = (end - 1u) >> 12u;
	if (last - first < 256u) {
		for (auto page = first; page <= last; page++) {
			if (const auto it = g_late_reads.find(page); it != g_late_reads.end()) {
				for (const auto& read: it->second) check(read);
			}
		}
	} else if (g_late_reads.size() < 4096u) {
		for (const auto& [page, slots]: g_late_reads) {
			if (page >= first && page <= last) {
				for (const auto& read: slots) check(read);
			}
		}
	}
}
} // namespace

void BufferCache::ReadMemory(uint64_t vaddr, uint64_t size, bool is_write, const char* reason) {
	const ReadSiteScope read_site(vaddr, is_write);
	if (!GuestGpu::IsGpuThread() && !is_write) {
		NoteLateRead(vaddr, size);
	}
	struct WatchScope {
		BufferCache* self;
		uint64_t     vaddr, size;
		const char*  reason;
		~WatchScope() { LogWatchRead(vaddr, size, reason, self->m_scheduler.CurrentTick()); }
	} watch_scope {this, vaddr, size, reason};
	// Names what the GPU thread itself waits for (KYTY_READ_ORIGIN).
	struct GraphicsWaitScope {
		BufferCache*                          self = nullptr;
		uint64_t                              word = 0;
		uint32_t                              before = 0;
		bool                                  known = false;
		std::chrono::steady_clock::time_point start;
		GraphicsWaitScope(BufferCache* cache, uint64_t vaddr) {
			if (!ReadOriginEnabled() || !GuestGpu::IsGpuThread() || cache->m_graphics_wait) {
				return;
			}
			self                        = cache;
			word                        = Common::AlignDown(vaddr, uint64_t {4});
			known                       = LibKernel::Memory::TryReadBacking(word, &before, sizeof(before));
			self->m_graphics_wait       = true;
			self->m_graphics_wait_entry = nullptr;
			start                       = std::chrono::steady_clock::now();
		}
		~GraphicsWaitScope() {
			if (self == nullptr) {
				return;
			}
			self->m_graphics_wait = false;
			if (auto* wait = std::exchange(self->m_graphics_wait_entry, nullptr); wait != nullptr) {
				wait->count++;
				wait->ns += static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
				                                      std::chrono::steady_clock::now() - start)
				                                      .count());
				uint32_t after = 0;
				if (known && LibKernel::Memory::TryReadBacking(word, &after, sizeof(after)) &&
				    after == before) {
					wait->same++;
				}
			}
		}
		KYTY_CLASS_NO_COPY(GraphicsWaitScope);
	} graphics_wait_scope {this, vaddr};
	static auto* const gpu_thread_slot = ::Common::HostProfile::Register("readback.on-gpu-thread");
	const ::Common::HostProfile::Scope gpu_thread_scope(
	    Libs::Graphics::GuestGpu::IsGpuThread() ? gpu_thread_slot : nullptr);
	const auto profile_start = std::chrono::steady_clock::now();
	bool       profile_dirty = false;
	struct ProfileScope {
		uint64_t                               vaddr, size;
		bool                                   is_write;
		bool&                                  dirty;
		std::chrono::steady_clock::time_point start;
		const char*                            reason;
		~ProfileScope() {
			if (dirty) {
				::Common::FaultProfile::t_tags |= ::Common::FaultProfile::TagReadback;
			}
			g_readback_profile.Add(
			    reason, vaddr, size, is_write, dirty,
			    static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
			                              std::chrono::steady_clock::now() - start)
			                              .count()));
		}
	} profile_scope {vaddr, size, is_write, profile_dirty, profile_start,
	                 GuestGpu::IsGpuThread() ? (std::string_view {reason} == "fault"
	                                                ? "gpu-thread-fault"
	                                                : reason)
	                                         : reason};
	if (!GuestGpu::IsGpuThread() && CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported buffer readback from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	const auto* previous_reason = t_readback_reason;
	t_readback_reason = GuestGpu::IsGpuThread() && std::string_view {reason} == "fault"
	                        ? "gpu-thread-fault"
	                        : reason;
	struct RestoreReason {
		const char* previous;
		~RestoreReason() { t_readback_reason = previous; }
	} restore_reason {previous_reason};
	if (!GuestGpu::IsGpuThread() && OffThreadReadbacks() &&
	    ReadMemoryOffThread(vaddr, size, is_write, reason, profile_dirty)) {
		return;
	}
	if (!GuestGpu::IsGpuThread() && CopyReadbacks() &&
	    ReadMemoryByCopy(vaddr, size, is_write, reason, profile_dirty)) {
		return;
	}
	const char* tagged_reason = t_readback_reason;
	const bool  own_read      = GuestGpu::IsGpuThread() && !is_write;
	m_scheduler.Context().GetGpu().SendCommandSync([this, vaddr, size, is_write, &profile_dirty, reason,
	                                                tagged_reason, own_read] {
		struct Tag {
			const char* previous;
			~Tag() { t_readback_reason = previous; }
		} tag {t_readback_reason};
		t_readback_reason = tagged_reason;
		if (is_write && !IsRegionRegistered(vaddr, size)) {
			return;
		}
		// An off-thread readback over these pages publishes its bytes first.
		WaitInflightPublished(vaddr, size);
		const auto buffer_id = FindBuffer(vaddr, size);
		auto&      buffer    = m_slot_buffers[buffer_id];
		if (buffer.IsZeroCopy()) {
			if (IsRegionGpuModified(vaddr, size)) {
				profile_dirty = true;
				WaitZeroCopyBuffer(buffer_id);
			}
			if (is_write) {
				m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
				QueueBdaSync(vaddr, size);
			}
			return;
		}
		if (IsRegionGpuModified(vaddr, size)) {
			profile_dirty = true;
			if (HotSysmemEnabled() && !buffer.IsHostCached() && buffer.readbacks++ == 0) {
				m_readback_buffers.push_back(buffer_id);
			}
			LogDirtyOrigin(reason, vaddr);
			std::vector<DirectSample> samples;
			if (own_read && DirectReadLevel() != 0 &&
			    TryDirectRead(buffer, vaddr, size, std::string_view {reason} == "fault", samples)) {
				return;
			}
			// Mapped VRAM reads cost per byte, so they take only the pages asked for.
			const bool mapped = BarReadbackEnabled() && !buffer.Mapped().empty() &&
			                    buffer.IsCoherent();
			const auto window = mapped ? TRACKER_PAGE_SIZE : DownloadWindowSize;
			const auto start  = std::max(Common::AlignDown(vaddr, window), buffer.CpuAddress());
			const auto end    = std::min(mapped ? Common::AlignUp(vaddr + size, window)
			                                    : std::max(start + DownloadWindowSize, vaddr + size),
			                             buffer.CpuAddress() + buffer.Size());
			if (!m_copies.empty()) {
				// The whole window opens below, so copies over any of it publish first.
				WaitCopies(start, end - start);
			}
			// The window's GPU bytes are in guest memory now. With none to copy (CPU patches
			// replaced them), its pages still lose their GPU mark before a CPU mark.
			(void)DownloadBufferMemory<false>(buffer, start, end - start);
			CheckDirectRead(samples, reason);
			WatchAddressLog("gpu-release-sync", start, end - start, is_write ? 1u : 0u);
			m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
		}
		if (is_write) {
			m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
			QueueBdaSync(vaddr, size);
		}
	});
}

bool BufferCache::TryDirectRead(Buffer& buffer, uint64_t vaddr, uint64_t size, bool fault,
                                std::vector<DirectSample>& samples) {
	constexpr uint64_t MaxSize = 64ull * 1024; // Reads of the mapping cost per byte.
	auto&              stats   = g_direct_read_stats;
	if (buffer.Mapped().empty() || !buffer.IsCoherent()) {
		stats.unmapped++;
		return false;
	}
	const auto start = std::chrono::steady_clock::now();
	auto       first = std::max(Common::AlignDown(vaddr, TRACKER_PAGE_SIZE), buffer.CpuAddress());
	auto       last  = std::min(Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE),
	                            buffer.CpuAddress() + buffer.Size());
	if (last - first > MaxSize) {
		stats.large++;
		return false;
	}
	if (!m_copies.empty()) {
		// The pages open below, so copies over them publish first.
		WaitCopies(first, last - first);
	}
	// Bytes game threads stored since are newer than the GPU's.
	ApplyCpuPatches();

	// The tick that finishes the GPU's bytes in a range, or why there is none.
	const auto current = m_scheduler.CurrentTick();
	const auto newest  = [&](uint64_t begin, uint64_t end, uint64_t*& refused) {
		uint64_t tick = buffer.join_tick;
		refused       = tick >= current ? &stats.joined : nullptr;
		m_gpu_modified_ranges.ForEachInRange(begin, end - begin, [&](uint64_t from, uint64_t to) {
			const auto written = m_write_times.Newest(from, to - from);
			if (written == WriteTimes::Pending) {
				refused = &stats.pending;
			} else if (written == WriteTimes::Unknown) {
				refused = &stats.unknown;
			} else if (written >= current) {
				refused = &stats.recording;
			}
			tick = std::max(tick, written);
		});
		return tick;
	};
	uint64_t* refused = nullptr;
	auto      tick    = newest(first, last, refused);
	bool      exact   = false;
	if (refused != nullptr && !fault) {
		exact = true;
		first = vaddr;
		last  = std::min(vaddr + size, last);
		tick  = newest(first, last, refused);
	}
	if (refused != nullptr) {
		(*refused)++;
		return false;
	}
	if (tick != 0) {
		if (!m_scheduler.IsFree(tick)) {
			const auto wait_start = std::chrono::steady_clock::now();
			m_scheduler.Wait(tick);
			stats.waited++;
			stats.wait_ns += NsSince(wait_start);
		}
		// Image write-backs older than these bytes land before them.
		m_scheduler.WaitPriorityOperations(tick);
	}

	const auto sample = [&](uint64_t from, uint64_t to) {
		samples.push_back({from, tick, std::vector<uint8_t>(to - from)});
		const auto* source = buffer.Mapped().data() + (from - buffer.CpuAddress());
		if (buffer.IsHostCached()) {
			std::memcpy(samples.back().bytes.data(), source, to - from);
		} else {
			CopyFromMappedVram(samples.back().bytes.data(), source, to - from);
		}
		stats.bytes += to - from;
	};
	(exact ? stats.exact : stats.pages)++;
	if (DirectReadLevel() == 2) {
		m_gpu_modified_ranges.ForEachInRange(first, last - first, sample);
		stats.ns += NsSince(start);
		return false;
	}
	const auto unpublished = BeginUnpublished();
	std::vector<std::pair<uint64_t, uint64_t>> ranges;
	TakeGpuBytes(first, last - first, *unpublished,
	             [&](uint64_t from, uint64_t to) { ranges.emplace_back(from, to); });
	for (const auto& [from, to]: ranges) {
		sample(from, to);
	}
	for (const auto& taken: samples) {
		PublishBacking(taken.vaddr, taken.bytes.data(), taken.bytes.size());
	}
	unpublished->done.store(true, std::memory_order_release);
	ForgetColorMetadataChecks(first, last - first);
	if (!exact) {
		WatchAddressLog("gpu-release-direct", first, last - first, 0);
		m_memory_tracker.UnmarkRegionAsGpuModified(first, last - first);
	}
	stats.ns += NsSince(start);
	return true;
}

void BufferCache::CheckDirectRead(const std::vector<DirectSample>& samples, const char* reason) {
	auto& stats = g_direct_read_stats;
	for (const auto& sample: samples) {
		std::vector<uint8_t> copied(sample.bytes.size());
		if (m_gpu_modified_ranges.Intersects(sample.vaddr, sample.bytes.size()) ||
		    !LibKernel::Memory::TryReadBacking(sample.vaddr, copied.data(), copied.size())) {
			continue; // The copy did not bring these bytes.
		}
		stats.checked++;
		stats.checked_bytes += copied.size();
		const auto [direct, other] = std::ranges::mismatch(sample.bytes, copied);
		if (direct == sample.bytes.end()) {
			continue;
		}
		if (stats.different++ < 64) {
			const auto address = sample.vaddr + static_cast<uint64_t>(direct - sample.bytes.begin());
			LOGF("DirectRead: DIFFERENT at 0x%016" PRIx64 " (0x%016" PRIx64 "+0x%zx, %s): direct 0x%02x "
			     "copied 0x%02x, written in tick %" PRIu64 ", now %" PRIu64 "\n",
			     address, sample.vaddr, copied.size(), reason, *direct, *other, sample.tick,
			     m_scheduler.CurrentTick());
			LogDirtyOriginAlways("direct-read", address);
		}
	}
}

void BufferCache::ReportDirectRead(double seconds) {
	if (DirectReadLevel() == 0) {
		return;
	}
	const auto s        = g_direct_read_stats;
	g_direct_read_stats = {};
	g_direct_read_stats.different = s.different;
	const auto rate = [seconds](uint64_t value) { return static_cast<double>(value) / seconds; };
	LOGF("DirectRead: level %d, pages %.0f/s, exact ranges %.0f/s, %.1f KiB/s taking %.1f ms/s, of it "
	     "waiting for a submitted writer %.0f/s %.1f ms/s | left to the copy: not submitted %.0f/s, still "
	     "recording %.0f/s, buffer just joined %.0f/s, no write time %.0f/s, not mapped %.0f/s, large "
	     "%.0f/s | compared %.0f/s %.1f KiB/s, different so far %" PRIu64 " | write times kept %zu\n",
	     DirectReadLevel(), rate(s.pages), rate(s.exact), rate(s.bytes) / 1024.0, rate(s.ns) / 1e6,
	     rate(s.waited), rate(s.wait_ns) / 1e6, rate(s.pending), rate(s.recording), rate(s.joined),
	     rate(s.unknown), rate(s.unmapped), rate(s.large), rate(s.checked),
	     rate(s.checked_bytes) / 1024.0, s.different, m_write_times.Count());
}

bool BufferCache::ZeroCopyEnabled() const {
	return ZeroCopyRequested() && m_graphics.external_memory_host_enabled;
}

// Zero copy: written ranges per buffer, released (opened to the CPU) once the buffer's writes
// complete. Nothing is copied either way: the GPU wrote the guest's bytes.
void BufferCache::ReleaseZeroCopyBuffer(BufferId id) {
	const auto it = m_zc_written.find(id.index);
	if (it == m_zc_written.end()) {
		return;
	}
	it->second.ForEach([&](uint64_t begin, uint64_t end) {
		m_memory_tracker.ReleaseGpuWritten(begin, end - begin);
		QueueBdaSync(begin, end - begin);
	});
	m_zc_written.erase(it);
}

bool BufferCache::TrySpeculateRead(uint64_t vaddr, uint32_t* value) {
	if (m_spec_guard == nullptr) {
		return false;
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return false;
	}
	// Guest memory holds the word's last value (downloaded, or written in place under zero
	// copy); the guard compares it with the GPU copy, which is current when the guard runs.
	const auto& buffer = m_slot_buffers[*owner];
	if (!buffer.IsInBounds(vaddr, sizeof(uint32_t)) ||
	    !LibKernel::Memory::TryReadBacking(vaddr, value, sizeof(uint32_t))) {
		return false;
	}
	return m_spec_guard->TrySpeculate(vaddr, buffer.BufferDeviceAddress() + buffer.Offset(vaddr),
	                                  *value);
}

void BufferCache::QueueSpeculatedCheck(uint64_t vaddr) {
	if (m_spec_check_seen.insert(vaddr).second) {
		m_spec_check.push_back(vaddr);
	}
}

void BufferCache::CheckSpeculatedWords() {
	{
		std::vector<uint64_t> changed;
		{
			std::scoped_lock lock {m_spec_changed_mutex};
			changed.swap(m_spec_changed);
		}
		for (const auto vaddr: changed) {
			if (TextureCacheTraceActive()) {
				LOGF("TraceWalk stop addr=0x%" PRIx64 "\n", vaddr);
			}
			if (m_spec_guard != nullptr) {
				m_spec_guard->Ban(vaddr);
			}
			LibKernel::Memory::ForgetSpeculatedWalkerWord(vaddr);
		}
		m_spec_stopped += changed.size();
	}
	const auto now = std::chrono::steady_clock::now();
	if (now - m_spec_check_log >= std::chrono::seconds {5}) {
		if (m_spec_checked != 0 || m_spec_stopped != 0) {
			LOGF("SpecCheck: %" PRIu64 " guessed words checked, %" PRIu64 " stopped guessing\n",
			     m_spec_checked, m_spec_stopped);
		}
		m_spec_check_log = now;
		m_spec_checked = m_spec_stopped = 0;
	}
	if (m_spec_check.empty() || !m_scheduler.Active() ||
	    now - m_spec_check_time < std::chrono::milliseconds {16}) {
		return;
	}
	m_spec_check_time = now;
	++m_spec_check_epoch;
	auto words = std::exchange(m_spec_check, {});
	m_spec_check_seen.clear();
	std::ranges::sort(words);
	m_spec_checked += words.size();
	// One copy per word into a download buffer; the comparison runs when the copy completes.
	const auto record = [&](BufferId id, std::vector<uint64_t>& addresses) {
		if (addresses.empty()) {
			return;
		}
		auto&      buffer = m_slot_buffers[id];
		const auto bytes  = addresses.size() * sizeof(uint32_t);
		auto       download = m_download_buffer.MapDownload(bytes, 64);
		std::vector<vk::BufferCopy> copies(addresses.size());
		for (size_t i = 0; i < addresses.size(); i++) {
			copies[i] = {addresses[i] - buffer.CpuAddress(), download.offset + i * sizeof(uint32_t),
			             sizeof(uint32_t)};
		}
		auto& command = m_scheduler.Current();
		command.EndRendering();
		const auto              native = command.Handle();
		vk::BufferMemoryBarrier before {};
		before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
		before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
		before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		before.buffer              = buffer.Handle();
		before.offset              = 0;
		before.size                = buffer.Size();
		native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
		                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
		                       nullptr);
		native.copyBuffer(buffer.Handle(), download.buffer->Handle(),
		                  static_cast<uint32_t>(copies.size()), copies.data());
		auto after          = before;
		after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
		after.dstAccessMask = vk::AccessFlagBits::eHostRead;
		after.buffer        = download.buffer->Handle();
		after.offset        = download.offset;
		after.size          = bytes;
		native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
		                       vk::PipelineStageFlagBits::eAllCommands |
		                           vk::PipelineStageFlagBits::eHost,
		                       {}, 0, nullptr, 1, &after, 0, nullptr);
		m_scheduler.DeferPriorityOperation(
		    [this, addresses = std::move(addresses), download = std::move(download), bytes] {
			    download.buffer->Invalidate(download.offset, bytes);
			    std::vector<uint64_t> changed;
			    for (size_t i = 0; i < addresses.size(); i++) {
				    uint32_t gpu   = 0;
				    uint32_t guess = 0;
				    std::memcpy(&gpu, download.mapped + i * sizeof(uint32_t), sizeof(gpu));
				    if (LibKernel::Memory::TryReadBacking(addresses[i], &guess, sizeof(guess)) &&
				        guess != gpu) {
					    changed.push_back(addresses[i]);
				    }
			    }
			    if (!changed.empty()) {
				    std::scoped_lock lock {m_spec_changed_mutex};
				    m_spec_changed.insert(m_spec_changed.end(), changed.begin(), changed.end());
			    }
		    },
		    GuestTouch::None()); // Reads that find nothing where a page is gone.
		addresses = {};
	};
	BufferId              current {};
	std::vector<uint64_t> group;
	for (const auto vaddr: words) {
		const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
		if (owner == nullptr || !*owner || !m_slot_buffers[*owner].IsInBounds(vaddr, sizeof(uint32_t)) ||
		    !NeedsGpuSync(vaddr, sizeof(uint32_t))) {
			continue;
		}
		if (*owner != current) {
			if (current) {
				record(current, group);
			}
			current = *owner;
			group.clear();
		}
		group.push_back(vaddr);
	}
	if (current) {
		record(current, group);
	}
}

void BufferCache::ReleaseZeroCopyWrites() {
	if (!m_copies.empty()) {
		PollCopies();
	}
	if (m_spec_guard != nullptr) {
		CheckSpeculatedWords();
		m_spec_guard->Poll();
	}
	if (m_zc_written.empty()) {
		return;
	}
	const auto known = m_scheduler.GetMasterSemaphore().KnownGpuTick();
	if (known == m_zc_known_tick) {
		return;
	}
	m_zc_known_tick = known;
	KYTY_HOST_SCOPE("zc.release");
	std::vector<uint32_t> done;
	for (const auto& [index, ranges]: m_zc_written) {
		(void)ranges;
		const auto* buffer = m_slot_buffers.try_get(BufferId {index});
		if (buffer == nullptr || buffer->is_deleted ||
		    (!buffer->write_pending && buffer->gpu_write_tick <= known)) {
			done.push_back(index);
		}
	}
	for (const auto index: done) {
		ReleaseZeroCopyBuffer(BufferId {index});
	}
}

// A guest access to a zero-copy buffer's pending write: waits for the GPU, then opens the pages.
void BufferCache::WaitZeroCopyBuffer(BufferId id) {
	const auto& buffer = m_slot_buffers[id];
	const auto  tick   = buffer.write_pending ? m_scheduler.CurrentTick() : buffer.gpu_write_tick;
	if (tick != 0 && !m_scheduler.IsFree(tick)) {
		KYTY_HOST_SCOPE("zc.wait");
		m_scheduler.Wait(tick);
	}
	ReleaseZeroCopyBuffer(id);
}

// Unmapped guest memory takes its zero-copy buffers with it: they would keep the old pages.
void BufferCache::UnmapZeroCopy(uint64_t vaddr, uint64_t size) {
	if (!ZeroCopyEnabled()) {
		return;
	}
	std::vector<BufferId> doomed;
	auto it = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < vaddr + size; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.IsZeroCopy() && buffer.CpuAddress() + buffer.Size() > vaddr) {
			doomed.push_back(it->second);
		}
	}
	for (const auto id: doomed) {
		DeleteBuffer(id);
	}
}

bool BufferCache::OffThreadReadbacks() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_OFFTHREAD_READBACK");
		return BarReadbackEnabled() && text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

bool BufferCache::EagerFlushEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_EAGER_FLUSH");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

void BufferCache::NoteGpuThreadWait(uint64_t vaddr, uint64_t size) {
	if (EagerFlushEnabled() && size != 0) {
		m_eager_flush_ranges.Add(vaddr, size);
	}
}

bool BufferCache::HasReadbackInflight(uint64_t vaddr, uint64_t size) {
	if (!m_copies.empty() && HasUnpublishedCopy(vaddr, size)) {
		return true;
	}
	std::scoped_lock lock(m_inflight_mutex);
	return std::ranges::any_of(m_inflight, [&](const Inflight& entry) {
		return entry.start < vaddr + size && vaddr < entry.end;
	});
}

void BufferCache::WaitInflightPublished(uint64_t vaddr, uint64_t size) {
	if (!m_copies.empty() && HasUnpublishedCopy(vaddr, size)) {
		WaitCopies(vaddr, size);
	}
	if (!OffThreadReadbacks()) {
		return;
	}
	for (;;) {
		std::shared_future<void> published;
		{
			std::scoped_lock lock(m_inflight_mutex);
			for (const auto& entry: m_inflight) {
				if (entry.start < vaddr + size && vaddr < entry.end &&
				    published.valid() == false) {
					published = entry.published;
				}
			}
		}
		if (!published.valid()) {
			return;
		}
		published.wait();
		// Its entry stays until the GPU thread finishes it; a published one no longer blocks.
		std::scoped_lock lock(m_inflight_mutex);
		bool unpublished = false;
		for (const auto& entry: m_inflight) {
			if (entry.start < vaddr + size && vaddr < entry.end &&
			    entry.published.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
				unpublished = true;
			}
		}
		if (!unpublished) {
			return;
		}
	}
}

// KYTY_OFFTHREAD_READBACK: a readback asked for by a game thread of a buffer in mapped VRAM.
// The GPU thread only plans it (which bytes, which tick) and later releases its pages; the game
// thread waits for the GPU and copies the bytes itself, so the GPU thread neither waits nor
// copies. False when the readback needs the usual path.
bool BufferCache::ReadMemoryOffThread(uint64_t vaddr, uint64_t size, bool is_write,
                                      const char* reason, bool& profile_dirty) {
	struct Plan {
		bool                         done     = false;
		bool                         fallback = false;
		std::shared_future<void>     wait;
		std::vector<vk::BufferCopy>  copies; // srcOffset = offset in the buffer
		const uint8_t*               mapped         = nullptr;
		uint64_t                     buffer_address = 0;
		uint64_t                     tick           = 0;
		uint64_t                     start          = 0;
		uint64_t                     end            = 0;
		bool                         host_cached    = false;
		std::shared_ptr<std::promise<void>> published;
		std::shared_ptr<std::promise<void>> finished;
		std::shared_ptr<Unpublished>        unpublished;
	};
	auto& gpu = m_scheduler.Context().GetGpu();
	for (;;) {
		Plan plan;
		gpu.SendCommandSync([&] {
			if (is_write && !IsRegionRegistered(vaddr, size)) {
				plan.done = true;
				return;
			}
			if (!IsRegionGpuModified(vaddr, size)) {
				if (is_write) {
					WatchAddressLog("cpu-mark", vaddr, size, 0);
					m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
					QueueBdaSync(vaddr, size);
				}
				plan.done = true;
				return;
			}
			const auto start = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
			const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
			{
				std::scoped_lock lock(m_inflight_mutex);
				for (const auto& entry: m_inflight) {
					if (entry.start < end && start < entry.end) {
						plan.wait = entry.finished;
						return;
					}
				}
			}
			const auto buffer_id = FindBuffer(vaddr, size);
			auto&      buffer    = m_slot_buffers[buffer_id];
			if (buffer.IsZeroCopy() || buffer.Mapped().empty() || !buffer.IsCoherent()) {
				plan.fallback = true;
				return;
			}
			profile_dirty = true;
			LogDirtyOrigin(reason, vaddr);
			plan.start          = std::max(start, buffer.CpuAddress());
			plan.end            = std::min(end, buffer.CpuAddress() + buffer.Size());
			plan.mapped         = buffer.Mapped().data();
			plan.buffer_address = buffer.CpuAddress();
			plan.host_cached    = buffer.IsHostCached();
			ApplyCpuPatches();
			plan.unpublished = BeginUnpublished();
			m_memory_tracker.ForEachDownloadRange<false>(
			    plan.start, plan.end - plan.start, [&](uint64_t address, uint64_t bytes) noexcept {
				    TakeGpuBytes(address, bytes, *plan.unpublished, [&](uint64_t first, uint64_t last) {
					    plan.copies.emplace_back(first - plan.buffer_address, 0, last - first);
				    });
				    ForgetColorMetadataChecks(address, bytes);
			    });
			plan.tick = buffer.write_pending || buffer.gpu_write_tick == 0 ? m_scheduler.CurrentTick()
			                                                               : buffer.gpu_write_tick;
			if (plan.tick >= m_scheduler.CurrentTick()) {
				// The writer is still recording: submit it so the game thread can wait for it.
				m_scheduler.Flush();
			}
			plan.published = std::make_shared<std::promise<void>>();
			plan.finished  = std::make_shared<std::promise<void>>();
			std::scoped_lock lock(m_inflight_mutex);
			m_inflight.push_back({plan.start, plan.end, plan.published->get_future().share(),
			                      plan.finished->get_future().share()});
			if (WalkerMemoLevel() < 2) {
				m_dirty_generation.fetch_add(1, std::memory_order_acq_rel);
			}
		});
		if (plan.done) {
			return true;
		}
		if (plan.fallback) {
			return false;
		}
		if (plan.wait.valid()) {
			plan.wait.wait();
			continue;
		}
		// The bytes: wait for the writer, then copy them out of mapped memory.
		{
			m_scheduler.GetMasterSemaphore().Wait(plan.tick);
			m_scheduler.WaitPriorityOperations(plan.tick);
			std::shared_lock lifetime(m_readback_lifetime_mutex);
			std::vector<uint8_t> staging;
			for (const auto& copy: plan.copies) {
				staging.resize(copy.size);
				if (plan.host_cached) {
					std::memcpy(staging.data(), plan.mapped + copy.srcOffset, copy.size);
				} else {
					CopyFromMappedVram(staging.data(), plan.mapped + copy.srcOffset, copy.size);
				}
				PublishBacking(plan.buffer_address + copy.srcOffset, staging.data(), copy.size);
			}
		}
		plan.unpublished->done.store(true, std::memory_order_release);
		plan.published->set_value();
		// The pages: the GPU thread releases them unless it recorded new writes to them since.
		const auto start = plan.start;
		const auto end   = plan.end;
		gpu.SendCommandSync([&] {
			for (auto page = start; page < end; page += TRACKER_PAGE_SIZE) {
				bool written = false;
				{
					std::shared_lock modified_lock(m_gpu_modified_mutex);
					written = m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE);
				}
				if (written) {
					continue;
				}
				WatchAddressLog("gpu-release", page, TRACKER_PAGE_SIZE, is_write ? 1u : 0u);
				m_memory_tracker.UnmarkRegionAsGpuModified(page, TRACKER_PAGE_SIZE);
				if (is_write && page < vaddr + size && vaddr < page + TRACKER_PAGE_SIZE) {
					const auto first = std::max(page, vaddr);
					const auto last  = std::min(page + TRACKER_PAGE_SIZE, vaddr + size);
					m_memory_tracker.MarkRegionAsCpuModified(first, last - first);
					QueueBdaSync(first, last - first);
				}
			}
			std::scoped_lock lock(m_inflight_mutex);
			std::erase_if(m_inflight, [&](const Inflight& entry) {
				return entry.start == start && entry.end == end;
			});
		});
		plan.finished->set_value();
		return true;
	}
}

namespace {
// Predictions work on blocks: small enough not to copy much that nobody reads, large enough that
// neighbouring faults share one.
constexpr uint64_t PredictBlockSize = 64 * 1024;
constexpr uint64_t PredictHotFrames = 120; // Then one real readback has to confirm it.
constexpr size_t   PredictMaxBlocks = 64;  // Per submission.

// On unless the switch says 0.
bool SwitchNotOff(const char* name) {
	const char* text = std::getenv(name);
	return text == nullptr || *text == '\0' || *text != '0';
}

struct CopyStats {
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	// Game threads.
	std::atomic<uint64_t> queue_ns {0};        // Until the GPU thread took the request.
	std::atomic<uint64_t> wait_ns {0};         // For a copy started by the request.
	std::atomic<uint64_t> waits {0};
	std::atomic<uint64_t> late_ns {0};         // For a predicted copy not published yet.
	std::atomic<uint64_t> late {0};
	// GPU thread.
	uint64_t requests = 0, copies = 0, bytes = 0, retries = 0, fallbacks = 0;
	uint64_t gpu_waits = 0, gpu_wait_ns = 0, superseded = 0;
	uint64_t batches = 0, blocks = 0, block_bytes = 0;
	uint64_t unasked = 0, ready = 0, overwritten = 0, cooled = 0;
};
CopyStats g_copy_stats;

uint64_t NsSince(std::chrono::steady_clock::time_point start) {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now() - start)
	                                 .count());
}
} // namespace

bool BufferCache::CopyReadbacks() {
	// Mapped VRAM has its own off-thread path, and precise or zero-copy pages follow other rules.
	// KYTY_OFFTHREAD_COPY=0 turns off predictions too: they are the same copies.
	static const bool enabled =
	    SwitchNotOff("KYTY_OFFTHREAD_COPY") &&
	    !BarReadbackEnabled() && !PreciseFaultsEnabled() && !ZeroCopyRequested();
	return enabled;
}

bool BufferCache::PredictReadbacks() const {
	static const bool enabled = CopyReadbacks() && SwitchNotOff("KYTY_PREDICT_READBACK");
	return enabled;
}

bool BufferCache::HasUnpublishedCopy(uint64_t vaddr, uint64_t size) const {
	return std::ranges::any_of(m_copies, [&](const auto& copy) {
		return copy->start < vaddr + size && vaddr < copy->end &&
		       !copy->published.load(std::memory_order_acquire) &&
		       copy->bytes.Intersects(vaddr, size);
	});
}

void BufferCache::WaitCopies(uint64_t vaddr, uint64_t size) {
	for (const auto& copy: m_copies) {
		if (copy->start < vaddr + size && vaddr < copy->end &&
		    !copy->published.load(std::memory_order_acquire) &&
		    copy->bytes.Intersects(vaddr, size)) {
			KYTY_HOST_SCOPE("copy.gpu-thread-wait");
			const auto start = std::chrono::steady_clock::now();
			copy->future.wait();
			g_copy_stats.gpu_waits++;
			g_copy_stats.gpu_wait_ns += NsSince(start);
		}
	}
}

void BufferCache::SettleCopies(uint64_t vaddr, uint64_t size) {
	CopyList found;
	for (const auto& copy: m_copies) {
		if (copy->start < vaddr + size && vaddr < copy->end && copy->bytes.Intersects(vaddr, size)) {
			found.push_back(copy);
		}
	}
	if (found.empty()) {
		return;
	}
	g_copy_stats.superseded += found.size();
	WaitCopies(vaddr, size);
	for (const auto& copy: found) {
		FinishCopy(copy);
	}
}

BufferCache::CopyList BufferCache::StartCopies(const std::vector<CopyWindow>& windows,
                                               bool predicted) {
	// A download must not overwrite CPU bytes still on their way to the GPU copy.
	ApplyCpuPatches();
	struct Group {
		vk::Buffer                  buffer;
		uint64_t                    address = 0;
		std::vector<vk::BufferCopy> copies;
		std::shared_ptr<CopyOut>    entry;
	};
	std::vector<Group> groups;
	CopyList           entries;
	uint64_t           total       = 0;
	const auto         unpublished = BeginUnpublished();
	for (const auto& window: windows) {
		auto& buffer = m_slot_buffers[window.id];
		Group group {buffer.Handle(), buffer.CpuAddress(), {}, std::make_shared<CopyOut>()};
		auto& entry     = *group.entry;
		entry.start     = window.start;
		entry.end       = window.end;
		entry.predicted = predicted;
		entry.future    = entry.promise.get_future().share();
		m_memory_tracker.ForEachDownloadRange<false>(
		    window.start, window.end - window.start, [&](uint64_t address, uint64_t bytes) noexcept {
			    TakeGpuBytes(address, bytes, *unpublished, [&](uint64_t first, uint64_t last) {
				    group.copies.emplace_back(first - group.address, total, last - first);
				    entry.bytes.Add(first, last - first);
				    entry.size += last - first;
				    total += Common::AlignUp(last - first, 64);
			    });
			    ForgetColorMetadataChecks(address, bytes);
		    });
		if (group.copies.empty()) {
			continue;
		}
		entries.push_back(group.entry);
		groups.push_back(std::move(group));
	}
	if (groups.empty()) {
		unpublished->done.store(true, std::memory_order_release);
		return entries;
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferDownloadBytes, total);

	// Mapping can wait for the ring and submit, so it comes before anything is recorded.
	auto download = m_download_buffer.MapDownload(total, 64);
	m_scheduler.ProfileMark("buffer-download");
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.WorkStream();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 1, &before, 0, nullptr, 0,
	                       nullptr);
	for (auto& group: groups) {
		for (auto& copy: group.copies) {
			copy.dstOffset += download.offset;
		}
		native.copyBuffer(group.buffer, download.buffer->Handle(),
		                  static_cast<uint32_t>(group.copies.size()), group.copies.data());
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eHostRead};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands | vk::PipelineStageFlagBits::eHost,
	                       {}, 1, &after, 0, nullptr, 0, nullptr);
	m_copies.insert(m_copies.end(), entries.begin(), entries.end());
	if (WalkerMemoLevel() < 2) {
		m_dirty_generation.fetch_add(1, std::memory_order_acq_rel);
	}
	std::vector<GuestRange> touched;
	for (const auto& group: groups) {
		for (const auto& copy: group.copies) {
			touched.push_back({group.address + copy.srcOffset, copy.size});
		}
	}
	m_scheduler.DeferPriorityOperation(
	    [groups = std::move(groups), download = std::move(download), total, unpublished] {
		    download.buffer->Invalidate(download.offset, total);
		    for (const auto& group: groups) {
			    for (const auto& copy: group.copies) {
				    PublishBacking(group.address + copy.srcOffset,
				                   download.mapped + (copy.dstOffset - download.offset), copy.size);
			    }
			    group.entry->published.store(true, std::memory_order_release);
			    group.entry->promise.set_value();
		    }
		    unpublished->done.store(true, std::memory_order_release);
	    },
	    GuestTouch::Only(std::move(touched)));
	return entries;
}

void BufferCache::FinishCopy(const std::shared_ptr<CopyOut>& copy) {
	const auto entry = copy; // The caller's reference may be the list's own.
	if (std::erase(m_copies, entry) == 0) {
		return;
	}
	// The GPU thread alone writes the ranges, so it reads them without the lock.
	uint64_t run_start = entry->start;
	uint64_t kept      = 0;
	uint64_t held      = 0;
	const auto open = [&](uint64_t end) {
		if (run_start < end) {
			WatchAddressLog("gpu-release-copy", run_start, end - run_start, 0);
			m_memory_tracker.UnmarkRegionAsGpuModified(run_start, end - run_start);
		}
	};
	const auto window = entry->end - entry->start;
	const bool mixed  = m_gpu_modified_ranges.Intersects(entry->start, window) ||
	                   std::ranges::any_of(m_copies, [&](const auto& other) {
		                   return other->start < entry->end && entry->start < other->end;
	                   });
	if (mixed) {
		for (auto page = entry->start; page < entry->end; page += TRACKER_PAGE_SIZE) {
			const bool copied  = entry->bytes.Intersects(page, TRACKER_PAGE_SIZE);
			const bool written = m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE);
			held += copied ? 1 : 0;
			kept += copied && written ? 1 : 0;
			if (written || std::ranges::any_of(m_copies, [&](const auto& other) {
				    return other->start < page + TRACKER_PAGE_SIZE && page < other->end &&
				           other->bytes.Intersects(page, TRACKER_PAGE_SIZE);
			    })) {
				open(page);
				run_start = page + TRACKER_PAGE_SIZE;
			}
		}
	}
	open(entry->end);
	if (!entry->predicted) {
		return;
	}
	const bool wasted = held != 0 && kept == held && !entry->asked;
	if (wasted) {
		g_copy_stats.overwritten++;
	} else if (!entry->asked) {
		g_copy_stats.unasked++;
	}
	const auto it = m_predicted.find(Common::AlignDown(entry->start, PredictBlockSize));
	if (it == m_predicted.end()) {
		return;
	}
	auto& block       = it->second;
	block.overwritten = wasted ? block.overwritten + 1 : 0;
	if (block.overwritten >= 8 && block.hot_until != 0) {
		// The GPU writes it again before anyone could read the copy.
		block.hot_until   = 0;
		block.overwritten = 0;
		block.streak      = 0;
		block.cool_until  = m_gc_tick + 300;
		m_hot_ranges.Subtract(it->first, PredictBlockSize);
		g_copy_stats.cooled++;
	}
}

void BufferCache::PollCopies() {
	for (size_t i = 0; i < m_copies.size();) {
		if (m_copies[i]->published.load(std::memory_order_acquire)) {
			FinishCopy(m_copies[i]); // Removes it.
		} else {
			i++;
		}
	}
}

bool BufferCache::ReadMemoryByCopy(uint64_t vaddr, uint64_t size, bool is_write,
                                   const char* reason, bool& profile_dirty) {
	auto&      gpu   = m_scheduler.Context().GetGpu();
	const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto last  = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	for (uint32_t started = 0, rounds = 0;; rounds++) {
		bool                     done     = false;
		bool                     fallback = false;
		bool                     late     = false;
		std::shared_future<void> wait;
		const auto               asked_at = std::chrono::steady_clock::now();
		gpu.SendCommandSync([&] {
			g_copy_stats.queue_ns.fetch_add(NsSince(asked_at), std::memory_order_relaxed);
			g_copy_stats.requests++;
			if (is_write && !IsRegionRegistered(vaddr, size)) {
				done = true;
				return;
			}
			CopyList found;
			for (const auto& copy: m_copies) {
				if (copy->start < last && first < copy->end &&
				    copy->bytes.Intersects(first, last - first)) {
					found.push_back(copy);
				}
			}
			for (const auto& copy: found) {
				const bool published = copy->published.load(std::memory_order_acquire);
				if (copy->predicted && !copy->asked) {
					copy->asked = true;
					g_copy_stats.ready += published ? 1 : 0;
					late |= !published;
				}
				if (!published && started == 0 && rounds == 0) {
					NoteReadOrigin(reason, vaddr, copy->bytes);
				}
				if (!published && rounds >= 4) {
					// Copied again each time this thread looks; the usual path ends it.
					g_copy_stats.fallbacks++;
					fallback = true;
					return;
				}
				if (!published) {
					profile_dirty = true;
					wait          = copy->future;
					return;
				}
				FinishCopy(copy);
			}
			if (!IsRegionGpuModified(vaddr, size)) {
				if (is_write) {
					m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
					QueueBdaSync(vaddr, size);
				}
				done = true;
				return;
			}
			const auto buffer_id = FindBuffer(vaddr, size);
			auto&      buffer    = m_slot_buffers[buffer_id];
			// The GPU thread may record new writes to the page while this thread waits. After two
			// copies the usual path, which holds the GPU thread, settles it.
			if (buffer.IsZeroCopy() || started == 2) {
				g_copy_stats.fallbacks++;
				fallback = true;
				return;
			}
			profile_dirty = true;
			LogDirtyOrigin(reason, vaddr);
			const auto start =
			    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
			const auto end = std::min(std::max(start + DownloadWindowSize, last),
			                          buffer.CpuAddress() + buffer.Size());
			NotePredictable(vaddr, size);
			const auto entries = StartCopies(
			    std::vector<CopyWindow> {CopyWindow {buffer_id, start, end}}, false);
			if (entries.empty()) {
				// Marked pages with no GPU bytes left: the usual path opens them without a wait.
				fallback = true;
				return;
			}
			g_copy_stats.copies++;
			g_copy_stats.bytes += entries.front()->size;
			g_copy_stats.retries += started != 0 ? 1 : 0;
			started++;
			wait = entries.front()->future;
			m_scheduler.Flush();
		});
		if (done || fallback) {
			return done;
		}
		const auto wait_start = std::chrono::steady_clock::now();
		wait.wait();
		const auto ns = NsSince(wait_start);
		(late ? g_copy_stats.late_ns : g_copy_stats.wait_ns).fetch_add(ns, std::memory_order_relaxed);
		(late ? g_copy_stats.late : g_copy_stats.waits).fetch_add(1, std::memory_order_relaxed);
	}
}

void BufferCache::NotePredictable(uint64_t vaddr, uint64_t size) {
	if (!PredictReadbacks()) {
		return;
	}
	const auto frame = m_gc_tick;
	const auto begin = Common::AlignDown(vaddr, PredictBlockSize);
	const auto end   = std::min(vaddr + size, begin + 16 * PredictBlockSize);
	for (auto address = begin; address < end; address += PredictBlockSize) {
		auto& block = m_predicted[address];
		if (block.last_frame == frame && block.streak != 0) {
			continue;
		}
		block.streak     = frame - block.last_frame <= 4 ? block.streak + 1 : 1;
		block.last_frame = frame;
		if (block.streak >= 3 && block.hot_until == 0 && frame >= block.cool_until) {
			block.hot_until = frame + PredictHotFrames;
			m_hot_ranges.Add(address, PredictBlockSize);
		}
	}
}

void BufferCache::AgePredictions() {
	const auto frame = m_gc_tick;
	if (frame % 8 != 0) {
		return;
	}
	for (auto it = m_predicted.begin(); it != m_predicted.end();) {
		auto& [address, block] = *it;
		if (block.hot_until != 0 && frame >= block.hot_until) {
			// A predicted block no longer faults, so its use cannot be seen. Stop: if a game thread
			// still reads it, the next readback makes it hot again.
			block.hot_until  = 0;
			block.streak     = 2;
			block.last_frame = frame;
			m_hot_ranges.Subtract(address, PredictBlockSize);
		}
		if (block.hot_until == 0 && frame - block.last_frame > 600 && frame >= block.cool_until) {
			it = m_predicted.erase(it);
		} else {
			++it;
		}
	}
}

void BufferCache::StartPredictedReadbacks() {
	if (m_predict_due.Empty() || !PredictReadbacks()) {
		return;
	}
	KYTY_HOST_SCOPE("copy.predict");
	const auto due = std::exchange(m_predict_due, {});
	RangeSet   blocks;
	due.ForEach([&](uint64_t begin, uint64_t end) {
		m_hot_ranges.ForEachInRange(begin, end - begin, [&](uint64_t first, uint64_t last) {
			const auto start = Common::AlignDown(first, PredictBlockSize);
			blocks.Add(start, Common::AlignUp(last, PredictBlockSize) - start);
		});
	});
	std::vector<CopyWindow> windows;
	blocks.ForEach([&](uint64_t begin, uint64_t end) {
		for (auto block = begin; block < end; block += PredictBlockSize) {
			if (!m_gpu_modified_ranges.Intersects(block, PredictBlockSize)) {
				continue;
			}
			// Written again while its last copy is under way: next submission.
			if (windows.size() >= PredictMaxBlocks || HasUnpublishedCopy(block, PredictBlockSize)) {
				m_predict_due.Add(block, PredictBlockSize);
				continue;
			}
			for (auto page = block; page < block + PredictBlockSize; page += CACHING_PAGESIZE) {
				const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
				if (owner == nullptr || !*owner || IsBufferInvalid(*owner) ||
				    m_slot_buffers[*owner].IsZeroCopy()) {
					continue;
				}
				if (!windows.empty() && windows.back().id == *owner && windows.back().end == page &&
				    windows.back().start >= block) {
					windows.back().end += CACHING_PAGESIZE;
				} else {
					windows.push_back({*owner, page, page + CACHING_PAGESIZE});
				}
			}
		}
	});
	if (windows.empty()) {
		return;
	}
	for (const auto& entry: StartCopies(windows, true)) {
		g_copy_stats.blocks++;
		g_copy_stats.block_bytes += entry->size;
	}
	g_copy_stats.batches++;
}

void BufferCache::ReportCopies() {
	auto&      s       = g_copy_stats;
	const auto now     = std::chrono::steady_clock::now();
	const auto elapsed = std::chrono::duration<double>(now - s.last).count();
	if (elapsed < 5.0) {
		return;
	}
	s.last          = now;
	const auto rate = [elapsed](uint64_t& value) {
		return static_cast<double>(std::exchange(value, 0)) / elapsed;
	};
	const auto shared = [elapsed](std::atomic<uint64_t>& value) {
		return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / elapsed;
	};
	LOGF("CopyReadback: requests %.0f/s (queued %.1f ms/s), copies %.0f/s %.2f MiB/s, waited %.1f ms/s "
	     "%.0f/s, retries %.1f/s, fallbacks %.1f/s, gpu thread waited %.1f ms/s %.0f/s, settled early "
	     "%.0f/s, open %zu\n",
	     rate(s.requests), shared(s.queue_ns) / 1e6, rate(s.copies), rate(s.bytes) / 1048576.0,
	     shared(s.wait_ns) / 1e6, shared(s.waits), rate(s.retries), rate(s.fallbacks),
	     rate(s.gpu_wait_ns) / 1e6, rate(s.gpu_waits), rate(s.superseded), m_copies.size());
	if (!PredictReadbacks()) {
		return;
	}
	const auto hot = std::ranges::count_if(
	    m_predicted, [](const auto& item) { return item.second.hot_until != 0; });
	LOGF("PredictReadback: hot %zu of %zu blocks, copies %.0f/s in %.0f batches/s %.2f MiB/s, released "
	     "unasked %.0f/s, asked when ready %.0f/s, asked early %.0f/s (waited %.1f ms/s), overwritten "
	     "%.0f/s, cooled %.1f/s\n",
	     static_cast<size_t>(hot), m_predicted.size(), rate(s.blocks), rate(s.batches),
	     rate(s.block_bytes) / 1048576.0, rate(s.unasked), rate(s.ready), shared(s.late),
	     shared(s.late_ns) / 1e6, rate(s.overwritten), rate(s.cooled));
}

void BufferCache::ReadMemoryAsync(uint64_t vaddr, uint64_t size) {
	const auto start_download = [this, vaddr, size] {
		if (!IsRegionRegistered(vaddr, size) || !IsRegionGpuModified(vaddr, size)) {
			return;
		}
		auto&      buffer = m_slot_buffers[FindBuffer(vaddr, size)];
		const auto start =
		    std::max(Common::AlignDown(vaddr, DownloadWindowSize), buffer.CpuAddress());
		const auto end = std::min(std::max(start + DownloadWindowSize, vaddr + size),
		                          buffer.CpuAddress() + buffer.Size());
		if (!m_copies.empty()) {
			WaitCopies(start, end - start);
		}
		if (DownloadBufferMemory<true>(buffer, start, end - start)) {
			WatchAddressLog("gpu-release-async", start, end - start, 0);
			m_memory_tracker.UnmarkRegionAsGpuModified(start, end - start);
			// Submit, so the copy completes and publishes without waiting for more work.
			m_scheduler.Flush();
		}
	};
	if (GuestGpu::IsGpuThread()) {
		start_download();
	} else {
		m_scheduler.Context().GetGpu().SendCommandSync(start_download);
	}
}

BufferId BufferCache::FindBuffer(uint64_t vaddr, uint64_t size) {
	if (vaddr == 0) {
		return NULL_BUFFER_ID;
	}
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid buffer discovery request\n");
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			return *owner;
		}
	}
	return CreateBuffer(vaddr, size);
}

BufferCache::OverlapResult BufferCache::ResolveOverlaps(uint64_t vaddr, uint64_t size) {
	static constexpr int      StreamLeapThreshold = 16;
	static constexpr uint64_t StreamLeapSize      = CACHING_PAGESIZE * 128;

	auto       begin      = vaddr;
	auto       end        = vaddr + size;
	const auto find_first = [&](uint64_t address) {
		auto first = m_buffers.lower_bound(address);
		if (first != m_buffers.begin()) {
			const auto  previous = std::prev(first);
			const auto& buffer   = m_slot_buffers[previous->second];
			if (buffer.CpuAddress() + buffer.Size() > address) {
				first = previous;
			}
		}
		return first;
	};
	auto first           = find_first(begin);
	auto last            = first;
	int  stream_score    = 0;
	bool has_stream_leap = false;
	for (; last != m_buffers.end() && last->first < end; ++last) {
		const auto& buffer        = m_slot_buffers[last->second];
		const auto  buffer_begin  = buffer.CpuAddress();
		const auto  buffer_end    = buffer_begin + buffer.Size();
		const bool  expands_left  = buffer_begin < begin;
		const bool  expands_right = buffer_end > end;
		begin                     = std::min(begin, buffer_begin);
		end                       = std::max(end, buffer_end);
		if (!has_stream_leap && (stream_score += buffer.StreamScore()) > StreamLeapThreshold) {
			has_stream_leap = true;
			// Reserve space in the incoming stream's direction of growth.
			// The old buffer extending left of the request predicts growth to the right, and vice versa.
			if (expands_left) {
				end += std::min(StreamLeapSize, (vaddr < LOWER_ADDRESS_SIZE ? LOWER_ADDRESS_SIZE
				                                       : LibKernel::Memory::kExtendedMemoryBase +
				                                             LibKernel::Memory::kExtendedMemorySize) - end);
			}
			if (expands_right) {
				const auto minimum = vaddr < LOWER_ADDRESS_SIZE
				                         ? CACHING_PAGESIZE * 2
				                         : LibKernel::Memory::kExtendedMemoryBase;
				if (begin > minimum) {
					begin -= std::min(StreamLeapSize, begin - minimum);
				}
				first = find_first(begin);
				begin = std::min(begin, first->first);
			}
		}
	}
	return {first, last, begin, end, has_stream_leap};
}

void BufferCache::JoinOverlap(BufferId new_id, BufferId overlap_id, bool accumulate_stream_score) {
	auto& new_buffer = m_slot_buffers[new_id];
	auto& overlap    = m_slot_buffers[overlap_id];
	if (accumulate_stream_score) {
		new_buffer.IncreaseStreamScore(overlap.StreamScore() + 1);
	}
	new_buffer.bda_pinned = new_buffer.bda_pinned || overlap.bda_pinned;
	if (!overlap.Handle()) {
		// MakeRoomForJoin took its bytes back to guest memory, which the new buffer uploads.
	} else if (!new_buffer.IsZeroCopy() || !overlap.IsZeroCopy()) {
		new_buffer.CopyFrom(m_scheduler.Current(), overlap, 0,
		                    overlap.CpuAddress() - new_buffer.CpuAddress(), overlap.Size());
	} else {
		// The old buffer's pending writes land in the same guest bytes.
		new_buffer.gpu_write_tick = std::max(new_buffer.gpu_write_tick, overlap.gpu_write_tick);
		if (overlap.write_pending) {
			new_buffer.gpu_write_tick = m_scheduler.CurrentTick();
		}
		if (const auto it = m_zc_written.find(overlap_id.index); it != m_zc_written.end()) {
			auto& target = m_zc_written[new_id.index];
			it->second.ForEach([&](uint64_t begin, uint64_t end) { target.Add(begin, end - begin); });
			m_zc_written.erase(overlap_id.index);
		}
	}
	DeleteBuffer(overlap_id);
}

void BufferCache::MakeRoomForJoin(const OverlapResult& overlap) {
	static constexpr uint64_t MinSize = 256 * MiB;
	// Parts small enough for the download ring.
	static constexpr uint64_t DownloadPart = 16 * MiB;

	const auto size = overlap.end - overlap.begin;
	if (size < MinSize || overlap.first == overlap.last || CommandScheduler::InDeferredOperation() ||
	    GuestBufferFits(m_graphics, size)) {
		return;
	}
	uint64_t old_size = 0;
	bool     in_use   = false;
	for (auto it = overlap.first; it != overlap.last; ++it) {
		const auto& buffer = m_slot_buffers[it->second];
		if (buffer.IsZeroCopy()) {
			return;
		}
		in_use |= buffer.guest_work == m_scheduler.GuestWork();
		old_size += buffer.Size();
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
		LOGF("Buffer join: 0x%016" PRIx64 " size=0x%" PRIx64 " does not fit beside the old 0x%" PRIx64
		     " bytes, %s\n",
		     overlap.begin, size, old_size,
		     in_use ? "which are in use" : "which go back to guest memory first");
		m_graphics.LogMemoryBudget();
	}
	if (in_use) {
		return;
	}
	for (auto it = overlap.first; it != overlap.last; ++it) {
		auto&      buffer = m_slot_buffers[it->second];
		const auto end    = buffer.CpuAddress() + buffer.Size();
		for (auto part = buffer.CpuAddress(); part < end; part += DownloadPart) {
			const auto bytes = std::min(DownloadPart, end - part);
			if (m_memory_tracker.IsRegionGpuModified(part, bytes)) {
				(void)DownloadBufferMemory<true>(buffer, part, bytes);
			}
		}
	}
	const auto tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(tick);
	m_scheduler.WaitPriorityOperations(tick);
	for (auto it = overlap.first; it != overlap.last; ++it) {
		auto& buffer = m_slot_buffers[it->second];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		std::unique_lock lifetime(m_readback_lifetime_mutex);
		buffer.ReleaseMemory();
	}
}

BufferId BufferCache::CreateBuffer(uint64_t vaddr, uint64_t size) {
	KYTY_HOST_SCOPE("buf.create");
	const auto end = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	vaddr = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	size               = end - vaddr;
	const auto overlap = ResolveOverlaps(vaddr, size);

	// A buffer joining one in cached system memory stays there while small enough.
	bool host_cached = m_create_host_cached;
	for (auto it = overlap.first; !host_cached && it != overlap.last; ++it) {
		host_cached = m_slot_buffers[it->second].IsHostCached();
	}
	host_cached = host_cached && overlap.end - overlap.begin <= HotSysmemMaxSize;
	uint64_t zero_copy_alias = 0;
	if (ZeroCopyEnabled()) {
		bool joins_copies = false;
		for (auto it = overlap.first; it != overlap.last; ++it) {
			joins_copies |= !m_slot_buffers[it->second].IsZeroCopy();
		}
		if (!joins_copies) {
			zero_copy_alias = LibKernel::Memory::ContiguousBackingAlias(overlap.begin,
			                                                            overlap.end - overlap.begin);
		}
	}
	if (zero_copy_alias == 0) {
		MakeRoomForJoin(overlap);
	}
	const auto create_start = std::chrono::steady_clock::now();
	const auto id = m_slot_buffers.insert(
	    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, overlap.begin,
	    AllFlags | vk::BufferUsageFlagBits::eShaderDeviceAddress, overlap.end - overlap.begin,
	    host_cached && zero_copy_alias == 0, zero_copy_alias);
	if (zero_copy_alias != 0) {
		static std::atomic<uint32_t> logged {0};
		const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
		                                                          create_start)
		                    .count();
		if (ms > 5.0 && logged.fetch_add(1, std::memory_order_relaxed) < 40) {
			LOGF("ZeroCopy: create 0x%016" PRIx64 " size=0x%" PRIx64 " took %.1f ms (joins %zu)\n",
			     overlap.begin, overlap.end - overlap.begin, ms,
			     static_cast<size_t>(std::distance(overlap.first, overlap.last)));
		}
	}
	auto& buffer = m_slot_buffers[id];
	::Common::FlightRecorder::NoteOne(
	    "buf-create", overlap.begin, overlap.end - overlap.begin,
	    static_cast<uint64_t>(std::distance(overlap.first, overlap.last)), 0, id.index);
	if (WatchAddressHit(overlap.begin, overlap.end - overlap.begin)) {
		WatchAddressLog("buf-create", overlap.begin, overlap.end - overlap.begin,
		                static_cast<uint64_t>(std::distance(overlap.first, overlap.last)) |
		                    (uint64_t {id.index} << 32u));
		// Pages no joined buffer holds and the tracker calls clean (neither CPU- nor GPU-dirty):
		// nothing uploads them, so the new buffer holds whatever its memory held.
		uint64_t run_begin = 0;
		uint64_t run_end   = 0;
		const auto flush   = [&] {
			if (run_end > run_begin) {
				WatchAddressLog("buf-create-clean", run_begin, run_end - run_begin, id.index);
			}
			run_begin = run_end = 0;
		};
		for (auto page = overlap.begin; page < overlap.end; page += TRACKER_PAGE_SIZE) {
			bool covered = false;
			for (auto it = overlap.first; it != overlap.last && !covered; ++it) {
				const auto& old = m_slot_buffers[it->second];
				covered = page >= old.CpuAddress() && page < old.CpuAddress() + old.Size();
			}
			const bool clean = !covered && WatchAddressHit(page, TRACKER_PAGE_SIZE) &&
			                   !m_memory_tracker.IsRegionCpuModified(page, TRACKER_PAGE_SIZE) &&
			                   !m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE);
			if (!clean) {
				flush();
			} else if (run_end == page) {
				run_end += TRACKER_PAGE_SIZE;
			} else {
				flush();
				run_begin = page;
				run_end   = page + TRACKER_PAGE_SIZE;
			}
		}
		flush();
	}
	// Joining copies the old buffers' GPU-written bytes in this tick.
	buffer.gpu_write_tick = m_scheduler.CurrentTick();
	buffer.join_tick      = m_scheduler.CurrentTick();
	SetVulkanObjectNameF(m_graphics.device, buffer.Handle(),
	                     "Kyty.GameBuffer[guest=0x{:016x} size=0x{:x}]", overlap.begin,
	                     overlap.end - overlap.begin);
	for (auto it = overlap.first; it != overlap.last;) {
		const auto old_id = (it++)->second;
		JoinOverlap(id, old_id, !overlap.has_stream_leap);
	}
	Register(id);
	return id;
}

bool BufferCache::SynchronizeBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written,
                                    bool is_texel_buffer) {
	if (buffer.IsZeroCopy()) {
		return false;
	}
	KYTY_HOST_SCOPE("buf.synchronize");
	std::vector<vk::BufferCopy> copies;
	uint64_t                    total_size = 0;
	m_memory_tracker.ForEachUploadRange(
	    vaddr, size, is_written,
	    [&](uint64_t address, uint64_t bytes) noexcept {
		    WatchAddressLog(is_written ? "buf-upload-w" : "buf-upload", address, bytes, vaddr);
		    copies.emplace_back(total_size, buffer.Offset(address), bytes);
		    total_size += bytes;
	    },
	    [&]() noexcept {
		    const BufferUpload upload {&buffer, copies.size()};
		    UploadCopies({&upload, 1}, copies, total_size);
	    });
	// A large raw read starting at an image takes the image's GPU data too: a compute copy of a
	// render target (such as a cubemap rendered face by face, then copied into place) reads the
	// rendered texels, not the memory beneath them.
	// KYTY_RAW_IMAGE_SYNC=0 turns it off.
	static const bool raw_image_sync = [] {
		const char* text = std::getenv("KYTY_RAW_IMAGE_SYNC");
		return text == nullptr || *text != '0';
	}();
	// KYTY_RAW_IMAGE_READ_MIN=<bytes>: smallest raw read synchronized (PPSA15508 reads small
	// tile-summary images such as 80x45 R16G16 through buffers).
	static const uint64_t RAW_IMAGE_READ_MIN = [] {
		const char* text = std::getenv("KYTY_RAW_IMAGE_READ_MIN");
		return text == nullptr || *text == '\0' ? uint64_t {0x10000}
		                                       : static_cast<uint64_t>(std::strtoull(text, nullptr, 0));
	}();
	const bool         raw = !is_texel_buffer && raw_image_sync && size >= RAW_IMAGE_READ_MIN &&
	                 // GPU writes to the buffer range are newer than the image beneath it.
	                 !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	                 // Image uploads and copies obtain buffers under the texture cache lock.
	                 !m_texture_cache.m_lock.HeldByCurrentThread();
	if (!is_written && !is_texel_buffer && raw_image_sync && size >= RAW_IMAGE_READ_MIN && !raw &&
	    m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    !m_texture_cache.m_lock.HeldByCurrentThread()) {
		static std::atomic<uint32_t> reported {0};
		if (reported.load(std::memory_order_relaxed) < 32 && m_texture_cache.FindImageFromRange(vaddr, size)) {
			reported.fetch_add(1, std::memory_order_relaxed);
			LOGF("Raw image sync skipped: read=0x%016" PRIx64 "+0x%" PRIx64 " buffer range GPU-written\n",
			     vaddr, size);
		}
	}
	if (!is_written && (is_texel_buffer || raw)) {
		const bool synchronized = SynchronizeBufferFromImage(buffer, vaddr, size, raw);
		if (synchronized) {
			static std::atomic<uint32_t> reported {0};
			static std::atomic<uint32_t> reported_small {0};
			if (reported.fetch_add(1, std::memory_order_relaxed) < 32 ||
			    (size < 0x10000 && reported_small.fetch_add(1, std::memory_order_relaxed) < 64)) {
				LOGF("Image-buffer synchronization: addr=0x%016" PRIx64
				     " size=0x%" PRIx64 " raw=%d\n", vaddr, size, raw ? 1 : 0);
			}
		}
		return synchronized;
	}
	return false;
}

void BufferCache::UploadCopies(std::span<const BufferUpload> uploads,
                               std::span<vk::BufferCopy> copies, uint64_t total_size) {
	if (copies.empty()) {
		return;
	}
	KYTY_HOST_SCOPE("buf.upload");
	Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferUploadBytes, total_size);

	const auto source = UploadMemory(
	    m_graphics, m_scheduler, m_staging_buffer, total_size, 4,
	    vk::BufferUsageFlagBits::eTransferSrc, [&](uint8_t* mapped, uint64_t base_offset) {
		    size_t first = 0;
		    for (const auto& upload: uploads) {
			    for (auto& copy: copies.subspan(first, upload.end - first)) {
				    const auto address = upload.buffer->CpuAddress() + copy.dstOffset;
				    if (!LibKernel::Memory::CopySparseMemory(address, mapped + copy.srcOffset,
					                                         copy.size)) {
					    EXIT("BufferCache: failed to read sparse guest buffer memory\n");
				    }
				    copy.srcOffset += base_offset;
			    }
			    first = upload.end;
		    }
	    });
	m_scheduler.ProfileMark("buffer-upload");
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.WorkStream();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite |
		                 vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                       1, &before, 0, nullptr, 0, nullptr);
	size_t first = 0;
	for (const auto& upload: uploads) {
		native.copyBuffer(source.first->Handle(), upload.buffer->Handle(),
		                  static_cast<uint32_t>(upload.end - first), copies.data() + first);
		first = upload.end;
	}
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands,
	                       vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
}

Buffer* BufferCache::FlightBuffer(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return nullptr;
	}
	auto& buffer = m_slot_buffers[*owner];
	return buffer.Handle() && !buffer.IsZeroCopy() && buffer.IsInBounds(vaddr, size) ? &buffer
	                                                                                 : nullptr;
}

void BufferCache::FlightCardHash(const char* what, Buffer& buffer, uint64_t vaddr, uint64_t size,
                                 uint64_t other, FlightHash result, FlightHash expected) {
	namespace Flight    = ::Common::FlightRecorder;
	const auto bytes    = Flight::SampledBytes(size);
	auto       download = m_download_buffer.MapDownload(bytes, 64);
	std::array<vk::BufferCopy, Flight::PartCount> parts {};
	uint32_t                                      count = 1;
	const auto                                    begin = buffer.Offset(vaddr);
	if (size <= Flight::SampleSize) {
		parts[0] = vk::BufferCopy {begin, download.offset, size};
	} else {
		count = static_cast<uint32_t>(Flight::PartCount);
		for (uint32_t i = 0; i < count; i++) {
			parts[i] = vk::BufferCopy {begin + Flight::PartOffset(size, i),
			                           download.offset + i * Flight::PartSize, Flight::PartSize};
		}
	}
	auto& command = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	const vk::MemoryBarrier before {.srcAccessMask = vk::AccessFlagBits::eMemoryWrite,
	                                .dstAccessMask = vk::AccessFlagBits::eTransferRead};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlags {}, 1, &before,
	                       0, nullptr, 0, nullptr);
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(), count, parts.data());
	// Later writes wait for the copy too.
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eHostRead};
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       vk::DependencyFlags {}, 1, &after, 0, nullptr, 0, nullptr);
	m_scheduler.DeferPriorityOperation([what, vaddr, size, other, bytes, work = m_origin_work,
	                                    result = std::move(result), expected = std::move(expected),
	                                    download = std::move(download)] {
		download.buffer->Invalidate(download.offset, bytes);
		const auto hash = Flight::HashSample(download.mapped, bytes);
		if (result) {
			result->store(hash, std::memory_order_release);
		}
		const auto wanted = expected ? expected->load(std::memory_order_acquire) : 0;
		Flight::SetWork(work);
		// Info: 1 the same, 2 different, 0 nothing to compare.
		Flight::NoteOne(what, vaddr, size, other, hash, wanted == 0 ? 0u : wanted == hash ? 1u : 2u);
		Flight::SetWork(0);
	});
}

void BufferCache::FlightRemember(uint64_t dst, uint64_t src, uint64_t size, FlightHash hash) {
	if (m_flight_targets.size() >= 32768) {
		m_flight_targets.clear();
	}
	m_flight_targets.insert_or_assign(dst, FlightTarget {size, src, std::move(hash)});
}

void BufferCache::FlightCopy(const char* what, uint64_t dst, uint64_t src, uint64_t size) {
	namespace Flight = ::Common::FlightRecorder;
	if (!Flight::Enabled()) {
		return;
	}
	const auto hash = Flight::HashMemory(src, size);
	if (size < TRACKER_PAGE_SIZE) {
		Flight::Note(what, dst, size, src, hash);
		return;
	}
	Flight::NoteOne(what, dst, size, src, hash);
	FlightRemember(dst, src, size, std::make_shared<std::atomic<uint64_t>>(hash));
}

void BufferCache::FlightBind(uint64_t vaddr, uint64_t size, bool written) {
	if (size >= 0x4000 && m_flight_bindings.size() < 64) {
		m_flight_bindings.push_back({vaddr, size, written});
	}
}

void BufferCache::FlightDispatched() {
	if (m_flight_bindings.empty()) {
		return;
	}
	const auto bindings = std::exchange(m_flight_bindings, {});
	if (m_flight_writes.size() >= 65536) {
		m_flight_writes.clear();
	}
	uint32_t taken = 0;
	for (const auto& target: bindings) {
		// What is written over and over is no copy into place, and each hash costs the card a copy.
		if (!target.written || taken == 4 || m_flight_writes[target.address] >= 16) {
			continue;
		}
		auto* buffer = FlightBuffer(target.address, target.size);
		if (buffer == nullptr) {
			continue;
		}
		m_flight_writes[target.address]++;
		taken++;
		uint64_t source = 0;
		for (const auto& read: bindings) {
			if (!read.written && read.size == target.size) {
				source = read.address;
				if (auto* from = FlightBuffer(read.address, read.size); from != nullptr) {
					FlightCardHash("shader-input-bytes", *from, read.address, read.size,
					               target.address, nullptr, nullptr);
				}
				break;
			}
		}
		auto hash = std::make_shared<std::atomic<uint64_t>>(0);
		FlightCardHash("shader-output-bytes", *buffer, target.address, target.size, source, hash,
		               nullptr);
		FlightRemember(target.address, source, target.size, std::move(hash));
	}
}

void BufferCache::FlightImageLoad(uint64_t vaddr, uint64_t size, const Buffer& source) {
	namespace Flight = ::Common::FlightRecorder;
	if (!Flight::Enabled()) {
		return;
	}
	auto*      cached  = FlightBuffer(vaddr, size);
	const bool on_card = cached == &source;
	Flight::Note("image-load", vaddr, size, on_card ? 1 : 0, Flight::HashMemory(vaddr, size),
	             IsRegionGpuModified(vaddr, size) ? 1u : 0u);
	if (m_flight_writes.size() >= 65536) {
		m_flight_writes.clear();
	}
	const bool hash_card = on_card && m_flight_writes[vaddr] < 16;
	if (hash_card) {
		m_flight_writes[vaddr]++;
		FlightCardHash("image-load-bytes", *cached, vaddr, size, 0, nullptr, nullptr);
	}
	uint32_t checked = 0;
	for (auto it = m_flight_targets.lower_bound(vaddr);
	     it != m_flight_targets.end() && it->first < vaddr + size && checked < 32; ++it) {
		const auto& [address, target] = *it;
		if (address + target.size > vaddr + size) {
			continue;
		}
		checked++;
		if (on_card) {
			if (hash_card) {
				FlightCardHash("copy-check", *cached, address, target.size, target.source, nullptr,
				               target.hash);
			}
			continue;
		}
		const auto wanted = target.hash->load(std::memory_order_acquire);
		const auto now    = Flight::HashMemory(address, target.size);
		Flight::Note("copy-check", address, target.size, target.source, now,
		             wanted == 0 || now == 0 ? 0u : wanted == now ? 1u : 2u);
	}
}

// KYTY_TRACE_GPU_HASH=<max bytes>: during a trace, every bound buffer up to that size whose
// newest bytes are only on the GPU is copied out before the work runs (in the work's own command
// buffer, no wait) and logged when the copy completes: TraceGpuBuf with the bind's number (gseq,
// also on the TraceBuf line), a hash and the first dwords. Shows GPU-made inputs frame by frame.
void BufferCache::TraceGpuBufferHash(Buffer& buffer, uint64_t vaddr, uint64_t size, bool is_written) {
	static const uint64_t max_bytes = [] {
		const char* text = std::getenv("KYTY_TRACE_GPU_HASH");
		return text == nullptr ? 0ull : static_cast<uint64_t>(std::strtoull(text, nullptr, 0));
	}();
	const bool dump = TextureCacheTraceActive() && size <= TraceCapture::BufferDumpLimit() &&
	                  TraceCapture::WorkChosen();
	if (((max_bytes == 0 || size > max_bytes) && !dump) || size == 0 ||
	    !TextureCacheTraceActive() || buffer.IsZeroCopy() ||
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size)) {
		return;
	}
	static std::atomic<uint32_t> s_seq {0};
	const auto seq      = s_seq.fetch_add(1, std::memory_order_relaxed) + 1;
	auto       download = m_download_buffer.MapDownload(size, 64);
	auto&      command  = m_scheduler.Current();
	command.EndRendering();
	const auto              native = command.Handle();
	vk::BufferMemoryBarrier before {};
	before.srcAccessMask       = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	before.dstAccessMask       = vk::AccessFlagBits::eTransferRead;
	before.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	before.buffer              = buffer.Handle();
	before.offset              = buffer.Offset(vaddr);
	before.size                = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                       vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 1, &before, 0,
	                       nullptr);
	const vk::BufferCopy copy {buffer.Offset(vaddr), download.offset, size};
	native.copyBuffer(buffer.Handle(), download.buffer->Handle(), 1, &copy);
	auto after          = before;
	after.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	after.dstAccessMask = vk::AccessFlagBits::eHostRead;
	after.buffer        = download.buffer->Handle();
	after.offset        = download.offset;
	after.size          = size;
	native.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                       vk::PipelineStageFlagBits::eAllCommands |
	                           vk::PipelineStageFlagBits::eHost,
	                       {}, 0, nullptr, 1, &after, 0, nullptr);
	LOGF("TraceBuf gseq=%u addr=0x%010" PRIx64 " size=0x%" PRIx64 " w=%d copied\n", seq, vaddr,
	     size, is_written ? 1 : 0);
	m_scheduler.DeferPriorityOperation(
	    [seq, vaddr, size, is_written, dump, work = TraceCapture::WorkShaders(), download = std::move(download)] {
		    download.buffer->Invalidate(download.offset, size);
		    const auto* data = download.mapped;
		    if (dump) {
			    TraceCapture::Buffer(vaddr, std::vector<uint8_t>(data, data + size), true, work);
		    }
		    const auto  hash = XXH3_64bits(data, size);
		    std::string words;
		    for (uint64_t i = 0; i + 4 <= size && i < 64; i += 4) {
			    uint32_t word = 0;
			    std::memcpy(&word, data + i, 4);
			    char text[12];
			    std::snprintf(text, sizeof(text), " %08x", word);
			    words += text;
		    }
		    // Non-zero dwords and the mean of the finite floats: a blank buffer stands out.
		    uint64_t nonzero = 0;
		    uint64_t finite  = 0;
		    double   sum     = 0.0;
		    for (uint64_t i = 0; i + 4 <= size; i += 4) {
			    uint32_t word = 0;
			    std::memcpy(&word, data + i, 4);
			    nonzero += word != 0 ? 1u : 0u;
			    float value = 0.0f;
			    std::memcpy(&value, &word, 4);
			    if (std::isfinite(value)) {
				    finite++;
				    sum += value;
			    }
		    }
		    LOGF("TraceGpuBuf gseq=%u addr=0x%010" PRIx64 " size=0x%" PRIx64
		         " w=%d hash=%016" PRIx64 " nz=%" PRIu64 "/%" PRIu64 " mean=%.6g data:%s\n",
		         seq, vaddr, size, is_written ? 1 : 0, hash, nonzero, size / 4,
		         finite != 0 ? sum / static_cast<double>(finite) : 0.0, words.c_str());
		    // Buffers of 512 KiB or more: one letter per 32 dwords, 0 all zero, 1 none zero,
		    // m mixed, to show whether zeros come in whole waves or single lanes.
		    if (size >= (512u << 10u)) {
			    std::string blocks;
			    blocks.reserve(static_cast<size_t>(size / 128u + 1u));
			    for (uint64_t block = 0; block < size; block += 128u) {
				    uint32_t zeros = 0;
				    uint32_t count = 0;
				    for (uint64_t i = block; i + 4 <= size && i < block + 128u; i += 4) {
					    uint32_t word = 0;
					    std::memcpy(&word, data + i, 4);
					    zeros += word == 0 ? 1u : 0u;
					    count++;
				    }
				    blocks += zeros == count ? '0' : zeros == 0 ? '1' : 'm';
			    }
			    LOGF("TraceGpuBuf gseq=%u blocks:%s\n", seq, blocks.c_str());
		    }
	    });
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBuffer(uint64_t vaddr, uint64_t size,
                                                       bool is_written, bool is_texel_buffer,
                                                       BufferId id) {
	KYTY_HOST_SCOPE("buf.obtain");
	if (m_scheduler.Context().GetOcclusionQueries().Writes().MayOverlapCounters(vaddr, size)) {
		g_queued_counter_reads++;
	}
	const auto level = DrawReuse::ObtainMemoLevel();
	if (level == 0 || m_bda_sampling || TextureCacheTraceActive()) {
		return ObtainBufferFull(vaddr, size, is_written, is_texel_buffer, id);
	}
	auto& stats = DrawReuse::g_obtain;
	if (is_written) {
		stats.written++;
		return ObtainBufferFull(vaddr, size, is_written, is_texel_buffer, id);
	}
	const bool image_read = is_texel_buffer || size >= ImageReadMin();
	if (image_read && level < 3) {
		stats.images++;
		return ObtainBufferFull(vaddr, size, is_written, is_texel_buffer, id);
	}
	// CPU bytes on their way into the buffers go there first, as on the full path.
	ApplyCpuPatches();
	auto&      last  = ObtainedSlot(vaddr, size);
	bool       known = false;
	bool       later = false;
	const bool same  = last.buffer != nullptr && last.vaddr == vaddr && last.size == size;
	using Images     = Obtained::Images;
	const auto registrations = Low(m_texture_cache.Registrations());
	const auto window        = Low(m_draw_window);
	const auto guest_epoch   = Low(m_guest_epoch);
	const auto host_tick     = Low(m_scheduler.CurrentTick());
	if (same && image_read && last.images == Images::Some && last.registrations == registrations) {
		stats.images++;
		return ObtainBufferFull(vaddr, size, is_written, is_texel_buffer, id);
	}
	if (level >= 5 && same && last.buffer != &m_stream_buffer &&
	    last.buffers == Low(m_buffer_changes) &&
	    (last.window != window || last.guest_epoch != guest_epoch || last.tick != host_tick) &&
	    // With no CPU bytes to upload, the full path finds the same buffer and leaves it alone.
	    !m_memory_tracker.IsRegionCpuModified(vaddr, size)) {
		last.window      = window;
		last.guest_epoch = guest_epoch;
		last.tick        = host_tick;
		later            = true;
	}
	if (!same) {
		stats.fresh++;
	} else if (last.window != window || last.guest_epoch != guest_epoch) {
		stats.window++;
	} else if (last.tick != host_tick) {
		stats.submit++;
	} else if (image_read ? last.images != Images::None || last.registrations != registrations
	                      : last.images == Images::Some) {
		stats.images++;
	} else if (last.buffers != Low(m_buffer_changes) ||
	           (last.buffer == &m_stream_buffer &&
	            // A copy taken at bind time ends when the ring comes near it, or when a shader may
	            // have written the range since.
	            (m_stream_buffer.Position() - last.position > m_stream_buffer.Size() / 8 ||
	             last.writes != Low(DirtyGeneration())))) {
		stats.buffers++;
	} else {
		known = true;
		stats.reused_later += later ? 1u : 0u;
		if (level % 2 == 1) {
			stats.reused++;
			stats.reused_images += image_read ? 1u : 0u;
			if (last.buffer != &m_stream_buffer) {
				TouchBuffer(*last.buffer); // In use by this draw too.
			}
			return {last.buffer, last.offset};
		}
	}
	const auto result = ObtainBufferFull(vaddr, size, is_written, is_texel_buffer, id);
	if (known) {
		const bool right = result.first == last.buffer && result.second == last.offset;
		(right ? stats.reused : stats.wrong)++;
		stats.reused_images += right && image_read ? 1u : 0u;
	}
	if (((size | result.second) >> 32u) != 0) {
		last = {};
		return result;
	}
	auto       images     = Images::Unknown;
	const auto registered = Low(m_texture_cache.Registrations());
	if (same && last.registrations == registered && last.images != Images::Unknown) {
		images = last.images;
	} else if (image_read && !m_texture_cache.LockHeldByCurrentThread()) {
		images = m_texture_cache.IsRegionRegistered(vaddr, size) ? Images::Some : Images::None;
	}
	const auto owned = result.first != &m_stream_buffer           ? Low(m_buffer_changes)
	                   : last.vaddr == vaddr && last.size == size ? last.owned
	                                                              : UINT32_MAX;
	// The state after the lookup: it may have made a buffer or submitted.
	last = {.vaddr         = vaddr,
	        .buffer        = result.first,
	        .position      = m_stream_buffer.Position(),
	        .size          = Low(size),
	        .offset        = Low(result.second),
	        .window        = Low(m_draw_window),
	        .guest_epoch   = Low(m_guest_epoch),
	        .tick          = Low(m_scheduler.CurrentTick()),
	        .buffers       = Low(m_buffer_changes),
	        .writes        = Low(DirtyGeneration()),
	        .registrations = registered,
	        .owned         = owned,
	        .images        = images};
	return result;
}

// SynchronizeBuffer takes the bytes of an image for typed reads and for raw reads from
// KYTY_RAW_IMAGE_READ_MIN on, 64 KiB unless set lower.
uint64_t BufferCache::ImageReadMin() {
	static const uint64_t image_read_min = [] {
		constexpr uint64_t standard = 0x10000;
		const char*        text     = std::getenv("KYTY_RAW_IMAGE_READ_MIN");
		return text == nullptr || *text == '\0'
		           ? standard
		           : std::min<uint64_t>(standard, std::strtoull(text, nullptr, 0));
	}();
	return image_read_min;
}

BufferCache::Obtained& BufferCache::ObtainedSlot(uint64_t vaddr, uint64_t size) {
	if (m_obtained.empty()) {
		m_obtained.resize(size_t {1} << BIG_OBTAINED_BITS);
	}
	// An entry left by the other size answers for its own range only, and holds in the same state.
	const auto bits = DrawFeatures::On(DrawFeatures::BigTable) ? BIG_OBTAINED_BITS : OBTAINED_BITS;
	return m_obtained[((vaddr ^ (size << 40u)) * 0x9e3779b97f4a7c15ull) >> (64u - bits)];
}

BufferId BufferCache::EnsureBuffer(uint64_t vaddr, uint64_t size) {
	auto&      last = ObtainedSlot(vaddr, size);
	const bool same = last.vaddr == vaddr && last.size == size;
	if (same && last.owned == Low(m_buffer_changes)) {
		BindingMemo::g_stats.finds_kept++;
		if (BindingMemo::BufferLevel() == 2 && !HoldsRange(vaddr, size)) {
			BindingMemo::g_stats.buffers_wrong++;
		}
		return {};
	}
	BindingMemo::g_stats.finds_full++;
	const auto id = FindBuffer(vaddr, size);
	if (same) {
		last.owned = Low(m_buffer_changes);
	}
	return id;
}

bool BufferCache::HoldsRange(uint64_t vaddr, uint64_t size) {
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	return owner != nullptr && *owner && m_slot_buffers[*owner].IsInBounds(vaddr, size);
}

BindingMemo::ReadStamp BufferCache::CurrentReadStamp() {
	ApplyCpuPatches();
	return {.window        = m_draw_window,
	        .guest_epoch   = m_guest_epoch,
	        .tick          = m_scheduler.CurrentTick(),
	        .buffers       = m_buffer_changes,
	        .registrations = m_texture_cache.Registrations(),
	        // Everything else wants each read to be seen, or checks the answers itself.
	        .usable = DrawReuse::ObtainMemoLevel() % 2 == 1 && !m_bda_sampling &&
	                  !TextureCacheTraceActive() && !::Common::FlightRecorder::Enabled()};
}

BindingMemo::ReadAnswer BufferCache::RepeatableRead(uint64_t vaddr, uint64_t size,
                                                    bool is_texel_buffer) {
	using Images           = Obtained::Images;
	const auto& last       = ObtainedSlot(vaddr, size);
	const bool  image_read = is_texel_buffer || size >= ImageReadMin();
	if (last.buffer == nullptr || last.vaddr != vaddr || last.size != size ||
	    last.window != Low(m_draw_window) || last.guest_epoch != Low(m_guest_epoch) ||
	    last.tick != Low(m_scheduler.CurrentTick()) || last.buffers != Low(m_buffer_changes) ||
	    (image_read ? last.images != Images::None ||
	                      last.registrations != Low(m_texture_cache.Registrations())
	                : last.images == Images::Some)) {
		return {};
	}
	const auto writes = DirtyGeneration();
	return {last.buffer, last.buffer == &m_stream_buffer, last.position,
	        last.writes == Low(writes) ? writes : ~writes};
}

bool BufferCache::RepeatRead(const BindingMemo::ReadAnswer& answer) {
	if (answer.buffer == nullptr) {
		return false;
	}
	if (answer.copy) {
		return m_stream_buffer.Position() - answer.position <= m_stream_buffer.Size() / 8 &&
		       answer.writes == DirtyGeneration();
	}
	TouchBuffer(*answer.buffer);
	return true;
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferFull(uint64_t vaddr, uint64_t size,
                                                           bool is_written, bool is_texel_buffer,
                                                           BufferId id) {
	EXIT_IF(!(GuestRange {vaddr, size}.Valid()));
	ApplyCpuPatches();
	if (is_written) {
		ReleaseSkippedPages(vaddr, size);
	}
	if (m_bda_sampling) {
		m_bda_sample_bound.Add(vaddr, size);
	}
	if (!is_written && g_address_watch.end != 0) {
		g_watch_last_read = {vaddr, size, m_memory_tracker.IsRegionGpuModified(vaddr, size)};
	}
	if (TextureCacheTraceActive()) {
		// Every buffer a traced draw or dispatch binds, with a hash of the guest bytes when the
		// CPU side is current (gpu=1: the GPU holds newer data, not hashed).
		const bool gpu_dirty = m_memory_tracker.IsRegionGpuModified(vaddr, size);
		const bool cpu_dirty = m_memory_tracker.IsRegionCpuModified(vaddr, size);
		uint64_t   hash      = 0;
		if (!gpu_dirty && size <= (8u << 20u)) {
			std::vector<uint8_t> bytes(size);
			if (LibKernel::Memory::CopySparseMemory(vaddr, bytes.data(), size)) {
				hash = XXH3_64bits(bytes.data(), bytes.size());
			}
		}
		LOGF("TraceBuf addr=0x%010" PRIx64 " size=0x%" PRIx64 " w=%d texel=%d gpu=%d cpu=%d "
		     "hash=%016" PRIx64 "\n",
		     vaddr, size, is_written ? 1 : 0, is_texel_buffer ? 1 : 0, gpu_dirty ? 1 : 0,
		     cpu_dirty ? 1 : 0, hash);
		// KYTY_CAPTURE_BUFFERS: the guest bytes of a chosen shader's buffer (GPU-dirty ones are
		// copied out in TraceGpuBufferHash instead).
		if (!gpu_dirty && size <= TraceCapture::BufferDumpLimit() && TraceCapture::WorkChosen()) {
			std::vector<uint8_t> bytes(size);
			if (LibKernel::Memory::CopySparseMemory(vaddr, bytes.data(), size)) {
				TraceCapture::Buffer(vaddr, std::move(bytes), false, TraceCapture::WorkShaders());
			}
		}
	}

	// KYTY_STREAM_COPY=0: small CPU-written buffers go through the buffer cache like the rest
	// instead of a copy taken at bind time.
	static const bool stream_copy = [] {
		const char* text = std::getenv("KYTY_STREAM_COPY");
		return text == nullptr || *text != '0';
	}();
	if (stream_copy && !ZeroCopyEnabled() && !is_written && size <= CACHING_PAGESIZE &&
	    !m_memory_tracker.IsRegionGpuModified(vaddr, size) &&
	    m_memory_tracker.IsRegionCpuModified(vaddr, size) &&
	    // A CPU-dirty buffer page does not rule out a newer GPU image alias.
	    // The streaming shortcut below never calls SynchronizeBufferFromImage.
	    // Preserve that synchronization whenever this read requests it.
	    (!is_texel_buffer || !m_texture_cache.IsRegionRegistered(vaddr, size))) {
		// Within one draw window the guest has no signal to rewrite the range. A copy made in this
		// tick at most an eighth of a lap ago is nearly a lap ahead of the ring's writes, like a
		// fresh copy, even if the draw's preparation submits the tick.
		auto& copy = m_stream_copies[(vaddr * 0x9e3779b97f4a7c15ull) >> (64u - STREAM_COPY_BITS)];
		const auto tick = m_scheduler.CurrentTick();
		if (copy.vaddr == vaddr && copy.size == size && copy.window == m_draw_window &&
		    copy.tick == tick &&
		    m_stream_buffer.Position() - copy.position <= m_stream_buffer.Size() / 8) {
			return {&m_stream_buffer, copy.offset};
		}
		const auto alignment = std::max<uint64_t>(
		    m_graphics.physical_device_properties.limits.minUniformBufferOffsetAlignment, 1);
		auto [mapped, offset] = m_stream_buffer.Map(size, alignment, false);
		if (mapped != nullptr) {
			if (!LibKernel::Memory::CopySparseMemory(vaddr, mapped, size)) {
				EXIT("BufferCache: failed to read sparse guest buffer memory\n");
			}
			m_stream_buffer.Commit();
			copy = {vaddr, size, m_draw_window, tick, offset, m_stream_buffer.Position()};
			return {&m_stream_buffer, offset};
		}
	}

	if (IsBufferInvalid(id) || !m_slot_buffers[id].IsInBounds(vaddr, size)) {
		id = FindBuffer(vaddr, size);
	}
	auto& buffer = m_slot_buffers[id];
	TouchBuffer(buffer);
	(void)SynchronizeBuffer(buffer, vaddr, size, is_written, is_texel_buffer);
	TraceGpuBufferHash(buffer, vaddr, size, is_written);
	if (is_written) {
		if (WatchAddressHit(vaddr, size)) {
			WatchAddressLogSource();
		}
		WatchAddressLog("bind-write", vaddr, size, 0);
		CheckLateWrite(vaddr, size, m_scheduler.CurrentTick());
		if (DirtyOriginEnabled() || ReadOriginEnabled()) {
			if (m_bind_writes.size() > 200000) {
				m_bind_writes.clear();
			}
			auto& entry = m_bind_writes[vaddr];
			entry.end   = std::max(entry.end, vaddr + size);
			entry.count++;
			entry.tick = m_scheduler.CurrentTick();
			if (m_origin_work != 0 && std::ranges::find(entry.works, m_origin_work) == entry.works.end()) {
				std::ranges::rotate(entry.works, entry.works.end() - 1);
				entry.works[0] = m_origin_work;
			}
		}
		if (buffer.IsZeroCopy()) {
			m_memory_tracker.MarkRegionGpuWritten(vaddr, size);
			m_zc_written[id.index].Add(vaddr, size);
		} else {
			std::unique_lock modified_lock(m_gpu_modified_mutex);
			// Rebinding an already GPU-written range changes nothing a clean-page reader saw.
			if (!m_eager_flush_ranges.Empty() && m_eager_flush_ranges.Intersects(vaddr, size)) {
				m_eager_flush_pending = true;
			}
			if (!m_hot_ranges.Empty() && m_hot_ranges.Intersects(vaddr, size)) {
				m_predict_due.Add(vaddr, size);
			}
			if (WalkerMemoLevel() < 2 || !m_gpu_modified_ranges.Contains(vaddr, size)) {
				m_gpu_modified_ranges.Add(vaddr, size);
				m_dirty_generation.fetch_add(1, std::memory_order_acq_rel);
			}
		}
		if (DirectReadLevel() != 0) {
			m_write_times.Bind(vaddr, size);
		}
		if (!buffer.write_pending) {
			buffer.write_pending = true;
			m_pending_write_buffers.push_back(id);
		}
		ForgetColorMetadataChecks(vaddr, size);
	}
	return {&buffer, buffer.Offset(vaddr)};
}

std::pair<Buffer*, uint64_t> BufferCache::ObtainBufferForImage(uint64_t vaddr, uint64_t size) {
	ApplyCpuPatches();
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner != nullptr && *owner) {
		auto& buffer = m_slot_buffers[*owner];
		if (buffer.IsInBounds(vaddr, size)) {
			TouchBuffer(buffer);
			(void)SynchronizeBuffer(buffer, vaddr, size, false, false);
			return {&buffer, buffer.Offset(vaddr)};
		}
	}
	if (IsRegionGpuModified(vaddr, size)) {
		return ObtainBuffer(vaddr, size, false, false);
	}

	return UploadMemory(m_graphics, m_scheduler, m_staging_buffer, size, 16,
	    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eStorageBuffer,
	    [&](uint8_t* mapped, uint64_t) {
		KYTY_HOST_SCOPE("copy.guest-memory");
		if (!::Common::CopyPool::Run(size, [&](uint64_t offset, uint64_t bytes) {
			    return Libs::LibKernel::Memory::TryReadSparseBacking(vaddr + offset, mapped + offset,
			                                                         bytes);
		    })) {
			// An image whose guest range is not (fully) mapped is uploaded as zeros instead of
			// stopping the emulator (Uncharted PPSA05389 binds such images).
			std::memset(mapped, 0, size);
			static std::atomic<uint32_t> warned {0};
			if (warned.fetch_add(1, std::memory_order_relaxed) < 32u) {
				LOGF("Warning: image backing not mapped, uploaded as zeros: addr=0x%016" PRIx64
				     " size=0x%" PRIx64 "\n",
				     vaddr, size);
			}
		}
	});
}

void BufferCache::FillBuffer(uint64_t vaddr, uint64_t size, uint32_t value, bool is_gds) {
	ApplyCpuPatches();
	if ((vaddr & 3u) != 0 || size == 0 || (size & 3u) != 0 || size > UINT64_MAX - vaddr) {
		EXIT("BufferCache: fill range must be dword aligned\n");
	}
	if (is_gds) {
		if (vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - vaddr) {
			EXIT("BufferCache: GDS fill range is out of bounds\n");
		}
		m_gds_buffer.Fill(vaddr, size, value);
		return;
	}
	if (vaddr == 0) {
		EXIT("BufferCache: invalid fill memory address\n");
	}
	WatchAddressLog(IsRegionGpuModified(vaddr, size) ? "fill-gpu" : "fill-cpu", vaddr, size, value);
	(void)m_texture_cache.ClearMeta(vaddr);
	if (!IsRegionGpuModified(vaddr, size)) {
		(void)m_scheduler.Context().InvalidateMemory(vaddr, size);
		auto&      stats = g_copy_buffer_stats;
		const auto start = std::chrono::steady_clock::now();
		if (CopyAliasEnabled() && LibKernel::Memory::TryFillBacking(vaddr, value, size)) {
			stats.fill_alias++;
		} else {
			auto* destination = reinterpret_cast<uint32_t*>(vaddr);
			std::fill(destination, destination + size / sizeof(uint32_t), value);
		}
		stats.fills++;
		stats.fill_bytes += size;
		stats.fill_ns += NsSince(start);
		return;
	}

	m_texture_cache.InvalidateMemoryFromGPU(vaddr, size, true);
	NoteWork(OriginWorkFill);
	auto [dst, dst_offset] = ObtainBuffer(vaddr, size, true, true);
	NoteWork(0);
	dst->Fill(dst_offset, size, value);
}

void BufferCache::CopyBuffer(uint64_t dst_vaddr, uint64_t src_vaddr, uint64_t size, bool dst_gds,
                             bool src_gds) {
	KYTY_HOST_SCOPE("copy.buffer");
	ApplyCpuPatches();
	const bool dst_memory = !dst_gds;
	const bool src_memory = !src_gds;
	if ((dst_memory && dst_vaddr == 0) || (src_memory && src_vaddr == 0) || size == 0 ||
	    ((dst_gds || src_gds) && ((dst_vaddr | src_vaddr | size) & 3u) != 0) ||
	    size > UINT64_MAX - dst_vaddr || size > UINT64_MAX - src_vaddr || (dst_gds && src_gds) ||
	    (dst_gds && (dst_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - dst_vaddr)) ||
	    (src_gds && (src_vaddr > m_gds_buffer.Size() || size > m_gds_buffer.Size() - src_vaddr))) {
		EXIT("BufferCache: invalid copy range, src=0x%016" PRIx64 " dst=0x%016" PRIx64
		     " size=0x%016" PRIx64 " src_gds=%d dst_gds=%d\n",
		     src_vaddr, dst_vaddr, size, static_cast<int>(src_gds), static_cast<int>(dst_gds));
	}
	WatchAddressLog("copy-dst", dst_vaddr, size, src_vaddr);
	// A copy into whole levels of a GPU-written image lands on its GPU contents, not stale guest
	// bytes, while no buffer holds the range.
	if (src_memory && dst_memory && !IsRegionRegistered(dst_vaddr, size) &&
	    m_texture_cache.CopyToImage(dst_vaddr, src_vaddr, size)) {
		g_copy_buffer_stats.to_image++;
		if (CopyImageGuestEnabled()) {
			CopyImageBytesToGuest(dst_vaddr, src_vaddr, size);
		}
		FlightCopy("copy-into-image", dst_vaddr, src_vaddr, size);
		return;
	}
	if (src_memory && dst_memory && !IsRegionGpuModified(dst_vaddr, size) &&
	    !IsRegionGpuModified(src_vaddr, size) && !m_texture_cache.FindImageFromRange(src_vaddr, size)) {
		auto&      stats = g_copy_buffer_stats;
		const auto pages = (Common::AlignUp(dst_vaddr + size, TRACKER_PAGE_SIZE) -
		                    Common::AlignDown(dst_vaddr, TRACKER_PAGE_SIZE)) /
		                   TRACKER_PAGE_SIZE;
		if (CopySkipEnabled() && size >= CopyTargetSize && CopyChangedParts(dst_vaddr, src_vaddr, size)) {
			stats.pages += pages;
			const size_t bucket = size <= 65536u ? 1u : size <= 1048576u ? 2u : 3u;
			stats.counts[bucket]++;
			stats.bytes[bucket] += size;
			FlightCopy("copy-changed-parts", dst_vaddr, src_vaddr, size);
			NoteCommandWrite(dst_vaddr, size, nullptr);
			return;
		}
		if (CopyImageRestoreEnabled() && size >= CopyTargetSize && !ZeroCopyEnabled()) {
			auto& context = m_scheduler.Context();
			if (context.IsMapped(dst_vaddr, size) && context.IsMapped(src_vaddr, size)) {
				// Bytes still on their way to either side land first.
				(void)context.WaitWriteBacks(src_vaddr, size);
				WaitInflightPublished(src_vaddr, size);
				(void)context.WaitWriteBacks(dst_vaddr, size);
				WaitInflightPublished(dst_vaddr, size);
				if (m_texture_cache.RestoreCopy(dst_vaddr, src_vaddr, size)) {
					// A buffer over the image may hold what the GPU drew.
					if (IsRegionRegistered(dst_vaddr, size)) {
						InvalidateMemory(dst_vaddr, size);
					}
					FlightCopy("copy-restore", dst_vaddr, src_vaddr, size);
					NoteCommandWrite(dst_vaddr, size, nullptr);
					return;
				}
			}
		}
		const auto start = std::chrono::steady_clock::now();
		// A page protected again before the copy reaches it still faults.
		bool alias = false;
		if (pages > 1 && (CopyRangeEnabled() || CopyAliasEnabled())) {
			// The alias takes no faults, so it needs what they would do: the destination marked
			// as written, and the source's pending write-backs landed. Only this thread uploads,
			// so nothing takes the destination for clean before the copy is in it.
			if (CopyAliasEnabled()) {
				(void)m_scheduler.Context().WaitWriteBacks(src_vaddr, size);
				WaitInflightPublished(src_vaddr, size);
			}
			const bool mapped = m_scheduler.Context().InvalidateMemory(dst_vaddr, size);
			stats.opened++;
			alias = CopyAliasEnabled() && mapped;
		}
		const auto opened = std::chrono::steady_clock::now();
		CopyTarget* target = nullptr;
		bool        sample = false;
		if (size >= CopyTargetSize && ::Common::HostProfile::Detailed()) {
			target = &g_copy_targets[dst_vaddr];
			target->repeats += target->src == src_vaddr && target->size == size ? 1u : 0u;
			target->src  = src_vaddr;
			target->size = size;
			target->count++;
			target->bytes += size;
			sample = ++g_copy_sample % CopySampleEvery == 0;
			if (sample) {
				const auto same = LibKernel::Memory::EqualBackingBytes(dst_vaddr, src_vaddr, size);
				target->sampled_bytes += size;
				target->same_bytes += same;
				target->buffer = IsRegionRegistered(dst_vaddr, size);
				target->image  = m_texture_cache.IsRegionRegistered(dst_vaddr, size);
				stats.sampled++;
				stats.sampled_bytes += size;
				stats.same_bytes += same;
			}
		}
		const auto copy_start = std::chrono::steady_clock::now();
		if (alias) {
			alias = LibKernel::Memory::TryCopyBacking(dst_vaddr, src_vaddr, size);
			(alias ? stats.alias : stats.alias_refused)++;
		}
		if (!alias) {
			stats.copying = true;
			std::memcpy(reinterpret_cast<void*>(dst_vaddr),
			            reinterpret_cast<const void*>(src_vaddr), size);
			stats.copying = false;
		}
		if (::Common::FlightRecorder::Enabled()) {
			FlightCopy(alias ? "copy-alias" : "copy-cpu", dst_vaddr, src_vaddr, size);
			if (const auto after = ::Common::FlightRecorder::HashMemory(dst_vaddr, size);
			    after != ::Common::FlightRecorder::HashMemory(src_vaddr, size)) {
				::Common::FlightRecorder::NoteOne("copy-differs-at-once", dst_vaddr, size, src_vaddr,
				                                  after);
			}
		}
		const auto elapsed = [](auto from, auto to) {
			return static_cast<uint64_t>(
			    std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
		};
		stats.open_ns += elapsed(start, opened);
		(sample ? stats.sampled_ns : stats.copy_ns) +=
		    elapsed(copy_start, std::chrono::steady_clock::now());
		if (sample && alias &&
		    std::memcmp(reinterpret_cast<const void*>(dst_vaddr),
		                reinterpret_cast<const void*>(src_vaddr), size) != 0 &&
		    g_copy_different++ < 32) {
			// The game may have written either side since; if so the alias shows it too.
			const auto same = LibKernel::Memory::EqualBackingBytes(dst_vaddr, src_vaddr, size);
			LOGF("CopyAlias: different after the copy: src=0x%016" PRIx64 " dst=0x%016" PRIx64
			     " size=0x%" PRIx64 " same through the alias 0x%" PRIx64 "%s\n",
			     src_vaddr, dst_vaddr, size, same, same == size ? " WRONG VIEW" : "");
		}
		stats.pages += pages;
		const size_t bucket = size <= TRACKER_PAGE_SIZE ? 0u : size <= 65536u ? 1u : size <= 1048576u ? 2u : 3u;
		stats.counts[bucket]++;
		stats.bytes[bucket] += size;
		NoteCommandWrite(dst_vaddr, size, nullptr);
		return;
	}

	g_copy_buffer_stats.on_gpu++;
	g_copy_buffer_stats.gpu_bytes += size;
	auto& command = m_scheduler.Current();
	if (dst_memory) {
		m_texture_cache.InvalidateMemoryFromGPU(dst_vaddr, size, true);
	}
	const auto src_id      = src_memory ? FindBuffer(src_vaddr, size) : BufferId {};
	const auto dst_id      = dst_memory ? FindBuffer(dst_vaddr, size) : BufferId {};
	auto [src, src_offset] = src_memory ? ObtainBuffer(src_vaddr, size, false, true, src_id)
	                                    : std::pair {&m_gds_buffer, src_vaddr};
	NoteWork(OriginWorkCopy);
	auto [dst, dst_offset] = dst_memory ? ObtainBuffer(dst_vaddr, size, true, true, dst_id)
	                                    : std::pair {&m_gds_buffer, dst_vaddr};
	NoteWork(0);
	dst->CopyFrom(command, *src, src_offset, dst_offset, size);
	if (dst_memory && src_memory && ::Common::FlightRecorder::Enabled()) {
		// The guest's view of the source, which the card may be ahead of.
		::Common::FlightRecorder::NoteOne("copy-card", dst_vaddr, size, src_vaddr,
		                                  ::Common::FlightRecorder::HashMemory(src_vaddr, size));
		if (size >= TRACKER_PAGE_SIZE && m_flight_writes[dst_vaddr] < 16 && !dst->IsZeroCopy()) {
			m_flight_writes[dst_vaddr]++;
			auto hash = std::make_shared<std::atomic<uint64_t>>(0);
			FlightCardHash("copy-card-bytes", *dst, dst_vaddr, size, src_vaddr, hash, nullptr);
			FlightRemember(dst_vaddr, src_vaddr, size, std::move(hash));
		}
	}
}

void BufferCache::CopyImageBytesToGuest(uint64_t dst, uint64_t src, uint64_t size) {
	auto&      stats   = g_copy_buffer_stats;
	auto&      context = m_scheduler.Context();
	const auto start   = std::chrono::steady_clock::now();
	// CopyToImage takes no source under a GPU-written image, but a buffer may hold newer bytes.
	const bool readback = IsRegionGpuModified(src, size);
	if (readback) {
		ReadMemory(src, size, false, "copy-into-image");
	}
	// Bytes still on their way to either side land first: an older write-back of the image must not
	// replace the copy.
	(void)context.WaitWriteBacks(src, size);
	WaitInflightPublished(src, size);
	(void)context.WaitWriteBacks(dst, size);
	WaitInflightPublished(dst, size);
	// Through the alias, so that the image stays tracked and keeps what the GPU drew elsewhere in it.
	const bool copied = LibKernel::Memory::TryCopyBacking(dst, src, size);
	if (copied) {
		stats.to_guest++;
		stats.to_guest_bytes += size;
		NoteCommandWrite(dst, size, nullptr);
	}
	stats.to_guest_readbacks += readback ? 1u : 0u;
	stats.to_guest_ns += NsSince(start);
	// The first copies, and separately the first refusals: those bytes are only in the image.
	static uint32_t logged = 0, refused = 0;
	if (copied ? logged < 64u : refused < 64u) {
		(copied ? logged : refused)++;
		LOGF("CopyIntoImage: dst=0x%016" PRIx64 " src=0x%016" PRIx64 " size=0x%" PRIx64
		     " source newer on the card %d, guest memory %s\n",
		     dst, src, size, readback ? 1 : 0, copied ? "written" : "NOT WRITTEN");
	}
}

bool BufferCache::CopyChangedParts(uint64_t dst, uint64_t src, uint64_t size) {
	auto& stats   = g_copy_buffer_stats;
	auto& context = m_scheduler.Context();
	if (!context.IsMapped(dst, size)) {
		stats.unmapped++;
		return false;
	}
	// An image the GPU wrote can hold newer contents than guest memory: bytes that are the same
	// there still have to replace it. Any other image already matches them.
	bool any_image = false;
	if (m_texture_cache.HasGpuImageInRegion(dst, size, &any_image)) {
		stats.over_image++;
		return false;
	}
	// Bytes still on their way to either side land before the comparison.
	(void)context.WaitWriteBacks(src, size);
	WaitInflightPublished(src, size);
	(void)context.WaitWriteBacks(dst, size);
	WaitInflightPublished(dst, size);
	static std::vector<LibKernel::Memory::BackingPart> parts; // GPU thread only.
	const auto start = std::chrono::steady_clock::now();
	const bool found = LibKernel::Memory::FindBackingDifferences(dst, src, size, parts);
	stats.compare_ns += NsSince(start);
	if (!found) {
		stats.not_backed++;
		return false;
	}
	stats.compared++;
	stats.compared_bytes += size;
	stats.images += any_image ? 1u : 0u;
	stats.image_bytes += any_image ? size : 0u;
	stats.unchanged += parts.empty() ? 1u : 0u;
	uint64_t changed = 0;
	for (const auto& [offset, bytes]: parts) {
		const auto open = std::chrono::steady_clock::now();
		(void)context.InvalidateMemory(dst + offset, bytes);
		stats.opened++;
		stats.open_ns += NsSince(open);
		const auto copy = std::chrono::steady_clock::now();
		if (CopyAliasEnabled() && LibKernel::Memory::TryCopyBacking(dst + offset, src + offset, bytes)) {
			stats.alias++;
		} else {
			stats.copying = true;
			std::memcpy(reinterpret_cast<void*>(dst + offset),
			            reinterpret_cast<const void*>(src + offset), bytes);
			stats.copying = false;
		}
		stats.copy_ns += NsSince(copy);
		changed += bytes;
	}
	stats.parts += parts.size();
	stats.part_bytes += changed;
	if (!::Common::HostProfile::Detailed()) {
		return true;
	}
	auto& target = g_copy_targets[dst];
	target.repeats += target.src == src && target.size == size ? 1u : 0u;
	target.src  = src;
	target.size = size;
	target.count++;
	target.bytes += size;
	target.sampled_bytes += size;
	target.same_bytes += size - changed;
	target.buffer = IsRegionRegistered(dst, size);
	target.image  = any_image;
	if (++g_copy_sample % CopySampleEvery == 0) {
		const auto check = std::chrono::steady_clock::now();
		stats.sampled++;
		stats.sampled_bytes += size;
		stats.same_bytes += size - changed;
		if (std::memcmp(reinterpret_cast<const void*>(dst), reinterpret_cast<const void*>(src), size) != 0 &&
		    g_copy_different++ < 32) {
			// The game may have written either side since; if so the alias shows it too.
			const auto same = LibKernel::Memory::EqualBackingBytes(dst, src, size);
			LOGF("CopySkip: different after the copy: src=0x%016" PRIx64 " dst=0x%016" PRIx64
			     " size=0x%" PRIx64 " parts %zu, same through the alias 0x%" PRIx64 "%s\n",
			     src, dst, size, parts.size(), same, same == size ? " WRONG VIEW" : "");
		}
		stats.sampled_ns += NsSince(check);
	}
	return true;
}

bool BufferCache::IsRegionRegistered(uint64_t vaddr, uint64_t size) {
	if (!GuestRange {vaddr, size}.Valid()) {
		EXIT("BufferCache: invalid registered-region query\n");
	}
	// Cached buffers are ordered and non-overlapping. The last buffer beginning before the query
	// end is therefore the only possible intersection.
	const auto candidate = m_buffers.lower_bound(vaddr + size);
	if (candidate == m_buffers.begin()) {
		return false;
	}
	const auto& [address, id] = *std::prev(candidate);
	return address + m_slot_buffers[id].Size() > vaddr;
}

void BufferCache::MarkColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0) {
			m_checked_color_metadata[slot].Add(vaddr, size);
		}
	}
}

bool BufferCache::IsColorMetadataChecked(uint64_t vaddr, uint64_t size, uint32_t keys) const {
	for (uint32_t slot = 0; slot < m_checked_color_metadata.size(); slot++) {
		if ((keys & (1u << slot)) != 0 && !m_checked_color_metadata[slot].Contains(vaddr, size)) {
			return false;
		}
	}
	return true;
}

void BufferCache::WatchColorMetadata(uint64_t vaddr, uint64_t size) {
	if (size == 0) {
		return;
	}
	std::scoped_lock lock(m_watched_metadata_mutex);
	m_watched_metadata.Add(vaddr, size);
}

void BufferCache::ForgetColorMetadataChecks(uint64_t vaddr, uint64_t size) {
	{
		std::scoped_lock lock(m_watched_metadata_mutex);
		if (m_watched_metadata.Intersects(vaddr, size)) {
			m_watched_metadata_generation.fetch_add(1, std::memory_order_acq_rel);
		}
	}
	for (auto& checked: m_checked_color_metadata) {
		checked.Subtract(vaddr, size);
	}
}

bool BufferCache::IsRegionGpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionGpuModified(vaddr, size);
}

void BufferCache::SupersedeGpuWrites(uint64_t vaddr, uint64_t size) {
	// KYTY_IMAGE_SUPERSEDES_BUFFER=0 keeps older buffer writes counting as the newest data.
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_IMAGE_SUPERSEDES_BUFFER");
		return text == nullptr || *text != '0';
	}();
	if (!enabled || size == 0 || ZeroCopyEnabled()) {
		return;
	}
	if (!m_copies.empty()) {
		// Bytes on their way to guest memory are older than the image too. Their pages must lose
		// the GPU mark below, or raw reads keep taking the buffer's bytes over the image's.
		const auto first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
		SettleCopies(first, Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE) - first);
	}
	{
		std::shared_lock lock(m_gpu_modified_mutex);
		if (!m_gpu_modified_ranges.Intersects(vaddr, size)) {
			return;
		}
	}
	// Games reuse frame-transient memory: a pass writes it as a buffer, a later pass renders an
	// image there, and a compute copy then reads the memory raw. The copy must take the image's
	// texels (Requiem copies its depth pyramid into last frame's this way), and a raw read only
	// takes them while no GPU buffer write is recorded over the range.
	WatchAddressLog("gpu-supersede", vaddr, size, 0);
	const auto end   = vaddr + size;
	auto       first = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	auto       last  = Common::AlignUp(end, TRACKER_PAGE_SIZE);
	{
		std::unique_lock lock(m_gpu_modified_mutex);
		m_gpu_modified_ranges.Subtract(vaddr, size);
		// Only the first and last page can keep GPU bytes, where the image covers them in part.
		// Asking for every page of a layered image of hundreds of MiB, once per draw, took a
		// quarter of the frame in The Last of Us Part II's menu (tlou2_32).
		if (first != vaddr && m_gpu_modified_ranges.Intersects(first, TRACKER_PAGE_SIZE)) {
			first += TRACKER_PAGE_SIZE;
		}
		if (last != end && first < last &&
		    m_gpu_modified_ranges.Intersects(last - TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE)) {
			last -= TRACKER_PAGE_SIZE;
		}
	}
	// One call for the whole run, so neighbouring pages change protection together.
	if (first < last) {
		m_memory_tracker.UnmarkRegionAsGpuModified(first, last - first);
	}
}

bool BufferCache::HasGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	// Bytes a copy has not published yet are not in guest memory either.
	return m_gpu_modified_ranges.Intersects(vaddr, size) ||
	       (!m_copies.empty() && HasUnpublishedCopy(vaddr, size));
}

bool BufferCache::HasOnlyGpuDirtyBytes(uint64_t vaddr, uint64_t size) {
	return m_gpu_modified_ranges.Contains(vaddr, size);
}

bool BufferCache::IsRegionCpuModified(uint64_t vaddr, uint64_t size) {
	return m_memory_tracker.IsRegionCpuModified(vaddr, size);
}

// Rebuilds hot buffers in cached system memory, joining each into a new buffer over its range.
void BufferCache::MigrateHotBuffers() {
	auto candidates = std::exchange(m_readback_buffers, {});
	for (const auto id: candidates) {
		auto* buffer = m_slot_buffers.try_get(id);
		if (buffer == nullptr || buffer->is_deleted) {
			continue;
		}
		const auto readbacks = std::exchange(buffer->readbacks, 0u);
		if (readbacks < HotSysmemReadbacks || buffer->IsHostCached() ||
		    buffer->Size() > HotSysmemMaxSize) {
			continue;
		}
		const auto address = buffer->CpuAddress();
		const auto size    = buffer->Size();
		m_create_host_cached = true;
		(void)CreateBuffer(address, size);
		m_create_host_cached = false;
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
			LOGF("HotSysmem: moved 0x%016" PRIx64 " size=0x%" PRIx64 " after %u readbacks\n",
			     address, size, readbacks);
		}
	}
}

void BufferCache::RunGarbageCollector() {
	ReportPreciseStats();
	if (HotSysmemEnabled()) {
		MigrateHotBuffers();
	}
	const auto tick = m_gc_tick++;
	ReportReadOrigins();
	ReportShared();
	ReportBda();
	if (CopyReadbacks()) {
		AgePredictions();
		ReportCopies();
	}
	if (m_graphics.CanReportMemoryUsage()) {
		m_total_used_memory = m_graphics.GetDeviceMemoryUsage();
	}
	if (Config::LateGcEnabled() && m_graphics.CanReportMemoryUsage()) {
		const auto levels    = m_graphics.GetGcLevels();
		m_total_used_memory  = levels.used;
		m_trigger_gc_memory  = levels.pressure;
		m_critical_gc_memory = levels.critical;
	} else if (Config::LiveBudgetEnabled() && m_graphics.CanReportMemoryUsage()) {
		// Same levels as the image collector (KYTY_LIVE_BUDGET): the current budget, less room for
		// the largest single allocation seen.
		constexpr int64_t GiB    = 1024ll * 1024 * 1024;
		const auto        budget = static_cast<int64_t>(
            std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto reserve = std::max<int64_t>(
		    static_cast<int64_t>(std::min<uint64_t>(GraphicContext::LargestRequest(), 4ull << 30u)) * 5 / 4,
		    GiB + GiB / 2);
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		const auto critical  = std::max<int64_t>(std::min(budget - 2 * threshold / 10, budget - reserve), 2 * GiB);
		const auto expected  = std::min<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB), critical - GiB / 2);
		m_trigger_gc_memory  = static_cast<uint64_t>(std::max<int64_t>(expected, GiB));
		m_critical_gc_memory = static_cast<uint64_t>(critical);
	}
	// KYTY_MEM_LOG=1: every 120 collections, the cached buffers' device memory and the largest ones.
	static const bool mem_log = [] {
		const char* text = std::getenv("KYTY_MEM_LOG");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	if (mem_log && tick % 120u == 0u) {
		uint64_t count = 0, bytes = 0, imported = 0, imported_bytes = 0, pinned_bytes = 0;
		std::vector<std::pair<uint64_t, uint64_t>> largest;
		m_slot_buffers.ForEach([&](Common::SlotId, const Buffer& buffer) {
			if (buffer.is_deleted) return;
			if (buffer.IsZeroCopy()) {
				++imported;
				imported_bytes += buffer.Size();
				return;
			}
			++count;
			bytes += buffer.Size();
			if (buffer.bda_pinned) pinned_bytes += buffer.Size();
			largest.emplace_back(buffer.Size(), buffer.CpuAddress());
		});
		std::ranges::sort(largest, std::greater {});
		LOGF("MemLog: buffers %" PRIu64 " (%" PRIu64 " MiB device, %" PRIu64 " MiB BDA-pinned), "
		     "imported %" PRIu64 " (%" PRIu64 " MiB)\n",
		     count, bytes >> 20u, pinned_bytes >> 20u, imported, imported_bytes >> 20u);
		for (size_t i = 0; i < std::min<size_t>(largest.size(), 4u); ++i) {
			LOGF("MemLog:   buffer 0x%010" PRIx64 " %" PRIu64 " MiB\n", largest[i].second,
			     largest[i].first >> 20u);
		}
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}

	const bool     aggressive = m_total_used_memory >= m_critical_gc_memory;
	const uint64_t age        = std::min<uint64_t>(aggressive ? 80 : 160, tick);
	const size_t   limit      = aggressive ? 64 : 32;

	std::vector<BufferId> dirty_buffers;
	size_t                retire_count = 0;
	m_lru_cache.ForEachItemBelow(tick - age, [&](BufferId id) {
		auto& buffer = m_slot_buffers[id];
		// Zero-copy buffers hold no device memory, and importing again pins the pages again.
		if (buffer.IsZeroCopy()) {
			return false;
		}
		// A BDA-read buffer evicted here would read as zeros until its next fault creates it
		// again: whole meshes vanish for a frame, about every age frames.
		if (buffer.bda_pinned && BdaPinMode() != 0) {
			if (BdaPinMode() == 2 && tick - buffer.bda_refresh_tick >= age &&
			    !m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size())) {
				buffer.bda_refresh_tick = tick;
				m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
				QueueBdaSync(buffer.CpuAddress(), buffer.Size());
			}
			return false;
		}
		m_memory_tracker.ValidateGpuDirtyOwnership(m_gpu_modified_ranges, buffer.CpuAddress(),
		                                           buffer.Size(), "garbage collection");
		bool dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		if (dirty && !aggressive) {
			return false;
		}
		if (dirty && !m_copies.empty()) {
			// Pages marked only for a copy have nothing left to download.
			SettleCopies(buffer.CpuAddress(), buffer.Size());
			dirty = m_memory_tracker.IsRegionGpuModified(buffer.CpuAddress(), buffer.Size());
		}
		if (dirty && buffer.IsZeroCopy()) {
			return false;
		}
		if (dirty) {
			EXIT_NOT_IMPLEMENTED(!DownloadBufferMemory<true>(buffer, buffer.CpuAddress(), buffer.Size()));
			dirty_buffers.push_back(id);
		} else {
			m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
			DeleteBuffer(id);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::BufferEvictions);
		}
		return ++retire_count == limit;
	});
	if (dirty_buffers.empty()) {
		return;
	}

	// Publish all queued downloads before releasing their tracked pages and owners.
	const auto completion_tick = m_scheduler.CurrentTick();
	m_scheduler.Wait(completion_tick);
	m_scheduler.WaitPriorityOperations(completion_tick);
	for (const auto id: dirty_buffers) {
		auto& buffer = m_slot_buffers[id];
		m_memory_tracker.UnmarkRegionAsGpuModified(buffer.CpuAddress(), buffer.Size());
		m_memory_tracker.MarkRegionAsCpuModified(buffer.CpuAddress(), buffer.Size());
		Unregister(id);
		std::unique_lock lifetime(m_readback_lifetime_mutex);
		m_slot_buffers.erase(id);
	}
}

void BufferCache::ProcessFaultBuffer() {
	m_fault_manager.ProcessFaultBuffer();
}

int BufferCache::BdaPinMode() {
	static const int mode = [] {
		const char* text = std::getenv("KYTY_BDA_PIN");
		return text == nullptr || *text == '\0' ? 2 : std::clamp(std::atoi(text), 0, 2);
	}();
	return mode;
}

namespace {
bool BdaEpochEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BDA_EPOCH");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// GPU thread.
struct BdaStats {
	std::chrono::steady_clock::time_point  last = std::chrono::steady_clock::now();
	uint64_t                               epoch = 0, cpu_waits = 0, gpu_waits = 0;
	uint64_t                               syncs = 0, uploads = 0, due_again = 0;
	uint64_t                               pages = 0, runs = 0, bytes = 0, bulk_bytes = 0;
	uint64_t                               same_epoch = 0, last_epoch = 0, near_epoch = 0, older = 0;
	std::unordered_map<uint64_t, uint64_t> page_epochs; // When each page was last uploaded.
	std::unordered_map<uint64_t, uint64_t> page_frames;
	// Inside bda.collect.
	uint64_t ranges = 0, range_bytes = 0, visits = 0, empty_visits = 0;
	uint64_t protect_ns = 0, protect_calls = 0, protect_bytes = 0;
	uint64_t same_frame = 0, last_frame = 0, near_frame = 0, older_frame = 0, first_time = 0;

	void AddRun(uint64_t address, uint64_t size, uint64_t now, uint64_t frame) {
		// Whole new buffers would hide the pages games keep writing.
		if (size > 1024 * 1024) {
			bulk_bytes += size;
			return;
		}
		runs++;
		bytes += size;
		if (page_epochs.size() > 500000) {
			page_epochs.clear();
			page_frames.clear();
		}
		for (uint64_t page = address; page < address + size; page += TRACKER_PAGE_SIZE) {
			auto&      synced = page_epochs[page];
			const auto age    = now - synced;
			pages++;
			(synced == 0 || age > 16 ? older
			 : age == 0              ? same_epoch
			 : age == 1              ? last_epoch
			                         : near_epoch)++;
			synced = now;
			const auto [seen, added] = page_frames.try_emplace(page, frame);
			const auto frames        = frame - seen->second;
			(added         ? first_time
			 : frames == 0 ? same_frame
			 : frames == 1 ? last_frame
			 : frames <= 8 ? near_frame
			               : older_frame)++;
			seen->second = frame;
		}
	}
};
BdaStats g_bda_stats;
} // namespace

void BufferCache::PinForBda(uint64_t vaddr, uint64_t size) {
	auto it = m_buffers.upper_bound(vaddr);
	if (it != m_buffers.begin()) {
		--it;
	}
	for (; it != m_buffers.end() && it->first < vaddr + size; ++it) {
		auto& buffer = m_slot_buffers[it->second];
		if (buffer.CpuAddress() + buffer.Size() > vaddr && !buffer.bda_pinned) {
			buffer.bda_pinned       = true;
			buffer.bda_refresh_tick = m_gc_tick;
		}
	}
}

void BufferCache::ForceCpuResync(uint64_t vaddr, uint64_t size) {
	// Pointer-chased memory may have no buffer yet; create one so the BDA view covers it.
	if (!IsRegionRegistered(vaddr, size)) {
		(void)FindBuffer(vaddr, size);
	}
	if (!IsRegionRegistered(vaddr, size) || IsRegionGpuModified(vaddr, size)) {
		return;
	}
	m_memory_tracker.MarkRegionAsCpuModified(vaddr, size);
	QueueBdaSync(vaddr, size);
}

void BufferCache::QueueBdaSync(uint64_t vaddr, uint64_t size) {
	const auto begin = Common::AlignDown(vaddr, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(vaddr + size, TRACKER_PAGE_SIZE);
	const bool wait_for_epoch = BdaEpochEnabled() && !GuestGpu::IsGpuThread();
	std::lock_guard lock(m_bda_sync_mutex);
	(wait_for_epoch ? m_bda_sync_cpu : m_bda_sync).Add(begin, end - begin);
}

void BufferCache::NoteCommandWrite(uint64_t vaddr, uint64_t size, const void* data) {
	if (data != nullptr && size >= sizeof(uint32_t)) {
		uint32_t value = 0;
		std::memcpy(&value, data, sizeof(value));
		m_command_writes[(vaddr >> 2u) % m_command_writes.size()] = {vaddr, value};
	}
	KeepBdaPages(vaddr, size, false);
	// The page may be open since a game thread's write, so this store did not fault.
	if (BdaEpochEnabled()) {
		QueueBdaSync(vaddr, size);
	}
}

void BufferCache::NotePassedWait(uint64_t vaddr, uint32_t value) {
	const auto& write = m_command_writes[(vaddr >> 2u) % m_command_writes.size()];
	if (write.vaddr == vaddr && write.value == value) {
		g_bda_stats.gpu_waits++;
		return;
	}
	g_bda_stats.cpu_waits++;
	AdvanceGuestEpoch();
}

void BufferCache::ReportCopyBuffer(double seconds) {
	if (CopyImageRestoreEnabled()) {
		m_texture_cache.ReportRestores(seconds);
	}
	if (::Common::FreezeTrace::Enabled()) {
		uint64_t bytes = 0;
		m_slot_buffers.ForEach(
		    [&](::Common::SlotId, const Buffer& buffer) { bytes += buffer.Size(); });
		m_texture_cache.ReportMemory(bytes);
		// What the cached buffers hold by how long ago one was last used, in collections.
		uint64_t count = 0, pinned = 0;
		std::array<uint64_t, 4> ages {};
		m_lru_cache.ForEachItemBelow(m_gc_tick, [&](BufferId id) {
			const auto& buffer = m_slot_buffers[id];
			if (buffer.IsZeroCopy()) {
				return;
			}
			count++;
			pinned += buffer.bda_pinned ? buffer.Size() : 0u;
			ages[0] += buffer.Size();
		});
		constexpr std::array<uint64_t, 4> limits {0, 80, 640, 5120};
		for (size_t i = 1; i < limits.size(); i++) {
			if (m_gc_tick < limits[i]) {
				break;
			}
			m_lru_cache.ForEachItemBelow(m_gc_tick - limits[i], [&](BufferId id) {
				const auto& buffer = m_slot_buffers[id];
				ages[i] += buffer.IsZeroCopy() ? 0u : buffer.Size();
			});
		}
		LOGF("BufferAges: %" PRIu64 " buffers %" PRIu64 " MiB, read by address %" PRIu64
		     " MiB | unused for %" PRIu64 " collections %" PRIu64 " MiB, %" PRIu64 " %" PRIu64
		     " MiB, %" PRIu64 " %" PRIu64 " MiB\n",
		     count, ages[0] >> 20u, pinned >> 20u, limits[1], ages[1] >> 20u, limits[2],
		     ages[2] >> 20u, limits[3], ages[3] >> 20u);
	}
	const auto s    = std::exchange(g_copy_buffer_stats, {});
	const auto rate = [seconds](uint64_t value) { return static_cast<double>(value) / seconds; };
	const auto mib  = [&](uint64_t value) { return rate(value) / 1048576.0; };
	LOGF("CopyBuffer: range %d, on the CPU %.1f ms/s with %.0f page faults/s over %.0f pages/s, opened "
	     "first %.0f/s taking %.1f ms/s | sizes: page %.0f/s %.1f MiB/s, 64 KiB %.0f/s %.1f MiB/s, 1 MiB "
	     "%.0f/s %.1f MiB/s, larger %.0f/s %.1f MiB/s | on the GPU %.0f/s %.1f MiB/s, into images %.0f/s\n",
	     CopyRangeEnabled() ? 1 : 0, rate(s.copy_ns) / 1e6, rate(s.faults), rate(s.pages),
	     rate(s.opened), rate(s.open_ns) / 1e6, rate(s.counts[0]), mib(s.bytes[0]), rate(s.counts[1]),
	     mib(s.bytes[1]), rate(s.counts[2]), mib(s.bytes[2]), rate(s.counts[3]), mib(s.bytes[3]),
	     rate(s.on_gpu), mib(s.gpu_bytes), rate(s.to_image));
	if (s.to_image != 0) {
		LOGF("CopyIntoImage: guest %d, copies %" PRIu64 ", also in guest memory %" PRIu64
		     " (%.1f MiB) taking %.2f ms, source read back %" PRIu64 "\n",
		     CopyImageGuestEnabled() ? 1 : 0, s.to_image, s.to_guest,
		     static_cast<double>(s.to_guest_bytes) / 1048576.0,
		     static_cast<double>(s.to_guest_ns) / 1e6, s.to_guest_readbacks);
	}
	const auto percent = [](uint64_t part, uint64_t whole) {
		return whole == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
	};
	LOGF("CopyAlias: alias %d, copies through it %.0f/s, refused %.0f/s | sampled %.1f/s %.1f MiB/s taking "
	     "%.1f ms/s, already the same %.1f%%, different after %" PRIu64 " since the start | fills %.0f/s "
	     "%.1f MiB/s taking %.1f ms/s, through it %.0f/s\n",
	     CopyAliasEnabled() ? 1 : 0, rate(s.alias), rate(s.alias_refused), rate(s.sampled),
	     mib(s.sampled_bytes), rate(s.sampled_ns) / 1e6, percent(s.same_bytes, s.sampled_bytes),
	     g_copy_different, rate(s.fills), mib(s.fill_bytes), rate(s.fill_ns) / 1e6, rate(s.fill_alias));
	LOGF("CopySkip: skip %d, compared %.0f/s %.1f MiB/s taking %.1f ms/s, unchanged %.0f/s | written "
	     "%.0f parts/s %.1f MiB/s (%.1f%% of the bytes) | left to the plain copy: GPU image "
	     "%.0f/s, unmapped %.0f/s, not backed %.0f/s | compared over images %.0f/s %.1f MiB/s\n",
	     CopySkipEnabled() ? 1 : 0, rate(s.compared), mib(s.compared_bytes), rate(s.compare_ns) / 1e6,
	     rate(s.unchanged), rate(s.parts), mib(s.part_bytes), percent(s.part_bytes, s.compared_bytes),
	     rate(s.over_image), rate(s.unmapped), rate(s.not_backed), rate(s.images), mib(s.image_bytes));
	{
		using ::Common::DebugCounters::Counter;
		static uint64_t buffers = 0, textures = 0;
		const auto      now_buffers  = ::Common::DebugCounters::Get(Counter::BufferUploadBytes);
		const auto      now_textures = ::Common::DebugCounters::Get(Counter::TextureUploadBytes);
		LOGF("Uploads: buffers %.1f MiB/s, textures %.1f MiB/s\n", mib(now_buffers - buffers),
		     mib(now_textures - textures));
		buffers  = now_buffers;
		textures = now_textures;
	}
	std::vector<std::pair<uint64_t, CopyTarget>> targets(g_copy_targets.begin(), g_copy_targets.end());
	g_copy_targets.clear();
	const auto shown = std::min<size_t>(targets.size(), 8);
	std::partial_sort(targets.begin(), targets.begin() + static_cast<ptrdiff_t>(shown), targets.end(),
	                  [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
	for (size_t i = 0; i < shown; i++) {
		const auto& [dst, t] = targets[i];
		LOGF("CopyTarget: %zu of %zu dst=0x%016" PRIx64 " last src=0x%016" PRIx64 " size=0x%" PRIx64
		     " %.1f/s %.1f MiB/s, same source again %.0f%%, sampled %.1f MiB already the same %.1f%%, "
		     "buffer %d image %d\n",
		     i + 1, targets.size(), dst, t.src, t.size, rate(t.count), mib(t.bytes),
		     percent(t.repeats, t.count), static_cast<double>(t.sampled_bytes) / 1048576.0,
		     percent(t.same_bytes, t.sampled_bytes), t.buffer ? 1 : 0, t.image ? 1 : 0);
	}
}

void BufferCache::ReportBda() {
	auto& s = g_bda_stats;
	if (!::Common::HostProfile::Enabled()) {
		return;
	}
	const auto now     = std::chrono::steady_clock::now();
	const auto elapsed = std::chrono::duration<double>(now - s.last).count();
	if (elapsed < 5.0) {
		return;
	}
	s.last          = now;
	const auto rate = [elapsed](uint64_t& value) {
		return static_cast<double>(std::exchange(value, 0)) / elapsed;
	};
	ReportCopyBuffer(elapsed);
	ReportDirectRead(elapsed);
	ReportBdaReads(elapsed);
	const auto epochs = m_guest_epoch - std::exchange(s.epoch, m_guest_epoch);
	LOGF("BdaSync: epochs %.0f/s (CPU waits %.0f/s, GPU waits %.0f/s), syncs %.0f/s, with uploads %.0f/s, "
	     "due again %.0f/s, pages %.0f/s in %.0f runs/s %.1f MiB/s, bulk %.1f MiB/s | pages synced "
	     "before: same epoch %.0f/s, previous %.0f/s, within 16 %.0f/s, older or new %.0f/s\n",
	     static_cast<double>(epochs) / elapsed, rate(s.cpu_waits), rate(s.gpu_waits), rate(s.syncs),
	     rate(s.uploads), rate(s.due_again), rate(s.pages), rate(s.runs), rate(s.bytes) / 1048576.0,
	     rate(s.bulk_bytes) / 1048576.0, rate(s.same_epoch), rate(s.last_epoch), rate(s.near_epoch),
	     rate(s.older));
	LOGF("BdaCollect: ranges %.0f/s %.1f MiB/s, buffers visited %.0f/s (%.0f/s without a written page), "
	     "protection calls %.0f/s %.1f MiB/s taking %.1f ms/s\n",
	     rate(s.ranges), rate(s.range_bytes) / 1048576.0, rate(s.visits), rate(s.empty_visits),
	     rate(s.protect_calls), rate(s.protect_bytes) / 1048576.0, rate(s.protect_ns) / 1e6);
	auto&      b      = g_page_batch_stats;
	const auto shared = [elapsed](std::atomic<uint64_t>& value) {
		return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / elapsed;
	};
	LOGF("PageBatch: mode %u, write faults %.0f/s, opened with them %.0f/s repeated, %.0f/s sequential, "
	     "too early %.0f/s | queued ranges %.0f/s merged to %.0f/s | pages last synced in: same frame "
	     "%.0f/s, previous %.0f/s, within 8 %.0f/s, older %.0f/s, never %.0f/s\n",
	     PageBatchMode(), shared(b.faults), shared(b.repeated), shared(b.sequential), shared(b.early),
	     rate(b.ranges), rate(b.merged), rate(s.same_frame), rate(s.last_frame), rate(s.near_frame),
	     rate(s.older_frame), rate(s.first_time));
}

// The guest bytes a left-out page's entry points at may be others from here on.
void BufferCache::QueueBdaRemap(uint64_t vaddr, uint64_t size) {
	if (BdaReadsLevel() != 1 || size == 0) {
		return;
	}
	std::lock_guard lock(m_bda_remapped_mutex);
	m_bda_remapped.Add(vaddr, size);
}

void BufferCache::QueueBdaFallback(uint64_t vaddr, uint64_t size) {
	QueueBdaRemap(vaddr, size);
	if (!BdaFallbackRequested()) {
		return;
	}
	const auto begin = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	const auto end   = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	std::lock_guard lock(m_bda_fallback_mutex);
	m_bda_fallback.Add(begin, end - begin);
}

bool BufferCache::MayReadGuestMemory() const {
	return ZeroCopyEnabled() || BdaFallbackRequested();
}

bool BufferCache::ReadInPlace(uint64_t vaddr, uint64_t size) const {
	return ZeroCopyEnabled() || BdaFallbackRequested() ||
	       (BdaReadsLevel() == 1 && size != 0 &&
	        m_bda_reads.AnySkipped(vaddr >> CACHING_PAGEBITS,
	                               ((vaddr + size - 1) >> CACHING_PAGEBITS) + 1));
}

void BufferCache::ClearBdaFallback(uint64_t vaddr, uint64_t size) {
	QueueBdaRemap(vaddr, size);
	if (!BdaFallbackRequested()) {
		return;
	}
	{
		const auto begin = Common::AlignDown(vaddr, CACHING_PAGESIZE);
		const auto end   = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
		std::lock_guard lock(m_bda_fallback_mutex);
		m_bda_fallback.Subtract(begin, end - begin);
	}
	WriteBdaFallback(vaddr, size, true);
}

// A page-table entry with bit 0 set points at the guest's own bytes (imported backing store):
// shaders read it and still report the page, so a buffer replaces it.
void BufferCache::WriteBdaFallback(uint64_t vaddr, uint64_t size, bool clear) {
	const auto begin      = Common::AlignDown(vaddr, CACHING_PAGESIZE);
	const auto end        = Common::AlignUp(vaddr + size, CACHING_PAGESIZE);
	std::vector<vk::DeviceAddress> run;
	uint64_t                       run_start = 0;
	const auto flush = [&] {
		if (!run.empty()) {
			WriteDataBuffer(m_bda_pagetable_buffer, PageIndex(run_start) * sizeof(vk::DeviceAddress),
			                run.data(), run.size() * sizeof(vk::DeviceAddress));
			run.clear();
		}
	};
	for (auto page = begin; page < end; page += CACHING_PAGESIZE) {
		const auto* owner = m_page_table.Find(page >> PageTable::kPageBits);
		if ((owner != nullptr && *owner) || !(GuestRange {page, CACHING_PAGESIZE}.Valid())) {
			flush();
			continue;
		}
		vk::DeviceAddress entry = 0;
		if (!clear) {
			const auto address = GuestPageAddress(page);
			if (address != 0) {
				entry = address | 1u;
				m_bda_fallback_pages++;
			}
		}
		if (run.empty()) {
			run_start = page;
		}
		run.push_back(entry);
	}
	flush();
}

namespace {
// GPU thread, since the last report. Pages are of 4 KiB unless named otherwise.
struct BdaReadStats {
	uint64_t reports = 0, returned = 0, entries = 0, writes = 0;
	uint64_t skips = 0, left_out = 0, refused = 0, gpu_bytes = 0; // Guest pages of 16 KiB.
	// Level 2: uploaded pages by what is known of them, and the uploaded runs.
	uint64_t watching = 0, read = 0, kept = 0, unowned = 0, unread = 0, unread_gpu = 0;
	uint64_t unread_no_import = 0, runs = 0, runs_unread = 0;
	uint64_t sampled = 0, sampled_bound = 0;
};
BdaReadStats g_bda_read_stats;
} // namespace

vk::DeviceAddress BufferCache::GuestPageAddress(uint64_t vaddr) {
	const auto alias = LibKernel::Memory::ContiguousBackingAlias(vaddr, CACHING_PAGESIZE);
	if (alias == 0 ||
	    ((alias - LibKernel::Memory::BackingAliasBase()) & (CACHING_PAGESIZE - 1)) != 0) {
		return 0;
	}
	const auto address = BackingDeviceAddress(m_graphics, alias);
	return (address & 3u) == 0 ? address : vk::DeviceAddress {0};
}

bool BufferCache::NoteBdaRead(uint64_t vaddr) {
	if (BdaReadsLevel() == 0) {
		return false;
	}
	const bool owned =
	    m_bda_reads.NoteRead(vaddr >> CACHING_PAGEBITS, BdaFrame(), [this](uint64_t page) {
		    g_bda_read_stats.returned++;
		    QueueBdaSync(page << CACHING_PAGEBITS, CACHING_PAGESIZE);
	    });
	g_bda_read_stats.reports += owned ? 1u : 0u;
	return owned;
}

void BufferCache::ReleaseSkippedPages(uint64_t vaddr, uint64_t size) {
	if (BdaReadsLevel() == 0 || size == 0) {
		return;
	}
	m_bda_reads.Release(vaddr >> CACHING_PAGEBITS, ((vaddr + size - 1) >> CACHING_PAGEBITS) + 1,
	                    BdaFrame(), [this](uint64_t page) {
		                    QueueBdaSync(page << CACHING_PAGEBITS, CACHING_PAGESIZE);
	                    });
}

void BufferCache::KeepBdaPages(uint64_t vaddr, uint64_t size, bool forever) {
	if (BdaReadsLevel() == 0 || size == 0) {
		return;
	}
	m_bda_reads.Keep(vaddr >> CACHING_PAGEBITS, ((vaddr + size - 1) >> CACHING_PAGEBITS) + 1,
	                 BdaFrame(), forever, [this](uint64_t page) {
		                 QueueBdaSync(page << CACHING_PAGEBITS, CACHING_PAGESIZE);
	                 });
}

// Whether the page a game write queued stays out of this upload.
bool BufferCache::SkipBdaPage(uint64_t page) {
	const auto use = m_bda_reads.Check(page, BdaFrame());
	if (use == BdaReads::Use::Skipped) {
		g_bda_read_stats.left_out++;
		return true;
	}
	if (use != BdaReads::Use::Unread || BdaReadsLevel() != 1) {
		return false;
	}
	const auto vaddr = page << CACHING_PAGEBITS;
	if (m_memory_tracker.IsRegionGpuModified(vaddr, CACHING_PAGESIZE)) {
		g_bda_read_stats.gpu_bytes++;
		return false;
	}
	if (GuestPageAddress(vaddr) == 0) {
		g_bda_read_stats.refused++;
		KeepBdaPages(vaddr, CACHING_PAGESIZE, false);
		return false;
	}
	m_bda_reads.Skip(page, BdaFrame());
	g_bda_read_stats.skips++;
	g_bda_read_stats.left_out++;
	return true;
}

// Points the changed pages' table entries at their buffer or at guest memory, in one copy.
void BufferCache::WriteChangedBdaEntries() {
	if (!m_bda_reads.HasChanges()) {
		return;
	}
	KYTY_HOST_SCOPE("bda.entries");
	std::vector<vk::DeviceAddress> entries;
	std::vector<vk::BufferCopy>    regions;
	for (const auto page: m_bda_reads.TakeChanged()) {
		const auto  state = m_bda_reads.StateOf(page);
		const auto* owner = m_page_table.Find(page);
		if (state == BdaReads::State::None || owner == nullptr || !*owner) {
			continue; // Unregistering wrote the entry.
		}
		const auto        vaddr  = page << CACHING_PAGEBITS;
		const auto&       buffer = m_slot_buffers[*owner];
		vk::DeviceAddress entry  = buffer.BufferDeviceAddress() + (vaddr - buffer.CpuAddress());
		if (state == BdaReads::State::Watched) {
			entry |= 1u;
		} else if (state == BdaReads::State::Skipped) {
			if (const auto address = GuestPageAddress(vaddr); address != 0) {
				entry = address | 1u;
			} else {
				KeepBdaPages(vaddr, CACHING_PAGESIZE, false);
			}
		}
		const auto source = entries.size() * sizeof(vk::DeviceAddress);
		const auto target = PageIndex(vaddr) * sizeof(vk::DeviceAddress);
		entries.push_back(entry);
		if (!regions.empty() && regions.back().dstOffset + regions.back().size == target) {
			regions.back().size += sizeof(vk::DeviceAddress);
		} else {
			regions.emplace_back(source, target, sizeof(vk::DeviceAddress));
		}
	}
	if (entries.empty()) {
		return;
	}
	g_bda_read_stats.entries += entries.size();
	g_bda_read_stats.writes++;
	const auto offset = m_staging_buffer.Copy(entries.data(), entries.size() * sizeof(entries[0]), 8);
	for (auto& region: regions) {
		region.srcOffset += offset;
	}
	m_scheduler.EndRendering();
	const auto              command = m_scheduler.Current().Handle();
	const vk::MemoryBarrier before {
	    .srcAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite,
	    .dstAccessMask = vk::AccessFlagBits::eTransferWrite};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eTransfer, vk::DependencyFlagBits::eByRegion,
	                        1, &before, 0, nullptr, 0, nullptr);
	command.copyBuffer(m_staging_buffer.Handle(), m_bda_pagetable_buffer.Handle(),
	                   static_cast<uint32_t>(regions.size()), regions.data());
	const vk::MemoryBarrier after {.srcAccessMask = vk::AccessFlagBits::eTransferWrite,
	                               .dstAccessMask = vk::AccessFlagBits::eMemoryRead |
	                                                vk::AccessFlagBits::eMemoryWrite};
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eAllCommands,
	                        vk::DependencyFlagBits::eByRegion, 1, &after, 0, nullptr, 0, nullptr);
}

// KYTY_BDA_READS=2: sorts the pages of an uploaded run by whether shaders read them.
void BufferCache::MeasureBdaRun(uint64_t vaddr, uint64_t size) {
	auto& stats  = g_bda_read_stats;
	bool  unread = true;
	stats.runs++;
	for (auto begin = vaddr; begin < vaddr + size;) {
		const auto page  = begin >> CACHING_PAGEBITS;
		const auto end   = std::min((page + 1) << CACHING_PAGEBITS, vaddr + size);
		const auto count = (end - begin) / TRACKER_PAGE_SIZE;
		const auto use   = m_bda_reads.Check(page, BdaFrame());
		auto*      field = &stats.unowned;
		switch (use) {
			case BdaReads::Use::Watching: field = &stats.watching; break;
			case BdaReads::Use::Read: field = &stats.read; break;
			case BdaReads::Use::Kept: field = &stats.kept; break;
			case BdaReads::Use::Unread: {
				const auto start = page << CACHING_PAGEBITS;
				field = m_memory_tracker.IsRegionGpuModified(start, CACHING_PAGESIZE) ? &stats.unread_gpu
				        : LibKernel::Memory::ContiguousBackingAlias(start, CACHING_PAGESIZE) == 0
				            ? &stats.unread_no_import
				            : &stats.unread;
				break;
			}
			default: break;
		}
		*field += count;
		if (field != &stats.unread) {
			unread = false;
		} else if (m_bda_sampling) {
			m_bda_sample_unread.Add(begin, end - begin);
		}
		begin = end;
	}
	stats.runs_unread += unread ? 1u : 0u;
}

// KYTY_BDA_READS=2: how many pages that could be left out ordinary bindings use in the same frame;
// their upload would only move there.
void BufferCache::SampleBdaBindings() {
	const bool sampling = BdaFrame() % 16u == 0;
	if (m_bda_sampling && !sampling) {
		m_bda_sample_unread.ForEach([this](uint64_t begin, uint64_t end) {
			for (auto page = begin; page < end; page += TRACKER_PAGE_SIZE) {
				g_bda_read_stats.sampled++;
				g_bda_read_stats.sampled_bound +=
				    m_bda_sample_bound.Intersects(page, TRACKER_PAGE_SIZE) ? 1u : 0u;
			}
		});
		m_bda_sample_unread = {};
		m_bda_sample_bound  = {};
	}
	m_bda_sampling = sampling;
}

void BufferCache::ReportBdaReads(double seconds) {
	if (BdaReadsLevel() == 0) {
		return;
	}
	const auto s     = std::exchange(g_bda_read_stats, {});
	const auto rate  = [seconds](uint64_t value) { return static_cast<double>(value) / seconds; };
	const auto pages = s.watching + s.read + s.kept + s.unowned + s.unread + s.unread_gpu +
	                   s.unread_no_import;
	const auto share = [](uint64_t part, uint64_t whole) {
		return whole == 0 ? 0.0 : 100.0 * static_cast<double>(part) / static_cast<double>(whole);
	};
	LOGF("BdaReads: level %d, read reports %.0f/s, table entries %.0f/s in %.0f writes/s | left out now "
	     "%zu pages of 16 KiB (new %.0f/s, back after a read %.0f/s), kept out of uploads %.0f/s, not "
	     "possible: GPU bytes %.0f/s, no import %.0f/s\n",
	     BdaReadsLevel(), rate(s.reports), rate(s.entries), rate(s.writes), m_bda_reads.SkippedCount(),
	     rate(s.skips), rate(s.returned), rate(s.left_out), rate(s.gpu_bytes), rate(s.refused));
	if (BdaReadsLevel() == 2) {
		LOGF("BdaReads: uploaded pages %.0f/s: could stay out %.1f%% | read by shaders %.1f%%, still "
		     "watched %.1f%%, kept %.1f%%, GPU bytes %.1f%%, no import %.1f%%, no buffer %.1f%% | runs "
		     "%.0f/s, wholly able to stay out %.1f%% | of those pages also bound in the frame %.1f%% of "
		     "%" PRIu64 "\n",
		     rate(pages), share(s.unread, pages), share(s.read, pages), share(s.watching, pages),
		     share(s.kept, pages), share(s.unread_gpu, pages), share(s.unread_no_import, pages),
		     share(s.unowned, pages), rate(s.runs), share(s.runs_unread, s.runs),
		     share(s.sampled_bound, s.sampled), s.sampled);
	}
}

void BufferCache::SynchronizeBda(const RangeSet& mapped) {
	if (BdaReadsLevel() == 2) {
		SampleBdaBindings();
	} else if (BdaReadsLevel() == 1) {
		const auto remapped = [this] {
			std::lock_guard lock(m_bda_remapped_mutex);
			return std::exchange(m_bda_remapped, {});
		}();
		remapped.ForEach(
		    [this](uint64_t begin, uint64_t end) { ReleaseSkippedPages(begin, end - begin); });
	}
	CollectBda(mapped);
	WriteChangedBdaEntries();
}

void BufferCache::CollectBda(const RangeSet& mapped) {
	ApplyCpuPatches();
	if (BdaFallbackRequested()) {
		const auto fallback = [this] {
			std::lock_guard lock(m_bda_fallback_mutex);
			return std::exchange(m_bda_fallback, {});
		}();
		fallback.ForEach([&](uint64_t begin, uint64_t end) {
			mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
				WriteBdaFallback(start, finish - start, false);
			});
		});
		if (m_bda_fallback_pages != m_bda_fallback_logged &&
		    (m_bda_fallback_pages >> 16u) != (m_bda_fallback_logged >> 16u)) {
			LOGF("BdaFallback: %" PRIu64 " page entries written (%" PRIu64 " MiB)\n",
			     m_bda_fallback_pages, (m_bda_fallback_pages * CACHING_PAGESIZE) >> 20u);
		}
		m_bda_fallback_logged = m_bda_fallback_pages;
	}
	KYTY_HOST_SCOPE("bda.sync");
	const bool profiled = ::Common::HostProfile::Detailed();
	g_bda_stats.syncs++;
	bool cpu_due = false;
	if (BdaEpochEnabled()) {
		if (m_bda_epoch != m_guest_epoch) {
			cpu_due = true;
			// A game thread may be about to queue pages it has opened already. Look again before the
			// next commands, a few times at most: some of these threads wait for this one.
			if (m_bda_cpu_writers.load(std::memory_order_acquire) == 0 || ++m_bda_epoch_attempts >= 4) {
				m_bda_epoch          = m_guest_epoch;
				m_bda_epoch_attempts = 0;
			} else {
				g_bda_stats.due_again++;
			}
		}
	}
	std::array<RangeSet, 2> queued;
	{
		std::lock_guard lock(m_bda_sync_mutex);
		std::swap(queued[0], m_bda_sync);
		if (cpu_due) {
			std::swap(queued[1], m_bda_sync_cpu);
		}
	}
	if (queued[0].Empty() && queued[1].Empty()) {
		return;
	}
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	const auto collect_all = [&](uint64_t begin, uint64_t end) {
		g_bda_stats.ranges++;
		g_bda_stats.range_bytes += end - begin;
		mapped.ForEachInRange(begin, end - begin, [&](uint64_t start, uint64_t finish) {
			auto it = m_buffers.upper_bound(start);
			if (it != m_buffers.begin()) {
				--it;
			}
			for (; it != m_buffers.end() && it->first < finish; ++it) {
				auto&      buffer = m_slot_buffers[it->second];
				const auto first  = std::max(buffer.CpuAddress(), start);
				const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), finish);
				if (first < last && !buffer.IsZeroCopy()) {
					const auto known = copies.size();
					// Reads follow every range's protection; a write in between re-queues its page.
					m_memory_tracker.ForEachUploadRange(
					    first, last - first, false,
					    [&](uint64_t address, uint64_t bytes) noexcept {
						    if (uploads.empty() || uploads.back().buffer != &buffer) {
							    uploads.push_back({&buffer, 0});
						    }
						    copies.emplace_back(total_size, buffer.Offset(address), bytes);
						    uploads.back().end = copies.size();
						    total_size += bytes;
						    if (profiled) {
							    g_bda_stats.AddRun(address, bytes, m_guest_epoch, m_gc_tick);
						    }
					    },
					    []() noexcept {});
					g_bda_stats.visits++;
					g_bda_stats.empty_visits += copies.size() == known ? 1u : 0u;
				}
			}
		});
	};
	const auto collect = [&](uint64_t begin, uint64_t end) {
		if (BdaReadsLevel() != 1) {
			collect_all(begin, end);
			return;
		}
		// Pages left out stay open and CPU-written: a binding that uses them uploads them.
		for (auto page = begin >> CACHING_PAGEBITS; (page << CACHING_PAGEBITS) < end; ++page) {
			if (!SkipBdaPage(page)) {
				continue;
			}
			if (const auto start = page << CACHING_PAGEBITS; begin < start) {
				collect_all(begin, start);
			}
			begin = std::min(end, (page + 1) << CACHING_PAGEBITS);
		}
		if (begin < end) {
			collect_all(begin, end);
		}
	};
	{
		KYTY_HOST_SCOPE("bda.collect"); // Protects the pages again.
		const auto protect_before = t_protect_calls;
		if ((PageBatchMode() & 1u) == 0) {
			for (const auto& ranges: queued) {
				ranges.ForEach(collect);
			}
		} else {
			// Ranges close together are collected as one span: it still uploads only the written
			// pages, and one protection call covers the clean pages between them.
			constexpr uint64_t MaxGap = 32 * TRACKER_PAGE_SIZE;
			for (const auto& ranges: queued) {
				uint64_t   begin = 0;
				uint64_t   end   = 0;
				const auto flush = [&] {
					if (begin != end) {
						g_page_batch_stats.merged++;
						collect(begin, end);
					}
				};
				ranges.ForEach([&](uint64_t first, uint64_t last) {
					g_page_batch_stats.ranges++;
					if (begin != end && first - end <= MaxGap) {
						end = last;
						return;
					}
					flush();
					begin = first;
					end   = last;
				});
				flush();
			}
		}
		g_bda_stats.protect_ns += t_protect_calls.ns - protect_before.ns;
		g_bda_stats.protect_calls += t_protect_calls.calls - protect_before.calls;
		g_bda_stats.protect_bytes += t_protect_calls.bytes - protect_before.bytes;
	}
	if (copies.empty()) {
		return;
	}
	if (profiled && BdaReadsLevel() == 2) {
		size_t index = 0;
		for (const auto& upload: uploads) {
			for (; index < upload.end; ++index) {
				// Whole new buffers would hide the pages games keep writing, as in AddRun.
				if (copies[index].size <= 1024 * 1024) {
					MeasureBdaRun(upload.buffer->CpuAddress() + copies[index].dstOffset,
					              copies[index].size);
				}
			}
		}
	}
	g_bda_stats.uploads++;
	KYTY_HOST_SCOPE("bda.upload");
	if (total_size <= m_staging_buffer.Size()) {
		UploadCopies(uploads, copies, total_size);
		return;
	}
	// More than the staging ring holds: in parts, instead of one temporary copy of all of it.
	constexpr uint64_t          PartSize = 128 * MiB;
	std::vector<vk::BufferCopy> part_copies;
	std::vector<BufferUpload>   part_uploads;
	uint64_t                    part_size = 0;
	const auto                  flush     = [&] {
		UploadCopies(part_uploads, part_copies, part_size);
		part_copies.clear();
		part_uploads.clear();
		part_size = 0;
	};
	size_t next = 0;
	for (const auto& upload: uploads) {
		for (; next < upload.end; ++next) {
			const auto& copy = copies[next];
			for (uint64_t done = 0; done < copy.size;) {
				const auto bytes = std::min<uint64_t>(copy.size - done, PartSize - part_size);
				if (part_uploads.empty() || part_uploads.back().buffer != upload.buffer) {
					part_uploads.push_back({upload.buffer, 0});
				}
				part_copies.emplace_back(part_size, copy.dstOffset + done, bytes);
				part_uploads.back().end = part_copies.size();
				part_size += bytes;
				done += bytes;
				if (part_size == PartSize) {
					flush();
				}
			}
		}
	}
	flush();
}

namespace {
struct PreciseAccess {
	bool                                         active     = false;
	bool                                         is_write   = false;
	uint64_t                                     page       = 0;
	uint64_t                                     fault      = 0;
	uint64_t                                     generation = 0;
	uint64_t                                     store_end  = 0; // Bytes the store writes.
	alignas(64) std::array<uint8_t, TRACKER_PAGE_SIZE> before {};
	alignas(64) std::array<uint8_t, TRACKER_PAGE_SIZE> after {};
};
thread_local PreciseAccess t_precise_access;

struct PreciseStats {
	std::atomic<uint64_t> accesses {0};
	std::atomic<uint64_t> writes {0};
	std::atomic<uint64_t> reads {0};
	std::atomic<uint64_t> unchanged {0};
	std::atomic<uint64_t> patched_runs {0};
	std::atomic<uint64_t> patched_bytes {0};
	std::atomic<uint64_t> fallbacks {0};
	std::atomic<uint64_t> raced {0};
	std::atomic<uint64_t> budget_rejects {0};
	std::atomic<uint64_t> store_budget_rejects {0};
	std::atomic<uint64_t> uploads {0};
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
};
PreciseStats g_precise_stats;

uint32_t PreciseBudget() {
	static const uint32_t budget = [] {
		// Only the Windows exception filter arms single steps.
		const char* text = KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		                       ? std::getenv("KYTY_PRECISE_FAULTS")
		                       : nullptr;
		if (text == nullptr) {
			return uint32_t {0};
		}
		const auto value = std::strtoul(text, nullptr, 10);
		if (value == 0) {
			return uint32_t {0};
		}
		// 1 picks the default per-page budget; larger values set it.
		return value == 1 ? uint32_t {2048} : static_cast<uint32_t>(value);
	}();
	return budget;
}
// KYTY_PRECISE_STORES=N: a plain store may overwrite GPU-written bytes without a readback, up to
// N times per page per second (1 picks the default). Each keeps the page protected, so a page
// stored to more often is cheaper to read back once and hand to the CPU.
uint32_t PreciseStoreBudget() {
	static const uint32_t budget = [] {
		const char* text = std::getenv("KYTY_PRECISE_STORES");
		if (text == nullptr) {
			return uint32_t {0};
		}
		const auto value = std::strtoul(text, nullptr, 10);
		return value == 1 ? uint32_t {64} : static_cast<uint32_t>(value);
	}();
	return budget;
}
} // namespace

bool BufferCache::PreciseFaultsEnabled() {
	return PreciseBudget() != 0;
}

bool BufferCache::BeginPreciseAccess(uint64_t fault_vaddr, bool is_write, uint32_t store_width) {
	auto& state = t_precise_access;
	// Zero-copy pages have no GPU-written bytes on record, only pending pages: every access waits.
	if (state.active || !PreciseFaultsEnabled() || ZeroCopyEnabled()) {
		return false;
	}
	const auto page = Common::AlignDown(fault_vaddr, TRACKER_PAGE_SIZE);
	// A page the GPU never wrote needs no readback; the usual path is cheaper.
	if (!m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
		return false;
	}
	// The host reports one byte. A load may read a few more, so reads keep clear of GPU bytes
	// for a cache line; a write that reaches GPU bytes is caught after it runs.
	const auto probe_end = std::min(page + TRACKER_PAGE_SIZE, fault_vaddr + (is_write ? 1 : 64));
	// A plain store replaces its bytes whatever the GPU wrote there.
	bool plain_store = is_write && store_width != 0 && PreciseStoreBudget() != 0;
	if (plain_store) {
		const auto epoch = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::seconds>(
		        std::chrono::steady_clock::now().time_since_epoch())
		        .count());
		std::scoped_lock lock(m_precise_budget_mutex);
		if (epoch != m_precise_store_epoch) {
			m_precise_store_budget.clear();
			m_precise_store_epoch = epoch;
		}
		if (++m_precise_store_budget[page] > PreciseStoreBudget()) {
			g_precise_stats.store_budget_rejects.fetch_add(1, std::memory_order_relaxed);
			plain_store = false;
		}
	}
	if (!plain_store) {
		std::shared_lock lock(m_gpu_modified_mutex);
		if (m_gpu_modified_ranges.Intersects(fault_vaddr, probe_end - fault_vaddr)) {
			return false;
		}
	}
	{
		const auto epoch = static_cast<uint64_t>(
		    std::chrono::duration_cast<std::chrono::seconds>(
		        std::chrono::steady_clock::now().time_since_epoch())
		        .count());
		std::scoped_lock lock(m_precise_budget_mutex);
		if (epoch != m_precise_budget_epoch) {
			m_precise_budget.clear();
			m_precise_budget_epoch = epoch;
		}
		// A page written over and over is cheaper to read back once and leave unprotected.
		if (++m_precise_budget[page] > PreciseBudget()) {
			g_precise_stats.budget_rejects.fetch_add(1, std::memory_order_relaxed);
			return false;
		}
	}
	state.generation = PublishSeq(page).load(std::memory_order_acquire);
	if ((state.generation & 1u) != 0u) {
		return false; // A download is writing the page.
	}
	if (!LibKernel::Memory::TryReadBacking(page, state.before.data(), TRACKER_PAGE_SIZE)) {
		return false;
	}
	if (!m_page_manager.OpenPage(page)) {
		return false;
	}
	state.active    = true;
	state.is_write  = is_write;
	state.page      = page;
	state.fault     = fault_vaddr;
	state.store_end = plain_store ? std::min(page + TRACKER_PAGE_SIZE, fault_vaddr + store_width)
	                              : fault_vaddr;
	g_precise_stats.accesses.fetch_add(1, std::memory_order_relaxed);
	(is_write ? g_precise_stats.writes : g_precise_stats.reads).fetch_add(1, std::memory_order_relaxed);
	return true;
}

bool BufferCache::EndPreciseAccess() {
	auto& state = t_precise_access;
	if (!state.active) {
		return false;
	}
	state.active = false;
	m_page_manager.ClosePage(state.page);
	if (!LibKernel::Memory::TryReadBacking(state.page, state.after.data(), TRACKER_PAGE_SIZE)) {
		EXIT("BufferCache: failed to read back a precisely accessed page 0x%016" PRIx64 "\n",
		     state.page);
	}
	// A download that published while the page was open changed bytes the CPU did not write.
	const bool raced =
	    PublishSeq(state.page).load(std::memory_order_acquire) != state.generation;
	if (raced) {
		g_precise_stats.raced.fetch_add(1, std::memory_order_relaxed);
	}

	// Changed runs, joined across gaps shorter than a cache line.
	std::vector<std::pair<uint64_t, uint64_t>> runs;
	for (uint64_t i = 0; i < TRACKER_PAGE_SIZE;) {
		if (std::memcmp(state.before.data() + i, state.after.data() + i, 8) == 0) {
			i += 8;
			continue;
		}
		for (uint64_t j = i; j < i + 8; j++) {
			if (state.before[j] == state.after[j]) {
				continue;
			}
			if (!runs.empty() && j - runs.back().second < 64) {
				runs.back().second = j + 1;
			} else {
				runs.emplace_back(j, j + 1);
			}
		}
		i += 8;
	}
	// The store's own bytes count as written even where it wrote the value already there.
	if (state.store_end > state.fault) {
		runs.emplace_back(state.fault - state.page, state.store_end - state.page);
		std::sort(runs.begin(), runs.end());
		std::vector<std::pair<uint64_t, uint64_t>> merged;
		for (const auto& run: runs) {
			if (!merged.empty() && run.first <= merged.back().second) {
				merged.back().second = std::max(merged.back().second, run.second);
			} else {
				merged.push_back(run);
			}
		}
		runs = std::move(merged);
	}
	if (runs.empty()) {
		g_precise_stats.unchanged.fetch_add(1, std::memory_order_relaxed);
		return true;
	}

	bool queued = false;
	for (const auto& [first, last]: runs) {
		const auto vaddr = state.page + first;
		const auto size  = last - first;
		bool       overlap = raced;
		if (!overlap) {
			// GPU bytes inside the store are replaced; GPU bytes elsewhere in the run would need
			// the readback.
			std::shared_lock lock(m_gpu_modified_mutex);
			const auto store_first = state.fault;
			const auto store_last  = state.store_end;
			m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t begin, uint64_t end) {
				if (begin < store_first || end > store_last) {
					overlap = true;
				}
			});
		}
		if (overlap) {
			// The CPU wrote over bytes only the GPU copy holds: take the usual readback, then
			// put the CPU's bytes back over the downloaded ones.
			g_precise_stats.fallbacks.fetch_add(1, std::memory_order_relaxed);
			m_memory_tracker.InvalidateRegion(
			    vaddr, size, [this, vaddr, size] { ReadMemory(vaddr, size, true, "precise-overlap"); });
			PublishBacking(vaddr, state.after.data() + first, size);
			QueueBdaSync(vaddr, size);
			continue;
		}
		g_precise_stats.patched_runs.fetch_add(1, std::memory_order_relaxed);
		g_precise_stats.patched_bytes.fetch_add(size, std::memory_order_relaxed);
		std::scoped_lock lock(m_cpu_patch_mutex);
		m_cpu_patches.Add(vaddr, size);
		queued = true;
	}
	if (queued) {
		m_cpu_patches_pending.store(true, std::memory_order_release);
	}
	return true;
}

namespace {
using SharedClock = std::chrono::steady_clock;

struct SharedStep {
	bool     active  = false;
	bool     writes  = false;
	bool     restore = false; // The base register; the instruction did not replace it.
	uint8_t  base    = 0;
	uint64_t value   = 0;
	uint64_t vaddr   = 0;
	uint64_t size    = 0;
};
thread_local SharedStep t_shared_step;

enum SharedReason : int {
	SharedOff,         // Would have been served with KYTY_SHARED_ACCESS=1.
	SharedGpuLoad,     // Loads GPU-written bytes: a real wait.
	SharedGpuStore,    // Plain store over GPU-written bytes: served with KYTY_SHARED_ACCESS=2.
	SharedGpuOther,    // Another store that touches GPU-written bytes.
	SharedUnderWay,    // Touches bytes a download is bringing in.
	SharedUndecoded,   // Not one plain access of its own (string instructions, two operands).
	SharedFixedBase,   // Its address cannot be moved to the alias.
	SharedCrossesPage,
	SharedBusyPage,    // Too many accesses to the page in a short time.
	SharedNoAlias,
	SharedReasonCount
};
constexpr const char* SharedReasonNames[SharedReasonCount] = {
    "switched-off", "gpu-load",   "gpu-plain-store", "gpu-other-store", "under-way",
    "undecoded",    "fixed-base", "crosses-page",    "busy-page",       "no-alias"};

struct SharedStats {
	std::atomic<uint64_t> loads {0}, stores {0}, over_gpu {0}, steps {0}, ns {0}, asked {0};
	struct Reason {
		std::atomic<uint64_t> count {0}, ns {0};
	};
	std::array<Reason, SharedReasonCount> waits {};
	SharedClock::time_point               last = SharedClock::now();
};
SharedStats g_shared_stats;

// Accesses per page and time window. After SharedCopyAfter the GPU thread copies the page out, so
// it opens while the accesses go on; a page used far more than that waits as before.
struct SharedPage {
	std::atomic<uint64_t> tag {0};
	std::atomic<uint32_t> count {0};
};
constexpr int64_t  SharedWindowMs   = 64;
constexpr uint32_t SharedCopyAfter  = 64;
constexpr uint32_t SharedPageBudget = 4096;
std::array<SharedPage, 1024> g_shared_pages {};

uint32_t CountSharedAccess(uint64_t page) {
	const auto window = static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::milliseconds>(SharedClock::now().time_since_epoch())
	        .count() / SharedWindowMs);
	const auto number = page / TRACKER_PAGE_SIZE;
	const auto tag    = (number << 24u) ^ (window & 0xffffffu);
	auto&      slot   = g_shared_pages[(number * 0x9e3779b97f4a7c15ull) >> 54u];
	auto       seen   = slot.tag.load(std::memory_order_relaxed);
	if (seen != tag && slot.tag.compare_exchange_strong(seen, tag, std::memory_order_relaxed)) {
		slot.count.store(0, std::memory_order_relaxed);
	}
	return slot.count.fetch_add(1, std::memory_order_relaxed) + 1;
}

// One host access for the widths the guest's own instruction would make atomic.
void StoreAlias(uint64_t alias, const uint8_t* value, uint32_t size) {
	const auto store = [&]<typename T>(T) {
		T typed {};
		std::memcpy(&typed, value, sizeof(typed));
		*reinterpret_cast<volatile T*>(alias) = typed;
	};
	switch (size) {
		case 1: store(uint8_t {}); break;
		case 2: store(uint16_t {}); break;
		case 4: store(uint32_t {}); break;
		case 8: store(uint64_t {}); break;
		case 16:
			_mm_storeu_si128(reinterpret_cast<__m128i*>(alias),
			                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(value)));
			break;
		default: std::memcpy(reinterpret_cast<void*>(alias), value, size); break;
	}
}

bool LoadAlias(uint64_t alias, uint32_t size, uint64_t& value) {
	switch (size) {
		case 1: value = *reinterpret_cast<const volatile uint8_t*>(alias); return true;
		case 2: value = *reinterpret_cast<const volatile uint16_t*>(alias); return true;
		case 4: value = *reinterpret_cast<const volatile uint32_t*>(alias); return true;
		case 8: value = *reinterpret_cast<const volatile uint64_t*>(alias); return true;
		default: return false;
	}
}

// The kinds of instructions that had to wait although the wait was not for their bytes.
void LogSharedInstruction(SharedReason reason, const char* name, uint32_t size) {
	static std::mutex                      mutex;
	static std::unordered_set<std::string> seen;
	if (reason != SharedUndecoded && reason != SharedFixedBase && reason != SharedNoAlias &&
	    reason != SharedGpuOther) {
		return;
	}
	const std::scoped_lock lock(mutex);
	if (seen.size() < 64 &&
	    seen.insert(std::string(SharedReasonNames[reason]) + " " + name).second) {
		LOGF("SharedAccess: %s instruction: %s, %u bytes\n", SharedReasonNames[reason], name, size);
	}
}
} // namespace

int BufferCache::SharedAccessLevel() {
	static const int level = [] {
		const char* text = std::getenv("KYTY_SHARED_ACCESS");
		const auto  value =
		    text == nullptr ? 0 : static_cast<int>(std::strtol(text, nullptr, 10));
		// Zero-copy pages have no GPU-written bytes on record, and precise faults open pages.
		return PreciseFaultsEnabled() || ZeroCopyRequested() ? 0 : std::clamp(value, 0, 2);
	}();
	return level;
}

bool BufferCache::SharedAccessWatched() {
	return SharedAccessLevel() != 0 || (::Common::HostProfile::Detailed() && !ZeroCopyRequested());
}

BufferCache::SharedWait::~SharedWait() {
	if (reason >= 0) {
		auto& wait = g_shared_stats.waits[static_cast<size_t>(reason)];
		wait.count.fetch_add(1, std::memory_order_relaxed);
		wait.ns.fetch_add(NsSince(start), std::memory_order_relaxed);
	}
}

std::shared_ptr<BufferCache::Unpublished> BufferCache::BeginUnpublished() {
	auto             entry = std::make_shared<Unpublished>();
	std::unique_lock lock(m_gpu_modified_mutex);
	std::erase_if(m_unpublished, [](const auto& old) {
		return old->done.load(std::memory_order_acquire);
	});
	m_unpublished.push_back(entry);
	return entry;
}

bool BufferCache::IsUnpublished(uint64_t vaddr, uint64_t size) const {
	return std::ranges::any_of(m_unpublished, [&](const auto& entry) {
		return !entry->done.load(std::memory_order_acquire) && entry->bytes.Intersects(vaddr, size);
	});
}

bool BufferCache::TrySharedAccess(uint64_t fault_vaddr, bool is_write, void* native_context,
                                  SharedWait&                                    wait,
                                  const std::function<void(uint64_t, uint64_t)>& invalidate) {
	namespace Emulator = Loader::X64InstructionEmulator;
	const auto page = Common::AlignDown(fault_vaddr, TRACKER_PAGE_SIZE);
	// Without GPU-written bytes there is nothing to wait for; the usual path is cheaper.
	if (t_shared_step.active || !m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
		return false;
	}
	wait.start = SharedClock::now();
	Emulator::MemoryAccess access;
	const auto             reject = [&](SharedReason reason) {
        wait.reason = reason;
        LogSharedInstruction(reason, access.name, access.size);
        return false;
	};
	if (!Emulator::DecodeAccess(native_context, access) || fault_vaddr < access.address ||
	    fault_vaddr - access.address >= access.size || (is_write && !access.writes)) {
		return reject(SharedUndecoded);
	}
	if (access.address < page || access.size > page + TRACKER_PAGE_SIZE - access.address) {
		return reject(SharedCrossesPage);
	}
	const auto level = SharedAccessLevel();
	// What the access touches. Under the lock: a download takes its bytes under the exclusive one,
	// so a store recorded while it is held is either seen by the download or waits for it.
	const auto touches = [&]() -> int {
		if (IsUnpublished(access.address, access.size)) {
			return SharedUnderWay;
		}
		if (!m_gpu_modified_ranges.Intersects(access.address, access.size)) {
			return -1;
		}
		if (level >= 2) {
			std::scoped_lock patch_lock(m_cpu_patch_mutex);
			if (m_cpu_patches.Contains(access.address, access.size)) {
				return -1; // A game thread stored these bytes since.
			}
		}
		if (!access.writes) {
			return SharedGpuLoad;
		}
		return access.plain_store ? SharedGpuStore : SharedGpuOther;
	};
	const auto allowed = [level](int found) {
		return found == -1 || (found == SharedGpuStore && level >= 2);
	};
	{
		std::shared_lock lock(m_gpu_modified_mutex);
		const auto       found = touches();
		if (!allowed(found)) {
			lock.unlock();
			return reject(static_cast<SharedReason>(found));
		}
	}
	const bool direct = access.plain_store || access.plain_load;
	if (!direct && !access.redirectable) {
		return reject(SharedFixedBase);
	}
	const auto alias = LibKernel::Memory::ContiguousBackingAlias(access.address, access.size);
	if (alias == 0) {
		return reject(SharedNoAlias);
	}
	if (level == 0) {
		return reject(SharedOff);
	}
	const auto count = CountSharedAccess(page);
	if (count == SharedCopyAfter) {
		RequestSharedCopy(page);
	}
	if (count > SharedPageBudget) {
		return reject(SharedBusyPage);
	}

	auto& stats = g_shared_stats;
	if (access.writes) {
		// Before, for the images' own GPU data, and again after, for one uploaded in between.
		invalidate(access.address, access.size);
	}
	if (!direct) {
		auto& step   = t_shared_step;
		step.writes  = access.writes;
		step.restore = !access.base_replaced;
		step.base    = access.base_register;
		step.value   = access.base_value;
		step.vaddr   = access.address;
		step.size    = access.size;
		Emulator::SetRegister(native_context, step.base, step.value + (alias - access.address));
		if (!::Common::HostException::RequestSingleStep(native_context)) {
			Emulator::SetRegister(native_context, step.base, step.value);
			return reject(SharedFixedBase);
		}
		step.active = true;
		stats.steps.fetch_add(1, std::memory_order_relaxed);
	} else if (access.plain_store) {
		{
			std::shared_lock lock(m_gpu_modified_mutex);
			const auto       found = touches();
			if (!allowed(found)) {
				lock.unlock();
				return reject(static_cast<SharedReason>(found));
			}
			StoreAlias(alias, access.value.data(), access.size);
			std::scoped_lock patch_lock(m_cpu_patch_mutex);
			m_cpu_patches.Add(access.address, access.size);
			m_cpu_patches_pending.store(true, std::memory_order_release);
			if (found == SharedGpuStore) {
				stats.over_gpu.fetch_add(1, std::memory_order_relaxed);
			}
		}
		invalidate(access.address, access.size);
		Emulator::SkipInstruction(native_context, access.length);
	} else {
		uint64_t value = 0;
		if (!LoadAlias(alias, access.size, value)) {
			return reject(SharedUndecoded);
		}
		Emulator::SetRegister(native_context, access.load_register, value);
		Emulator::SkipInstruction(native_context, access.length);
	}
	(access.writes ? stats.stores : stats.loads).fetch_add(1, std::memory_order_relaxed);
	stats.ns.fetch_add(NsSince(wait.start), std::memory_order_relaxed);
	return true;
}

bool BufferCache::EndSharedStep(void* native_context, uint64_t& vaddr, uint64_t& size) {
	auto& step = t_shared_step;
	if (!step.active) {
		return false;
	}
	step.active = false;
	if (step.restore) {
		Loader::X64InstructionEmulator::SetRegister(native_context, step.base, step.value);
	}
	vaddr = step.vaddr;
	size  = step.writes ? step.size : 0;
	if (step.writes) {
		std::scoped_lock lock(m_cpu_patch_mutex);
		m_cpu_patches.Add(step.vaddr, step.size);
		m_cpu_patches_pending.store(true, std::memory_order_release);
	}
	return true;
}

void BufferCache::RequestSharedCopy(uint64_t page) {
	if (!CopyReadbacks()) {
		return; // The page then waits as before once its budget is used up.
	}
	g_shared_stats.asked.fetch_add(1, std::memory_order_relaxed);
	m_scheduler.Context().GetGpu().SendCommand([this, page] {
		PollCopies();
		if (!IsRegionRegistered(page, TRACKER_PAGE_SIZE) ||
		    !IsRegionGpuModified(page, TRACKER_PAGE_SIZE) ||
		    HasUnpublishedCopy(page, TRACKER_PAGE_SIZE) ||
		    !m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE)) {
			return;
		}
		const auto buffer_id = FindBuffer(page, TRACKER_PAGE_SIZE);
		auto&      buffer    = m_slot_buffers[buffer_id];
		if (buffer.IsZeroCopy()) {
			return;
		}
		NotePredictable(page, 1);
		const std::vector<CopyWindow> window {
		    CopyWindow {buffer_id, page, page + TRACKER_PAGE_SIZE}};
		if (!StartCopies(window, false).empty()) {
			m_scheduler.Flush();
		}
	});
}

void BufferCache::ReportShared() {
	if (!SharedAccessWatched() || !::Common::HostProfile::Enabled()) {
		return;
	}
	auto&      stats   = g_shared_stats;
	const auto now     = SharedClock::now();
	const auto elapsed = std::chrono::duration<double>(now - stats.last).count();
	if (elapsed < 5.0) {
		return;
	}
	stats.last      = now;
	const auto rate = [elapsed](std::atomic<uint64_t>& value) {
		return static_cast<double>(value.exchange(0, std::memory_order_relaxed)) / elapsed;
	};
	std::string waits;
	for (size_t i = 0; i < stats.waits.size(); i++) {
		const auto count = rate(stats.waits[i].count);
		const auto ms    = rate(stats.waits[i].ns) / 1e6;
		if (count > 0) {
			char text[96];
			std::snprintf(text, sizeof(text), " %s %.1f ms/s %.1f/s,", SharedReasonNames[i], ms, count);
			waits += text;
		}
	}
	LOGF("SharedAccess: level %d, loads %.0f/s, stores %.0f/s (over GPU bytes %.0f/s), stepped %.0f/s, "
	     "%.1f ms/s, copies asked %.0f/s | waited:%s\n",
	     SharedAccessLevel(), rate(stats.loads), rate(stats.stores), rate(stats.over_gpu),
	     rate(stats.steps), rate(stats.ns) / 1e6, rate(stats.asked), waits.c_str());
}

template <typename Func>
void BufferCache::TakeGpuBytes(uint64_t vaddr, uint64_t size, Unpublished& entry, Func&& func) {
	std::unique_lock lock(m_gpu_modified_mutex);
	if (m_cpu_patches_pending.load(std::memory_order_acquire)) {
		std::scoped_lock patch_lock(m_cpu_patch_mutex);
		m_cpu_patches.ForEachInRange(vaddr, size, [&](uint64_t first, uint64_t last) {
			m_gpu_modified_ranges.Subtract(first, last - first);
		});
	}
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t first, uint64_t last) {
		entry.bytes.Add(first, last - first);
		func(first, last);
	});
	m_gpu_modified_ranges.Subtract(vaddr, size);
}

void BufferCache::PatchGpuPage(uint64_t vaddr, uint64_t size) {
	std::scoped_lock lock(m_cpu_patch_mutex);
	m_cpu_patches.Add(vaddr, size);
	m_cpu_patches_pending.store(true, std::memory_order_release);
}

void BufferCache::ApplyCpuPatches() {
	if (!m_cpu_patches_pending.load(std::memory_order_acquire)) {
		return;
	}
	const auto patches = [this] {
		std::scoped_lock lock(m_cpu_patch_mutex);
		m_cpu_patches_pending.store(false, std::memory_order_relaxed);
		return std::exchange(m_cpu_patches, {});
	}();
	std::vector<vk::BufferCopy> copies;
	std::vector<BufferUpload>   uploads;
	uint64_t                    total_size = 0;
	std::vector<uint64_t>       emptied; // Pages the CPU patched with no GPU bytes left.
	patches.ForEach([&](uint64_t begin, uint64_t end) {
		{
			// The CPU write is newer than any GPU write recorded before it.
			std::unique_lock lock(m_gpu_modified_mutex);
			m_gpu_modified_ranges.Subtract(begin, end - begin);
			for (auto page = Common::AlignDown(begin, TRACKER_PAGE_SIZE); page < end;
			     page += TRACKER_PAGE_SIZE) {
				// A page whose bytes are still on their way to guest memory stays closed; the
				// download that carries them opens it.
				if (!m_gpu_modified_ranges.Intersects(page, TRACKER_PAGE_SIZE) &&
				    !IsUnpublished(page, TRACKER_PAGE_SIZE)) {
					emptied.push_back(page);
				}
			}
		}
		auto it = m_buffers.upper_bound(begin);
		if (it != m_buffers.begin()) {
			--it;
		}
		for (; it != m_buffers.end() && it->first < end; ++it) {
			auto&      buffer = m_slot_buffers[it->second];
			const auto first  = std::max(buffer.CpuAddress(), begin);
			const auto last   = std::min(buffer.CpuAddress() + buffer.Size(), end);
			if (first >= last) {
				continue;
			}
			if (uploads.empty() || uploads.back().buffer != &buffer) {
				uploads.push_back({&buffer, 0});
			}
			copies.emplace_back(total_size, buffer.Offset(first), last - first);
			uploads.back().end = copies.size();
			total_size += last - first;
		}
	});
	if (!copies.empty()) {
		g_precise_stats.uploads.fetch_add(copies.size(), std::memory_order_relaxed);
		UploadCopies(uploads, copies, total_size);
	}
	// Plain stores can replace every GPU byte of a page. Its GPU mark goes with them, or a later
	// CPU write would find a GPU-dirty page with nothing to download, and the page would keep
	// faulting.
	for (const auto page: emptied) {
		if (m_memory_tracker.IsRegionGpuModified(page, TRACKER_PAGE_SIZE)) {
			m_memory_tracker.UnmarkRegionAsGpuModified(page, TRACKER_PAGE_SIZE);
		}
	}
}

bool BufferCache::TryReadMappedBytes(uint64_t vaddr, void* data, uint64_t size) {
	if (!BarReadbackEnabled() || size == 0) {
		return false;
	}
	const auto* owner = m_page_table.Find(vaddr >> PageTable::kPageBits);
	if (owner == nullptr || !*owner) {
		return false;
	}
	auto& buffer = m_slot_buffers[*owner];
	if (!buffer.IsInBounds(vaddr, size) || buffer.Mapped().empty() || !buffer.IsCoherent()) {
		return false;
	}
	if (!LibKernel::Memory::TryReadBacking(vaddr, data, size)) {
		return false;
	}
	if (!m_gpu_modified_ranges.Intersects(vaddr, size)) {
		return true;
	}
	if (m_cpu_patches_pending.load(std::memory_order_acquire)) {
		// A game thread's newer store has yet to reach the buffer; the usual path puts it there.
		std::scoped_lock patch_lock(m_cpu_patch_mutex);
		if (m_cpu_patches.Intersects(vaddr, size)) {
			return false;
		}
	}
	// Only the work that last wrote the buffer has to finish; the bytes stay GPU-owned.
	const auto tick = buffer.write_pending || buffer.gpu_write_tick == 0
	                      ? m_scheduler.CurrentTick()
	                      : buffer.gpu_write_tick;
	m_scheduler.Wait(tick);
	auto& mapped = m_slot_buffers[*m_page_table.Find(vaddr >> PageTable::kPageBits)];
	m_gpu_modified_ranges.ForEachInRange(vaddr, size, [&](uint64_t start, uint64_t end) {
		CopyFromMappedVram(static_cast<uint8_t*>(data) + (start - vaddr),
		                   mapped.Mapped().data() + (start - mapped.CpuAddress()), end - start);
	});
	return true;
}

void BufferCache::CommitWriteTicks(uint64_t tick) {
	if (DirectReadLevel() != 0) {
		m_write_times.Record(tick);
		if (m_write_times.Count() > m_write_times_limit) {
			m_write_times.Merge(m_scheduler.GetMasterSemaphore().KnownGpuTick());
			m_write_times_limit = std::max<size_t>(16384, m_write_times.Count() * 2);
		}
	}
	for (const auto id: m_pending_write_buffers) {
		if (IsBufferInvalid(id)) {
			continue;
		}
		auto& buffer          = m_slot_buffers[id];
		buffer.gpu_write_tick = tick;
		buffer.write_pending  = false;
	}
	m_pending_write_buffers.clear();
}

void BufferCache::ReportPreciseStats() {
	if (!PreciseFaultsEnabled()) {
		return;
	}
	const auto now     = std::chrono::steady_clock::now();
	const auto elapsed = std::chrono::duration<double>(now - g_precise_stats.start).count();
	if (elapsed < 5.0) {
		return;
	}
	g_precise_stats.start = now;
	const auto rate = [elapsed](std::atomic<uint64_t>& counter) {
		return static_cast<uint64_t>(static_cast<double>(counter.exchange(0)) / elapsed);
	};
	const auto accesses  = rate(g_precise_stats.accesses);
	const auto writes    = rate(g_precise_stats.writes);
	const auto reads     = rate(g_precise_stats.reads);
	const auto unchanged = rate(g_precise_stats.unchanged);
	const auto runs      = rate(g_precise_stats.patched_runs);
	const auto bytes     = rate(g_precise_stats.patched_bytes);
	const auto fallbacks = rate(g_precise_stats.fallbacks);
	const auto raced     = rate(g_precise_stats.raced);
	const auto rejects   = rate(g_precise_stats.budget_rejects);
	const auto uploads   = rate(g_precise_stats.uploads);
	const auto stores    = rate(g_precise_stats.store_budget_rejects);
	LOGF("PreciseFaults: %" PRIu64 " accesses/s (%" PRIu64 " writes, %" PRIu64 " reads, %" PRIu64
	     " unchanged), %" PRIu64 " patch runs/s (%" PRIu64 " B/s, %" PRIu64 " uploads/s), %" PRIu64
	     " fallbacks/s, %" PRIu64 " raced/s, %" PRIu64 " over budget/s, %" PRIu64
	     " stores over budget/s\n",
	     accesses, writes, reads, unchanged, runs, bytes, uploads, fallbacks, raced, rejects, stores);
}

} // namespace Libs::Graphics
