#include "graphics/presentation/videoRecorder.h"

#include "common/logging/log.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "loader/systemContent.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <fmt/format.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STBIWDEF static inline
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

namespace Libs::Graphics {

namespace {

using Clock = std::chrono::steady_clock;

std::atomic<bool>    g_requested {false};
std::atomic<bool>    g_active {false};
// Steady-clock milliseconds at which a timed recording stops; 0 for none.
std::atomic<int64_t> g_stop_at_ms {0};

[[nodiscard]] int64_t NowMs() {
	return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch())
	    .count();
}

[[nodiscard]] long EnvNumber(const char* name, long fallback) {
	const char* text = std::getenv(name);
	if (text == nullptr || *text == '\0') {
		return fallback;
	}
	char*      end   = nullptr;
	const long value = std::strtol(text, &end, 10);
	return end == text ? fallback : value;
}

[[nodiscard]] std::filesystem::path OutputPath() {
	const char*           dir = std::getenv("KYTY_RECORD_DIR");
	std::filesystem::path folder(dir != nullptr && *dir != '\0' ? dir : "_videos");
	std::error_code       error;
	std::filesystem::create_directories(folder, error);
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) {
		title_id = "kyty";
	}
	const auto now   = std::time(nullptr);
	std::tm    local = {};
#if defined(_WIN32)
	localtime_s(&local, &now);
#else
	localtime_r(&now, &local);
#endif
	char stamp[32] = {};
	std::strftime(stamp, sizeof(stamp), "%Y%m%d_%H%M%S", &local);
	auto path = folder / fmt::format("{}_{}.avi", title_id, stamp);
	for (int i = 2; std::filesystem::exists(path, error); i++) {
		path = folder / fmt::format("{}_{}_{}.avi", title_id, stamp, i);
	}
	return std::filesystem::absolute(path, error);
}

void Put16(std::vector<uint8_t>& out, uint32_t value) {
	out.push_back(static_cast<uint8_t>(value));
	out.push_back(static_cast<uint8_t>(value >> 8u));
}

void Put32(std::vector<uint8_t>& out, uint32_t value) {
	Put16(out, value & 0xffffu);
	Put16(out, value >> 16u);
}

void PutTag(std::vector<uint8_t>& out, const char* tag) {
	out.insert(out.end(), tag, tag + 4);
}

// Motion-JPEG AVI. The header is rewritten every second, so a file cut short by a crash still
// plays; the index is written when the recording finishes.
class AviWriter {
public:
	static constexpr uint32_t HeaderSize = 224; // up to and including the 'movi' tag

	bool Open(const std::filesystem::path& path, uint32_t width, uint32_t height) {
		m_width  = width;
		m_height = height;
		m_file.open(path, std::ios::binary | std::ios::out | std::ios::trunc);
		if (!m_file) {
			return false;
		}
		WriteHeader(30.0);
		return static_cast<bool>(m_file);
	}

	void AddFrame(const std::vector<uint8_t>& jpeg) {
		const auto size   = static_cast<uint32_t>(jpeg.size());
		const auto offset = static_cast<uint32_t>(m_movi_bytes + 4);
		std::vector<uint8_t> chunk;
		chunk.reserve(8);
		PutTag(chunk, "00dc");
		Put32(chunk, size);
		m_file.write(reinterpret_cast<const char*>(chunk.data()), 8);
		m_file.write(reinterpret_cast<const char*>(jpeg.data()), size);
		if ((size & 1u) != 0) {
			m_file.put(0);
		}
		m_index.push_back({offset, size});
		m_movi_bytes += 8u + size + (size & 1u);
		m_max_chunk = std::max(m_max_chunk, size);
	}

	[[nodiscard]] uint32_t Frames() const { return static_cast<uint32_t>(m_index.size()); }

	void Patch(double fps) {
		m_file.seekp(0);
		WriteHeader(fps);
		m_file.seekp(0, std::ios::end);
		m_file.flush();
	}

	void Close(double fps) {
		std::vector<uint8_t> index;
		index.reserve(8 + m_index.size() * 16);
		PutTag(index, "idx1");
		Put32(index, static_cast<uint32_t>(m_index.size() * 16));
		for (const auto& entry: m_index) {
			PutTag(index, "00dc");
			Put32(index, 0x10); // AVIIF_KEYFRAME
			Put32(index, entry.offset);
			Put32(index, entry.size);
		}
		m_file.seekp(0, std::ios::end);
		m_file.write(reinterpret_cast<const char*>(index.data()),
		             static_cast<std::streamsize>(index.size()));
		m_index_bytes = index.size();
		Patch(fps);
		m_file.close();
	}

private:
	struct Entry {
		uint32_t offset;
		uint32_t size;
	};

	void WriteHeader(double fps) {
		fps                    = std::clamp(fps, 1.0, 240.0);
		const auto rate        = static_cast<uint32_t>(fps * 1000.0 + 0.5);
		const auto frames      = Frames();
		const auto movi_size   = static_cast<uint32_t>(4 + m_movi_bytes);
		const auto riff_size   = static_cast<uint32_t>(HeaderSize - 8 + m_movi_bytes + m_index_bytes);
		const auto buffer_size = std::max<uint32_t>(m_max_chunk + 8, 1u << 16u);

		std::vector<uint8_t> out;
		out.reserve(HeaderSize);
		PutTag(out, "RIFF");
		Put32(out, riff_size);
		PutTag(out, "AVI ");
		PutTag(out, "LIST");
		Put32(out, 192);
		PutTag(out, "hdrl");
		PutTag(out, "avih");
		Put32(out, 56);
		Put32(out, static_cast<uint32_t>(1000000.0 / fps + 0.5)); // microseconds per frame
		Put32(out, static_cast<uint32_t>(buffer_size * fps));       // max bytes per second
		Put32(out, 0);                                              // padding granularity
		Put32(out, 0x10);                                           // AVIF_HASINDEX
		Put32(out, frames);
		Put32(out, 0); // initial frames
		Put32(out, 1); // streams
		Put32(out, buffer_size);
		Put32(out, m_width);
		Put32(out, m_height);
		for (int i = 0; i < 4; i++) {
			Put32(out, 0);
		}
		PutTag(out, "LIST");
		Put32(out, 116);
		PutTag(out, "strl");
		PutTag(out, "strh");
		Put32(out, 56);
		PutTag(out, "vids");
		PutTag(out, "MJPG");
		Put32(out, 0); // flags
		Put16(out, 0); // priority
		Put16(out, 0); // language
		Put32(out, 0); // initial frames
		Put32(out, 1000);
		Put32(out, rate);
		Put32(out, 0); // start
		Put32(out, frames);
		Put32(out, buffer_size);
		Put32(out, 0xffffffffu); // quality
		Put32(out, 0);           // sample size
		Put16(out, 0);
		Put16(out, 0);
		Put16(out, m_width);
		Put16(out, m_height);
		PutTag(out, "strf");
		Put32(out, 40);
		Put32(out, 40);
		Put32(out, m_width);
		Put32(out, m_height);
		Put16(out, 1);  // planes
		Put16(out, 24); // bits per pixel
		PutTag(out, "MJPG");
		Put32(out, m_width * m_height * 3);
		for (int i = 0; i < 4; i++) {
			Put32(out, 0);
		}
		PutTag(out, "LIST");
		Put32(out, movi_size);
		PutTag(out, "movi");
		m_file.write(reinterpret_cast<const char*>(out.data()),
		             static_cast<std::streamsize>(out.size()));
	}

	std::ofstream      m_file;
	uint32_t           m_width       = 0;
	uint32_t           m_height      = 0;
	uint64_t           m_movi_bytes  = 0;
	uint64_t           m_index_bytes = 0;
	uint32_t           m_max_chunk   = 0;
	std::vector<Entry> m_index;
};

struct RawFrame {
	uint64_t             sequence = 0;
	double               ms       = 0.0; // since the recording started
	std::vector<uint8_t> rgba;
};

// One recording: JPEG encoding on worker threads, frames written in order.
class Session {
public:
	Session(std::filesystem::path path, uint32_t width, uint32_t height)
	    : m_path(std::move(path)), m_width(width), m_height(height) {
		m_quality = static_cast<int>(std::clamp(EnvNumber("KYTY_RECORD_QUALITY", 90), 1L, 100L));
		m_ok      = m_avi.Open(m_path, width, height);
		auto times_path = m_path;
		times_path.replace_extension(".txt");
		m_times.open(times_path, std::ios::out | std::ios::trunc);
		m_times << "# frame  flip_ms  (frames of " << width << "x" << height
		        << ", steady clock at start " << NowMs() << " ms)\n";
		const auto workers =
		    std::clamp<uint32_t>(std::thread::hardware_concurrency() / 4u, 2u, 4u);
		for (uint32_t i = 0; m_ok && i < workers; i++) {
			m_threads.emplace_back([this] { Run(); });
		}
	}

	~Session() { Finish(); }

	[[nodiscard]] bool Ok() const { return m_ok; }
	[[nodiscard]] const std::filesystem::path& Path() const { return m_path; }

	// False when the encoders are too far behind and the frame is dropped.
	bool Push(RawFrame&& frame) {
		std::scoped_lock lock(m_mutex);
		if (!m_ok || m_queue.size() >= MaxQueued) {
			return false;
		}
		m_queue.push_back(std::move(frame));
		m_cv.notify_one();
		return true;
	}

	void Finish() {
		{
			std::scoped_lock lock(m_mutex);
			if (m_closing) {
				return;
			}
			m_closing = true;
		}
		m_cv.notify_all();
		for (auto& thread: m_threads) {
			thread.join();
		}
		m_threads.clear();
		if (m_ok) {
			m_avi.Close(Fps());
		}
		m_times.close();
	}

	[[nodiscard]] uint32_t Frames() const { return m_avi.Frames(); }
	[[nodiscard]] double   Fps() const {
		const auto frames = m_avi.Frames();
		return frames > 1 && m_last_ms > m_first_ms
		           ? static_cast<double>(frames - 1) * 1000.0 / (m_last_ms - m_first_ms)
		           : 30.0;
	}

private:
	static constexpr size_t MaxQueued = 24;

	void Run() {
		for (;;) {
			RawFrame frame;
			{
				std::unique_lock lock(m_mutex);
				m_cv.wait(lock, [this] { return m_closing || !m_queue.empty(); });
				if (m_queue.empty()) {
					return;
				}
				frame = std::move(m_queue.front());
				m_queue.pop_front();
			}
			std::vector<uint8_t> jpeg;
			jpeg.reserve(frame.rgba.size() / 8);
			stbi_write_jpg_to_func(
			    [](void* context, void* data, int size) {
				    auto* out   = static_cast<std::vector<uint8_t>*>(context);
				    auto* bytes = static_cast<const uint8_t*>(data);
				    out->insert(out->end(), bytes, bytes + size);
			    },
			    &jpeg, static_cast<int>(m_width), static_cast<int>(m_height), 4,
			    frame.rgba.data(), m_quality);
			frame.rgba = {};

			std::scoped_lock write_lock(m_write_mutex);
			m_done.emplace(frame.sequence, std::make_pair(frame.ms, std::move(jpeg)));
			while (!m_done.empty() && m_done.begin()->first == m_next) {
				auto& [ms, data] = m_done.begin()->second;
				if (m_avi.Frames() == 0) {
					m_first_ms = ms;
				}
				m_last_ms = ms;
				m_times << m_avi.Frames() << ' ' << fmt::format("{:.2f}", ms) << '\n';
				m_avi.AddFrame(data);
				m_done.erase(m_done.begin());
				m_next++;
				if (m_avi.Frames() % 30u == 0u) {
					m_avi.Patch(Fps());
				}
			}
		}
	}

	std::filesystem::path m_path;
	uint32_t              m_width   = 0;
	uint32_t              m_height  = 0;
	int                   m_quality = 90;
	bool                  m_ok      = false;
	AviWriter             m_avi;
	std::ofstream         m_times;

	std::mutex               m_mutex;
	std::condition_variable  m_cv;
	std::deque<RawFrame>     m_queue;
	bool                     m_closing = false;
	std::vector<std::thread> m_threads;

	std::mutex                                                  m_write_mutex;
	std::map<uint64_t, std::pair<double, std::vector<uint8_t>>> m_done;
	uint64_t                                                    m_next     = 0;
	double                                                      m_first_ms = 0.0;
	double                                                      m_last_ms  = 0.0;
};

} // namespace

void VideoRecorderToggle() {
	const bool start = !g_requested.load();
	g_stop_at_ms     = 0;
	g_requested      = start;
	LOGF("Video recording: %s requested\n", start ? "start" : "stop");
}

bool VideoRecorderActive() noexcept {
	return g_active.load(std::memory_order_relaxed);
}

void VideoRecorderStartFromEnvironment() {
	const char* text = std::getenv("KYTY_RECORD_AT");
	if (text == nullptr || *text == '\0') {
		return;
	}
	std::vector<double> times;
	for (const char* cursor = text; *cursor != '\0';) {
		char*        end = nullptr;
		const double at  = std::strtod(cursor, &end);
		if (end == cursor) {
			break;
		}
		times.push_back(at);
		cursor = *end == ',' ? end + 1 : end;
	}
	const auto seconds = std::max(1L, EnvNumber("KYTY_RECORD_SECONDS", 10));
	std::thread([times, seconds] {
		const auto start = Clock::now();
		for (const auto at: times) {
			std::this_thread::sleep_until(start + std::chrono::duration<double>(at));
			LOGF("Video recording: %ld s from %.1f s\n", seconds, at);
			g_stop_at_ms = NowMs() + seconds * 1000;
			g_requested  = true;
		}
	}).detach();
}

struct FrameRecorder::Impl {
	struct Slot {
		VulkanImage   image;
		VkBuffer      buffer     = VK_NULL_HANDLE;
		VmaAllocation allocation = nullptr;
		const void*   mapped     = nullptr;
		bool          pending    = false;
		uint64_t      tick       = 0;
		uint64_t      order      = 0;
		double        ms         = 0.0;
	};

	Impl(GraphicContext& g, CommandScheduler& s): graphics(g), scheduler(s) {}

	~Impl() {
		Finish();
		FreeSlots();
	}

	void FreeSlots() {
		for (auto& slot: slots) {
			if (slot.buffer != VK_NULL_HANDLE) {
				vmaDestroyBuffer(graphics.allocator, slot.buffer, slot.allocation);
				slot.buffer     = VK_NULL_HANDLE;
				slot.allocation = nullptr;
				slot.mapped     = nullptr;
			}
			if (slot.image.image != nullptr) {
				graphics.DeleteImage(slot.image);
			}
		}
	}

	bool AllocateSlots(uint32_t w, uint32_t h) {
		FreeSlots();
		for (auto& slot: slots) {
			vk::ImageCreateInfo create {};
			create.imageType     = vk::ImageType::e2D;
			create.extent        = vk::Extent3D {w, h, 1};
			create.mipLevels     = 1;
			create.arrayLayers   = 1;
			create.format        = vk::Format::eR8G8B8A8Unorm;
			create.tiling        = vk::ImageTiling::eOptimal;
			create.initialLayout = vk::ImageLayout::eUndefined;
			create.usage = vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eTransferSrc;
			create.sharingMode = vk::SharingMode::eExclusive;
			create.samples     = vk::SampleCountFlagBits::e1;
			if (!graphics.CreateImage(create, slot.image)) {
				return false;
			}
			vk::BufferCreateInfo buffer {};
			buffer.size  = static_cast<vk::DeviceSize>(w) * h * 4u;
			buffer.usage = vk::BufferUsageFlagBits::eTransferDst;
			VmaAllocationCreateInfo allocation {};
			allocation.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
			allocation.flags =
			    VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
			VmaAllocationInfo info {};
			if (vmaCreateBuffer(graphics.allocator,
			                    reinterpret_cast<const VkBufferCreateInfo*>(&buffer), &allocation,
			                    &slot.buffer, &slot.allocation, &info) != VK_SUCCESS) {
				return false;
			}
			slot.mapped = info.pMappedData;
		}
		width  = w;
		height = h;
		return true;
	}

	void Start(const VulkanImage& source) {
		const auto src_w     = source.extent.width;
		const auto src_h     = source.extent.height;
		const long max_width = EnvNumber("KYTY_RECORD_WIDTH", 1920);
		uint32_t   w = max_width > 0 ? std::min<uint32_t>(src_w, static_cast<uint32_t>(max_width))
		                             : src_w;
		w            = std::max(16u, w & ~1u);
		uint32_t h   = static_cast<uint32_t>(
            static_cast<double>(src_h) * w / std::max(1u, src_w) + 0.5);
		h            = std::max(16u, h & ~1u);
		if ((w != width || h != height) && !AllocateSlots(w, h)) {
			LOGF("Video recording: could not allocate %ux%u readback\n", w, h);
			FreeSlots();
			width = height = 0;
			g_requested    = false;
			return;
		}
		session = std::make_unique<Session>(OutputPath(), w, h);
		if (!session->Ok()) {
			LOGF("Video recording: could not create %s\n", session->Path().string().c_str());
			session.reset();
			g_requested = false;
			return;
		}
		start_time = Clock::now();
		dropped    = 0;
		g_active   = true;
		LOGF("Video recording: %ux%u to %s\n", w, h, session->Path().string().c_str());
	}

	void Collect(bool wait) {
		std::array<Slot*, SlotCount> ready {};
		size_t                       count = 0;
		for (auto& slot: slots) {
			if (!slot.pending || slot.tick == 0) {
				continue;
			}
			if (wait) {
				scheduler.Wait(slot.tick);
			} else if (!scheduler.IsFree(slot.tick)) {
				continue;
			}
			ready[count++] = &slot;
		}
		std::sort(ready.begin(), ready.begin() + static_cast<ptrdiff_t>(count),
		          [](const Slot* a, const Slot* b) { return a->order < b->order; });
		for (size_t i = 0; i < count; i++) {
			auto* slot    = ready[i];
			slot->pending = false;
			slot->tick    = 0;
			if (session == nullptr) {
				continue;
			}
			vmaInvalidateAllocation(graphics.allocator, slot->allocation, 0, VK_WHOLE_SIZE);
			RawFrame frame;
			frame.ms = slot->ms;
			const auto* bytes = static_cast<const uint8_t*>(slot->mapped);
			frame.rgba.assign(bytes, bytes + static_cast<size_t>(width) * height * 4u);
			frame.sequence = sequence;
			if (session->Push(std::move(frame))) {
				sequence++;
			} else {
				dropped++;
			}
		}
	}

	void Finish() {
		if (session == nullptr) {
			return;
		}
		Collect(true);
		session->Finish();
		LOGF("Video recording: %u frames at %.1f fps (%u dropped) in %s\n", session->Frames(),
		     session->Fps(), dropped, session->Path().string().c_str());
		session.reset();
		sequence = 0;
		g_active = false;
	}

	static constexpr size_t SlotCount = 4;

	GraphicContext&                 graphics;
	CommandScheduler&               scheduler;
	std::array<Slot, SlotCount>     slots {};
	uint32_t                        width  = 0;
	uint32_t                        height = 0;
	std::unique_ptr<Session>        session;
	Clock::time_point               start_time {};
	uint64_t                        sequence = 0;
	uint64_t                        order    = 0;
	uint32_t                        dropped  = 0;
};

FrameRecorder::FrameRecorder(GraphicContext& graphics, CommandScheduler& scheduler)
    : m_impl(std::make_unique<Impl>(graphics, scheduler)) {}

FrameRecorder::~FrameRecorder() = default;

void FrameRecorder::Update() {
	auto& impl = *m_impl;
	if (const auto stop_at = g_stop_at_ms.load(); stop_at != 0 && NowMs() >= stop_at) {
		g_stop_at_ms = 0;
		g_requested  = false;
	}
	if (impl.session != nullptr) {
		impl.Collect(false);
		if (!g_requested.load()) {
			impl.Finish();
		}
	}
}

bool FrameRecorder::Wanted() const noexcept {
	return g_requested.load(std::memory_order_relaxed);
}

int FrameRecorder::Record(vk::CommandBuffer command, const VulkanImage& source) {
	auto& impl = *m_impl;
	if (impl.session == nullptr) {
		impl.Start(source);
		if (impl.session == nullptr) {
			return -1;
		}
	}
	auto free = std::ranges::find_if(impl.slots, [](const auto& slot) { return !slot.pending; });
	if (free == impl.slots.end()) {
		impl.Collect(false);
		free = std::ranges::find_if(impl.slots, [](const auto& slot) { return !slot.pending; });
	}
	if (free == impl.slots.end()) {
		impl.dropped++;
		return -1;
	}
	auto& slot = *free;
	slot.ms    = std::chrono::duration<double, std::milli>(Clock::now() - impl.start_time).count();
	slot.order = impl.order++;

	const vk::ImageSubresourceRange range {vk::ImageAspectFlagBits::eColor, 0, 1, 0, 1};
	vk::ImageMemoryBarrier          to_dst {};
	to_dst.srcAccessMask       = {};
	to_dst.dstAccessMask       = vk::AccessFlagBits::eTransferWrite;
	to_dst.oldLayout           = vk::ImageLayout::eUndefined;
	to_dst.newLayout           = vk::ImageLayout::eTransferDstOptimal;
	to_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_dst.image               = slot.image.image;
	to_dst.subresourceRange    = range;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 0, nullptr, 1,
	                        &to_dst);

	vk::ImageBlit blit {};
	blit.srcSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	blit.srcOffsets[1]  = vk::Offset3D {static_cast<int32_t>(source.extent.width),
                                       static_cast<int32_t>(source.extent.height), 1};
	blit.dstSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	blit.dstOffsets[1]  = vk::Offset3D {static_cast<int32_t>(impl.width),
                                       static_cast<int32_t>(impl.height), 1};
	command.blitImage(source.image, vk::ImageLayout::eTransferSrcOptimal, slot.image.image,
	                  vk::ImageLayout::eTransferDstOptimal, 1, &blit, vk::Filter::eLinear);

	vk::ImageMemoryBarrier to_src = to_dst;
	to_src.srcAccessMask          = vk::AccessFlagBits::eTransferWrite;
	to_src.dstAccessMask          = vk::AccessFlagBits::eTransferRead;
	to_src.oldLayout              = vk::ImageLayout::eTransferDstOptimal;
	to_src.newLayout              = vk::ImageLayout::eTransferSrcOptimal;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eTransfer, {}, 0, nullptr, 0, nullptr, 1,
	                        &to_src);

	vk::BufferImageCopy copy {};
	copy.imageSubresource = {vk::ImageAspectFlagBits::eColor, 0, 0, 1};
	copy.imageExtent      = vk::Extent3D {impl.width, impl.height, 1};
	command.copyImageToBuffer(slot.image.image, vk::ImageLayout::eTransferSrcOptimal,
	                          vk::Buffer(slot.buffer), 1, &copy);

	vk::BufferMemoryBarrier to_host {};
	to_host.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	to_host.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	to_host.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_host.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	to_host.buffer              = vk::Buffer(slot.buffer);
	to_host.offset              = 0;
	to_host.size                = VK_WHOLE_SIZE;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eHost, {}, 0, nullptr, 1, &to_host, 0,
	                        nullptr);

	slot.pending = true;
	slot.tick    = 0;
	return static_cast<int>(free - impl.slots.begin());
}

void FrameRecorder::Submitted(int slot, uint64_t tick) {
	if (slot >= 0 && static_cast<size_t>(slot) < Impl::SlotCount) {
		m_impl->slots[static_cast<size_t>(slot)].tick = tick;
	}
}

} // namespace Libs::Graphics
