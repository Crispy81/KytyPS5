#include "graphics/host_gpu/renderer/cache/traceCapture.h"

#include "common/logging/log.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fmt/format.h>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STBIWDEF static inline
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

namespace Libs::Graphics {

namespace TextureTrace {
// textureCache.cpp
bool DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                 uint32_t& channels);
} // namespace TextureTrace

namespace TraceCapture {

namespace {

[[nodiscard]] const char* Env(const char* name) {
	const char* value = std::getenv(name);
	return value != nullptr && value[0] != '\0' ? value : nullptr;
}

[[nodiscard]] uint64_t EnvNumber(const char* name, uint64_t fallback) {
	const char* text = Env(name);
	return text != nullptr ? std::strtoull(text, nullptr, 10) : fallback;
}

const std::filesystem::path& Folder() {
	static const std::filesystem::path folder = [] {
		const char* text = Env("KYTY_CAPTURE_DIR");
		return std::filesystem::path(text != nullptr ? text : "_capture");
	}();
	return folder;
}

std::atomic<uint32_t> g_trace {0};
std::atomic<uint64_t> g_inflight {0};

// Writes on a thread of its own so PNG encoding does not stall the GPU thread.
class Writer {
public:
	Writer(): m_thread([this] { Run(); }) {}
	~Writer() {
		{
			std::scoped_lock lock {m_mutex};
			m_stop = true;
		}
		m_cv.notify_all();
		m_thread.join();
	}
	void Push(std::function<void()> job) {
		{
			std::scoped_lock lock {m_mutex};
			m_jobs.push_back(std::move(job));
		}
		m_cv.notify_one();
	}

private:
	void Run() {
		for (;;) {
			std::function<void()> job;
			{
				std::unique_lock lock {m_mutex};
				m_cv.wait(lock, [this] { return m_stop || !m_jobs.empty(); });
				if (m_jobs.empty()) {
					return;
				}
				job = std::move(m_jobs.front());
				m_jobs.pop_front();
			}
			job();
		}
	}
	std::mutex                        m_mutex;
	std::condition_variable           m_cv;
	std::deque<std::function<void()>> m_jobs;
	bool                              m_stop = false;
	std::thread                       m_thread;
};

Writer& GetWriter() {
	static Writer writer;
	return writer;
}

// Writer-thread state.
struct State {
	std::ofstream                          index;
	std::unordered_map<uint64_t, uint64_t> last_hash; // (trace << 32 | id) -> content hash
	uint32_t                               trace       = 0;
	uint64_t                               files       = 0;
	uint64_t                               cap_logged  = 0;
};
State g_state;

void WriteFile(const std::filesystem::path& path, const void* data, size_t size) {
	std::error_code error;
	std::filesystem::create_directories(path.parent_path(), error);
	std::ofstream file(path, std::ios::binary | std::ios::trunc);
	if (!file) {
		LOGF("Capture: can't create %s\n", path.string().c_str());
		return;
	}
	file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
}

void IndexLine(const std::string& line) {
	if (!g_state.index.is_open()) {
		std::error_code error;
		std::filesystem::create_directories(Folder(), error);
		g_state.index.open(Folder() / "index.txt", std::ios::app);
	}
	g_state.index << line << '\n';
	g_state.index.flush();
}

void WritePng(const std::filesystem::path& path, int width, int height, int components,
              const std::vector<uint8_t>& pixels) {
	std::vector<uint8_t> encoded;
	stbi_write_png_compression_level = 4;
	stbi_write_png_to_func(
	    [](void* context, void* data, int size) {
		    auto* out   = static_cast<std::vector<uint8_t>*>(context);
		    const auto* bytes = static_cast<const uint8_t*>(data);
		    out->insert(out->end(), bytes, bytes + size);
	    },
	    &encoded, width, height, components, pixels.data(), width * components);
	WriteFile(path, encoded.data(), encoded.size());
}

enum class Kind { Norm, Float, Int, Depth };

[[nodiscard]] Kind KindOf(vk::Format format, bool depth) {
	if (depth) {
		return Kind::Depth;
	}
	if (format == vk::Format::eR16G16B16A16Uint) {
		return Kind::Norm; // Decoded as the packed bytes of a G-buffer.
	}
	const auto name = vk::to_string(format);
	if (name.find("float") != std::string::npos) {
		return Kind::Float;
	}
	if (name.find("Uint") != std::string::npos || name.find("Sint") != std::string::npos) {
		return Kind::Int;
	}
	return Kind::Norm;
}

[[nodiscard]] uint32_t DepthTexelSize(vk::Format format) {
	switch (format) {
		case vk::Format::eS8Uint: return 1;
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: return 2;
		case vk::Format::eD32Sfloat:
		case vk::Format::eD32SfloatS8Uint:
		case vk::Format::eD24UnormS8Uint:
		case vk::Format::eX8D24UnormPack32: return 4;
		default: return 0;
	}
}

[[nodiscard]] double DecodeDepth(vk::Format format, const uint8_t* texel) {
	uint32_t v = 0;
	switch (format) {
		case vk::Format::eS8Uint: return texel[0];
		case vk::Format::eD16Unorm:
		case vk::Format::eD16UnormS8Uint: {
			uint16_t h;
			std::memcpy(&h, texel, 2);
			return h / 65535.0;
		}
		case vk::Format::eD32Sfloat:
		case vk::Format::eD32SfloatS8Uint: {
			float f;
			std::memcpy(&f, texel, 4);
			return f;
		}
		default: std::memcpy(&v, texel, 4); return (v & 0xffffffu) / 16777215.0;
	}
}

[[nodiscard]] std::array<uint8_t, 3> HashColor(uint64_t value) {
	if (value == 0) {
		return {0, 0, 0};
	}
	const auto h = XXH3_64bits(&value, sizeof(value));
	return {static_cast<uint8_t>(64 + (h & 0xbfu)), static_cast<uint8_t>(64 + ((h >> 8u) & 0xbfu)),
	        static_cast<uint8_t>(64 + ((h >> 16u) & 0xbfu))};
}

[[nodiscard]] uint8_t ToByte(double v) {
	return static_cast<uint8_t>(std::clamp(v, 0.0, 1.0) * 255.0 + 0.5);
}

// Halves the picture with a 2x2 box filter.
void Halve(std::vector<uint8_t>& pixels, uint32_t& width, uint32_t& height, int components) {
	const uint32_t w = width / 2, h = height / 2;
	std::vector<uint8_t> out(static_cast<size_t>(w) * h * components);
	for (uint32_t y = 0; y < h; y++) {
		for (uint32_t x = 0; x < w; x++) {
			for (int c = 0; c < components; c++) {
				const auto at = [&](uint32_t sx, uint32_t sy) {
					return pixels[(static_cast<size_t>(sy) * width + sx) * components + c];
				};
				const uint32_t sum = at(2 * x, 2 * y) + at(2 * x + 1, 2 * y) +
				                     at(2 * x, 2 * y + 1) + at(2 * x + 1, 2 * y + 1);
				out[(static_cast<size_t>(y) * w + x) * components + c] =
				    static_cast<uint8_t>((sum + 2) / 4);
			}
		}
	}
	pixels = std::move(out);
	width  = w;
	height = h;
}

[[nodiscard]] std::string NamePart(const std::string& label) {
	// "snap#000123 after DrawIndex a/b" -> "000123_DrawIndex"; "stats" -> "stats".
	std::vector<std::string> words;
	std::string              word;
	for (const char c: label + " ") {
		if (c == ' ') {
			if (!word.empty()) words.push_back(std::move(word));
			word.clear();
		} else if (std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '-') {
			word += c;
		}
	}
	if (words.size() >= 3 && words[0].rfind("snap", 0) == 0) {
		return words[0].substr(4) + "_" + words[2];
	}
	return words.empty() ? std::string("image") : words[0];
}

void WriteImage(uint32_t trace, const std::string& label, uint64_t frame, uint32_t id,
                uint64_t address, vk::Format format, uint32_t width, uint32_t height, bool depth,
                const std::vector<uint8_t>& data) {
	const auto hash = XXH3_64bits(data.data(), data.size());
	const auto key  = (uint64_t {trace} << 32u) | id;
	auto       base = fmt::format("trace{} {} frame={} id={} addr=0x{:x} {} {}x{} hash={:016x}",
	                              trace, label, frame, id, address, vk::to_string(format), width,
	                              height, hash);
	if (const auto it = g_state.last_hash.find(key); it != g_state.last_hash.end() &&
	                                                 it->second == hash) {
		IndexLine(base + " unchanged");
		return;
	}
	g_state.last_hash[key] = hash;
	// KYTY_CAPTURE_PIXEL=<x>,<y>: no pictures; each changed target logs its texel at that pixel,
	// to find the draw that writes it.
	static const std::pair<uint32_t, uint32_t> pixel = [] {
		const char* text = Env("KYTY_CAPTURE_PIXEL");
		if (text == nullptr) {
			return std::pair<uint32_t, uint32_t> {UINT32_MAX, UINT32_MAX};
		}
		char*      end = nullptr;
		const auto x   = static_cast<uint32_t>(std::strtoul(text, &end, 10));
		const auto y   = *end == ',' ? static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10)) : 0u;
		return std::pair<uint32_t, uint32_t> {x, y};
	}();
	if (pixel.first != UINT32_MAX) {
		const uint64_t texel_size = depth ? DepthTexelSize(format) : vk::blockSize(format);
		std::array<double, 4> texel {};
		uint32_t              texel_channels = 0;
		const uint64_t        offset = (uint64_t {pixel.second} * width + pixel.first) * texel_size;
		if (pixel.first < width && pixel.second < height && texel_size != 0 &&
		    offset + texel_size <= data.size() &&
		    TextureTrace::DecodeTexel(format, data.data() + offset, texel, texel_channels)) {
			IndexLine(base + fmt::format(" px=({:.5g},{:.5g},{:.5g},{:.5g})", texel[0], texel[1],
			                             texel[2], texel[3]));
		} else {
			IndexLine(base + " px=n/a");
		}
		return;
	}
	if (g_state.trace != trace) {
		g_state.trace = trace;
		g_state.files = 0;
	}
	static const uint64_t max_files = EnvNumber("KYTY_CAPTURE_MAX", 600);
	if (g_state.files >= max_files) {
		IndexLine(base + " over-cap");
		if (g_state.cap_logged != trace) {
			g_state.cap_logged = trace;
			LOGF("Capture: trace %u reached %" PRIu64 " pictures (KYTY_CAPTURE_MAX)\n", trace,
			     max_files);
		}
		return;
	}

	const auto     kind   = KindOf(format, depth);
	const uint64_t texels = uint64_t {width} * height;
	const uint64_t stride = depth ? DepthTexelSize(format) : vk::blockSize(format);
	if (stride == 0 || texels * stride > data.size()) {
		IndexLine(base + " not-decoded");
		return;
	}
	std::vector<uint8_t> rgb(texels * 3);
	std::vector<uint8_t> alpha;
	uint64_t             nan = 0, inf = 0;
	double               low = std::numeric_limits<double>::max(), high = std::numeric_limits<double>::lowest();
	std::string          note;
	if (kind == Kind::Depth) {
		std::vector<double> values(texels);
		for (uint64_t i = 0; i < texels; i++) {
			values[i] = DecodeDepth(format, data.data() + i * stride);
			if (std::isfinite(values[i])) {
				low  = std::min(low, values[i]);
				high = std::max(high, values[i]);
			}
		}
		const double range = high > low ? high - low : 1.0;
		for (uint64_t i = 0; i < texels; i++) {
			const auto b = std::isfinite(values[i]) ? ToByte((values[i] - low) / range) : 0;
			rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = b;
		}
		note = fmt::format(" {}={:.6g}..{:.6g}", format == vk::Format::eS8Uint ? "stencil" : "depth",
		                   low, high);
	} else {
		// Floats above 1 are compressed so bright HDR content stays visible; NaN shows magenta and
		// infinity cyan.
		std::array<double, 4> value {};
		uint32_t              channels = 0;
		double                peak     = 0.0;
		if (kind == Kind::Float) {
			for (uint64_t i = 0; i < texels; i += 7) {
				if (!TextureTrace::DecodeTexel(format, data.data() + i * stride, value, channels)) {
					break;
				}
				for (uint32_t c = 0; c < std::min(channels, 3u); c++) {
					if (std::isfinite(value[c])) peak = std::max(peak, value[c]);
				}
			}
		}
		const bool hdr        = peak > 1.5;
		// Signed normalized data (motion vectors, normals) shows -1..1 as 0..255, so 0 is grey.
		const bool snorm = vk::to_string(format).find("Snorm") != std::string::npos;
		if (snorm) note += " snorm=x*0.5+0.5";
		bool       alpha_used = false;
		uint8_t    alpha_first = 0;
		for (uint64_t i = 0; i < texels; i++) {
			if (!TextureTrace::DecodeTexel(format, data.data() + i * stride, value, channels)) {
				IndexLine(base + " not-decoded");
				return;
			}
			auto* px = &rgb[i * 3];
			if (kind == Kind::Int) {
				const uint64_t packed =
				    static_cast<uint64_t>(value[0]) ^ (channels > 1 ? static_cast<uint64_t>(value[1]) << 32u : 0);
				const auto color = HashColor(packed);
				std::memcpy(px, color.data(), 3);
				continue;
			}
			bool bad = false;
			for (uint32_t c = 0; c < channels; c++) {
				if (std::isnan(value[c])) {
					nan++;
					std::memcpy(px, "\xff\x00\xff", 3);
					bad = true;
					break;
				}
				if (std::isinf(value[c])) {
					inf++;
					std::memcpy(px, "\x00\xff\xff", 3);
					bad = true;
					break;
				}
			}
			if (bad) continue;
			for (uint32_t c = 0; c < 3; c++) {
				double v = c < channels ? value[c] : (channels == 1 ? value[0] : 0.0);
				if (hdr && v > 0.0) v = v / (1.0 + v) * 2.0;
				if (snorm) v = v * 0.5 + 0.5;
				px[c] = ToByte(v);
			}
			if (channels == 4) {
				const auto a = ToByte(value[3]);
				if (i == 0) alpha_first = a;
				alpha_used = alpha_used || a != alpha_first;
			}
		}
		if (alpha_used) {
			alpha.resize(texels);
			for (uint64_t i = 0; i < texels; i++) {
				(void)TextureTrace::DecodeTexel(format, data.data() + i * stride, value, channels);
				alpha[i] = ToByte(value[3]);
			}
		}
		if (hdr) note += fmt::format(" peak={:.4g}", peak);
		if (nan != 0 || inf != 0) note += fmt::format(" nan={} inf={}", nan, inf);
	}

	static const bool full = EnvNumber("KYTY_CAPTURE_FULL", 0) != 0;
	uint32_t          w = width, h = height;
	if (!full && width >= 1600) {
		Halve(rgb, w, h, 3);
		if (!alpha.empty()) {
			uint32_t aw = width, ah = height;
			Halve(alpha, aw, ah, 1);
		}
	}
	const auto dir  = Folder() / fmt::format("trace{}", trace);
	const auto name = fmt::format("{}_f{}_id{}_{}x{}{}", NamePart(label), frame, id, width, height,
	                              format == vk::Format::eS8Uint ? "_stencil"
	                              : depth                       ? "_depth"
	                                                            : "");
	WritePng(dir / (name + ".png"), static_cast<int>(w), static_cast<int>(h), 3, rgb);
	g_state.files++;
	if (!alpha.empty()) {
		WritePng(dir / (name + "_alpha.png"), static_cast<int>(w), static_cast<int>(h), 1, alpha);
		g_state.files++;
	}
	// KYTY_CAPTURE_RAW=1 also keeps the texels as they are (linear, width*height*texel bytes).
	static const bool raw = EnvNumber("KYTY_CAPTURE_RAW", 0) != 0;
	if (raw) {
		WriteFile(dir / (name + ".raw"), data.data(), static_cast<size_t>(texels * stride));
		g_state.files++;
	}
	IndexLine(base + note + " -> " + name + ".png" + (alpha.empty() ? "" : " +alpha") +
	          (raw ? " +raw" : ""));
}

} // namespace

bool Enabled() noexcept {
	static const bool enabled = [] {
		const char* text = Env("KYTY_CAPTURE");
		return text == nullptr || text[0] != '0';
	}();
	return enabled;
}

void BeginTrace() noexcept {
	if (!Enabled()) {
		return;
	}
	const auto trace = g_trace.fetch_add(1, std::memory_order_relaxed) + 1;
	LOGF("Capture: trace %u pictures and shaders go to %s\n", trace,
	     std::filesystem::absolute(Folder()).string().c_str());
}

bool EveryWork(uint32_t seq) noexcept {
	static const std::pair<uint32_t, uint32_t> range = [] {
		const char* text = Env("KYTY_CAPTURE_EVERY");
		if (text == nullptr || text[0] == '0') {
			return std::pair<uint32_t, uint32_t> {1, 0};
		}
		char*      end  = nullptr;
		const auto from = std::strtoul(text, &end, 10);
		if (end == nullptr || *end != '-') {
			return std::pair<uint32_t, uint32_t> {0, UINT32_MAX};
		}
		return std::pair<uint32_t, uint32_t> {static_cast<uint32_t>(from),
		                                      static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10))};
	}();
	return seq >= range.first && seq <= range.second;
}

bool ShaderWanted(uint64_t shader, uint64_t secondary) noexcept {
	static const std::vector<uint64_t> hashes = [] {
		std::vector<uint64_t> list;
		if (const char* text = Env("KYTY_CAPTURE_SHADERS"); text != nullptr) {
			for (const char* cursor = text; *cursor != '\0';) {
				char*      end   = nullptr;
				const auto value = std::strtoull(cursor, &end, 16);
				if (end == cursor) break;
				list.push_back(value);
				cursor = *end == ',' ? end + 1 : end;
			}
		}
		return list;
	}();
	return !hashes.empty() && (std::find(hashes.begin(), hashes.end(), shader) != hashes.end() ||
	                           std::find(hashes.begin(), hashes.end(), secondary) != hashes.end());
}

bool OnlyChosenShaders() noexcept {
	static const bool only = [] {
		const char* text = Env("KYTY_CAPTURE_ONLY");
		return text != nullptr && text[0] == '1' && Env("KYTY_CAPTURE_SHADERS") != nullptr;
	}();
	return only;
}

bool FormatSupported(vk::Format format, bool depth) noexcept {
	if (depth) {
		return DepthTexelSize(format) != 0;
	}
	std::array<uint8_t, 16> zero {};
	std::array<double, 4>   value {};
	uint32_t                channels = 0;
	return vk::blockSize(format) <= zero.size() &&
	       TextureTrace::DecodeTexel(format, zero.data(), value, channels);
}

bool Reserve(uint64_t bytes) noexcept {
	static const uint64_t budget = EnvNumber("KYTY_CAPTURE_BUDGET_MB", 768) << 20u;
	auto current = g_inflight.load(std::memory_order_relaxed);
	do {
		if (current + bytes > budget) {
			return false;
		}
	} while (!g_inflight.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed));
	return true;
}

void Release(uint64_t bytes) noexcept {
	g_inflight.fetch_sub(bytes, std::memory_order_relaxed);
}

void Image(std::string label, uint64_t frame, uint32_t id, uint64_t address, vk::Format format,
           uint32_t width, uint32_t height, bool depth, const uint8_t* data, uint64_t size) {
	std::vector<uint8_t> copy(data, data + size);
	const auto           trace = g_trace.load(std::memory_order_relaxed);
	GetWriter().Push([=, label = std::move(label), copy = std::move(copy)] {
		WriteImage(trace, label, frame, id, address, format, width, height, depth, copy);
		Release(size);
	});
}

namespace {
std::atomic<uint64_t> g_work_shader {0};
std::atomic<uint64_t> g_work_secondary {0};
std::atomic<uint32_t> g_buffer_seq {0};
} // namespace

void SetWorkShaders(uint64_t shader, uint64_t secondary) noexcept {
	g_work_shader.store(shader, std::memory_order_relaxed);
	g_work_secondary.store(secondary, std::memory_order_relaxed);
}

bool WorkChosen() noexcept {
	return ShaderWanted(g_work_shader.load(std::memory_order_relaxed),
	                    g_work_secondary.load(std::memory_order_relaxed));
}

uint64_t BufferDumpLimit() noexcept {
	static const uint64_t limit =
	    Env("KYTY_CAPTURE_SHADERS") != nullptr ? EnvNumber("KYTY_CAPTURE_BUFFERS", 0) : 0;
	return limit;
}

std::pair<uint64_t, uint64_t> WorkShaders() noexcept {
	return {g_work_shader.load(std::memory_order_relaxed), g_work_secondary.load(std::memory_order_relaxed)};
}

void Buffer(uint64_t address, std::vector<uint8_t> data, bool gpu, std::pair<uint64_t, uint64_t> work) {
	const auto trace   = g_trace.load(std::memory_order_relaxed);
	const auto seq     = g_buffer_seq.fetch_add(1, std::memory_order_relaxed) + 1;
	const auto shader  = work.first;
	const auto second  = work.second;
	const auto hash    = XXH3_64bits(data.data(), data.size());
	LOGF("TraceBufDump n=%u addr=0x%010" PRIx64 " size=0x%zx gpu=%d hash=%016" PRIx64 "\n", seq,
	     address, data.size(), gpu ? 1 : 0, hash);
	GetWriter().Push([=, data = std::move(data)] {
		static std::set<std::tuple<uint32_t, uint64_t, uint64_t>> written;
		const auto name = fmt::format("buf_{:010x}_{:x}_{:016x}.bin", address, data.size(), hash);
		const bool fresh = written.emplace(trace, address, hash).second;
		if (fresh) {
			WriteFile(Folder() / fmt::format("trace{}", trace) / "buffers" / name, data.data(),
			          data.size());
		}
		IndexLine(fmt::format("trace{} buffer n={} {:016x}/{:016x} addr=0x{:010x} size=0x{:x} gpu={} "
		                      "-> buffers/{}{}",
		                      trace, seq, shader, second, address, data.size(), gpu ? 1 : 0, name,
		                      fresh ? "" : " (same)"));
	});
}

void RawFile(std::string name, const uint8_t* data, uint64_t size) {
	std::vector<uint8_t> copy(data, data + size);
	const auto           trace = g_trace.load(std::memory_order_relaxed);
	GetWriter().Push([trace, name = std::move(name), copy = std::move(copy)] {
		WriteFile(Folder() / fmt::format("trace{}", trace) / name, copy.data(), copy.size());
		IndexLine(fmt::format("trace{} raw -> {}", trace, name));
	});
}

bool WantShader(int stage, uint64_t hash) {
	static std::mutex                               mutex;
	static std::set<std::pair<int, uint64_t>>       seen;
	std::scoped_lock                                lock {mutex};
	return seen.emplace(stage, hash).second;
}

void Shader(const char* stage, uint64_t hash, std::string text) {
	GetWriter().Push([name = fmt::format("{}_{:016x}.txt", stage, hash), text = std::move(text)] {
		WriteFile(Folder() / "shaders" / name, text.data(), text.size());
		IndexLine("shader " + name);
	});
}

} // namespace TraceCapture

} // namespace Libs::Graphics
