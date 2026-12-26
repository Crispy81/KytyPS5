#include <cstdlib>
#include <cstdio>
#include <unordered_map>
#include <unordered_set>
#include "graphics/host_gpu/renderer/cache/textureCache.h"

#include "common/liveSwitches.h"
#include "common/copyPool.h"
#include "common/freezeTrace.h"
#include "common/flightRecorder.h"
#include "common/faultProfile.h"
#include "common/hostProfile.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/textureLoads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/tile.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/host_gpu/renderer/commandScheduler.h"
#include "graphics/host_gpu/renderer/drawReuse.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/image/tiler.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/resolveCache.h"
#include "graphics/host_gpu/renderer/slowTargets.h"
#include "kernel/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <map>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <memory>
#include <fmt/format.h>
#include <functional>
#include <limits>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#include <vulkan/vulkan_format_traits.hpp>
#include <xxhash.h>

#include "graphics/host_gpu/renderer/cache/traceCapture.h"

namespace Libs::Graphics {

namespace TextureTrace {

// F9 trace: every texture-cache lookup, guest upload and free for whole frames. F9 arms it;
// it starts at the next frame boundary so each traced frame is complete.
std::atomic<uint32_t> g_frames {0};
std::atomic<uint32_t> g_pending {0};

[[nodiscard]] bool Active() noexcept {
	return g_frames.load(std::memory_order_relaxed) != 0;
}

[[nodiscard]] const char* BindingName(TextureCache::BindingType type) noexcept {
	switch (type) {
		case TextureCache::BindingType::Texture: return "texture";
		case TextureCache::BindingType::Storage: return "storage";
		case TextureCache::BindingType::RenderTarget: return "render-target";
		case TextureCache::BindingType::DepthTarget: return "depth-target";
		case TextureCache::BindingType::VideoOut: return "video-out";
	}
	return "?";
}

void Log(const char* event, const char* detail, uint64_t frame, ImageId id, const Image& image) {
	const auto& info = image.info;
	LOGF("TextureTrace frame=%" PRIu64 " %s %s id=%u addr=0x%016" PRIx64 " size=0x%" PRIx64
	     " %s %ux%ux%u mips=%u layers=%u gpu=%d buf=%d cpu=%d\n",
	     frame, event, detail, id.index, info.data.address, info.data.size,
	     vk::to_string(info.pixel_format).c_str(), info.extent.width, info.extent.height,
	     info.extent.depth, info.resources.levels, info.resources.layers,
	     image.IsGpuModified() ? 1 : 0, image.IsBufferModified() ? 1 : 0,
	     image.IsCpuDirty() ? 1 : 0);
}

// Colour images bound for writing in the traced frame; guarded by the texture cache lock.
std::vector<uint32_t> g_written;

// Images written by the current draw or dispatch, and per-work snapshots still to take. A
// snapshot waits for the next texture-cache lookup, when the work is recorded and rendering can
// end; all of these are guarded by the texture cache lock.
std::vector<uint32_t>                                      g_work_written;
std::vector<std::pair<std::string, std::vector<uint32_t>>> g_snapshots;
// The textures the current work samples: pictured with its output when the work's shader is one
// of KYTY_CAPTURE_SHADERS.
std::vector<uint32_t>                                      g_work_sampled;
std::mutex                                                 g_work_mutex;

void NoteSampled(ImageId id);

void NoteWritten(ImageId id) {
	if (std::find(g_written.begin(), g_written.end(), id.index) == g_written.end()) {
		g_written.push_back(id.index);
	}
	std::scoped_lock lock {g_work_mutex};
	if (std::find(g_work_written.begin(), g_work_written.end(), id.index) ==
	    g_work_written.end()) {
		g_work_written.push_back(id.index);
	}
}

// Textures sampled in the traced frames, pictured once per trace at the frame end; guarded by
// g_work_mutex.
std::vector<uint32_t>        g_sampled;
std::unordered_set<uint32_t> g_sampled_seen;
// The images the previous work wrote and its label: with the capture on, an image is pictured
// when a pass that wrote it ends (the next work no longer writes it).
std::vector<uint32_t> g_prev_written;
std::string           g_prev_label;

std::atomic<uint32_t> g_work_seq {0};
std::atomic<uint64_t> g_capture_skipped {0};

void NoteSampled(ImageId id) {
	std::scoped_lock lock {g_work_mutex};
	if (std::find(g_work_sampled.begin(), g_work_sampled.end(), id.index) ==
	    g_work_sampled.end()) {
		g_work_sampled.push_back(id.index);
	}
	if (g_sampled_seen.insert(id.index).second) {
		g_sampled.push_back(id.index);
	}
}

bool DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                 uint32_t& channels);

// Per-work snapshots cover the hair visibility buffer and full-size HDR targets; with the
// capture on, every colour and depth target the capture can picture.
[[nodiscard]] bool SnapshotPerWork(vk::Format format, uint32_t width, bool depth) {
	if (TraceCapture::Enabled()) {
		return width >= 16 && TraceCapture::FormatSupported(format, depth);
	}
	if (depth) {
		return false;
	}
	// Float images of any useful size, to find the work that first writes NaN, infinity or a
	// value at the 16-bit float limit; the visibility buffer at full resolution.
	if (width >= 1920 && format == vk::Format::eR32G32Uint) {
		return true;
	}
	return width >= 32 && (format == vk::Format::eB10G11R11UfloatPack32 ||
	                       format == vk::Format::eR16Sfloat || format == vk::Format::eR16G16Sfloat ||
	                       format == vk::Format::eR16G16B16A16Sfloat ||
	                       format == vk::Format::eR32Sfloat || format == vk::Format::eR32G32Sfloat ||
	                       format == vk::Format::eR32G32B32A32Sfloat);
}

[[nodiscard]] float HalfToFloat(uint16_t h) {
	const uint32_t sign = (h >> 15u) & 1u;
	const uint32_t exp  = (h >> 10u) & 0x1fu;
	const uint32_t mant = h & 0x3ffu;
	float          v    = 0.0f;
	if (exp == 0) {
		v = std::ldexp(static_cast<float>(mant), -24);
	} else if (exp == 31) {
		v = mant != 0 ? std::numeric_limits<float>::quiet_NaN()
		              : std::numeric_limits<float>::infinity();
	} else {
		v = std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25);
	}
	return sign != 0 ? -v : v;
}

// Unsigned small floats with a 5-bit exponent (B10G11R11).
[[nodiscard]] float SmallFloat(uint32_t bits, uint32_t mantissa_bits) {
	const uint32_t exp  = bits >> mantissa_bits;
	const uint32_t mant = bits & ((1u << mantissa_bits) - 1u);
	if (exp == 0) {
		return std::ldexp(static_cast<float>(mant), -14 - static_cast<int>(mantissa_bits));
	}
	if (exp == 31) {
		return mant != 0 ? std::numeric_limits<float>::quiet_NaN()
		                 : std::numeric_limits<float>::infinity();
	}
	return std::ldexp(static_cast<float>(mant | (1u << mantissa_bits)),
	                  static_cast<int>(exp) - 15 - static_cast<int>(mantissa_bits));
}

// Decodes one texel into up to four channels; false for formats the statistics skip.
[[nodiscard]] bool DecodeTexel(vk::Format format, const uint8_t* texel, std::array<double, 4>& out,
                               uint32_t& channels) {
	const auto u8  = [&](int i) { return texel[i] / 255.0; };
	const auto u16 = [&](int i) {
		uint16_t v;
		std::memcpy(&v, texel + 2 * i, 2);
		return v;
	};
	const auto u32 = [&](int i) {
		uint32_t v;
		std::memcpy(&v, texel + 4 * i, 4);
		return v;
	};
	switch (format) {
		case vk::Format::eR8Unorm: channels = 1; out[0] = u8(0); return true;
		case vk::Format::eR8Uint: channels = 1; out[0] = texel[0]; return true;
		case vk::Format::eR8G8Unorm: channels = 2; out = {u8(0), u8(1)}; return true;
		case vk::Format::eB5G6R5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: {
			// Pack16 formats: the first named channel is in the high bits.
			const uint32_t v = u16(0);
			const double   hi = ((v >> 11u) & 31u) / 31.0;
			const double   mid = ((v >> 5u) & 63u) / 63.0;
			const double   lo = (v & 31u) / 31.0;
			channels = 3;
			out      = format == vk::Format::eB5G6R5UnormPack16 ? std::array<double, 4> {lo, mid, hi, 0.0}
			                                                     : std::array<double, 4> {hi, mid, lo, 0.0};
			return true;
		}
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb: channels = 4; out = {u8(0), u8(1), u8(2), u8(3)}; return true;
		case vk::Format::eR8G8B8A8Snorm:
			channels = 4;
			for (int i = 0; i < 4; i++) out[i] = static_cast<int8_t>(texel[i]) / 127.0;
			return true;
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32: {
			const auto v = u32(0);
			channels     = 4;
			out = {(v & 0x3ffu) / 1023.0, ((v >> 10u) & 0x3ffu) / 1023.0,
			       ((v >> 20u) & 0x3ffu) / 1023.0, (v >> 30u) / 3.0};
			return true;
		}
		case vk::Format::eB10G11R11UfloatPack32: {
			const auto v = u32(0);
			channels     = 3;
			out = {SmallFloat(v & 0x7ffu, 6), SmallFloat((v >> 11u) & 0x7ffu, 6),
			       SmallFloat(v >> 22u, 5)};
			return true;
		}
		case vk::Format::eR16Sfloat: channels = 1; out[0] = HalfToFloat(u16(0)); return true;
		case vk::Format::eR16G16Sfloat:
			channels = 2;
			out      = {HalfToFloat(u16(0)), HalfToFloat(u16(1))};
			return true;
		case vk::Format::eR16G16B16A16Sfloat:
			channels = 4;
			for (int i = 0; i < 4; i++) out[i] = HalfToFloat(u16(i));
			return true;
		case vk::Format::eR16Unorm: channels = 1; out[0] = u16(0) / 65535.0; return true;
		case vk::Format::eR16G16Unorm:
			channels = 2;
			out      = {u16(0) / 65535.0, u16(1) / 65535.0};
			return true;
		case vk::Format::eR16Snorm:
			channels = 1;
			out[0]   = static_cast<int16_t>(u16(0)) / 32767.0;
			return true;
		case vk::Format::eR16G16B16A16Unorm:
			channels = 4;
			for (int i = 0; i < 4; i++) out[i] = u16(i) / 65535.0;
			return true;
		case vk::Format::eR16G16B16A16Snorm:
			channels = 4;
			for (int i = 0; i < 4; i++) out[i] = static_cast<int16_t>(u16(i)) / 32767.0;
			return true;
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
			channels = static_cast<uint32_t>(vk::blockSize(format) / 4);
			for (uint32_t i = 0; i < channels; i++) {
				float f;
				std::memcpy(&f, texel + 4 * i, 4);
				out[i] = f;
			}
			return true;
		case vk::Format::eR16G16B16A16Uint:
			// Packed G-buffers: the first four bytes, two 8-bit values per channel.
			channels = 4;
			out      = {u8(0), u8(1), u8(2), u8(3)};
			return true;
		case vk::Format::eR32Uint:
		case vk::Format::eR32G32Uint:
		case vk::Format::eR32G32B32A32Uint:
			channels = static_cast<uint32_t>(vk::blockSize(format) / 4);
			for (uint32_t i = 0; i < channels; i++) out[i] = u32(static_cast<int>(i));
			return true;
		case vk::Format::eR32Sint:
			channels = 1;
			out[0]   = static_cast<int32_t>(u32(0));
			return true;
		default: return false;
	}
}

void LogStatistics(const std::string& label, uint64_t frame, uint32_t id, uint64_t address,
                   vk::Format format, uint32_t width, uint32_t height, const uint8_t* data,
                   uint64_t size) {
	const auto hash = XXH3_64bits(data, static_cast<size_t>(size));
	const auto texel_size = vk::blockSize(format);
	std::array<double, 4> sum {}, low {}, high {};
	low.fill(std::numeric_limits<double>::max());
	high.fill(std::numeric_limits<double>::lowest());
	// KYTY_TRACE_EXTREME=<value>: the magnitude that flags an image (default 60000).
	static const double extreme_limit = [] {
		const char* text  = std::getenv("KYTY_TRACE_EXTREME");
		const double value = text != nullptr ? std::strtod(text, nullptr) : 0.0;
		return value > 0.0 ? value : 60000.0;
	}();
	uint64_t nan = 0, inf = 0, texels = 0, over = 0;
	uint32_t channels = 0;
	for (uint64_t offset = 0; offset + texel_size <= size; offset += texel_size) {
		std::array<double, 4> value {};
		if (!DecodeTexel(format, data + offset, value, channels)) {
			break;
		}
		texels++;
		for (uint32_t c = 0; c < channels; c++) {
			if (std::isnan(value[c])) {
				nan++;
				continue;
			}
			if (std::isinf(value[c])) {
				inf++;
				continue;
			}
			if (std::abs(value[c]) >= extreme_limit) {
				over++;
			}
			sum[c] += value[c];
			low[c]  = std::min(low[c], value[c]);
			high[c] = std::max(high[c], value[c]);
		}
	}
	// Per-work snapshots log only images holding NaN, infinity or values of 60000 and more,
	// and the snapshot where such an image becomes clean again.
	if (label.rfind("snap", 0) == 0 && format != vk::Format::eR32G32Uint) {
		static std::mutex                        flagged_mutex;
		static std::unordered_map<uint32_t, bool> flagged;
		bool extreme = nan != 0 || inf != 0;
		for (uint32_t c = 0; c < channels && texels != 0; c++) {
			extreme = extreme || high[c] >= extreme_limit || low[c] <= -extreme_limit;
		}
		std::scoped_lock lock {flagged_mutex};
		auto&            was = flagged[id];
		if (!extreme && !was) {
			return;
		}
		was = extreme;
	}
	std::string channel_text;
	for (uint32_t c = 0; c < channels && texels != 0; c++) {
		channel_text += fmt::format(" c{}={:.4g}/{:.4g}/{:.4g}", c, low[c],
		                            sum[c] / static_cast<double>(texels), high[c]);
	}
	LOGF("TextureTrace %s frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%u hash=%016" PRIx64
	     " nan=%" PRIu64 " inf=%" PRIu64 " over=%" PRIu64 "%s\n",
	     label.c_str(), frame, id, address, vk::to_string(format).c_str(), width, height, hash, nan,
	     inf, over, texels == 0 ? " (format not decoded)" : channel_text.c_str());
}

} // namespace TextureTrace

void TextureCacheTraceFrames(uint32_t frames) noexcept {
	TraceCapture::BeginTrace();
	{
		std::scoped_lock lock {TextureTrace::g_work_mutex};
		TextureTrace::g_sampled_seen.clear();
	}
	// Each trace numbers its works from 1, so KYTY_CAPTURE_EVERY ranges fit every trace.
	TextureTrace::g_work_seq.store(0, std::memory_order_relaxed);
	TextureTrace::g_pending.store(frames, std::memory_order_relaxed);
	LOGF("TextureTrace: tracing %u frames from the next frame boundary\n", frames);
}

bool TextureCacheTraceActive() noexcept {
	return TextureTrace::Active();
}

uint32_t TextureCacheTraceWork(const char* kind, uint64_t shader, uint64_t secondary) {
	if (!TextureTrace::Active()) {
		return 0;
	}
	const auto seq = TextureTrace::g_work_seq.fetch_add(1, std::memory_order_relaxed) + 1;
	std::scoped_lock lock {TextureTrace::g_work_mutex};
	auto  written = std::exchange(TextureTrace::g_work_written, {});
	auto  sampled = std::exchange(TextureTrace::g_work_sampled, {});
	if (TraceCapture::Enabled() && TraceCapture::ShaderWanted(shader, secondary)) {
		for (const auto index: sampled) {
			if (std::find(written.begin(), written.end(), index) == written.end()) {
				written.push_back(index);
			}
		}
	}
	auto  label   = fmt::format("snap#{:06} after {} {:016x}/{:016x}", seq, kind, shader, secondary);
	if (TraceCapture::Enabled() && TraceCapture::OnlyChosenShaders() &&
	    !TraceCapture::ShaderWanted(shader, secondary)) {
		// KYTY_CAPTURE_ONLY=1: other works take no pictures, which keeps the readback budget
		// for the chosen ones.
		TextureTrace::g_prev_written.clear();
		return seq;
	}
	if (TraceCapture::Enabled() && !TraceCapture::EveryWork(seq) &&
	    !TraceCapture::ShaderWanted(shader, secondary)) {
		// End of pass: the images the previous work wrote that this one does not.
		std::vector<uint32_t> ended;
		for (const auto index: TextureTrace::g_prev_written) {
			if (std::find(written.begin(), written.end(), index) == written.end()) {
				ended.push_back(index);
			}
		}
		if (!ended.empty()) {
			TextureTrace::g_snapshots.emplace_back(TextureTrace::g_prev_label, std::move(ended));
		}
		TextureTrace::g_prev_written = std::move(written);
		TextureTrace::g_prev_label   = std::move(label);
	} else if (!written.empty()) {
		TextureTrace::g_snapshots.emplace_back(std::move(label), std::move(written));
	}
	return seq;
}

void TextureCacheTraceNoteWritten(Common::SlotId id) {
	if (!TextureTrace::Active() || !id) {
		return;
	}
	std::scoped_lock lock {TextureTrace::g_work_mutex};
	if (std::find(TextureTrace::g_work_written.begin(), TextureTrace::g_work_written.end(),
	              id.index) == TextureTrace::g_work_written.end()) {
		TextureTrace::g_work_written.push_back(id.index);
	}
}


namespace {

constexpr uint64_t NumFramesBeforeRemoval = 16;
// Largest GPU-written tiled image (in texels) that is written back to guest memory on submit.
constexpr uint64_t SmallTiledReadbackTexels = 64 * 64;
// KYTY_TILED_READBACK_MAX_TEXELS=<n>: write back tiled images up to n texels instead (testing).
[[nodiscard]] uint64_t TiledReadbackMaxTexels() {
	static const uint64_t max = [] {
		const char* text = std::getenv("KYTY_TILED_READBACK_MAX_TEXELS");
		const auto  value = text == nullptr ? uint64_t {0} : static_cast<uint64_t>(std::strtoull(text, nullptr, 10));
		return value == 0 ? SmallTiledReadbackTexels : value;
	}();
	return max;
}

// KYTY_SNORM_CLEAR (default on; 0 for the old way): DCC fast clears of signed normalized colors.
[[nodiscard]] bool SnormClearEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SNORM_CLEAR");
		return text == nullptr || *text == '\0' || *text != '0';
	}();
	return enabled;
}

[[nodiscard]] bool IsSnormColor(vk::Format format) {
	switch (format) {
		case vk::Format::eR8Snorm:
		case vk::Format::eR8G8Snorm:
		case vk::Format::eR8G8B8A8Snorm:
		case vk::Format::eB8G8R8A8Snorm:
		case vk::Format::eR16Snorm:
		case vk::Format::eR16G16Snorm:
		case vk::Format::eR16G16B16A16Snorm: return true;
		default: return false;
	}
}

[[nodiscard]] bool DecodeColorClear(const TextureCache::ImageDesc& desc, uint8_t code,
                                  vk::ClearColorValue& clear) {
	const auto& metadata = desc.info.metadata;
	const auto  format   = desc.info.IsDepth()
	                           ? TextureGetSurfaceFormatInfo(desc.info.guest_format).vk_format
	                           : desc.view_info.format;
	const bool  cmask    = metadata.kind == ImageMetadataKind::Cmask;
	if (cmask ? code == 0 : code == 0x20) {
		// Register clears belong to the color buffer; the texture pipe cannot decode them.
		return desc.type == TextureCache::BindingType::RenderTarget &&
		       metadata.clear_register_valid &&
		       DecodePackedColorClear(format, metadata.clear_word, clear);
	}
	if (cmask) {
		return false;
	}
	switch (code) {
		case 0x00:
		case 0x40:
		case 0x80:
		case 0xc0: break;
		default: return false;
	}
	clear = {};
	if (code == 0x00) {
		return true;
	}
	switch (format) {
		case vk::Format::eR8Unorm:
		case vk::Format::eR8G8Unorm:
		case vk::Format::eR8G8B8A8Unorm:
		case vk::Format::eR8G8B8A8Srgb:
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eA2B10G10R10UnormPack32:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eR5G6B5UnormPack16:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR4G4B4A4UnormPack16:
		case vk::Format::eR16Unorm:
		case vk::Format::eR16G16Unorm:
		case vk::Format::eR16G16B16A16Unorm:
		case vk::Format::eR16Sfloat:
		case vk::Format::eR16G16Sfloat:
		case vk::Format::eR16G16B16A16Sfloat:
		case vk::Format::eR32Sfloat:
		case vk::Format::eR32G32Sfloat:
		case vk::Format::eR32G32B32A32Sfloat:
		case vk::Format::eB10G11R11UfloatPack32: break;
		default:
			// The keys mean 0 and 1 here too. Jedi: Fallen Order clears its 1024x1024 R8G8B8A8Snorm
			// map of the ground around the player to alpha 1 this way every frame.
			if (IsSnormColor(format) && SnormClearEnabled()) {
				break;
			}
			return false;
	}
	const float          rgb   = (code & 0x80u) != 0 ? 1.0f : 0.0f;
	const float          alpha = (code & 0x40u) != 0 ? 1.0f : 0.0f;
	std::array<float, 4> channels {rgb, rgb, rgb, alpha};
	if (!metadata.dcc_alpha_msb) {
		std::swap(channels[0], channels[3]);
	}
	// DCC clear decoding clamps missing lanes before applying the format swizzle.
	const auto components = vk::componentCount(format);
	if (components == 1) {
		channels[0] = channels[3];
	} else if (components == 2) {
		channels[1] = channels[3];
	}
	switch (format) {
		case vk::Format::eB8G8R8A8Unorm:
		case vk::Format::eB8G8R8A8Srgb:
		case vk::Format::eB8G8R8A8Snorm:
		case vk::Format::eA2R10G10B10UnormPack32:
		case vk::Format::eA1R5G5B5UnormPack16:
		case vk::Format::eR5G6B5UnormPack16: std::swap(channels[0], channels[2]); break;
		case vk::Format::eR4G4B4A4UnormPack16:
			std::reverse(channels.begin(), channels.end());
			break;
		default: break;
	}
	clear.float32 = channels;
	return true;
}

// Names each format and key of a fast clear once: decoded signed ones, and any that is dropped, which
// leaves old memory in the image. certain is false where only the GPU sees the metadata.
void NoteColorClear(const TextureCache::ImageDesc& desc, uint8_t code, bool decoded, bool certain) {
	const auto format = desc.view_info.format;
	if (decoded ? !IsSnormColor(format) : (code & 0x1fu) != 0) {
		return;
	}
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> seen;
	const uint64_t key = (static_cast<uint64_t>(format) << 16u) | (uint64_t {code} << 8u) |
	                     (static_cast<uint64_t>(desc.type) << 2u) | (decoded ? 2u : 0u) |
	                     (certain ? 1u : 0u);
	std::scoped_lock lock {mutex};
	if (seen.size() < 256u && seen.insert(key).second) {
		LOGF("ColorClearKey: %s code=0x%02x %s addr=0x%016" PRIx64 " %ux%u binding=%u meta=0x%016" PRIx64
		     " word=0x%016" PRIx64 "\n",
		     vk::to_string(format).c_str(), code,
		     decoded ? "cleared" : (certain ? "NOT DECODED" : "cannot be decoded if used"),
		     desc.info.data.address, desc.info.extent.width, desc.info.extent.height,
		     static_cast<uint32_t>(desc.type), desc.info.metadata.range.address,
		     desc.info.metadata.clear_word);
	}
}

} // namespace

TextureCache::TextureCache(GraphicContext& graphics, CommandScheduler& scheduler,
                           PageManager& page_manager, BufferCache& buffer_cache,
                           ResolveCache& resolve_cache)
    : m_graphics(graphics), m_scheduler(scheduler), m_page_manager(page_manager),
      m_blit_helper(graphics, scheduler),
      m_tiler(graphics, scheduler, buffer_cache.GetUtilityBuffer(MemoryUsage::Stream)),
      m_buffer_cache(buffer_cache), m_resolve_cache(resolve_cache),
      m_readback_linear_images(Config::ReadbackLinearImagesEnabled()),
      m_track_layer_writes(Config::TrackArrayLayerWritesEnabled()),
      m_readback_tiled_images(Config::ReadbackTiledImagesEnabled()),
      m_readback_storage_images(Config::ReadbackStorageImagesEnabled()) {
	if (m_graphics.CanReportMemoryUsage()) {
		constexpr int64_t GiB = 1024ll * 1024 * 1024;
		const auto        budget =
		    static_cast<int64_t>(std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		m_pressure_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB), GiB + GiB / 2));
		m_critical_gc_memory = static_cast<uint64_t>(
		    std::max<int64_t>(std::min(budget - 2 * threshold / 10, budget - GiB / 2), 3 * GiB));
		m_trigger_gc_memory = static_cast<uint64_t>(std::max<int64_t>((budget - threshold) / 2, 0));
	}
}

TextureCache::~TextureCache() {
	for (auto& [address, kept]: m_kept_texels) {
		ReleaseKeptSource(kept);
	}
	m_slot_images.ForEach([&](ImageId id, const Image& image) {
		if (image.registered) {
			UnregisterImage(id);
		}
	});
}

bool TextureCache::SameBacking(const ImageInfo& cached, const ImageInfo& requested,
                               bool exact_format) {
	if (cached.data.address != requested.data.address) {
		return false;
	}
	if (cached.data.size != requested.data.size) {
		return false;
	}
	if (cached.extent != requested.extent) {
		return false;
	}
	if (cached.resources.levels < requested.resources.levels ||
	    cached.resources.layers < requested.resources.layers) {
		return false;
	}
	if (cached.samples != requested.samples) {
		return false;
	}
	if (cached.bytes_per_block != requested.bytes_per_block) {
		return false;
	}
	if (cached.tile_mode != requested.tile_mode) {
		return false;
	}
	if (cached.GetColorTransform() != requested.GetColorTransform()) {
		return false;
	}
	if (!ImageViewOps::FormatsCompatible(cached.pixel_format, requested.pixel_format) ||
	    cached.type != requested.type) {
		return false;
	}
	if (exact_format && cached.pixel_format != requested.pixel_format) {
		return false;
	}
	return true;
}

TextureCache::BindingType TextureCache::UploadBinding(const Image& image) {
	if (image.info.IsDepth()) {
		if (image.info.tile_mode == Prospero::TileMode::kDepth ||
		    image.info.tile_mode == Prospero::TileMode::kLinear) {
			return BindingType::DepthTarget;
		}
		return BindingType::Texture;
	}
	if (image.usage.render_target) {
		return BindingType::RenderTarget;
	}
	if (image.usage.video_out) {
		return BindingType::VideoOut;
	}
	return BindingType::Texture;
}

namespace {
struct ImageOriginNote {
	const char*             kind  = "other";
	std::array<uint32_t, 8> words = {};
	uint32_t                count = 0;
};
thread_local ImageOriginNote t_image_origin;
} // namespace

void TextureCache::NoteImageOrigin(const char* kind, const uint32_t* words,
                                   uint32_t count) noexcept {
	t_image_origin.kind  = kind;
	t_image_origin.count = std::min<uint32_t>(count, 8u);
	std::copy_n(words, t_image_origin.count, t_image_origin.words.begin());
}

namespace {
// KYTY_PERF_LOG=1: every 5 s, log the kinds of image created again soon after one like it was
// freed at the same address, and why it was freed (speed project: 120-240 images/s are created
// in steady gameplay in Survivor, Requiem and TLOU Part I).
class ImageChurn final {
public:
	static bool Enabled() {
		static const bool on = [] {
			const char* text = std::getenv("KYTY_PERF_LOG");
			return text != nullptr && *text != '\0' && *text != '0';
		}();
		return on;
	}

	void NoteFree(const ImageInfo& info, const char* why, uint64_t frame) {
		std::scoped_lock lock(m_mutex);
		if (m_freed.size() > 50000u) {
			m_freed.clear();
		}
		m_freed[info.data.address] = {info.pixel_format, info.extent.width, info.extent.height,
		                              info.resources.layers, why, frame};
		m_frees[why]++;
	}

	void NoteCreate(const ImageInfo& info, const char* path, uint64_t frame) {
		std::scoped_lock lock(m_mutex);
		const char* why     = "first";
		uint64_t    age     = 0;
		bool        same    = false;
		if (const auto it = m_freed.find(info.data.address); it != m_freed.end()) {
			const auto& freed = it->second;
			same = freed.format == info.pixel_format && freed.width == info.extent.width &&
			       freed.height == info.extent.height && freed.layers == info.resources.layers;
			why  = freed.why;
			age  = frame - freed.frame;
			m_freed.erase(it);
		}
		const auto key = fmt::format("{:<11} after {:<15} {:<4} {} {}x{}x{} age<={}", path, why,
		                             same ? "same" : "diff", vk::to_string(info.pixel_format),
		                             info.extent.width, info.extent.height, info.resources.layers,
		                             age <= 1 ? 1 : age <= 10 ? 10 : 1000);
		m_created[key]++;
		m_total++;
		Report();
	}

private:
	struct Freed {
		vk::Format  format = vk::Format::eUndefined;
		uint32_t    width = 0, height = 0, layers = 0;
		const char* why   = nullptr;
		uint64_t    frame = 0;
	};

	void Report() {
		const auto now = std::chrono::steady_clock::now();
		if (now - m_last < std::chrono::seconds(5)) {
			return;
		}
		const double seconds = std::chrono::duration<double>(now - m_last).count();
		m_last               = now;
		std::vector<std::pair<uint64_t, std::string>> top;
		top.reserve(m_created.size());
		for (const auto& [key, count]: m_created) {
			top.emplace_back(count, key);
		}
		std::sort(top.begin(), top.end(), std::greater<>());
		LOGF("ImageChurn: %.0f images/s created\n", static_cast<double>(m_total) / seconds);
		for (size_t i = 0; i < top.size() && i < 10; i++) {
			LOGF("ImageChurn:   %6.1f/s %s\n", static_cast<double>(top[i].first) / seconds,
			     top[i].second.c_str());
		}
		std::string frees;
		for (const auto& [why, count]: m_frees) {
			frees += fmt::format(" {}={:.1f}", why, static_cast<double>(count) / seconds);
		}
		LOGF("ImageChurn:   freed/s:%s\n", frees.c_str());
		m_created.clear();
		m_frees.clear();
		m_total = 0;
	}

	std::mutex                                m_mutex;
	std::unordered_map<uint64_t, Freed>       m_freed; // The last one at each address.
	std::map<std::string, uint64_t>           m_created;
	std::map<std::string, uint64_t>           m_frees;
	uint64_t                                  m_total = 0;
	std::chrono::steady_clock::time_point     m_last = std::chrono::steady_clock::now();
};

ImageChurn& Churn() {
	static ImageChurn churn;
	return churn;
}
} // namespace

// Read once at the start: set and not "0".
static bool SwitchOn(const char* name) {
	const char* text = std::getenv(name);
	return text != nullptr && *text != '\0' && *text != '0';
}

// KYTY_SKIP_POOL_CLEAR=1: a pooled image that takes over a whole other image at once is not
// cleared to zeros first.
static bool SkipPoolClear() {
	static const bool enabled = SwitchOn("KYTY_SKIP_POOL_CLEAR");
	return enabled;
}

ImageId TextureCache::InsertImage(const ImageInfo& info, const char* path, bool overwritten) {
	KYTY_HOST_SCOPE("tex.create-image");
	if (ImageChurn::Enabled()) {
		Churn().NoteCreate(info, path, m_gc_tick);
	}
	const auto id = m_slot_images.insert(m_graphics, m_scheduler, info);
	Common::FlightRecorder::NoteOne("image-create", info.data.address, info.data.size,
	                                Common::FlightRecorder::Letters(path),
	                                (uint64_t {info.extent.width} << 48u) |
	                                    (uint64_t {info.extent.height} << 32u) |
	                                    static_cast<uint32_t>(info.pixel_format),
	                                id.index);
	RegisterImage(id);
	if (auto& backing = m_slot_images[id].backing;
	    std::exchange(backing.recycled, false) &&
	    !(overwritten && !(ImageAspectMask(backing.format) & vk::ImageAspectFlagBits::eStencil))) {
		// A pooled image starts from zeros, like the new allocation it replaces.
		auto&       image   = m_slot_images[id];
		auto&       command = m_scheduler.Current();
		const auto  aspects = ImageAspectMask(backing.format);
		const vk::ImageSubresourceRange range {aspects, 0, backing.mip_levels, 0, backing.layers};
		command.EndRendering();
		image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
		              command.Handle());
		if (aspects == vk::ImageAspectFlagBits::eColor) {
			const vk::ClearColorValue zero {};
			command.Handle().clearColorImage(backing.image, vk::ImageLayout::eTransferDstOptimal,
			                                 &zero, 1, &range);
		} else {
			const vk::ClearDepthStencilValue zero {0.0f, 0u};
			command.Handle().clearDepthStencilImage(
			    backing.image, vk::ImageLayout::eTransferDstOptimal, &zero, 1, &range);
		}
	}
	// KYTY_WATCH_IMAGE=<w>x<h>x<layers>: point the address watch (KYTY_WATCH_ADDR) at each new
	// image of that size, for images whose address changes from run to run.
	static const std::array<uint32_t, 3> watch_image = [] {
		std::array<uint32_t, 3> result {};
		if (const char* text = std::getenv("KYTY_WATCH_IMAGE"); text != nullptr) {
			(void)std::sscanf(text, "%ux%ux%u", &result[0], &result[1], &result[2]);
		}
		return result;
	}();
	if (watch_image[0] != 0 && info.extent.width == watch_image[0] &&
	    info.extent.height == watch_image[1] && info.resources.layers == watch_image[2]) {
		WatchAddressSet(info.data.address, info.data.size);
		LOGF("AddrWatch: now watching image id=%u addr=0x%016" PRIx64 " size=0x%" PRIx64 "\n",
		     id.index, info.data.address, info.data.size);
	}
	// Images of 256 MB or more, with the descriptor that asked for them (TLOU Part II creates a
	// 2560x1440 R32 array of 28 layers again and again before it runs out of video memory).
	if (info.data.size >= (uint64_t {256} << 20u)) {
		GraphicContext::NoteLargeRequest(info.data.size);
		static std::atomic<uint32_t> large_logged {0};
		if (large_logged.fetch_add(1, std::memory_order_relaxed) < 128) {
			std::string words;
			for (uint32_t i = 0; i < t_image_origin.count; ++i) {
				words += fmt::format("{}{:08x}", i == 0 ? "" : ",", t_image_origin.words[i]);
			}
			LOGF("LargeImage: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " size=0x%" PRIx64
			     " %s %ux%ux%u mips=%u layers=%u type=%u depth=%d tiled=%d path=%s from=%s words=%s\n",
			     m_gc_tick, id.index, info.data.address, info.data.size,
			     vk::to_string(info.pixel_format).c_str(), info.extent.width, info.extent.height,
			     info.extent.depth, info.resources.levels, info.resources.layers,
			     static_cast<uint32_t>(info.type), info.IsDepth() ? 1 : 0, info.IsTiled() ? 1 : 0,
			     path, t_image_origin.kind, words.c_str());
		}
	}
	// An image larger than the guest mapping it starts in covers unrelated allocations: CPU
	// writes there re-upload it over GPU-written contents.
	if (const auto extent = Libs::LibKernel::Memory::MappingExtent(info.data.address);
	    extent != 0 && info.data.size > extent) {
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 256) {
			std::string words;
			for (uint32_t i = 0; i < t_image_origin.count; ++i) {
				words += fmt::format("{}{:08x}", i == 0 ? "" : ",", t_image_origin.words[i]);
			}
			LOGF("ImageBeyondMapping: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " size=0x%" PRIx64
			     " mapping=0x%" PRIx64 " %s %ux%ux%u mips=%u layers=%u type=%u from=%s words=%s\n",
			     m_gc_tick, id.index, info.data.address, info.data.size, extent,
			     vk::to_string(info.pixel_format).c_str(), info.extent.width, info.extent.height,
			     info.extent.depth, info.resources.levels, info.resources.layers,
			     static_cast<uint32_t>(info.type), t_image_origin.kind, words.c_str());
		}
	}
	// The Callisto Protocol grows its reflection-probe cube array by creating a bigger one, which
	// a compute copy fills with the old slices; the new slots hold stale bytes of whatever used
	// the memory before (movie data) until a capture is written there, and the glare/speckles
	// sample them. Such arrays, first seen as a storage target, start from zeros.
	if (m_track_layer_writes && std::strcmp(t_image_origin.kind, "storage") == 0 &&
	    info.resources.layers >= 6 && info.IsTiled() && !info.IsBlock() && !info.IsDepth() &&
	    !info.IsVolume() && !info.HasMetadata() && info.samples == 1) {
		m_slot_images[id].zero_init = true;
	}
	// KYTY_STORAGE_ZERO_INIT=1: the same for every new image first seen as a storage target
	// (any layer count, volumes too). Its guest memory holds stale CPU-side bytes, not what the
	// GPU last wrote there, so anything the shader leaves unwritten is junk. TLOU Part II's fog
	// volume (256x144x64) is only written up to the nearest surface in each tile; the far slices
	// came up from guest memory full of NaN, which spread into the frame as black popping.
	static const bool storage_zero_init = [] {
		const char* text = std::getenv("KYTY_STORAGE_ZERO_INIT");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	if (storage_zero_init && std::strcmp(t_image_origin.kind, "storage") == 0 &&
	    !info.IsBlock() && !info.IsDepth() && !info.HasMetadata() && info.samples == 1) {
		m_slot_images[id].zero_init = true;
	}
	t_image_origin = {};
	return id;
}

void TextureCache::RegisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	const auto& data  = image.info.data;
	if (image.registered || data.Empty()) {
		EXIT("TextureCache: invalid image registration\n");
	}
	if (data.size > UINT32_MAX) {
		EXIT("TextureCache: image larger than 4 GiB\n");
	}
	const BucketEntry entry {
	    .address = data.address, .size = static_cast<uint32_t>(data.size), .id = id};
	ForEachPage(data.address, data.size, [this, &entry](uint64_t page) {
		m_image_page_table[page].entries.push_back(entry);
	});
	m_registrations.fetch_add(1, std::memory_order_release);
	image.registered = true;
	image.HeapExtentChanged();
	image.lru_id     = m_lru_cache.Insert(id, m_gc_tick);
	m_resolve_cache.InvalidateRange(data.address, data.size);
	m_total_used_memory += image.AccountedSize();
}

void TextureCache::UnregisterImage(ImageId id) {
	auto& image = m_slot_images[id];
	image.HeapChanged();
	image.HeapExtentChanged();
	UntrackImage(id);
	ForEachPage(image.info.data.address, image.info.data.size, [this, id](uint64_t page) {
		auto* bucket = m_image_page_table.Find(page);
		if (bucket == nullptr) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		auto&      entries = bucket->entries;
		const auto entry   = std::ranges::find(entries, id, &BucketEntry::id);
		if (entry == entries.end()) {
			EXIT("TextureCache: image missing from page owner index\n");
		}
		entries.erase(entry);
	});
	m_lru_cache.Free(image.lru_id);
	m_total_used_memory -= image.AccountedSize();
	image.registered = false;
	m_resolve_cache.InvalidateRange(image.info.data.address, image.info.data.size);
}

void TextureCache::DeleteImage(ImageId id) {
	KYTY_HOST_SCOPE("tex.delete-image");
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	if (image.depth_id) {
		std::erase(m_slot_images[image.depth_id].stencil_ids, id);
	} else {
		// Detach first: deleting each association also unlinks it from its depth owner.
		for (const auto association: std::exchange(image.stencil_ids, {})) {
			FreeImage(association, "association");
		}
	}
	m_download_images.erase(id);
	if (image.info.metadata.kind == ImageMetadataKind::Htile) {
		ReleaseMeta(id, image.info.metadata.range.address);
	}
	UnregisterImage(id);
	if (m_scheduler.Active()) {
		const auto bytes = image.AccountedSize();
		m_pending_free_bytes += bytes;
		m_scheduler.DeferOperation([this, id, bytes] { EraseReplacedImage(id, bytes); });
	} else {
		m_slot_images.erase(id);
	}
}

void TextureCache::EraseReplacedImage(ImageId id, uint64_t bytes) {
	// Preparing a draw can submit the scheduler after the draw chose to keep this image.
	auto& keep = m_slot_images[id].binding.keep_replaced;
	if (keep != 0) {
		keep--;
		m_scheduler.DeferOperation([this, id, bytes] { EraseReplacedImage(id, bytes); });
		return;
	}
	m_pending_free_bytes -= bytes;
	m_slot_images.erase(id);
}

void TextureCache::FreeImage(ImageId id, const char* why) {
	if (Common::FlightRecorder::Enabled()) {
		const auto& gone = m_slot_images[id];
		Common::FlightRecorder::NoteOne(
		    "image-free", gone.info.data.address, gone.info.data.size,
		    Common::FlightRecorder::Letters(why),
		    (uint64_t {gone.info.extent.width} << 48u) | (uint64_t {gone.info.extent.height} << 32u) |
		        static_cast<uint32_t>(gone.info.pixel_format),
		    (gone.IsGpuModified() ? 0x80000000u : 0u) | id.index);
	}
	if (ImageChurn::Enabled()) {
		Churn().NoteFree(m_slot_images[id].info, why, m_gc_tick);
	}
	if (const auto& freed = m_slot_images[id].info; freed.data.size >= (uint64_t {256} << 20u)) {
		static std::atomic<uint32_t> large_freed {0};
		if (large_freed.fetch_add(1, std::memory_order_relaxed) < 128) {
			LOGF("LargeImage: frame=%" PRIu64 " id=%u freed (%s) addr=0x%016" PRIx64
			     " %s %ux%u layers=%u\n",
			     m_gc_tick, id.index, why, freed.data.address,
			     vk::to_string(freed.pixel_format).c_str(), freed.extent.width,
			     freed.extent.height, freed.resources.layers);
		}
	}
	if (TextureTrace::Active()) {
		TextureTrace::Log("free", "", m_gc_tick, id, m_slot_images[id]);
	}
	m_slot_images[id].ClearGpuModified();
	DeleteImage(id);
}

void TextureCache::TouchImage(Image& image) {
	if (image.registered) {
		m_lru_cache.Touch(image.lru_id, m_gc_tick);
	}
}

void TextureCache::MarkAsMaybeDirty(ImageId id, Image& image) {
	image.MarkMaybeCpuDirty();
	UntrackImage(id);
}

void TextureCache::TrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	const auto image_end   = image.info.data.End();
	if (image_begin == image.track_addr && image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked()) {
		image.track_addr     = image_begin;
		image.track_addr_end = image_end;
		m_page_manager.UpdatePageWatchers<true>(image_begin, image.info.data.size);
		return;
	}
	if (image_begin < image.track_addr) {
		TrackImageHead(id);
	}
	if (image.track_addr_end < image_end) {
		TrackImageTail(id);
	}
}

void TextureCache::TrackImageHead(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_begin = image.info.data.address;
	if (image_begin == image.track_addr) {
		return;
	}
	if (!image.IsTracked() || image_begin > image.track_addr) {
		EXIT("TextureCache: invalid image head tracking range\n");
	}
	const auto size  = image.track_addr - image_begin;
	image.track_addr = image_begin;
	m_page_manager.UpdatePageWatchers<true>(image_begin, size);
}

void TextureCache::TrackImageTail(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.registered) {
		return;
	}
	const auto image_end = image.info.data.End();
	if (image_end == image.track_addr_end) {
		return;
	}
	if (!image.IsTracked() || image.track_addr_end > image_end) {
		EXIT("TextureCache: invalid image tail tracking range\n");
	}
	const auto address   = image.track_addr_end;
	const auto size      = image_end - address;
	image.track_addr_end = image_end;
	m_page_manager.UpdatePageWatchers<true>(address, size);
}

void TextureCache::UntrackImage(ImageId id) {
	auto& image = m_slot_images[id];
	if (!image.IsTracked()) {
		return;
	}
	const auto address   = image.track_addr;
	const auto size      = image.track_addr_end - image.track_addr;
	image.track_addr     = 0;
	image.track_addr_end = 0;
	image.NoteChange();
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

void TextureCache::UntrackImageHead(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto begin = image.info.data.address;
	if (!image.IsTracked() || begin < image.track_addr) {
		return;
	}
	const auto address = Common::AlignDown(begin + TRACKER_PAGE_SIZE, TRACKER_PAGE_SIZE);
	const auto size    = address - begin;
	image.track_addr   = address;
	image.NoteChange();
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(begin, size);
	}
}

void TextureCache::UntrackImageTail(ImageId id) {
	auto&      image = m_slot_images[id];
	const auto end   = image.info.data.End();
	if (!image.IsTracked() || image.track_addr_end < end) {
		return;
	}
	const auto address   = Common::AlignDown(end, TRACKER_PAGE_SIZE);
	const auto size      = end - address;
	image.track_addr_end = address;
	image.NoteChange();
	image.HeapChanged();
	if (image.track_addr == image.track_addr_end) {
		MarkAsMaybeDirty(id, image);
	}
	if (size != 0) {
		m_page_manager.UpdatePageWatchers<false>(address, size);
	}
}

bool TextureCache::TrackImageDownload(ImageId id, Image& image) {
	// Small tiled targets are written back too: games read GPU results such as reductions and
	// simulation state from them on the CPU (PPSA04263 keeps the origin of its ocean wave grid
	// in a 1x1 R32G32 target, and its water physics read it to sample the wave heights).
	const auto& info   = image.info;
	const auto  texels = static_cast<uint64_t>(info.extent.width) * info.extent.height *
	                     info.extent.depth * info.resources.layers;
	if (info.IsTiled() ? m_readback_tiled_images && texels <= TiledReadbackMaxTexels()
	                   : m_readback_linear_images) {
		m_download_images.insert(id);
		return true;
	}
	return false;
}

void TextureCache::ValidateImageDesc(const ImageDesc& desc) const {
	ImageOps::Validate(desc.info);
	if (desc.view_info.format == vk::Format::eUndefined || desc.view_info.level_count == 0 ||
	    desc.view_info.layer_count == 0 ||
	    desc.view_info.base_level >= desc.info.resources.levels ||
	    desc.view_info.level_count > desc.info.resources.levels - desc.view_info.base_level ||
	    (!desc.info.IsVolume() &&
	     (desc.view_info.base_layer >= desc.info.resources.layers ||
	      desc.view_info.layer_count > desc.info.resources.layers - desc.view_info.base_layer))) {
		EXIT("TextureCache: invalid image view description\n");
	}
	if (desc.type == BindingType::DepthTarget && !IsSupportedDepthTargetFormat(desc.info)) {
		EXIT("TextureCache: unsupported depth image description\n");
	}
	if (desc.type == BindingType::VideoOut && !IsSupportedVideoOutFormat(desc.info)) {
		EXIT("TextureCache: unsupported video-out image description\n");
	}
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression == VideoOutCompression::Unsupported) {
		EXIT("TextureCache: unsupported compressed video-out description\n");
	}
}

void TextureCache::RefreshCopySource(ImageId id) {
	auto& image = m_slot_images[id];
	RefreshImage(id);
	if (image.IsDefinitelyCpuDirty()) {
		EXIT("TextureCache: image copy source remained CPU-dirty after refresh\n");
	}
}

bool TextureCache::CopyD16(Image& destination, Image& source) {
	// Converts guest D16 between a four-byte host depth aspect and two-byte color or D16 depth.
	const bool source_wide = DepthStencilTransferBytes(source.backing.format) == sizeof(uint32_t);
	if (source_wide ==
	    (DepthStencilTransferBytes(destination.backing.format) == sizeof(uint32_t))) {
		return false;
	}
	auto& depth  = source_wide ? source : destination;
	auto& narrow = source_wide ? destination : source;
	if (depth.info.bytes_per_block != sizeof(uint16_t) ||
	    narrow.info.bytes_per_block != sizeof(uint16_t)) {
		return false;
	}
	EXIT_IF(source.backing.samples != 1 || destination.backing.samples != 1 ||
	        source.info.resources.levels != 1 || destination.info.resources.levels != 1 ||
	        source.info.extent != destination.info.extent ||
	        source.info.resources.layers != destination.info.resources.layers);

	const auto     layers = depth.info.resources.layers;
	const uint64_t depth_slice =
	    static_cast<uint64_t>(depth.info.pitch) * depth.info.extent.height * sizeof(uint32_t);
	const uint64_t narrow_slice =
	    static_cast<uint64_t>(narrow.info.pitch) * narrow.info.extent.height * sizeof(uint16_t);
	EXIT_IF(layers == 0 || depth_slice > UINT64_MAX / layers || narrow_slice > UINT64_MAX / layers);
	const std::array depth_copies {
	    vk::BufferImageCopy {0,
	                         depth.info.pitch,
	                         depth.info.extent.height,
	                         {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                         {},
	                         depth.info.extent}};
	const std::array narrow_copies {
	    vk::BufferImageCopy {0,
	                         narrow.info.pitch,
	                         narrow.info.extent.height,
	                         {narrow.info.IsDepth() ? vk::ImageAspectFlagBits::eDepth
	                                                : vk::ImageAspectFlagBits::eColor,
	                          0, 0, layers},
	                         {},
	                         narrow.info.extent}};

	auto depth_buffer  = m_tiler.GetScratchBuffer(depth_slice * layers);
	auto narrow_buffer = m_tiler.GetScratchBuffer(narrow_slice * layers, depth_buffer.buffer);
	const TileManager::D16Layout promote_layout {
	    .width               = depth.info.extent.width,
	    .height              = depth.info.extent.height,
	    .layers              = layers,
	    .source_row_stride   = static_cast<uint64_t>(narrow.info.pitch) * sizeof(uint16_t),
	    .target_row_stride   = static_cast<uint64_t>(depth.info.pitch) * sizeof(uint32_t),
	    .source_slice_stride = narrow_slice,
	    .target_slice_stride = depth_slice,
	};
	const bool d32 = DepthAspectTransferFormat(depth.backing.format) == vk::Format::eD32Sfloat;
	if (source_wide) {
		source.Download(depth_copies, depth_buffer.buffer, depth_buffer.offset, depth_buffer.size);
		m_tiler.ConvertD16(depth_buffer, narrow_buffer, TileManager::D16Direction::Demote, d32,
		                   {.width               = promote_layout.width,
		                    .height              = promote_layout.height,
		                    .layers              = promote_layout.layers,
		                    .source_row_stride   = promote_layout.target_row_stride,
		                    .target_row_stride   = promote_layout.source_row_stride,
		                    .source_slice_stride = promote_layout.target_slice_stride,
		                    .target_slice_stride = promote_layout.source_slice_stride});
		destination.Upload(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                   narrow_buffer.size);
	} else {
		source.Download(narrow_copies, narrow_buffer.buffer, narrow_buffer.offset,
		                narrow_buffer.size);
		m_tiler.ConvertD16(narrow_buffer, depth_buffer, TileManager::D16Direction::Promote, d32,
		                   promote_layout);
		destination.Upload(depth_copies, depth_buffer.buffer, depth_buffer.offset,
		                   depth_buffer.size);
	}
	return true;
}

// maintenance8 allows bitwise copies between these color formats and a depth or stencil aspect.
static bool CanCopyAspectToColor(vk::Format depth, vk::Format color) {
	switch (DepthStencilTransferBytes(depth)) {
		case 1:
			return color == vk::Format::eR8Uint || color == vk::Format::eR8Sint ||
			       color == vk::Format::eR8Unorm || color == vk::Format::eR8Snorm;
		case 2:
			return color == vk::Format::eR16Uint || color == vk::Format::eR16Sint ||
			       color == vk::Format::eR16Unorm || color == vk::Format::eR16Snorm ||
			       color == vk::Format::eR16Sfloat;
		case 4:
			return color == vk::Format::eR32Uint || color == vk::Format::eR32Sint ||
			       color == vk::Format::eR32Sfloat;
		default: return false;
	}
}

void TextureCache::CopyImage(ImageId destination_id, ImageId source_id) {
	if (m_slot_images[source_id].backing.image == nullptr) {
		CopyImageMip(destination_id, source_id, 0, 0);
		return;
	}
	RefreshCopySource(source_id);
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: cannot issue an unequal-sample image copy\n");
	}
	// The address watch names the image a new or resized image takes its contents from.
	WatchAddressLog(source.IsGpuModified() ? "image-copy-gpu" : "image-copy-cpu",
	                destination.info.data.address, destination.info.data.size,
	                source.info.data.address);
	destination.RefreshComplete();
	if (source.IsBufferModified()) {
		if (source.info.data == destination.info.data) {
			destination.MarkBufferModified();
		}
		return;
	}
	const bool source_depth = source.info.IsDepth();
	const bool dest_depth   = destination.info.IsDepth();
	const bool direct_copy =
	    source.info.GetColorTransform() == destination.info.GetColorTransform() &&
	    (source.backing.format == destination.backing.format ||
	     (!source_depth && !dest_depth &&
	      vk::blockSize(source.backing.format) == vk::blockSize(destination.backing.format)) ||
	     (m_graphics.maintenance8_enabled && source_depth != dest_depth &&
	      source.backing.image_type == destination.backing.image_type &&
	      CanCopyAspectToColor(source_depth ? source.backing.format : destination.backing.format,
	                           source_depth ? destination.backing.format : source.backing.format)));
	if (direct_copy) {
		destination.CopyImage(source);
	} else if (!CopyD16(destination, source)) {
		if (source.backing.samples != 1 || destination.backing.samples != 1) {
			EXIT("TextureCache: cross-format multisample image copy is unsupported\n");
		}
		auto& copy_buffer = m_buffer_cache.GetUtilityBuffer(MemoryUsage::DeviceLocal);
		destination.CopyImageWithBuffer(source, copy_buffer, m_tiler);
	}
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
	}
	destination.ClearBufferModified();
}

void TextureCache::CopyImageMip(ImageId destination_id, ImageId source_id, uint32_t mip,
                                uint32_t layer) {
	if (m_slot_images[source_id].backing.image == nullptr) {
		// A stencil association has no image of its own: its texels are the stencil aspect of the
		// depth image that owns it (Uncharted PPSA05389 recycles such an address for a texture).
		// Only contents the GPU wrote need a copy, the destination already holds guest memory.
		if (m_slot_images[destination_id].IsBufferModified()) {
			RefreshImage(destination_id);
		}
		auto& destination = m_slot_images[destination_id];
		auto& plane       = m_slot_images[source_id];
		bool  copied      = false;
		if (plane.SafeToDownload() && IsRawStencilPlane(plane) &&
		    destination.backing.image != nullptr && destination.backing.samples == 1 &&
		    destination.backing.image_type == vk::ImageType::e2D && !destination.info.IsDepth() &&
		    vk::blockSize(destination.backing.format) == 1) {
			const auto linear = m_tiler.GetScratchBuffer(plane.info.LinearSize());
			auto       reads  = plane.info.BufferCopies(linear.offset);
			std::vector<vk::BufferImageCopy> writes;
			for (auto& read: reads) {
				auto write                        = read;
				write.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eColor;
				write.imageSubresource.mipLevel += mip;
				write.imageSubresource.baseArrayLayer += layer;
				read.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
				read.imageSubresource.baseArrayLayer += plane.stencil_subresources.base_layer;
				const auto level = write.imageSubresource.mipLevel;
				if (level >= destination.backing.mip_levels ||
				    write.imageSubresource.baseArrayLayer + write.imageSubresource.layerCount >
				        destination.backing.layers) {
					continue;
				}
				write.imageExtent.width =
				    std::min(write.imageExtent.width,
				             std::max(destination.backing.extent.width >> level, 1u));
				write.imageExtent.height =
				    std::min(write.imageExtent.height,
				             std::max(destination.backing.extent.height >> level, 1u));
				writes.push_back(write);
			}
			if (!writes.empty()) {
				m_slot_images[plane.depth_id].Download(reads, linear.buffer, linear.offset,
				                                       linear.size);
				destination.Upload(writes, linear.buffer, linear.offset, linear.size);
				destination.RefreshComplete();
				destination.MarkGpuModified();
				copied = true;
			}
		}
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 16u) {
			LOGF("TextureCache: image at 0x%010" PRIx64 " %ux%u %s replaces the stencil plane at "
			     "0x%010" PRIx64 " %ux%u gpu=%d copied=%d\n",
			     destination.info.data.address, destination.info.extent.width,
			     destination.info.extent.height,
			     vk::to_string(destination.info.pixel_format).c_str(), plane.info.data.address,
			     plane.info.extent.width, plane.info.extent.height, plane.IsGpuModified() ? 1 : 0,
			     copied ? 1 : 0);
		}
		return;
	}
	RefreshCopySource(source_id);
	if (m_slot_images[destination_id].IsBufferModified()) {
		RefreshImage(destination_id);
	}
	auto& destination = m_slot_images[destination_id];
	auto& source      = m_slot_images[source_id];
	TrackImage(destination_id);
	if (source.IsBufferModified() || source.backing.samples != destination.backing.samples) {
		EXIT("TextureCache: invalid mip-copy ownership or sample count\n");
	}
	WatchAddressLog(source.IsGpuModified() ? "image-copymip-gpu" : "image-copymip-cpu",
	                destination.info.data.address, destination.info.data.size,
	                source.info.data.address);
	destination.CopyMip(source, mip, layer);
	if (source.IsGpuModified()) {
		destination.MarkGpuModified();
	}
}

ImageId TextureCache::ResolveDepthOverlap(const ImageInfo& requested, BindingType binding,
                                          ImageId cached_id) {
	auto& cached = m_slot_images[cached_id];
	if ((!cached.info.IsDepth() && !requested.IsDepth()) ||
	    cached.info.tile_mode != requested.tile_mode) {
		return {};
	}
	const bool stencil_match = requested.HasStencil() == cached.info.HasStencil();
	const bool bpp_match     = requested.bytes_per_block == cached.info.bytes_per_block;
	// PPSA04264, PPSA04288
	// A depth or storage view can cover a prefix of the same array. HTile describes the
	// depth view separately from the texel layout preserved in either direction.
	const bool retain_cached_layout =
	    requested.samples == 1 && cached.info.samples == 1 && cached.backing.samples == 1 &&
	    requested.data.size < cached.info.data.size && requested.extent == cached.info.extent &&
	    requested.resources.levels == 1 && cached.info.resources.levels == 1 &&
	    requested.resources.layers != 0 &&
	    requested.resources.layers < cached.info.resources.layers &&
	    requested.type == cached.info.type && requested.pitch == cached.info.pitch &&
	    requested.mip_layout[0].offset == 0 &&
	    cached.info.mip_layout[0].offset == 0 &&
	    requested.mip_layout[0].size == requested.data.size &&
	    cached.info.mip_layout[0].size == cached.info.data.size &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers &&
	    !requested.HasStencil() && !cached.info.HasStencil() &&
	    (requested.metadata.kind == ImageMetadataKind::None ||
	     requested.metadata.kind == ImageMetadataKind::Htile) &&
	    (cached.info.metadata.kind == ImageMetadataKind::None ||
	     cached.info.metadata.kind == ImageMetadataKind::Htile);
	// Depth bytes sampled through a color format no depth view provides (16_UINT, 8_8_UNORM)
	// need a color copy of the whole single-sample depth layout.
	const bool raw_depth_texture =
	    cached.info.IsDepth() && !requested.IsDepth() && !cached.info.HasSeparateStencil() &&
	    !requested.HasMetadata() && cached.backing.samples == 1 && requested.samples == 1 &&
	    requested.pitch == cached.info.pitch &&
	    (requested.resources == cached.info.resources || retain_cached_layout) &&
	    !IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	// PPSA18026
	// An image heap samples a whole depth array while a draw renders one of its slices. A view the
	// depth format can be sampled as, with more layers or levels, grows the depth image instead
	// of moving it to a color copy.
	// PPSA15508 (KYTY_GROW_STENCIL_DEPTH): the same for a depth/stencil target that is the first
	// slice of the array. The stencil plane stays the target's slice. A colour copy here was
	// moved back to depth by the draw's own target, and every draw rebuilt a 413 MB copy.
	const bool grow_stencil_depth =
	    Config::GrowStencilDepthEnabled() && cached.info.HasStencil() &&
	    cached.backing.samples == 1 && requested.samples == 1 && !requested.HasStencil() &&
	    requested.pitch == cached.info.pitch &&
	    requested.resources.levels == cached.info.resources.levels &&
	    requested.resources.layers > cached.info.resources.layers &&
	    requested.data.size % requested.resources.layers == 0 &&
	    cached.info.data.size % cached.info.resources.layers == 0 &&
	    requested.data.size / requested.resources.layers ==
	        cached.info.data.size / cached.info.resources.layers;
	const bool grow_depth =
	    binding == BindingType::Texture && cached.info.IsDepth() &&
	    (!cached.info.HasStencil() || grow_stencil_depth) && !requested.IsVolume() &&
	    requested.samples == cached.info.samples &&
	    IsSupportedSampledDepthFormat(cached.info.pixel_format, requested.pixel_format);
	bool recreate = cached.info.resources < requested.resources ||
	                requested.IsVolume() != cached.info.IsVolume();
	switch (binding) {
		case BindingType::Texture:
			recreate |= requested.IsDepth() && !cached.info.IsDepth();
			recreate |= raw_depth_texture;
			break;
		case BindingType::Storage: recreate |= cached.info.IsDepth(); break;
		case BindingType::RenderTarget: recreate |= cached.info.IsDepth(); break;
		case BindingType::DepthTarget:
			recreate |= !cached.info.IsDepth();
			recreate |= cached.info.IsDepth() && !(stencil_match && bpp_match);
			break;
		case BindingType::VideoOut: recreate |= cached.info.IsDepth(); break;
	}
	if (!recreate) {
		return cached_id;
	}
	RefreshImage(cached_id);
	auto info = requested;
	if (retain_cached_layout) {
		info.data               = cached.info.data;
		info.resources          = cached.info.resources;
		info.mip_layout         = cached.info.mip_layout;
		info.tiling             = cached.info.tiling;
		info.tiled_slice_stride = cached.info.tiled_slice_stride;
		info.first_tail_level   = cached.info.first_tail_level;
	}
	if (grow_depth) {
		info.pixel_format = cached.info.pixel_format;
		info.guest_format = cached.info.guest_format;
		info.metadata     = cached.info.metadata;
		info.stencil      = cached.info.stencil;
	}
	info.htile_initial_clear  = false;
	// CopyImage below then writes every texel.
	const bool overwritten =
	    SkipPoolClear() && cached.backing.image != nullptr && !cached.IsBufferModified() &&
	    !cached.IsCpuDirty() && cached.backing.samples == 1 && info.samples == 1 &&
	    info.extent == cached.info.extent && info.resources == cached.info.resources &&
	    info.resources.levels == 1 && !info.IsVolume() && !cached.info.IsVolume() &&
	    cached.backing.extent == cached.info.extent &&
	    cached.backing.layers == cached.info.resources.layers;
	const auto replacement_id = InsertImage(info, "replacement", overwritten);
	auto&      replacement    = m_slot_images[replacement_id];
	replacement.usage         = cached.usage;
	if (grow_depth && cached.info.HasStencil()) {
		// Both start at the same address, so the target's slices are the same in the grown image.
		replacement.stencil_subresources = cached.stencil_subresources;
		static std::atomic<uint32_t> grown_logged {0};
		if (grown_logged.fetch_add(1, std::memory_order_relaxed) < 16u) {
			LOGF("TextureCache: depth/stencil at 0x%010" PRIx64 " grows to %u layers (%s view)\n",
			     cached.info.data.address, info.resources.layers,
			     vk::to_string(requested.pixel_format).c_str());
		}
	}
	if (cached.binding.is_bound || cached.binding.is_target) {
		cached.binding.needs_rebind = true;
	}
	// The copy below covers only the cached layers and levels; the rest start from guest memory.
	if (info.resources.levels > cached.info.resources.levels ||
	    info.resources.layers > cached.info.resources.layers) {
		InitializeImage(replacement_id);
	}
	if (cached.backing.samples == replacement.backing.samples) {
		const bool copy_supported =
		    cached.backing.samples == 1 || cached.backing.format == replacement.backing.format ||
		    (!cached.info.IsDepth() && !replacement.info.IsDepth() &&
		     ImageViewOps::FormatsCompatible(cached.backing.format, replacement.backing.format));
		if (copy_supported) {
			CopyImage(replacement_id, cached_id);
		} else {
			LOGF_COLOR(Log::Color::BrightYellow,
			           "TextureCache: unsupported cross-format multisample depth copy\n");
		}
	} else if (cached.backing.samples == 1 && replacement.backing.samples > 1 &&
	           replacement.info.IsDepth()) {
		RefreshCopySource(cached_id);
		if (cached.IsBufferModified() || cached.IsDefinitelyCpuDirty()) {
			EXIT("TextureCache: multisample depth conversion source is not native-current\n");
		}
		m_blit_helper.ReinterpretColorAsMsDepth(cached, replacement);
		CommitGpuWrite(replacement);
	} else {
		LOGF_COLOR(Log::Color::BrightYellow,
		           "TextureCache: unsupported unequal-sample depth overlap copy (%u -> %u)\n",
		           cached.backing.samples, replacement.backing.samples);
	}
	// The replacement keeps the pending HTile clears of every slice when it uses the same HTile
	// (a grown image, or the same depth seen with and without stencil). Freeing the cached image
	// would otherwise drop them, and the replacement would start from the old depth instead of
	// the clear: Requiem clears its depth this way each frame, and stale depth left trails of
	// earlier frames behind moving characters.
	if (info.metadata.kind == ImageMetadataKind::Htile &&
	    cached.info.metadata.kind == ImageMetadataKind::Htile &&
	    info.metadata.range.address == cached.info.metadata.range.address) {
		const auto metadata = m_surface_metas.find(info.metadata.range.address);
		if (metadata != m_surface_metas.end()) {
			auto& users = metadata->second.users;
			if (std::ranges::find(users, replacement_id) == users.end()) {
				users.push_back(replacement_id);
			}
			if (metadata->second.owner == cached_id) {
				metadata->second.owner = replacement_id;
				NoteMetaChange();
			}
		}
	}
	FreeImage(cached_id, "depth-overlap");
	return replacement_id;
}

namespace BcAlias {

bool Matches(const ImageInfo& requested, const ImageInfo& cached) {
	return requested.guest_format != cached.guest_format &&
	       requested.IsBlock() != cached.IsBlock() &&
	       requested.tile_mode == cached.tile_mode &&
	       requested.bytes_per_block == cached.bytes_per_block &&
	       requested.samples == 1 && cached.samples == 1 &&
	       (requested.data != cached.data || requested.resources != cached.resources ||
	        requested.BlockExtent() != cached.BlockExtent()) &&
	       !TextureCache::SameBacking(cached, requested, false);
}

bool Publish(TextureCache& cache, Image& image) {
	if (!cache.CanDownload(image)) {
		return false;
	}
	// ObtainBuffer preserves padding and records ownership before the GPU-only transfer.
	auto [buffer, offset] =
	    cache.m_buffer_cache.ObtainBuffer(image.info.data.address, image.info.data.size, true);
	cache.DownloadImage(image, *buffer, offset, image.info.data.size, image.info.resources.levels);
	image.ClearGpuModified();
	image.MarkBufferModified();
	return true;
}

void Resolve(TextureCache& cache, ImageId cached_id, ImageId merged_id) {
	auto& cached = cache.m_slot_images[cached_id];
	auto* merged = merged_id ? &cache.m_slot_images[merged_id] : nullptr;
	// PS5 raw block images can span several packed BC mips. Transfer their complete
	// guest bytes, including tail padding, before retiring the incompatible backing.
	if (cached.SafeToDownload()) {
		if (merged && merged->SafeToDownload() && !Publish(cache, *merged)) {
			return;
		}
		if (!Publish(cache, cached)) {
			return;
		}
		if (merged) {
			merged->MarkBufferModified();
		}
	}
	cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
	cache.FreeImage(cached_id, "bc-alias");
}

} // namespace BcAlias

TextureCache::OverlapResult TextureCache::ResolveOverlap(const ImageInfo& requested,
                                                         BindingType binding, ImageId cached_id,
                                                         ImageId merged_id, bool exact_format) {
	auto& cached = m_slot_images[cached_id];
	if (!cached.registered) {
		return {merged_id};
	}
	// PS5: image heaps keep BC images and raw block views of their layers resident together, so a
	// raw read of a layer subset with the same levels views the BC image instead of evicting it.
	const bool raw_view = binding == BindingType::Texture && !requested.IsBlock() &&
	                      requested.type == cached.info.type &&
	                      requested.data.address == cached.info.data.address &&
	                      requested.BlockExtent() == cached.info.BlockExtent() &&
	                      requested.resources.levels == cached.info.resources.levels &&
	                      requested.resources.layers < cached.info.resources.layers;
	if (!raw_view && BcAlias::Matches(requested, cached.info) && !cached.IsCpuDirty()) {
		BcAlias::Resolve(*this, cached_id, merged_id);
		return {merged_id};
	}
	const bool safe_to_delete = m_gc_tick - cached.tick_accessed_last > NumFramesBeforeRemoval &&
	                            cached.heap_refs.load(std::memory_order_relaxed) == 0u;

	const uint32_t requested_block = requested.bytes_per_block * requested.samples;
	const uint32_t cached_block    = cached.info.bytes_per_block * cached.info.samples;
	if (requested.data.address == cached.info.data.address &&
	    requested.BlockExtent() == cached.info.BlockExtent() && requested_block == cached_block) {
		if (const auto depth_id = ResolveDepthOverlap(requested, binding, cached_id)) {
			return {depth_id};
		}
		// Compare the levels both layouts store. A new texture at a recycled address can
		// have the same extent and pitch but place mip zero after a different mip tail.
		const auto shared_levels =
		    std::min(requested.resources.levels, cached.info.resources.levels);
		const bool guest_texture = binding == BindingType::Texture &&
		                           (!cached.IsGpuModified() || cached.IsDefinitelyCpuDirty() ||
		                            cached.IsBufferModified());
		const bool compare_mips =
		    requested.resources == cached.info.resources ||
		    (guest_texture && requested.resources.levels != cached.info.resources.levels);
		if (requested.tile_mode != cached.info.tile_mode ||
		    (compare_mips && !std::equal(requested.mip_layout.begin(),
		                                 requested.mip_layout.begin() + shared_levels,
		                                 cached.info.mip_layout.begin()))) {
			if (safe_to_delete) {
				FreeImage(cached_id, "overlap-mips");
			}
			return {merged_id};
		}
		if (requested.GetColorTransform() != cached.info.GetColorTransform()) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.IsBlock() && !cached.info.IsBlock()) {
			return {ExpandImage(requested, cached_id)};
		}
		// Guest compute encodes BC blocks through a same-size integer storage view. A BC image
		// created without storage usage cannot back that view, so its blocks move to an integer
		// image; the branch above converts them back when the BC texture is next sampled.
		if (binding == BindingType::Storage && cached.info.IsBlock() && !requested.IsBlock() &&
		    !(cached.backing.usage & vk::ImageUsageFlagBits::eStorage) &&
		    requested.resources == cached.info.resources) {
			return {ExpandImage(requested, cached_id)};
		}
		// Volume depth is not an array-layer count. A larger depth can retain the
		// same block-slice layout while requiring a larger native image.
		if ((requested.IsVolume() || cached.info.IsVolume()) &&
		    (requested.data.size == cached.info.data.size ||
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.extent.width == cached.info.extent.width &&
		      requested.extent.height == cached.info.extent.height &&
		      requested.extent.depth > cached.info.extent.depth) ||
		     // PPSA31246: a volume can return at the same pitch with a larger guest allocation.
		     (requested.type == cached.info.type && requested.resources == cached.info.resources &&
		      requested.data.size > cached.info.data.size))) {
			return {ExpandImage(requested, cached_id)};
		}
		// PPSA08394
		// A view cannot change the native image type or grow its extent.
		const bool compatible_format =
		    ImageViewOps::FormatsCompatible(cached.info.pixel_format, requested.pixel_format);
		if (requested.data.size == cached.info.data.size &&
		    requested.resources == cached.info.resources && compatible_format &&
		    (requested.type != cached.info.type
		         ? requested.extent == cached.info.extent
		         : requested.extent.width > cached.info.extent.width &&
		               requested.extent.height >= cached.info.extent.height &&
		               requested.extent.depth >= cached.info.extent.depth)) {
			return {ExpandImage(requested, cached_id)};
		}
		// Raw face writes can precede the first view of the full floating-point cube.
		const bool compatible_array = !exact_format && compatible_format && !cached.info.IsBlock() &&
		                              requested.extent == cached.info.extent &&
		                              requested.resources.levels == cached.info.resources.levels;
		// PS5 mip tails can expose more levels without increasing the guest allocation.
		if ((requested.pixel_format == cached.info.pixel_format || compatible_array) &&
		    requested.type == cached.info.type && requested.resources > cached.info.resources &&
		    (requested.data.size > cached.info.data.size ||
		     (requested.data.size == cached.info.data.size &&
		      requested.extent == cached.info.extent &&
		      cached.info.resources.levels > 1 &&
		      requested.resources.layers == cached.info.resources.layers))) {
			return {ExpandImage(requested, cached_id)};
		}
		if (requested.type != cached.info.type) {
			return {merged_id};
		}
		if (requested.pixel_format != cached.info.pixel_format ||
		    requested.data.size <= cached.info.data.size) {
			const auto result_id = merged_id ? merged_id : cached_id;
			return {ImageViewOps::FormatsCompatible(m_slot_images[result_id].info.pixel_format,
			                                        requested.pixel_format)
			            ? result_id
			            : ImageId {}};
		}
		// A recycled address: the new layout neither fits in nor contains the cached one (Uncharted
		// PPSA05389 reuses a 9-mip texture's address for a 2-layer image). Start a new image,
		// as for a mip layout mismatch above.
		static std::atomic<uint32_t> warned {0};
		if (warned.fetch_add(1, std::memory_order_relaxed) < 32u) {
			LOGF("Warning: equal-address image overlap, new image: address=0x%016" PRIx64
			     " requested=%ux%u cached=%ux%u requested_size=0x%016" PRIx64
			     " cached_size=0x%016" PRIx64 " type=%u/%u tile=%u/%u\n",
			     requested.data.address, requested.resources.levels, requested.resources.layers,
			     cached.info.resources.levels, cached.info.resources.layers, requested.data.size,
			     cached.info.data.size, static_cast<uint32_t>(requested.type),
			     static_cast<uint32_t>(cached.info.type), static_cast<uint32_t>(requested.tile_mode),
			     static_cast<uint32_t>(cached.info.tile_mode));
		}
		if (safe_to_delete) {
			FreeImage(cached_id, "overlap-layout");
		}
		return {merged_id};
	}

	if (const auto view = requested.SubresourceOf(cached.info); view.mip >= 0) {
		return {cached_id, view.mip, view.layer};
	}

	if (const auto view = cached.info.SubresourceOf(requested); view.mip >= 0) {
		if (!merged_id) {
			return {ExpandImage(requested, cached_id)};
		}
		cached.binding.needs_rebind |= cached.binding.is_bound || cached.binding.is_target;
		m_slot_images[merged_id].binding.is_target |= cached.binding.is_target;
		CopyImageMip(merged_id, cached_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
		FreeImage(cached_id, "overlap-merge");
		return {merged_id};
	}
	if (requested.data.address >= cached.info.data.address && safe_to_delete) {
		FreeImage(cached_id, "overlap-replace");
	}
	return {merged_id};
}

ImageId TextureCache::ExpandImage(const ImageInfo& info, ImageId source_id) {
	if (m_slot_images[source_id].backing.image != nullptr) {
		RefreshCopySource(source_id);
	}
	const auto expanded_id = InsertImage(info, "expand");
	auto&      source      = m_slot_images[source_id];
	if (source.info.IsBlock() != info.IsBlock()) {
		// Block-compressed images trade contents with their integer storage stand-ins here.
		static std::unordered_map<uint64_t, uint32_t> logged;
		if (++logged[info.data.address] <= 6u && logged.size() <= 2048u) {
			LOGF("BcAlias: frame=%" PRIu64 " %s addr=0x%016" PRIx64 " %s %ux%u mips=%u layers=%u "
			     "<- id=%u %s %ux%u mips=%u layers=%u gpu=%d buf=%d cpu=%d subresource=%d\n",
			     m_gc_tick, info.IsBlock() ? "to-block" : "to-integer", info.data.address,
			     vk::to_string(info.pixel_format).c_str(), info.extent.width, info.extent.height,
			     info.resources.levels, info.resources.layers, source_id.index,
			     vk::to_string(source.info.pixel_format).c_str(), source.info.extent.width,
			     source.info.extent.height, source.info.resources.levels,
			     source.info.resources.layers, source.IsGpuModified() ? 1 : 0,
			     source.IsBufferModified() ? 1 : 0, source.IsCpuDirty() ? 1 : 0,
			     source.info.SubresourceOf(info).mip);
		}
	}
	if (source.binding.is_bound || source.binding.is_target) {
		source.binding.needs_rebind = true;
	}
	InitializeImage(expanded_id);
	if (const auto view = source.info.SubresourceOf(info); view.mip >= 0) {
		CopyImageMip(expanded_id, source_id, static_cast<uint32_t>(view.mip),
		             static_cast<uint32_t>(view.layer));
	} else {
		CopyImage(expanded_id, source_id);
	}
	FreeImage(source_id, "expand");
	return expanded_id;
}

bool TextureCache::CanDownload(const Image& image) const {
	const auto& info = image.info;
	if (info.samples != 1 || image.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0) {
		return false;
	}
	if (UploadBinding(image) == BindingType::DepthTarget) {
		return IsSupportedDepthPlaneReadback(info) &&
		       Prospero::NumBytesPerElement(info.guest_format) == info.bytes_per_block;
	}
	return info.metadata.compression == VideoOutCompression::Uncompressed &&
	       (!info.IsTiled() || !Prospero::IsFmaskTextureFormat(info.guest_format)) &&
	       info.LinearSize() != 0;
}

namespace {
// KYTY_COPY_IMAGE_RESTORE, under m_lock.
struct RestoreStats {
	uint64_t restored = 0, bytes = 0, used = 0, late = 0, compared = 0, kept = 0;
	uint64_t no_texels = 0, different = 0, other = 0, no_room = 0;
	uint64_t wrong = 0, since_sample = 0; // Since the start.
};
RestoreStats g_restore_stats;

// GPU writes that start inside an image; see InvalidateMemoryFromGPU. Guarded by the cache's lock.
struct PartialWriteStats {
	uint64_t exact = 0, gpu_image = 0;         // By copies and fills.
	uint64_t shader = 0, shader_gpu_image = 0; // By shader buffer writes.
	uint64_t other = 0;                        // Depth, multisampled or compressed images.
};
PartialWriteStats g_partial_writes;
} // namespace

// KYTY_PARTIAL_GPU_WRITES: a GPU write that starts inside an image, not at its first byte, also
// makes the image upload again. A game that streams a texture in pieces copies most of them there.
// 0: off, 1: copies and fills, 2: buffer writes by shaders too. Images the GPU wrote stay as they
// are: their contents are newer than the bytes around the write.
static uint64_t PartialGpuWritesLevel() {
	static thread_local LiveSwitches::Cached<uint64_t> level(
	    [] { return LiveSwitches::Number("KYTY_PARTIAL_GPU_WRITES", 0); });
	return level.Value();
}

void TextureCache::UploadImage(Image& image, Buffer& source, uint64_t source_offset,
                               KeptTexels* kept) {
	auto& destination = image.depth_id ? m_slot_images[image.depth_id] : image;
	const auto& info        = image.info;
	const auto  binding     = image.depth_id ? BindingType::DepthTarget : UploadBinding(image);
	WatchAddressLog("upload", info.data.address, info.data.size, source_offset);
	if (binding != BindingType::DepthTarget) {
		Common::TextureLoads::Note({info.data.address, info.data.size,
		                            std::max(image.full_size, info.data.size),
		                            image.used_size != 0 ? image.used_size : info.data.size,
		                            image.used_base, image.used_min_lod, image.used_levels});
		if ((binding == BindingType::RenderTarget || binding == BindingType::VideoOut) &&
		    (info.resources.layers == 0 || info.data.size % info.resources.layers != 0 ||
		     image.backing.samples != 1)) {
			EXIT("TextureCache: invalid color-attachment upload\n");
		}
		const auto linear = [&] {
			KYTY_HOST_SCOPE("tex.detile");
			return m_tiler.Detile(source.Handle(), source_offset, info);
		}();
		const auto copies = info.BufferCopies(linear.offset);
		destination.Upload(copies, linear.buffer, linear.offset, linear.size);
		if (kept != nullptr) {
			KeepTexels(*kept, linear.buffer, linear.offset, linear.size, copies);
		}
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
		return;
	}

	if (destination.backing.samples != 1 || info.resources.layers == 0 ||
	    info.data.size % info.resources.layers != 0 ||
	    Prospero::NumBytesPerElement(info.guest_format) != info.bytes_per_block) {
		EXIT("TextureCache: invalid depth upload\n");
	}
	const auto layers          = info.resources.layers;
	const auto full_slice_size = info.LinearLayout().slice_stride;
	auto       linear          = m_tiler.Detile(source.Handle(), source_offset, info);
	auto       copies          = info.BufferCopies(linear.offset);
	if (image.depth_id) {
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer += image.stencil_subresources.base_layer;
		}
	}
	const auto transfer_bytes = DepthStencilTransferBytes(info.pixel_format);
	if (transfer_bytes != info.bytes_per_block) {
		const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
		EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
		                     transfer_bytes != sizeof(uint32_t) || texels_per_slice > UINT32_MAX ||
		                     texels_per_slice > UINT64_MAX / transfer_bytes);
		const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
		EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
		auto promoted = m_tiler.GetScratchBuffer(transfer_slice * layers, linear.buffer);
		m_tiler.ConvertD16(
		    linear, promoted, TileManager::D16Direction::Promote,
		    info.pixel_format == vk::Format::eD32SfloatS8Uint,
		    {.width               = info.extent.width,
		     .height              = info.extent.height,
		     .layers              = layers,
		     .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
		     .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
		     .source_slice_stride = full_slice_size,
		     .target_slice_stride = transfer_slice});
		linear = promoted;
		copies.resize(1);
		copies[0].bufferOffset      = linear.offset;
		copies[0].bufferRowLength   = info.pitch;
		copies[0].bufferImageHeight = info.extent.height;
		copies[0].imageSubresource  = {vk::ImageAspectFlagBits::eDepth, 0, 0, layers};
		copies[0].imageExtent       = info.extent;
	}
	destination.Upload(copies, linear.buffer, linear.offset, linear.size);
	if (kept != nullptr) {
		KeepTexels(*kept, linear.buffer, linear.offset, linear.size, copies);
	}
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
}

void TextureCache::InitializeImage(ImageId id) {
	KYTY_HOST_SCOPE("tex.upload");
	auto& image = m_slot_images[id];
	if (TextureTrace::Active()) {
		TextureTrace::Log("upload-from-guest", "", m_gc_tick, id, image);
	}
	TrackImage(id);
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		image.RefreshComplete();
		return;
	}
	if (image.info.samples > 1) {
		return;
	}
	if (std::exchange(image.zero_init, false)) {
		vk::ClearValue clear {};
		clear.color = vk::ClearColorValue {std::array<float, 4> {0.0f, 0.0f, 0.0f, 0.0f}};
		ClearImage(m_scheduler.Current(), id, image.backing.format,
		           {vk::ImageAspectFlagBits::eColor, 0, image.info.resources.levels, 0,
		            image.info.resources.layers},
		           clear);
		image.ClearBufferModified();
		image.RefreshComplete();
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 256u) {
			LOGF("ZeroInit: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%ux%u layers=%u "
			     "tiled=%d\n",
			     m_gc_tick, id.index, image.info.data.address,
			     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
			     image.info.extent.height, image.info.extent.depth, image.info.resources.layers,
			     image.info.IsTiled() ? 1 : 0);
		}
		return;
	}
	const bool upload = image.IsBufferModified() || image.IsCpuDirty();
	if (upload && image.info.IsBlock()) {
		// Uploads into block-compressed images: guest memory or GPU buffer writes replace them.
		static std::unordered_map<uint64_t, uint32_t> logged;
		if (++logged[image.info.data.address] <= 4u && logged.size() <= 2048u) {
			LOGF("BcUpload: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%u mips=%u layers=%u "
			     "gpu=%d buf=%d cpu=%d\n",
			     m_gc_tick, id.index, image.info.data.address,
			     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
			     image.info.extent.height, image.info.resources.levels, image.info.resources.layers,
			     image.IsGpuModified() ? 1 : 0, image.IsBufferModified() ? 1 : 0,
			     image.IsCpuDirty() ? 1 : 0);
		}
	}
	if (upload && image.IsGpuModified()) {
		// An upload replaces GPU-written contents with guest memory; log the first few per
		// address to find images whose GPU results are lost.
		static std::unordered_map<uint64_t, uint32_t> clobbered;
		static uint64_t                               total = 0;
		total++;
		auto& count = clobbered[image.info.data.address];
		if (++count <= 3u && clobbered.size() <= 4096u) {
			LOGF("ImageClobber: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " size=0x%" PRIx64
			     " %s %ux%u mips=%u layers=%u rt=%d buf=%d cpu=%d maybe=%d count=%u total=%" PRIu64
			     "\n",
			     m_gc_tick, id.index, image.info.data.address, image.info.data.size,
			     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
			     image.info.extent.height, image.info.resources.levels, image.info.resources.layers,
			     image.usage.render_target ? 1 : 0, image.IsBufferModified() ? 1 : 0,
			     image.IsDefinitelyCpuDirty() ? 1 : 0, image.IsMaybeCpuDirty() ? 1 : 0, count,
			     total);
		}
	}
	if (upload && UploadCpuDirtyLayers(id)) {
		image.RefreshComplete();
		return;
	}
	KeptTexels* kept = upload ? FindKeptTexels(image) : nullptr;
	if (kept != nullptr && std::exchange(kept->pending, false)) {
		if (kept->changes == image.changes.load(std::memory_order_relaxed) &&
		    !kept->image_writes.written.load(std::memory_order_acquire) &&
		    !image.IsBufferModified()) {
			image.Upload(kept->copies, kept->texels->Handle(), 0, kept->texels->Size());
			image.RefreshComplete();
			g_restore_stats.used++;
			Common::FlightRecorder::Note("upload-kept-texels", image.info.data.address,
			                             image.info.data.size, kept->source);
			return;
		}
		g_restore_stats.late++;
	}
	if (kept != nullptr) {
		// The texels stand for the guest bytes, which a GPU-written buffer range does not hold.
		if (!kept->wanted || image.IsBufferModified() ||
		    image.track_addr != image.info.data.address ||
		    image.track_addr_end != image.info.data.End() ||
		    m_buffer_cache.IsRegionGpuModified(image.info.data.address, image.info.data.size)) {
			kept = nullptr;
		} else {
			kept->image_writes.Set(image.info.data.address, image.info.data.size);
		}
	}
	if (upload) {
		const auto [source, source_offset] =
		    m_buffer_cache.ObtainBufferForImage(image.info.data.address, image.info.data.size);
		if (source == nullptr) {
			EXIT("TextureCache: failed to obtain image upload source\n");
		}
		m_buffer_cache.FlightImageLoad(image.info.data.address, image.info.data.size, *source);
		UploadImage(image, *source, source_offset, kept);
		if (kept != nullptr) {
			kept->changes = image.changes.load(std::memory_order_relaxed);
		}
		image.ClearBufferModified();
	}
	image.RefreshComplete();
}

TextureCache::KeptTexels* TextureCache::FindKeptTexels(const Image& image) {
	if (m_kept_texels.empty() || image.depth_id) {
		return nullptr;
	}
	const auto found = m_kept_texels.find(image.info.data.address);
	return found != m_kept_texels.end() && found->second.serial == image.serial ? &found->second
	                                                                            : nullptr;
}

void TextureCache::ReleaseKeptSource(KeptTexels& kept) {
	if (std::exchange(kept.source_watched, false)) {
		m_page_manager.UpdatePageWatchers<false>(kept.source, kept.size);
	}
	kept.source_writes.Clear();
	kept.source = 0;
}

void TextureCache::DropKeptTexels(KeptTexels& kept) {
	ReleaseKeptSource(kept);
	kept.pending = false;
	kept.wanted  = false;
	if (kept.texels) {
		m_kept_texel_bytes -= kept.texels->Size();
		if (m_scheduler.Active()) {
			// Commands already recorded may read it.
			m_scheduler.DeferOperation([texels = std::move(kept.texels)]() mutable { texels.reset(); });
		}
		kept.texels.reset();
	}
}

void TextureCache::KeepTexels(KeptTexels& kept, vk::Buffer texels, uint64_t offset, uint64_t size,
                              std::span<const vk::BufferImageCopy> copies) {
	constexpr uint64_t MaxBytes = 256ull << 20u;
	kept.wanted = false;
	if (kept.texels && kept.texels->Size() != size) {
		DropKeptTexels(kept);
	}
	if (!kept.texels) {
		if (size > MaxBytes - std::min(MaxBytes, m_kept_texel_bytes) || m_kept_texels_full) {
			g_restore_stats.no_room++;
			return;
		}
		kept.texels = std::make_unique<Buffer>(
		    m_graphics, m_scheduler, MemoryUsage::DeviceLocal, 0,
		    vk::BufferUsageFlagBits::eTransferSrc | vk::BufferUsageFlagBits::eTransferDst, size);
		m_kept_texel_bytes += size;
	}
	kept.copies.assign(copies.begin(), copies.end());
	for (auto& copy: kept.copies) {
		copy.bufferOffset -= offset;
	}
	m_scheduler.EndRendering();
	const auto        command = m_scheduler.Current().Handle();
	vk::MemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eTransferRead | vk::AccessFlagBits::eTransferWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                        vk::PipelineStageFlagBits::eTransfer, {}, 1, &barrier, 0, nullptr, 0,
	                        nullptr);
	const vk::BufferCopy region {offset, 0, size};
	command.copyBuffer(texels, kept.texels->Handle(), 1, &region);
	barrier.srcAccessMask = vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eMemoryRead | vk::AccessFlagBits::eMemoryWrite;
	command.pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                        vk::PipelineStageFlagBits::eAllCommands, {}, 1, &barrier, 0, nullptr, 0,
	                        nullptr);
	g_restore_stats.kept++;
}

bool TextureCache::RestoreCopy(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	auto&            stats = g_restore_stats;
	Image*           image = nullptr;
	uint32_t         count = 0;
	ForEachImageInRegion(address, size, [&](ImageId, Image& owner) {
		image = &owner;
		count++;
	});
	if (count == 0) {
		return false;
	}
	const auto& info = image->info;
	if (count != 1 || !image->registered || image->depth_id || info.data.address != address ||
	    info.data.size != size || info.resources.levels != 1 || info.resources.layers != 1 ||
	    info.samples != 1 || image->backing.samples != 1 || image->zero_init ||
	    info.metadata.compression != VideoOutCompression::Uncompressed ||
	    ((address | source | size) & (TRACKER_PAGE_SIZE - 1)) != 0 ||
	    (source < address + size && address < source + size)) {
		stats.other++;
		return false;
	}
	auto& kept = m_kept_texels[address];
	kept.tick  = m_gc_tick;
	if (kept.serial != image->serial || kept.size != size) {
		DropKeptTexels(kept);
		kept.serial   = image->serial;
		kept.size     = size;
		kept.failures = 0;
	}
	const auto refuse = [&](uint64_t& reason) {
		reason++;
		kept.pending = false;
		// Keeping texels costs a copy and a watch: after failures in a row, try now and then only.
		kept.failures++;
		kept.wanted = kept.failures < 8 || kept.failures % 64 == 0;
		return false;
	};
	if (!kept.texels || kept.changes != image->changes.load(std::memory_order_relaxed) ||
	    kept.image_writes.written.load(std::memory_order_acquire)) {
		return refuse(stats.no_texels);
	}
	const bool known = kept.source_watched && kept.source == source &&
	                   !kept.source_writes.written.load(std::memory_order_acquire);
	if (!known) {
		ReleaseKeptSource(kept);
		// Watched before the comparison, so a write after it is noticed.
		kept.source = source;
		kept.source_writes.Set(source, size);
		m_page_manager.UpdatePageWatchers<true>(source, size);
		kept.source_watched = true;
	}
	// Every 64th restore checks the watching itself.
	const bool sample = known && ++stats.since_sample % 64 == 0;
	if (!known || sample) {
		stats.compared++;
		if (LibKernel::Memory::EqualBackingBytes(address, source, size) != size) {
			if (known && stats.wrong++ < 32) {
				LOGF("ImageRestore: WRONG: a write went unnoticed: src=0x%016" PRIx64
				     " dst=0x%016" PRIx64 " size=0x%" PRIx64 "\n",
				     source, address, size);
			}
			ReleaseKeptSource(kept);
			return refuse(stats.different);
		}
	}
	// As after a CPU write to the whole image, but its pages stay watched.
	image->MarkCpuDirty();
	kept.changes  = image->changes.load(std::memory_order_relaxed);
	kept.pending  = true;
	kept.failures = 0;
	stats.restored++;
	stats.bytes += size;
	return true;
}

void TextureCache::CollectKeptTexels() {
	// Not the collector's levels: it settles near them by freeing textures that are made again,
	// which these few buffers must outlast. Free space inside the allocator's blocks takes them.
	m_kept_texels_full = false;
	if (m_graphics.CanReportMemoryUsage()) {
		const auto levels  = m_graphics.GetGcLevels();
		const auto real    = levels.used - std::min(levels.used, levels.slack);
		m_kept_texels_full = real + (uint64_t {512} << 20u) >= levels.budget;
	}
	for (auto it = m_kept_texels.begin(); it != m_kept_texels.end();) {
		auto& kept = it->second;
		if (kept.tick + 240 < m_gc_tick || (m_kept_texels_full && !kept.pending)) {
			DropKeptTexels(kept);
			it = m_kept_texels.erase(it);
		} else {
			++it;
		}
	}
}

void TextureCache::ReportRestores(double seconds) {
	std::scoped_lock lock {m_lock};
	const auto       s    = g_restore_stats;
	const auto       rate = [seconds](uint64_t value) { return static_cast<double>(value) / seconds; };
	const auto       p    = g_partial_writes;
	LOGF("PartialGpuWrites: level %" PRIu64 " | since the start, images hit by copies %" PRIu64
	     " (GPU-written, left alone %" PRIu64 "), by shader writes %" PRIu64 " (%" PRIu64
	     "), depth and others %" PRIu64 "\n",
	     PartialGpuWritesLevel(), p.exact, p.gpu_image, p.shader, p.shader_gpu_image, p.other);
	LOGF("ImageRestore: restored %.1f/s %.1f MiB/s, used %.1f/s, too late %.1f/s | compared %.1f/s | "
	     "copied: no texels %.1f/s, different %.1f/s, not one whole image %.1f/s, no room %.1f/s | "
	     "kept %.1f/s, %zu images %.0f MiB | wrong %" PRIu64 " since the start\n",
	     rate(s.restored), rate(s.bytes) / 1048576.0, rate(s.used), rate(s.late), rate(s.compared),
	     rate(s.no_texels), rate(s.different), rate(s.other), rate(s.no_room), rate(s.kept),
	     m_kept_texels.size(), static_cast<double>(m_kept_texel_bytes) / 1048576.0, s.wrong);
	g_restore_stats              = {};
	g_restore_stats.wrong        = s.wrong;
	g_restore_stats.since_sample = s.since_sample;
}

// One hash per layer of the guest bytes; zero for a layer past the image's own mapping, whose bytes
// belong to unrelated allocations.
static std::vector<uint64_t> HashImageLayers(const ImageInfo& info) {
	const auto layers = info.resources.layers;
	if (layers < 2 || info.data.size % layers != 0) {
		return {};
	}
	const auto stride = info.data.size / layers;
	const auto extent = Libs::LibKernel::Memory::MappingExtent(info.data.address);
	std::vector<uint64_t> hashes(layers, 0);
	std::vector<uint8_t>  bytes(static_cast<size_t>(stride));
	for (uint32_t layer = 0; layer < layers; layer++) {
		if (extent != 0 && (layer + 1) * stride > extent) {
			break;
		}
		if (Libs::LibKernel::Memory::CopySparseMemory(info.data.address + layer * stride, bytes.data(),
		                                              stride)) {
			hashes[layer] = XXH3_64bits(bytes.data(), bytes.size()) | 1u;
		}
	}
	return hashes;
}

bool TextureCache::UploadCpuDirtyLayers(ImageId id) {
	auto&       image = m_slot_images[id];
	const auto& info  = image.info;
	const auto  before_write = std::exchange(image.layer_hashes, {});
	// A texture array can describe more layers than its allocation holds, so its range covers
	// unrelated memory. A CPU write there must not replace the layers the GPU rendered.
	const auto layers = info.resources.layers;
	if (!image.IsGpuModified() || image.IsBufferModified() || image.IsMaybeCpuDirty() ||
	    image.depth_id || layers < 2 || info.data.size % layers != 0 || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.IsBlock() || info.HasMetadata() ||
	    info.samples != 1 || image.CpuDirtyEnd() == UINT64_MAX ||
	    image.CpuDirtyBegin() >= image.CpuDirtyEnd()) {
		return false;
	}
	const auto stride = info.data.size / layers;
	const auto begin  = std::max(image.CpuDirtyBegin(), info.data.address) - info.data.address;
	const auto end    = std::min(image.CpuDirtyEnd(), info.data.End()) - info.data.address;
	if (begin >= end) {
		return false;
	}
	const auto first = static_cast<uint32_t>(begin / stride);
	const auto last  = static_cast<uint32_t>((end - 1) / stride);
	if (first == 0 && last + 1 >= layers) {
		return false;
	}
	for (uint32_t level = 0; level < info.resources.levels; level++) {
		const auto& mip = info.mip_layout[level];
		if (mip.size % layers != 0 || mip.offset + mip.size / layers > stride) {
			return false;
		}
	}
	// The first fault untracked the whole image, so later CPU writes to other layers went unseen:
	// also upload every layer whose guest bytes changed since that fault.
	std::vector<uint32_t> upload_layers;
	for (uint32_t layer = first; layer <= last; layer++) {
		upload_layers.push_back(layer);
	}
	uint32_t changed = 0;
	if (before_write.size() == layers) {
		const auto now = HashImageLayers(info);
		for (uint32_t layer = 0; layer < layers && now.size() == layers; layer++) {
			if ((layer < first || layer > last) && before_write[layer] != 0 && now[layer] != 0 &&
			    before_write[layer] != now[layer]) {
				upload_layers.push_back(layer);
				changed++;
			}
		}
	}
	for (const auto layer: upload_layers) {
		ImageInfo part     = info;
		part.data          = {info.data.address + layer * stride, stride};
		part.resources     = {info.resources.levels, 1};
		for (uint32_t level = 0; level < info.resources.levels; level++) {
			part.mip_layout[level].size /= layers;
		}
		const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(part.data.address, stride, false);
		const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
		auto       copies = part.BufferCopies(texels.offset);
		for (auto& copy: copies) {
			copy.imageSubresource.baseArrayLayer = layer;
		}
		image.Upload(copies, texels.buffer, texels.offset, texels.size);
		Common::FlightRecorder::Note("upload-layer", part.data.address, stride, layer);
		Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, texels.size);
	}
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 1500u) {
		std::string detail;
		for (const auto layer: upload_layers) {
			detail += fmt::format(" {}", layer);
		}
		LOGF("LayerUpload: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%u layers=%u-%u of %u"
		     " +%u changed, kept GPU layers;%s\n",
		     m_gc_tick, id.index, info.data.address, vk::to_string(info.pixel_format).c_str(),
		     info.extent.width, info.extent.height, first, last, layers, changed, detail.c_str());
	}
	return true;
}

// KYTY_COLOR_CLEAR_LOG=1: log how render targets' color metadata clears are handled, each distinct
// case once, to find fast clears that never reach the host image.
static bool ColorClearLog(uint64_t address, uint64_t kind, uint64_t detail) {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_COLOR_CLEAR_LOG");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	if (!enabled) {
		return false;
	}
	static std::mutex                   mutex;
	static std::unordered_set<uint64_t> seen;
	const uint64_t key = address ^ (kind << 60u) ^ (detail * 0x9e3779b97f4a7c15ull);
	std::scoped_lock lock {mutex};
	return seen.size() < 4000u && seen.insert(key).second;
}

void TextureCache::MaterializeColorClear(ImageId id, const ImageDesc& desc,
                                       uint32_t metadata_base_layer) {
	if (ColorClearLog(desc.info.data.address, 0,
	                  desc.info.metadata.range.address ^ desc.info.metadata.clear_word)) {
		LOGF("ColorClear: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%u kind=%d meta=0x%016" PRIx64
		     " size=0x%" PRIx64 " clear_word=0x%016" PRIx64 " levels=%u view_levels=%u\n",
		     m_gc_tick, id.index, desc.info.data.address,
		     vk::to_string(desc.info.pixel_format).c_str(), desc.info.extent.width,
		     desc.info.extent.height, static_cast<int>(desc.info.metadata.kind),
		     desc.info.metadata.range.address, desc.info.metadata.range.size,
		     desc.info.metadata.clear_word, desc.info.resources.levels, desc.view_info.level_count);
	}
	SlowTargets::g_clear = "none";
	if (desc.info.metadata.kind != ImageMetadataKind::Dcc &&
	    desc.info.metadata.kind != ImageMetadataKind::Cmask) {
		return;
	}
	const auto  range = desc.info.metadata.range;
	const auto& view  = desc.view_info;
	{
		std::scoped_lock lock {m_lock};
		auto& image         = m_slot_images[id];
		image.info.metadata = desc.info.metadata;
		// Native color metadata must not retain a reused HTile clear flag.
		m_surface_metas.erase(range.address);
		NoteMetaChange();
		if (range.size == 0 || view.level_count != 1) {
			return;
		}
	}
	const auto layers = desc.info.TransferLayers();
	// Color metadata slices consist of complete 4 KiB blocks.
	constexpr uint64_t MetadataBlockSize = 0x1000;
	if (!range.Valid() || range.address % MetadataBlockSize != 0 || layers == 0 ||
	    range.size % layers != 0 || (range.size / layers) % MetadataBlockSize != 0) {
		// The Last of Us Part II ended here after a while at its menu (tlou2_30, 2026-12-19). Draw
		// without the fast clear rather than stop, and describe the image.
		static std::atomic<uint32_t> logged {0};
		if (logged.fetch_add(1, std::memory_order_relaxed) < 32u) {
			LOGF("Warning: color metadata without aligned 4 KiB slices, clear skipped: id=%u "
			     "addr=0x%016" PRIx64 " %s %ux%ux%u layers=%u levels=%u samples=%u tile=%u "
			     "binding=%u kind=%u meta=0x%016" PRIx64 " size=0x%" PRIx64 "\n",
			     id.index, desc.info.data.address, vk::to_string(desc.info.pixel_format).c_str(),
			     desc.info.extent.width, desc.info.extent.height, desc.info.extent.depth, layers,
			     desc.info.resources.levels, desc.info.samples,
			     static_cast<uint32_t>(desc.info.tile_mode), static_cast<uint32_t>(desc.type),
			     static_cast<uint32_t>(desc.info.metadata.kind), range.address, range.size);
		}
		return;
	}
	const bool volume_texture = desc.info.IsVolume() && view.type == vk::ImageViewType::e3D;
	const auto first          = volume_texture ? 0u : metadata_base_layer;
	const auto image_first    = volume_texture ? 0u : view.base_layer;
	const auto count =
	    volume_texture ? std::max(desc.info.extent.depth >> view.base_level, 1u) : view.layer_count;
	if (first >= layers || count > layers - first) {
		EXIT("TextureCache: color view exceeds its native metadata slices\n");
	}
	const auto slice_size = range.size / layers;
	// Each slice holds the viewed mip's metadata in one run; DCC mips past the first tail mip
	// have none. FindImage moves base_level only for one-mip descriptors, which keep the slice.
	TileSizeOffset mip {.size = static_cast<uint32_t>(slice_size)};
	if (desc.info.metadata.kind == ImageMetadataKind::Dcc && desc.info.resources.levels > 1) {
		std::array<TileSizeOffset, 16> mips {};
		TileSizeAlign                  total {};
		(void)TileGetDccSize(desc.info.extent.width, desc.info.extent.height, layers,
		                     desc.info.bytes_per_block, desc.info.resources.levels,
		                     desc.info.tile_mode, total, 0, mips.data());
		mip = mips[view.base_level];
	}
	if (mip.size == 0) {
		return;
	}
	const GuestRange viewed {range.address + slice_size * first + mip.offset,
	                         slice_size * (count - 1) + mip.size};
	const auto run = [&](uint32_t slice) { return viewed.address + slice_size * slice; };
	if (m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size)) {
		std::array<vk::ClearAttachment, TileManager::ColorClearSlots> clears {};
		uint32_t keys = 0;
		for (uint32_t key = 0; key < clears.size(); key++) {
			clears[key].aspectMask = vk::ImageAspectFlagBits::eColor;
			if (DecodeColorClear(desc, static_cast<uint8_t>(key << 5u),
			                     clears[key].clearValue.color)) {
				keys |= 1u << key;
			}
		}
		// No selected key to clear, or none left since the last check.
		bool checked = true;
		for (uint32_t slice = 0; slice < count && checked; slice++) {
			checked = m_buffer_cache.IsColorMetadataChecked(run(slice), mip.size, keys);
		}
		if (checked) {
			SlowTargets::g_clear = "checked";
			if (ColorClearLog(desc.info.data.address, 1, keys)) {
				LOGF("ColorClear:   addr=0x%016" PRIx64 " metadata already checked (keys=0x%x)\n",
				     desc.info.data.address, keys);
			}
			return;
		}
		if (desc.info.metadata.kind == ImageMetadataKind::Dcc) {
			constexpr uint32_t OpaqueBlack = 0x40u >> 5u;
			NoteColorClear(desc, 0x40, (keys & (1u << OpaqueBlack)) != 0, false);
		}
		{
			std::scoped_lock lock {m_lock};
			auto&            image = m_slot_images[id];
			// Compressed images cannot upload, so they must already hold native contents.
			const bool native_current = (image.usage.render_target || image.IsGpuModified()) &&
			                            !image.IsBufferModified() && !image.IsCpuDirty();
			// 2D-array attachment views select 2D layers or, of a volume, depth slices.
			if (m_graphics.conditional_rendering_enabled &&
			    count <= m_graphics.GetPhysicalDeviceProperties().limits.maxFramebufferLayers &&
			    (image.backing.usage & vk::ImageUsageFlagBits::eColorAttachment) &&
			    (m_graphics.GetFormatProperties(view.format).optimalTilingFeatures &
			     vk::FormatFeatureFlagBits::eColorAttachment) &&
			    (desc.info.metadata.compression == VideoOutCompression::Uncompressed ||
			     native_current)) {
				KYTY_HOST_SCOPE("targets.clear-gpu");
				SlowTargets::g_clear = "gpu";
				// The GPU selects each slice's clear, so the CPU never waits for the metadata.
				if (ColorClearLog(desc.info.data.address, 2, keys)) {
					LOGF("ColorClear:   addr=0x%016" PRIx64 " GPU conditional clear (keys=0x%x count=%u)\n",
					     desc.info.data.address, keys, count);
				}
				Common::DebugCounters::Add(Common::DebugCounters::Counter::ColorMetadataChecks);
				{
					KYTY_HOST_SCOPE("targets.clear-gpu.image");
					InitializeImage(id);
				}
				const bool expand = desc.type != BindingType::VideoOut;
				const auto [buffer, offset] = [&] {
					KYTY_HOST_SCOPE("targets.clear-gpu.buffer");
					return m_buffer_cache.ObtainBuffer(viewed.address, viewed.size, expand);
				}();
				const auto predicates = [&, metadata = buffer->Handle(), start = offset] {
					KYTY_HOST_SCOPE("targets.clear-gpu.check");
					return m_tiler.CheckColorClear({metadata, start, viewed.size}, slice_size, count,
					                               keys, expand);
				}();
				for (uint32_t slice = 0; slice < count && expand; slice++) {
					m_buffer_cache.MarkColorMetadataChecked(run(slice), mip.size, keys);
				}
				const auto command = m_scheduler.Current().Handle();
				const auto area    = [&] {
					KYTY_HOST_SCOPE("targets.clear-gpu.begin");
					return BeginColorRendering(image, view.format, view.base_level, image_first, count,
					                           nullptr, command);
				}();
				// KYTY_CLEAR_DRAW=1: targets of several slices, such as fog volumes, take one draw
				// over all of them. Below, 64 slices of up to 5 keys each took 0.43 ms of CPU time.
				constexpr uint32_t                     DrawSlices = 4;
				static thread_local LiveSwitches::Flag clear_draw("KYTY_CLEAR_DRAW");
				if (count >= DrawSlices && clear_draw.Value() &&
				    BlitHelper::CanClearColorSlices(view.format)) {
					KYTY_HOST_SCOPE("targets.clear-gpu.draw");
					SlowTargets::g_clear = "gpu-draw";
					std::array<vk::ClearColorValue, TileManager::ColorClearSlots> colors {};
					for (uint32_t key = 0; key < colors.size(); key++) {
						colors[key] = clears[key].clearValue.color;
					}
					m_blit_helper.ClearColorSlices(command, view.format, image.backing.samples,
					                               area, count, predicates, colors);
					command.endRendering();
					CommitGpuWrite(image);
					return;
				}
				KYTY_HOST_SCOPE("targets.clear-gpu.keys");
				vk::ClearRect rect {.rect = area, .layerCount = 1};
				for (uint32_t slice = 0; slice < count; slice++) {
					rect.baseArrayLayer = slice;
					for (uint32_t key = 0; key < clears.size(); key++) {
						if ((keys & (1u << key)) != 0) {
							const vk::ConditionalRenderingBeginInfoEXT predicate {
							    .buffer = predicates,
							    .offset = (slice * clears.size() + key) * sizeof(uint32_t)};
							command.beginConditionalRenderingEXT(&predicate);
							command.clearAttachments(1, &clears[key], 1, &rect);
							command.endConditionalRenderingEXT();
						}
					}
				}
				command.endRendering();
				CommitGpuWrite(image);
				return;
			}
		}
		// Finish native metadata writes before reading backing bytes. This can submit the
		// scheduler, so discovery runs before final draw uploads and never holds the texture
		// lock across it.
		Common::DebugCounters::ScopedTimer timer(
		    Common::DebugCounters::Counter::ColorMetadataReadbacks,
		    Common::DebugCounters::Counter::ColorMetadataReadbackNs);
		KYTY_HOST_SCOPE("targets.clear-wait");
		SlowTargets::g_clear = "wait";
		m_buffer_cache.ReadMemory(viewed.address, viewed.size, false, "color-metadata");
	} else {
		SlowTargets::g_clear = "cpu";
	}
	KYTY_HOST_SCOPE("targets.clear-cpu");
	for (uint32_t slice = 0; slice < count; slice++) {
		const auto address = run(slice);
		uint8_t code = 0;
		if (!LibKernel::Memory::TryReadBacking(address, &code, sizeof(code))) {
			EXIT("TextureCache: failed to read color metadata backing\n");
		}
		vk::ClearValue clear {};
		if (!DecodeColorClear(desc, code, clear.color)) {
			if (desc.info.metadata.kind == ImageMetadataKind::Dcc) {
				NoteColorClear(desc, code, false, true);
			}
			continue;
		}
		std::array<uint8_t, MetadataBlockSize> block;
		std::array<uint8_t, MetadataBlockSize> codes;
		codes.fill(code);
		bool uniform = true;
		for (uint64_t offset = 0; uniform && offset < mip.size; offset += block.size()) {
			const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
			if (!LibKernel::Memory::TryReadBacking(address + offset, block.data(), size)) {
				EXIT("TextureCache: failed to read color metadata slice\n");
			}
			uniform = std::memcmp(block.data(), codes.data(), size) == 0;
		}
		if (ColorClearLog(desc.info.data.address, 3, code | (uniform ? 0x100u : 0u))) {
			LOGF("ColorClear:   addr=0x%016" PRIx64 " CPU path slice=%u code=0x%02x uniform=%d gpu_modified=%d\n",
			     desc.info.data.address, slice, code, uniform ? 1 : 0,
			     m_buffer_cache.IsRegionGpuModified(viewed.address, viewed.size) ? 1 : 0);
		}
		if (!uniform) {
			continue;
		}
		NoteColorClear(desc, code, true, true);
		{
			std::scoped_lock lock {m_lock};
			const auto& image = m_slot_images[id];
			const bool depth = image.info.IsDepth();
			if (depth) {
				const auto value = clear.color.float32[0];
				clear.depthStencil = {value, 0u};
			}
			ClearImage(m_scheduler.Current(), id, depth ? image.backing.format : view.format,
			           {depth ? vk::ImageAspectFlagBits::eDepth : vk::ImageAspectFlagBits::eColor,
			            view.base_level, view.level_count,
			            image_first + slice, 1}, clear);
		}
		// Publish the conversion's expanded keys without treating them as guest writes
		// to overlapping image data. Invalidate the buffer before updating its backing.
		if (desc.type != BindingType::VideoOut) {
			block.fill(0xff);
			m_buffer_cache.InvalidateMemory(address, mip.size);
			for (uint64_t offset = 0; offset < mip.size; offset += block.size()) {
				const auto size = std::min<uint64_t>(block.size(), mip.size - offset);
				LibKernel::Memory::WriteBacking(address + offset, block.data(), size);
			}
		}
	}
}

void TextureCache::RefreshImage(ImageId id) {
	KYTY_HOST_SCOPE("tex.refresh-image");
	auto& image = m_slot_images[id];
	if (image.depth_id &&
	    (m_slot_images[image.depth_id].info.metadata.stencil_compressed ||
	     m_slot_images[image.depth_id].info.samples != 1)) {
		return;
	}
	TrackImage(id);
	if (image.IsMaybeCpuDirty()) {
		image.ResolveMaybeCpuHash(image.HashGuestEdges());
	}
	bool cpu_dirty = image.IsBufferModified() || image.IsDefinitelyCpuDirty();
	if (image.info.metadata.compression != VideoOutCompression::Uncompressed) {
		if (cpu_dirty) {
			EXIT("TextureCache: compressed guest image refresh is unsupported\n");
		}
		return;
	}
	if (!cpu_dirty) {
		return;
	}
	InitializeImage(id);
}

ImageId TextureCache::FindStencilPlane(const Image& depth, GuestRange range) const {
	for (const auto id: depth.stencil_ids) {
		if (m_slot_images[id].info.data == range) {
			return id;
		}
	}
	return {};
}

ImageId TextureCache::AssociateStencil(ImageId depth_id, GuestRange stencil) {
	if (!stencil.Valid()) {
		EXIT("TextureCache: invalid stencil association range\n");
	}
	auto& depth = m_slot_images[depth_id];
	if (!depth.info.IsDepth() || !depth.info.HasStencil()) {
		EXIT("TextureCache: stencil association requires a depth/stencil image\n");
	}

	ImageId association = FindStencilPlane(depth, stencil);
	if (!association) {
		ForEachImageWithAddress(stencil.address, [&](ImageId id, Image& owner) {
			if (owner.info.data == stencil && owner.info.extent == depth.info.extent) {
				association = id;
			}
		});
	}
	if (!association) {
		ImageInfo info {};
		info.data   = stencil;
		info.extent = depth.info.extent;
		association = InsertImage(info, "stencil");
	}
	auto& record = m_slot_images[association];
	TouchImage(record);
	if (record.depth_id != depth_id || record.stencil_subresources != depth.stencil_subresources) {
		m_resolve_cache.Invalidate();
		// A standalone stencil target can become the stencil plane of this combined target.
		// Preserve its last GPU writes before the record begins referring to its new owner.
		// Per-title (Config::StencilFromR8WritesEnabled): a compute pass may write the stencil
		// plane as an 8-bit color storage image (R8Uint), which holds the same bytes.
		const bool r8_plane = Config::StencilFromR8WritesEnabled() &&
		                      (record.backing.format == vk::Format::eR8Uint ||
		                       record.backing.format == vk::Format::eR8Unorm) &&
		                      record.info.extent == depth.info.extent &&
		                      record.info.resources.levels == 1 &&
		                      record.info.resources.layers == 1;
		if (!record.depth_id &&
		    (record.backing.format == vk::Format::eS8Uint || r8_plane) &&
		    record.IsGpuModified()) {
			RefreshImage(association);
			EXIT_NOT_IMPLEMENTED(record.backing.samples != 1 || depth.backing.samples != 1);
			const auto linear = m_tiler.GetScratchBuffer(record.info.LinearSize());
			auto       copies = record.info.BufferCopies(linear.offset);
			record.Download(copies, linear.buffer, linear.offset, linear.size);
			for (auto& copy: copies) {
				copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
				copy.imageSubresource.baseArrayLayer += depth.stencil_subresources.base_layer;
			}
			static std::atomic<uint32_t> r8_logged {0};
			if (r8_plane && r8_logged.fetch_add(1, std::memory_order_relaxed) < 4u) {
				LOGF("StencilFromR8: addr=0x%016" PRIx64 " joins depth id=%u\n",
				     record.info.data.address, depth_id.index);
			}
			depth.Upload(copies, linear.buffer, linear.offset, linear.size);
		}
		ImageInfo plane {};
		plane.data         = stencil;
		plane.pixel_format = vk::Format::eS8Uint;
		plane.guest_format = Prospero::BufferFormat::k8UInt;
		plane.type         = depth.info.type;
		plane.extent       = depth.info.extent;
		plane.resources    = {depth.stencil_subresources.level_count,
		                      depth.stencil_subresources.layer_count};
		plane.tile_mode    = depth.info.tile_mode;
		plane.pitch =
		    plane.IsTiled() ? TileGetRenderTargetPitch(plane.extent.width, 1) : depth.info.pitch;
		plane.bytes_per_block = 1;
		plane.UpdateSize();
		if (record.depth_id != depth_id) {
			if (record.depth_id) {
				std::erase(m_slot_images[record.depth_id].stencil_ids, association);
			}
			depth.stencil_ids.push_back(association);
		}
		record.info                 = plane;
		record.depth_id             = depth_id;
		record.stencil_subresources = depth.stencil_subresources;
	}

	return association;
}

ImageId TextureCache::FindImage(ImageDesc& desc, bool exact_format) {
	KYTY_HOST_SCOPE("tex.find-image");
	ValidateImageDesc(desc);
	EXIT_IF(desc.info.data.Empty());
	const auto metadata_base_layer = desc.view_info.base_layer;

	ImageId     result {};
	const char* found = "";
	{
		std::scoped_lock lock {m_lock};
		if (TextureTrace::Active()) {
			TraceTakeSnapshots();
		}
		Common::SmallVector<ImageId, 8> candidates;
		ForEachImageInRegion(desc.info.data.address, desc.info.data.size,
		                     [&](ImageId id, Image&) { candidates.push_back(id); });
		bool        block_alias = false;
		const char* how         = "overlap";

		for (const auto id: candidates) {
			const auto& image = m_slot_images[id];
			// Stencil descriptors name the associated plane; its depth owner supplies
			// the native image and the canonical guest tiling.
			if ((desc.type == BindingType::Texture || desc.type == BindingType::Storage) &&
			    image.depth_id && image.info.data == desc.info.data &&
			    m_slot_images[image.depth_id].info.samples == desc.info.samples &&
			    image.info.extent == desc.info.extent && image.info.type == desc.info.type &&
			    image.info.resources.levels >= desc.info.resources.levels &&
			    image.info.resources.layers >= desc.info.resources.layers &&
			    desc.info.bytes_per_block == 1 &&
			    desc.info.guest_format == Prospero::BufferFormat::k8UInt) {
				result = id;
				break;
			}
			// Even equal-sized allocations can place different mip chains within one tail tile.
			if (image.info.resources.levels == desc.info.resources.levels &&
			    SameBacking(image.info, desc.info, exact_format)) {
				result = id;
				how    = "exact";
			} else if (image.SafeToDownload() &&
			           BcAlias::Matches(desc.info, image.info)) {
				block_alias = true;
			}
		}
		desc.stamp = m_resolve_cache.Stamp(desc.info, candidates.size(), result);

		int32_t view_mip   = -1;
		int32_t view_layer = -1;
		if (!result) {
			// The Last of Us Part II moves a two-layer mask by one layer. The draw to the new
			// array's first layer then matched the second layer of the old array, which was found
			// first and stayed alive because of it, and readers of the new array saw an empty layer.
			// A target's address is the base of its array, so the array starting there is the one.
			ImageId same_base {};
			if (candidates.size() > 1 && Config::SameBaseImageFirstEnabled()) {
				for (const auto candidate: candidates) {
					const auto& info = m_slot_images[candidate].info;
					if (m_slot_images[candidate].registered && !m_slot_images[candidate].depth_id &&
					    !info.IsDepth() && !info.IsBlock() && !desc.info.IsBlock() &&
					    info.data.address == desc.info.data.address &&
					    info.data.size >= desc.info.data.size && info.extent == desc.info.extent &&
					    info.type == desc.info.type && info.samples == desc.info.samples &&
					    info.bytes_per_block == desc.info.bytes_per_block &&
					    info.tile_mode == desc.info.tile_mode &&
					    info.GetColorTransform() == desc.info.GetColorTransform() &&
					    info.pixel_format == desc.info.pixel_format &&
					    info.resources.levels == desc.info.resources.levels &&
					    info.resources.layers > desc.info.resources.layers) {
						same_base = candidate;
						break;
					}
				}
			}
			if (same_base) {
				if (candidates.front() != same_base) {
					static std::atomic_uint logged = 0;
					if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
						const auto& other = m_slot_images[candidates.front()].info;
						LOGF("TextureCache: 0x%010" PRIx64 " %ux%u uses the array that starts there "
						     "(image %u), not image %u at 0x%010" PRIx64 "\n",
						     desc.info.data.address, desc.info.extent.width,
						     desc.info.extent.height, static_cast<uint32_t>(same_base.index),
						     static_cast<uint32_t>(candidates.front().index), other.data.address);
					}
				}
				result =
				    ResolveOverlap(desc.info, desc.type, same_base, result, exact_format).image;
			}
			// Later candidates resolve against a view's container and keep its layout, so
			// only a new view replaces the view's mip and layer.
			for (const auto candidate: candidates) {
				if (same_base && candidate == same_base) {
					continue;
				}
				const auto& merged_info = result ? m_slot_images[result].info : desc.info;
				const auto overlap = ResolveOverlap(merged_info, desc.type, candidate, result, exact_format);
				if (overlap.image) {
					result = overlap.image;
				}
				if (overlap.mip >= 0) {
					view_mip   = overlap.mip;
					view_layer = overlap.layer;
				}
			}
			// PS5: image heaps hold a descriptor per dynamic-resolution extent of a render target,
			// and only one extent at an address holds data, so heap lookups create no second one.
			// A streamed texture's levels are such extents too, but guest memory fills each of them.
			if (!result && desc.heap && !(ResidentMipsEnabled() && desc.info.IsBlock()) &&
			    std::any_of(candidates.begin(), candidates.end(), [&](ImageId id) {
				    const auto* image = m_slot_images.try_get(id);
				    return image != nullptr && image->registered &&
					       image->heap_refs.load(std::memory_order_relaxed) != 0u &&
					       image->info.data.address == desc.info.data.address &&
					       image->info.type == desc.info.type &&
					       image->info.extent != desc.info.extent;
			    })) {
				return {};
			}
		} else if (block_alias) {
			for (const auto candidate: candidates) {
				const auto& owner = m_slot_images[candidate];
				if (candidate != result && owner.registered && !owner.IsCpuDirty() &&
				    BcAlias::Matches(m_slot_images[result].info, owner.info)) {
					BcAlias::Resolve(*this, candidate, result);
				}
			}
		}

		if (result && !m_slot_images[result].depth_id) {
			auto& resolved = m_slot_images[result];
			// Shader-converted color views need their raw texels even when the guest
			// address also has a depth image whose sampling view would return depth.
			const bool needs_color = resolved.info.IsDepth() &&
			                         Prospero::RemapTextureFormat(desc.info.guest_format) !=
			                             desc.info.guest_format;
			if (needs_color || (exact_format && resolved.info.pixel_format != desc.info.pixel_format)) {
				result = {};
			} else if (resolved.info.resources < desc.info.resources) {
				FreeImage(result, "too-small");
				result = {};
			} else if (view_mip < 0 && !resolved.info.IsVolume() && !desc.info.IsVolume() &&
			           desc.view_info.base_layer + desc.view_info.layer_count >
			               resolved.info.resources.layers) {
				// The comparison above orders by levels first, so an image with more levels but
				// fewer layers passes it (Uncharted PPSA05389 reuses the address of a 14-level,
				// 2-layer image for a 3-layer array). No view of it can hold the requested layers:
				// start a new image and leave the old one to its remaining users.
				static std::atomic<uint32_t> logged {0};
				if (logged.fetch_add(1, std::memory_order_relaxed) < 16u) {
					LOGF("TextureCache: image %u at 0x%010" PRIx64 " %ux%u has %u levels and %u "
					     "layers, new image for %ux%u with %u levels and %u layers at 0x%010" PRIx64
					     " view=%u+%u gpu=%d\n",
					     static_cast<uint32_t>(result.index), resolved.info.data.address,
					     resolved.info.extent.width, resolved.info.extent.height,
					     resolved.info.resources.levels, resolved.info.resources.layers,
					     desc.info.extent.width, desc.info.extent.height,
					     desc.info.resources.levels, desc.info.resources.layers,
					     desc.info.data.address, desc.view_info.base_layer,
					     desc.view_info.layer_count, resolved.IsGpuModified() ? 1 : 0);
				}
				result = {};
			}
		}
		if (!result) {
			how            = "new";
			result         = InsertImage(desc.info, "new");
			auto& inserted = m_slot_images[result];
			if (m_buffer_cache.HasGpuDirtyBytes(inserted.info.data.address,
			                                    inserted.info.data.size)) {
				inserted.MarkBufferModified();
			}
		}
		found       = how;
		auto& image = m_slot_images[result];
		if (view_mip >= 0) {
			desc.view_info.base_level = static_cast<uint32_t>(view_mip);
		}
		desc.image_layer = 0;
		if (view_layer >= 0) {
			if (Config::ArrayViewOffsetEnabled()) {
				// The descriptor's array starts at this layer of the cached one, and the view may
				// start at a later layer of the descriptor's array.
				// An image that replaced the container starts at the descriptor's own address.
				desc.image_layer = image.info.data.address == desc.info.data.address
				                       ? 0u
				                       : static_cast<uint32_t>(view_layer);
				if (desc.view_info.base_layer != 0 && desc.image_layer != 0) {
					static std::atomic_uint logged = 0;
					if (logged.fetch_add(1, std::memory_order_relaxed) < 16) {
						LOGF("TextureCache: layer %u of the array at 0x%010" PRIx64
						     " is layer %u of image %u at 0x%010" PRIx64 "\n",
						     desc.view_info.base_layer, desc.info.data.address,
						     desc.view_info.base_layer + desc.image_layer,
						     static_cast<uint32_t>(result.index), image.info.data.address);
					}
				}
				desc.view_info.base_layer += desc.image_layer;
			} else {
				desc.view_info.base_layer = static_cast<uint32_t>(view_layer);
			}
		}
		if (desc.type == BindingType::DepthTarget && image.depth_id) {
			// The combined attachment already owns this stencil plane.
			desc.view_info.base_layer += image.stencil_subresources.base_layer;
			result                = image.depth_id;
			desc.view_info.format = m_slot_images[result].backing.format;
		}
		image.tick_accessed_last = m_gc_tick;
		TouchImage(image);
		if (desc.full_size != 0) {
			image.full_size    = desc.full_size;
			image.used_size    = desc.used_size;
			image.used_base    = desc.guest_base;
			image.used_min_lod = desc.view_info.min_lod >= 256u;
			image.used_levels  = desc.levels;
		}
		if (ResidentMipsEnabled() && desc.type == BindingType::Texture && desc.info.IsBlock()) {
			// The image of fewer levels that this one took over from. While both are cached, no
			// lookup at the address can be kept.
			for (const auto candidate: candidates) {
				const auto* smaller = m_slot_images.try_get(candidate);
				if (candidate == result || smaller == nullptr || !smaller->registered ||
				    smaller->depth_id || !smaller->info.IsBlock() ||
				    smaller->info.data.address != image.info.data.address ||
				    smaller->info.tile_mode != image.info.tile_mode ||
				    smaller->info.bytes_per_block != image.info.bytes_per_block ||
				    smaller->info.resources.layers != 1 || image.info.resources.layers != 1 ||
				    smaller->info.resources.levels >= image.info.resources.levels ||
				    smaller->IsGpuModified() || smaller->binding.is_bound ||
				    smaller->heap_refs.load(std::memory_order_relaxed) != 0u ||
				    m_gc_tick - smaller->tick_accessed_last <= NumFramesBeforeRemoval) {
					continue;
				}
				const auto left_out = image.info.resources.levels - smaller->info.resources.levels;
				if (smaller->info.extent.width == std::max(image.info.extent.width >> left_out, 1u) &&
				    smaller->info.extent.height == std::max(image.info.extent.height >> left_out, 1u)) {
					FreeImage(candidate, "larger-levels");
				}
			}
		}
		if (desc.type == BindingType::RenderTarget || desc.type == BindingType::Storage ||
		    desc.type == BindingType::DepthTarget) {
			WatchAddressLog(desc.type == BindingType::Storage ? "image-storage" : "image-target",
			                image.info.data.address, image.info.data.size,
			                (uint64_t {desc.view_info.base_level} << 32u) | desc.view_info.base_layer);
		}
		if (TextureTrace::Active()) {
			if (desc.type == BindingType::RenderTarget || desc.type == BindingType::Storage ||
			    (desc.type == BindingType::DepthTarget && TraceCapture::Enabled())) {
				TextureTrace::NoteWritten(result);
			} else if (desc.type == BindingType::Texture && TraceCapture::Enabled()) {
				TextureTrace::NoteSampled(result);
			}
			const auto detail = fmt::format("{}/{} want={} {}x{} at=0x{:x} layer={}/{}",
			                                TextureTrace::BindingName(desc.type), how,
			                                vk::to_string(desc.info.pixel_format),
			                                desc.info.extent.width, desc.info.extent.height,
			                                desc.info.data.address, desc.view_info.base_layer,
			                                desc.view_info.layer_count);
			TextureTrace::Log("find", detail.c_str(), m_gc_tick, result, image);
		}
	}
	SlowTargets::g_find = found;
	MaterializeColorClear(result, desc, metadata_base_layer);
	if (desc.type == BindingType::VideoOut &&
	    desc.info.metadata.compression != VideoOutCompression::Uncompressed) {
		std::scoped_lock lock {m_lock};
		const auto& image = m_slot_images[result];
		const bool guest_dirty = image.IsBufferModified() || image.IsCpuDirty();
		const bool native_current =
		    (image.usage.render_target || image.IsGpuModified()) && !guest_dirty;
		if (!native_current) {
			EXIT("TextureCache: compressed video-out read requires clean native GPU "
			     "contents\n");
		}
	}
	return result;
}

bool TextureCache::ResidentMipsEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_RESIDENT_MIPS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

uint32_t TextureCache::FindLargerLevels(const ImageInfo& full, uint32_t skip, bool& gpu_written) {
	std::scoped_lock lock {m_lock};
	uint32_t         found = skip;
	gpu_written            = false;
	ForEachImageInRegion(full.data.address, full.data.size, [&](ImageId, Image& image) {
		const auto& info = image.info;
		if (!image.depth_id && info.IsBlock() && info.data.address == full.data.address &&
		    info.type == full.type && info.tile_mode == full.tile_mode &&
		    info.bytes_per_block == full.bytes_per_block && info.samples == 1 &&
		    !info.HasMetadata() && info.resources.layers == 1 &&
		    info.resources.levels <= full.resources.levels &&
		    ImageViewOps::FormatsCompatible(info.pixel_format, full.pixel_format)) {
			const auto left_out = full.resources.levels - info.resources.levels;
			if (left_out <= skip &&
			    info.extent.width == std::max(full.extent.width >> left_out, 1u) &&
			    info.extent.height == std::max(full.extent.height >> left_out, 1u)) {
				found = std::min(found, left_out);
				return;
			}
		}
		gpu_written = gpu_written || image.IsGpuModified() || image.depth_id;
	});
	return found;
}

void TextureCache::ReportMemory(uint64_t buffer_bytes) {
	if (!Common::TextureLoads::Enabled()) {
		return;
	}
	struct Kind {
		uint64_t count = 0;
		uint64_t bytes = 0;
	};
	Kind block, drawn, other, freed;
	{
		std::scoped_lock lock {m_lock};
		m_slot_images.ForEach([&](ImageId, const Image& image) {
			auto& kind = !image.registered                                  ? freed
			             : image.info.IsBlock()                             ? block
			             : image.usage.render_target || image.usage.video_out ||
			                       image.info.IsDepth() || image.IsGpuModified()
			                 ? drawn
			                 : other;
			kind.count++;
			kind.bytes += image.AccountedSize();
		});
	}
	const auto mib    = [](uint64_t bytes) { return static_cast<double>(bytes) / 1048576.0; };
	const auto levels = m_graphics.CanReportMemoryUsage() ? m_graphics.GetGcLevels() : GcLevels {};
	LOGF("CardMemory: used %.0f of %.0f MiB, of it free inside blocks %.0f, plus pooled images %.0f | "
	     "block textures %" PRIu64 " %.0f MiB | drawn or GPU-written %" PRIu64 " %.0f MiB | other "
	     "textures %" PRIu64 " %.0f MiB | being freed %" PRIu64 " %.0f MiB | cached buffers %.0f MiB | "
	     "cleanup starts at %.0f MiB\n",
	     mib(levels.used), mib(levels.budget), mib(levels.slack), mib(m_graphics.GetPooledImageBytes()),
	     block.count, mib(block.bytes), drawn.count, mib(drawn.bytes), other.count, mib(other.bytes),
	     freed.count, mib(freed.bytes), mib(buffer_bytes), mib(levels.pressure));
}

void TextureCache::UpdateImage(ImageId id) {
	KYTY_HOST_SCOPE("tex.update-image");
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	RefreshImage(id);
}

ImageId TextureCache::FindImageFromRange(uint64_t address, uint64_t size, bool ensure_valid) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 4> matches;
	ForEachImageWithAddress(address, [&](ImageId id, Image& image) {
		const auto* owner = &image;
		if (ensure_valid && owner->depth_id) {
			owner = &m_slot_images[owner->depth_id];
		}
		if (ensure_valid && !owner->SafeToDownload()) {
			return;
		}
		matches.push_back(id);
	});
	ImageId selected {};
	if (matches.size() == 1) {
		selected = matches.front();
	} else {
		for (const auto id: matches) {
			const auto& image = m_slot_images[id];
			if (image.info.data.size == size) {
				selected = id;
				break;
			}
		}
	}
	if (selected && ensure_valid && m_slot_images[selected].depth_id) {
		selected = m_slot_images[selected].depth_id;
	}
	return selected;
}

vk::ImageView TextureCache::FindTexture(ImageId id, const ImageDesc& desc, vk::ImageView known) {
	KYTY_HOST_SCOPE("tex.find-texture");
	const bool reuse = DrawReuse::Enabled() && desc.type == BindingType::Texture;
	if (reuse && CanReuseTexture(m_slot_images[id], desc)) {
		if (known != nullptr && BindingMemo::BindLevel() == 1) {
			BindingMemo::g_stats.views_kept++;
			return known;
		}
		const auto view = m_slot_images[id].FindView(desc.view_info);
		if (known == nullptr) {
			BindingMemo::g_stats.views_full++;
		} else {
			(view == known ? BindingMemo::g_stats.views_kept : BindingMemo::g_stats.binds_wrong)++;
		}
		return view;
	}
	BindingMemo::g_stats.views_full++;
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	TouchImage(image);
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: texture requires rediscovery before final acquisition\n");
	}
	// Storage readback also queues the first GPU write since the CPU last wrote the image: an
	// image rewritten every frame would otherwise be downloaded at every GL2 writeback. GPU data
	// in the buffer cache over the whole image is not a CPU write. Read before RefreshImage
	// uploads the CPU write.
	const bool first_write =
	    m_readback_storage_images && (!image.IsGpuModified() || image.IsDefinitelyCpuDirty()) &&
	    !m_buffer_cache.HasOnlyGpuDirtyBytes(image.info.data.address, image.info.data.size);
	// KYTY_REUPLOAD_TEXTURES=1 (test only, slow): upload every sampled guest texture from guest
	// memory once per frame, to tell a missed guest write from bad guest data.
	static thread_local LiveSwitches::Flag reupload_textures("KYTY_REUPLOAD_TEXTURES");
	if (reupload_textures.Value() && desc.type == BindingType::Texture && !image.IsGpuModified() &&
	    !image.IsBufferModified() && image.forced_upload_tick != m_gc_tick) {
		image.forced_upload_tick = m_gc_tick;
		image.MarkCpuDirty();
		UntrackImage(id);
	}
	RefreshImage(id);
	if (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	    desc.info.data.End() <= image.info.stencil.End()) {
		if (const auto stencil_id = FindStencilPlane(image, image.info.stencil)) {
			RefreshImage(stencil_id);
		}
	}
	switch (desc.type) {
		case BindingType::Texture: break;
		case BindingType::Storage:
			CommitGpuWrite(image);
			(void)TrackImageDownload(id, image);
			if (first_write) {
				m_download_images.insert(id);
			}
			break;
		default: EXIT("TextureCache: invalid texture binding\n");
	}
	if (reuse) {
		(void)NoteAcquired(image);
	}
	return image.FindView(desc.view_info);
}

// The state RefreshImage leaves when it has nothing to do: watched all over and up to date.
bool TextureCache::NoteAcquired(Image& image) {
	if (!image.registered || image.depth_id || image.IsCpuDirty() || image.IsBufferModified() ||
	    image.track_addr != image.info.data.address ||
	    image.track_addr_end != image.info.data.End()) {
		return false;
	}
	image.acquired = {m_gc_tick, image.changes.load(std::memory_order_relaxed)};
	return true;
}

bool TextureCache::CanReuseTexture(const Image& image, const ImageDesc& desc) const {
	auto& stats = DrawReuse::g_stats.textures;
	if (image.acquired.tick != m_gc_tick) {
		stats.first++;
		return false;
	}
	// The stencil plane has a record of its own to refresh.
	if (image.acquired.changes != image.changes.load(std::memory_order_acquire) ||
	    !image.registered || image.depth_id || image.binding.needs_rebind ||
	    (image.info.HasSeparateStencil() && desc.info.data.address >= image.info.stencil.address &&
	     desc.info.data.End() <= image.info.stencil.End())) {
		stats.changed++;
		return false;
	}
	stats.reused++;
	return true;
}

void TextureCache::NoteAcquiredTarget(ImageId id, Image& image, const ImageDesc& desc, bool depth) {
	auto& kept = image.acquired_target;
	kept.tick  = ~uint64_t {0};
	if (!NoteAcquired(image)) {
		return;
	}
	kept.plane = {};
	if (depth && image.info.HasSeparateStencil()) {
		kept.plane = FindStencilPlane(image, desc.info.stencil);
		if (!desc.info.HasSeparateStencil() || !kept.plane) {
			return;
		}
		const auto& plane = m_slot_images[kept.plane];
		if (plane.depth_id != id || plane.IsCpuDirty() || plane.IsBufferModified() ||
		    plane.track_addr != plane.info.data.address ||
		    plane.track_addr_end != plane.info.data.End()) {
			return;
		}
		kept.plane_serial  = plane.serial;
		kept.plane_changes = plane.changes.load(std::memory_order_relaxed);
		kept.plane_written = Config::StencilRawReadsEnabled() && IsRawStencilPlane(plane);
	} else if (depth && desc.info.HasSeparateStencil()) {
		return;
	}
	kept.changes          = image.acquired.changes;
	kept.dirty_generation = m_buffer_cache.DirtyGeneration();
	kept.meta_changes     = m_meta_changes.load(std::memory_order_relaxed);
	kept.image_layer      = desc.image_layer;
	kept.format           = desc.info.pixel_format;
	kept.data             = desc.info.data;
	kept.stencil          = desc.info.stencil;
	kept.metadata         = desc.info.metadata;
	kept.resources        = desc.info.resources;
	kept.tick             = m_gc_tick;
}

// Whether acquiring the target again would only count another GPU write, which it then does.
bool TextureCache::ReuseTarget(ImageId id, const ImageDesc& desc, bool depth) {
	auto&       image = m_slot_images[id];
	const auto& kept  = image.acquired_target;
	auto&       stats = depth ? DrawReuse::g_stats.depths : DrawReuse::g_stats.colors;
	if (kept.tick != m_gc_tick) {
		stats.first++;
		return false;
	}
	if (kept.changes != image.changes.load(std::memory_order_acquire) || !image.registered ||
	    image.depth_id || image.binding.needs_rebind || !image.IsGpuModified() ||
	    TextureTrace::Active()) {
		stats.changed++;
		return false;
	}
	Image* plane = nullptr;
	if (depth) {
		if (kept.meta_changes != m_meta_changes.load(std::memory_order_acquire) ||
		    kept.image_layer != desc.image_layer || kept.format != desc.info.pixel_format ||
		    kept.data != desc.info.data || kept.stencil != desc.info.stencil ||
		    kept.metadata != desc.info.metadata || kept.resources != desc.info.resources ||
		    image.info.metadata != desc.info.metadata) {
			stats.changed++;
			return false;
		}
		if (kept.plane) {
			plane = m_slot_images.try_get(kept.plane);
			if (plane == nullptr || plane->serial != kept.plane_serial || !plane->registered ||
			    plane->depth_id != id ||
			    plane->changes.load(std::memory_order_acquire) != kept.plane_changes ||
			    plane->stencil_subresources != image.stencil_subresources ||
			    (kept.plane_written && !plane->IsGpuModified())) {
				stats.changed++;
				return false;
			}
		}
	}
	// Each GPU write drops the older buffer writes over the image; there are none to drop while no
	// buffer range gained GPU-written bytes.
	if (kept.dirty_generation != m_buffer_cache.DirtyGeneration()) {
		stats.buffers++;
		return false;
	}
	image.gpu_write_serial++;
	if (plane != nullptr && kept.plane_written) {
		plane->gpu_write_serial++;
	}
	stats.reused++;
	return true;
}

vk::ImageView TextureCache::FindRenderTarget(ImageId id, const ImageDesc& desc) {
	if (DrawReuse::Enabled() && ReuseTarget(id, desc, false)) {
		return m_slot_images[id].FindView(desc.view_info);
	}
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (TextureTrace::Active()) {
		TextureTrace::NoteWritten(id);
		TextureTrace::Log("bind", "render-target", m_gc_tick, id, image);
	}
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: color target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	image.usage.render_target = true;
	RefreshImage(id);
	CommitGpuWrite(image);
	// A submission empties the download list, so a target on it is acquired in full every time.
	if (!TrackImageDownload(id, image) && DrawReuse::Enabled()) {
		NoteAcquiredTarget(id, image, desc, false);
	} else {
		image.acquired_target.tick = ~uint64_t {0};
	}
	return image.FindView(desc.view_info);
}

vk::ImageView TextureCache::FindDepthTarget(ImageId id, const ImageDesc& desc) {
	if (DrawReuse::Enabled() && ReuseTarget(id, desc, true)) {
		return m_slot_images[id].FindView(desc.view_info);
	}
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id || image.binding.needs_rebind) {
		EXIT("TextureCache: depth target requires rediscovery before final acquisition\n");
	}
	TouchImage(image);
	if (desc.info.HasSeparateStencil()) {
		const auto layers = image.info.resources.layers;
		EXIT_IF(layers == 0 || image.info.data.size % layers != 0 ||
		        desc.info.data.address < image.info.data.address);
		const auto slice_size = image.info.data.size / layers;
		const auto offset     = desc.info.data.address - image.info.data.address;
		EXIT_IF(slice_size == 0 || offset % slice_size != 0 || offset / slice_size >= layers ||
		        desc.info.resources.layers > layers - offset / slice_size);
		image.stencil_subresources = {0, desc.info.resources.levels,
		                             static_cast<uint32_t>(offset / slice_size),
		                             desc.info.resources.layers};
	}
	if (desc.info.pixel_format == image.info.pixel_format) {
		image.info.stencil = desc.info.stencil;
	}
	if (image.info.metadata.kind == ImageMetadataKind::Htile &&
	    (desc.info.metadata.kind != ImageMetadataKind::Htile ||
	     desc.info.metadata.range.address != image.info.metadata.range.address)) {
		ReleaseMeta(id, image.info.metadata.range.address);
	}
	image.info.metadata = desc.info.metadata;
	image.metadata_layer = desc.image_layer;
	if (desc.info.HasMetadata()) {
		const auto [metadata, inserted] = m_surface_metas.try_emplace(desc.info.metadata.range.address);
		if (inserted) {
			m_resolve_cache.Invalidate();
		}
		if (inserted && image.info.htile_initial_clear) {
			metadata->second.clear_mask.set();
		}
		if (metadata->second.owner != id) {
			NoteMetaChange();
		}
		metadata->second.owner = id;
		if (std::ranges::find(metadata->second.users, id) == metadata->second.users.end()) {
			metadata->second.users.push_back(id);
		}
		uint32_t slice_size = 0;
		if (desc.info.metadata.kind == ImageMetadataKind::Htile &&
		    Libs::Graphics::TileGetHtileSliceSize(image.info.extent.width, image.info.extent.height,
		                                          slice_size)) {
			auto& layout      = m_htile_layouts[desc.info.metadata.range.address];
			layout.slice_size = slice_size;
			layout.size       = std::max({layout.size, desc.info.metadata.range.size,
			                              uint64_t {slice_size} * image.info.resources.layers});
			metadata->second.clear_mask |= layout.pending_clears;
			layout.pending_clears.reset();
		}
		if (const auto fill = m_meta_fills.find(desc.info.metadata.range.address);
		    fill != m_meta_fills.end() && desc.info.metadata.kind == ImageMetadataKind::Htile) {
			if (fill->second.size == desc.info.metadata.range.size &&
			    m_gc_tick - fill->second.tick <= 1) {
				metadata->second.clear_mask.set();
				static std::atomic_uint logged = 0;
				if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
					LOGF("TextureCache: HTile 0x%010" PRIx64 " filled before its depth image %u "
					     "existed; the depth starts cleared\n",
					     desc.info.metadata.range.address, static_cast<uint32_t>(id.index));
				}
			}
			m_meta_fills.erase(fill);
		}
		if (const auto copy = m_meta_copies.find(desc.info.metadata.range.address);
		    copy != m_meta_copies.end()) {
			// The game copied real depth here: a range new to the cache must not start cleared.
			if (desc.info.metadata.kind == ImageMetadataKind::Htile &&
			    copy->second.size == desc.info.metadata.range.size &&
			    m_gc_tick - copy->second.tick <= 1 && metadata->second.clear_mask.any()) {
				metadata->second.clear_mask.reset();
				static std::atomic_uint logged = 0;
				if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
					LOGF("TextureCache: HTile 0x%010" PRIx64 " was copied from another depth image; "
					     "image %u keeps its depth\n",
					     desc.info.metadata.range.address, static_cast<uint32_t>(id.index));
				}
			}
			m_meta_copies.erase(copy);
		}
	}
	RefreshImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		if (desc.info.HasSeparateStencil()) {
			const auto plane = AssociateStencil(id, desc.info.stencil);
			RefreshImage(plane);
			if (Config::StencilRawReadsEnabled() && IsRawStencilPlane(m_slot_images[plane])) {
				CommitGpuWrite(m_slot_images[plane]);
			}
		} else {
			const auto plane = FindStencilPlane(image, desc.info.stencil);
			if (plane) RefreshImage(plane);
		}
	}
	if (DrawReuse::Enabled()) {
		NoteAcquiredTarget(id, image, desc, true);
	}
	return image.FindView(desc.view_info);
}

void TextureCache::MarkGpuWritten(ImageId id) {
	std::scoped_lock lock {m_lock};
	auto&            image = m_slot_images[id];
	if (!image.registered || image.depth_id) {
		EXIT("TextureCache: cannot mark an unavailable image GPU-written\n");
	}
	TrackImage(id);
	CommitGpuWrite(image);
	if (image.info.HasSeparateStencil()) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
}

void TextureCache::CommitGpuWrite(Image& image) {
	if (!image.depth_id && image.backing.image == nullptr) {
		EXIT("TextureCache: GPU writes require a native image or stencil association\n");
	}
	WatchAddressLog("image-commit-gpu-write", image.info.data.address, image.info.data.size,
	                image.gpu_write_serial);
	image.ClearBufferModified();
	image.RefreshComplete();
	image.MarkGpuModified();
	image.gpu_write_serial++;
	image.tick_gpu_written = m_gc_tick;
	if (!image.depth_id || (Config::StencilRawReadsEnabled() && IsRawStencilPlane(image))) {
		m_buffer_cache.SupersedeGpuWrites(image.info.data.address, image.info.data.size);
	}
}

bool TextureCache::IsRawStencilPlane(const Image& plane) const {
	if (!plane.depth_id) {
		return false;
	}
	const auto& owner = m_slot_images[plane.depth_id];
	return plane.info.samples == 1 && owner.info.samples == 1 && owner.backing.samples == 1 &&
	       owner.backing.image != nullptr && owner.info.HasStencil() &&
	       !owner.info.metadata.stencil_compressed && plane.info.bytes_per_block == 1 &&
	       plane.info.LinearSize() != 0;
}

bool TextureCache::SyncStencilToBuffer(Buffer& buffer, uint64_t vaddr, uint64_t size) {
	ImageId selected {};
	ForEachImageWithAddress(vaddr, [&](ImageId id, Image& image) {
		if (image.depth_id && image.info.data.size <= size) {
			selected = id;
		}
	});
	if (!selected) {
		return false;
	}
	auto& plane = m_slot_images[selected];
	// The same rules as other raw reads: once per GPU write, and not from an older frame.
	if (!plane.SafeToDownload() || !IsRawStencilPlane(plane) ||
	    plane.raw_sync_serial == plane.gpu_write_serial ||
	    m_gc_tick > plane.tick_gpu_written + 1 ||
	    !buffer.IsInBounds(plane.info.data.address, plane.info.data.size)) {
		return false;
	}
	const auto& info   = plane.info;
	auto&       owner  = m_slot_images[plane.depth_id];
	const auto  offset = buffer.Offset(info.data.address);
	const bool  tiled  = info.IsTiled();
	const auto  linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize())
	                           : TileManager::Result {buffer.Handle(), offset, info.data.size};
	auto        copies = info.BufferCopies(linear.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
		copy.imageSubresource.baseArrayLayer += plane.stencil_subresources.base_layer;
	}
	owner.Download(copies, linear.buffer, linear.offset, linear.size);
	if (tiled) {
		m_tiler.Tile(linear.buffer, linear.offset, linear.size, buffer.Handle(), offset,
		             info.data.size, info);
	}
	plane.raw_sync_serial = plane.gpu_write_serial;
	static std::atomic<uint32_t> logged {0};
	if (logged.fetch_add(1, std::memory_order_relaxed) < 16u) {
		LOGF("StencilRawRead: addr=0x%016" PRIx64 " size=0x%" PRIx64 " %ux%u tiled=%d\n",
		     info.data.address, info.data.size, info.extent.width, info.extent.height,
		     tiled ? 1 : 0);
	}
	return true;
}

bool TextureCache::ClearImageFromBuffer(CommandBuffer& command, uint64_t address, uint64_t size,
                                        uint32_t packed_clear) {
	if (command.IsInvalid() || !GuestRange {address, size}.Valid()) {
		EXIT("TextureCache: invalid image clear\n");
	}
	std::scoped_lock      lock {m_lock};
	ImageId               selected {};
	ImageId               stencil_id {};
	vk::ImageAspectFlags  aspect {};
	ImageSubresourceRange subresources;
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (const auto id: image_ids) {
		const auto&          owner = m_slot_images[id];
		vk::ImageAspectFlags candidate {};
		ImageId              candidate_id = id;
		ImageSubresourceRange candidate_subresources {
		    0, owner.info.resources.levels, 0, owner.info.TransferLayers()};
		if (owner.depth_id && owner.info.data.address == address &&
		    owner.info.data.size == size) {
			candidate              = vk::ImageAspectFlagBits::eStencil;
			candidate_id           = owner.depth_id;
			candidate_subresources = owner.stencil_subresources;
			const auto& depth      = m_slot_images[candidate_id];
			if (depth.backing.image == nullptr || !depth.info.HasStencil()) {
				continue;
			}
		} else if (!owner.depth_id && owner.info.data.address == address &&
		           owner.info.data.size == size) {
			candidate = DataAspect(owner.info.pixel_format);
		}
		if (!candidate) {
			continue;
		}
		if (selected && (selected != candidate_id || subresources != candidate_subresources)) {
			return false;
		}
		selected     = candidate_id;
		stencil_id   = owner.depth_id ? id : ImageId {};
		aspect       = candidate;
		subresources = candidate_subresources;
	}
	if (!selected) {
		return false;
	}
	auto&          image = m_slot_images[selected];
	vk::ClearValue clear {};
	if (aspect == vk::ImageAspectFlagBits::eColor) {
		if (!DecodeColorDwordFill(image.info.pixel_format, packed_clear, clear.color)) {
			return false;
		}
	} else {
		uint8_t stencil_clear = 0;
		if ((aspect == vk::ImageAspectFlagBits::eDepth &&
		     !DecodePackedDepthClear(image.info.pixel_format, packed_clear, clear.depthStencil.depth)) ||
		    (aspect == vk::ImageAspectFlagBits::eStencil &&
		     !DecodePackedStencilClear(packed_clear, stencil_clear))) {
			return false;
		}
		clear.depthStencil.stencil = stencil_clear;
	}
	ClearImage(command, selected, image.backing.format,
	           {aspect, subresources.base_level, subresources.level_count,
	            subresources.base_layer, subresources.layer_count}, clear);
	if (stencil_id) {
		TrackImage(stencil_id);
		CommitGpuWrite(m_slot_images[stencil_id]);
	}
	return true;
}

// KYTY_CLEAR_UPLOAD=1: a clear of an image's first levels loads only the smaller ones from guest
// memory. Those lie together at the start of the range, as a texture of their own.
bool TextureCache::UploadUnclearedLevels(ImageId id, const vk::ImageSubresourceRange& range) {
	static const bool enabled = SwitchOn("KYTY_CLEAR_UPLOAD");
	auto&             image   = m_slot_images[id];
	ImageInfo         rest;
	if (!enabled || range.aspectMask != vk::ImageAspectFlagBits::eColor || range.baseMipLevel != 0 ||
	    range.baseArrayLayer != 0 || range.layerCount != image.backing.layers || image.depth_id ||
	    image.zero_init || image.backing.samples != 1 || image.info.IsDepth() ||
	    image.info.metadata.compression != VideoOutCompression::Uncompressed ||
	    image.backing.mip_levels != image.info.resources.levels ||
	    FindKeptTexels(image) != nullptr || !image.info.WithoutLevels(range.levelCount, rest)) {
		return false;
	}
	KYTY_HOST_SCOPE("tex.upload");
	if (TextureTrace::Active()) {
		TextureTrace::Log("upload-uncleared-levels", "", m_gc_tick, id, image);
	}
	const auto [source, source_offset] =
	    m_buffer_cache.ObtainBufferForImage(rest.data.address, rest.data.size);
	if (source == nullptr) {
		EXIT("TextureCache: failed to obtain image upload source\n");
	}
	m_buffer_cache.FlightImageLoad(rest.data.address, rest.data.size, *source);
	const auto linear = m_tiler.Detile(source->Handle(), source_offset, rest);
	auto       copies = rest.BufferCopies(linear.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += range.levelCount;
	}
	image.Upload(copies, linear.buffer, linear.offset, linear.size);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureUploadBytes, linear.size);
	image.ClearBufferModified();
	image.RefreshComplete();
	static uint64_t count = 0; // Under m_lock.
	static uint64_t saved = 0;
	count++;
	saved += image.info.data.size - rest.data.size;
	if (count <= 32u || count % 1024u == 0) {
		LOGF("ClearUpload: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%u mips=%u: loaded %" PRIu64
		     " of %" PRIu64 " KiB, %u cleared levels left out; since the start %" PRIu64 " times, %" PRIu64
		     " MiB\n",
		     m_gc_tick, id.index, image.info.data.address,
		     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
		     image.info.extent.height, image.info.resources.levels, rest.data.size >> 10u,
		     image.info.data.size >> 10u, range.levelCount, count, saved >> 20u);
	}
	return true;
}

void TextureCache::ClearImage(CommandBuffer& command, ImageId id, vk::Format format,
                              const vk::ImageSubresourceRange& range, const vk::ClearValue& clear) {
	auto& image = m_slot_images[id];
	const auto aspects = ImageAspectMask(image.backing.format);
	EXIT_IF(range.baseMipLevel >= image.info.resources.levels);
	const auto layers = image.info.IsVolume()
	                        ? std::max(image.info.extent.depth >> range.baseMipLevel, 1u)
	                        : image.backing.layers;
	EXIT_IF(command.IsInvalid() || image.depth_id || !range.aspectMask || range.levelCount == 0 ||
	        range.levelCount > image.info.resources.levels - range.baseMipLevel ||
	        range.layerCount == 0 || range.baseArrayLayer >= layers ||
	        range.layerCount > layers - range.baseArrayLayer ||
	        (range.aspectMask & aspects) != range.aspectMask);
	const bool full_subresources = range.baseMipLevel == 0 &&
	                               range.levelCount == image.info.resources.levels &&
	                               range.baseArrayLayer == 0 && range.layerCount == layers;
	const bool full_image = range.aspectMask == aspects && full_subresources;
	TrackImage(id);
	if (!full_image && (image.IsBufferModified() || image.IsCpuDirty()) &&
	    !UploadUnclearedLevels(id, range)) {
		InitializeImage(id);
		if (image.info.samples == 1 && (image.IsBufferModified() || image.IsCpuDirty())) {
			EXIT("TextureCache: image clear retained guest ownership\n");
		}
	}
	if (image.info.HasSeparateStencil() && (range.aspectMask & vk::ImageAspectFlagBits::eStencil)) {
		const auto stencil_id = AssociateStencil(id, image.info.stencil);
		if (!full_subresources) {
			RefreshImage(stencil_id);
		} else {
			TrackImage(stencil_id);
			CommitGpuWrite(m_slot_images[stencil_id]);
		}
	}
	command.EndRendering();
	// Transfer clears use the backing format; aliased clears must encode through their view.
	if (format != image.backing.format || (image.info.IsVolume() && !full_image)) {
		EXIT_NOT_IMPLEMENTED(range.aspectMask != vk::ImageAspectFlagBits::eColor ||
		                     range.levelCount != 1);
		BeginColorRendering(image, format, range.baseMipLevel, range.baseArrayLayer,
		                    range.layerCount, &clear, command.Handle());
		command.Handle().endRendering();
		CommitGpuWrite(image);
		return;
	}
	image.Transit(vk::ImageLayout::eTransferDstOptimal, vk::AccessFlagBits2::eTransferWrite, {},
	              command.Handle());
	auto native_range = range;
	if (image.info.IsVolume()) {
		native_range.baseArrayLayer = 0;
		native_range.layerCount     = 1;
	}
	if (range.aspectMask == vk::ImageAspectFlagBits::eColor) {
		command.Handle().clearColorImage(image.backing.image, vk::ImageLayout::eTransferDstOptimal,
		                                 &clear.color, 1, &native_range);
	} else {
		command.Handle().clearDepthStencilImage(image.backing.image,
		                                        vk::ImageLayout::eTransferDstOptimal,
		                                        &clear.depthStencil, 1, &native_range);
	}
	CommitGpuWrite(image);
}

vk::Rect2D TextureCache::BeginColorRendering(Image& image, vk::Format format, uint32_t level,
                                             uint32_t layer, uint32_t layers,
                                             const vk::ClearValue* clear,
                                             vk::CommandBuffer     command) {
	ImageViewInfo view {};
	view.format      = format;
	view.type        = layers == 1 ? vk::ImageViewType::e2D : vk::ImageViewType::e2DArray;
	view.base_level  = level;
	view.base_layer  = layer;
	view.layer_count = layers;
	view.usage       = vk::ImageUsageFlagBits::eColorAttachment;
	image.Transit(vk::ImageLayout::eColorAttachmentOptimal,
	              vk::AccessFlagBits2::eColorAttachmentRead |
	                  vk::AccessFlagBits2::eColorAttachmentWrite,
	              {}, command);
	vk::RenderingAttachmentInfo attachment {};
	attachment.imageView   = image.FindView(view);
	attachment.imageLayout = vk::ImageLayout::eColorAttachmentOptimal;
	attachment.loadOp      = vk::AttachmentLoadOp::eLoad;
	attachment.storeOp     = vk::AttachmentStoreOp::eStore;
	if (clear != nullptr) {
		attachment.loadOp     = vk::AttachmentLoadOp::eClear;
		attachment.clearValue = *clear;
	}
	vk::RenderingInfo rendering {};
	rendering.renderArea.extent    = {std::max(image.info.extent.width >> level, 1u),
	                                  std::max(image.info.extent.height >> level, 1u)};
	rendering.layerCount           = layers;
	rendering.colorAttachmentCount = 1;
	rendering.pColorAttachments    = &attachment;
	command.beginRendering(&rendering);
	return rendering.renderArea;
}

void TextureCache::DownloadDepth(Image& image, Buffer& destination, uint64_t destination_offset) {
	const auto&    info             = image.info;
	const auto     layers           = info.resources.layers;
	const auto     full_slice_size  = info.LinearLayout().slice_stride;
	const auto     transfer_bytes   = DepthStencilTransferBytes(info.pixel_format);
	const uint64_t texels_per_slice = static_cast<uint64_t>(info.pitch) * info.extent.height;
	EXIT_NOT_IMPLEMENTED(transfer_bytes == 0 || texels_per_slice > UINT32_MAX ||
	                     texels_per_slice > UINT64_MAX / transfer_bytes ||
	                     texels_per_slice > UINT64_MAX / info.bytes_per_block);
	const uint64_t transfer_slice = texels_per_slice * transfer_bytes;
	const uint64_t guest_slice    = texels_per_slice * info.bytes_per_block;
	EXIT_NOT_IMPLEMENTED(transfer_slice > UINT64_MAX / layers);
	const uint64_t transfer_size = transfer_slice * layers;
	EXIT_NOT_IMPLEMENTED(guest_slice > full_slice_size);
	if (transfer_bytes == info.bytes_per_block) {
		if (!info.IsTiled()) {
			const auto copies = info.BufferCopies(destination_offset);
			image.Download(copies, destination.Handle(), destination_offset, info.data.size);
		} else {
			const auto copies = info.BufferCopies();
			m_tiler.TileImage(image, copies, destination.Handle(), destination_offset,
			                  info.data.size);
		}
		return;
	}
	EXIT_NOT_IMPLEMENTED(info.bytes_per_block != sizeof(uint16_t) ||
	                     transfer_bytes != sizeof(uint32_t));
	const std::array copies {vk::BufferImageCopy {0,
	                                              info.pitch,
	                                              info.extent.height,
	                                              {vk::ImageAspectFlagBits::eDepth, 0, 0, layers},
	                                              {},
	                                              info.extent}};
	auto host_linear = m_tiler.GetScratchBuffer(transfer_size);
	image.Download(copies, host_linear.buffer, 0, host_linear.size);
	const bool tiled        = info.IsTiled();
	auto guest_linear = tiled ? m_tiler.GetScratchBuffer(info.LinearSize(), host_linear.buffer)
	                          : TileManager::Result {destination.Handle(), destination_offset,
	                                                 destination.Size() - destination_offset};
	m_tiler.ConvertD16(host_linear, guest_linear, TileManager::D16Direction::Demote,
	                   DepthAspectTransferFormat(info.pixel_format) == vk::Format::eD32Sfloat,
	                   {.width               = info.extent.width,
	                    .height              = info.extent.height,
	                    .layers              = layers,
	                    .source_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint32_t),
	                    .target_row_stride   = static_cast<uint64_t>(info.pitch) * sizeof(uint16_t),
	                    .source_slice_stride = transfer_slice,
	                    .target_slice_stride = full_slice_size});
	if (tiled) {
		m_tiler.Tile(guest_linear.buffer, guest_linear.offset, guest_linear.size,
		             destination.Handle(), destination_offset, info.data.size, info);
	}
}

void TextureCache::DownloadImage(Image& image, Buffer& destination, uint64_t destination_offset,
                                 uint64_t destination_size, uint32_t levels) {
	if (UploadBinding(image) == BindingType::DepthTarget) {
		EXIT_IF(destination_size != image.info.data.size || levels != image.info.resources.levels);
		DownloadDepth(image, destination, destination_offset);
		return;
	}

	const auto& info      = image.info;
	const auto  transform = info.GetColorTransform();
	if (info.IsTiled()) {
		const auto copies = info.BufferCopies(0, levels);
		m_tiler.TileImage(image, copies, destination.Handle(), destination_offset, destination_size,
		                  levels);
	} else if (transform != ColorTransform::None) {
		auto       linear = m_tiler.GetScratchBuffer(destination_size);
		const auto copies = info.BufferCopies(0, levels);
		image.Download(copies, linear.buffer, 0, linear.size);
		m_tiler.TransformColor(linear, {destination.Handle(), destination_offset, destination_size},
		                       transform, false);
	} else {
		const auto copies = info.BufferCopies(destination_offset, levels);
		image.Download(copies, destination.Handle(), destination_offset, destination_size);
	}
}

bool BufferCache::SynchronizeBufferFromImage(Buffer& buffer, uint64_t vaddr, uint64_t size,
                                             bool raw) {
	if (raw && Config::StencilRawReadsEnabled()) {
		std::scoped_lock lock {m_texture_cache.m_lock};
		if (m_texture_cache.SyncStencilToBuffer(buffer, vaddr, size)) {
			NoteUnboundWrite(vaddr, size);
			return true;
		}
	}
	const auto selected = m_texture_cache.FindImageFromRange(vaddr, size);
	if (!selected) {
		return false;
	}

	std::scoped_lock lock {m_texture_cache.m_lock};
	auto& image = m_texture_cache.m_slot_images[selected];
	// A stencil plane resolves to its depth owner, whose own bytes live elsewhere.
	if (raw && Config::StencilRawReadsEnabled() && image.info.data.address != vaddr) {
		return false;
	}
	// The GPU thread owns image retirement; CPU invalidation can dirty this image after lookup.
	if (!image.SafeToDownload()) {
		return false;
	}
	// A raw read takes an image once per GPU write (render target or storage binding). An image
	// last written before the previous frame may sit over memory since reused for other data.
	if (raw && (image.raw_sync_serial == image.gpu_write_serial ||
	            m_texture_cache.m_gc_tick > image.tick_gpu_written + 1)) {
		if (image.raw_sync_serial != image.gpu_write_serial) {
			static std::atomic<uint32_t> reported {0};
			if (reported.fetch_add(1, std::memory_order_relaxed) < 64) {
				LOGF("Raw image sync skipped: id=%u read=0x%016" PRIx64 "+0x%" PRIx64
				     " image size=0x%" PRIx64 " %s %ux%u mips=%u layers=%u rt=%d age=%" PRIu64 "\n",
				     selected.index, vaddr, size, image.info.data.size,
				     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
				     image.info.extent.height, image.info.resources.levels,
				     image.info.resources.layers, image.usage.render_target ? 1 : 0,
				     m_texture_cache.m_gc_tick - image.tick_gpu_written);
			}
		}
		return false;
	}
	if (!buffer.IsInBounds(image.info.data.address, 1)) {
		return false;
	}
	const auto buf_offset = buffer.Offset(image.info.data.address);
	const auto available  = buffer.Size() - buf_offset;
	uint32_t   levels     = 0;
	uint64_t   copy_size  = 0;
	if (buffer.IsInBounds(image.info.data.address, image.info.data.size)) {
		levels    = image.info.resources.levels;
		copy_size = image.info.data.size;
	} else if (image.info.IsVolume() || image.info.resources.layers > 1) {
		// Array and volume slices are strided across the full mip chain.
		return false;
	} else {
		for (; levels < image.info.resources.levels; ++levels) {
			const auto& mip = image.info.mip_layout[levels];
			if (mip.size == 0 || mip.offset > available || mip.size > available - mip.offset) {
				break;
			}
			copy_size = std::max(copy_size, mip.offset + mip.size);
		}
	}
	if (copy_size == 0) {
		return false;
	}
	if (!m_texture_cache.CanDownload(image) ||
	    (TextureCache::UploadBinding(image) == TextureCache::BindingType::DepthTarget &&
	     copy_size != image.info.data.size)) {
		return false;
	}
	ForgetColorMetadataChecks(image.info.data.address, copy_size);
	if (raw) {
		static std::atomic<uint32_t> reported {0};
		if (reported.fetch_add(1, std::memory_order_relaxed) < 64) {
			LOGF("Raw image sync: id=%u read=0x%016" PRIx64 "+0x%" PRIx64 " image size=0x%" PRIx64
			     " %s %ux%ux%u mips=%u layers=%u copy=0x%" PRIx64 " levels=%u tiled=%d serial=%" PRIu64
			     "\n",
			     selected.index, vaddr, size, image.info.data.size,
			     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
			     image.info.extent.height, image.info.extent.depth, image.info.resources.levels,
			     image.info.resources.layers, copy_size, levels, image.info.IsTiled() ? 1 : 0,
			     image.gpu_write_serial);
		}
	}
	::Common::FlightRecorder::Note("image-into-buffer", image.info.data.address, copy_size,
	                               image.gpu_write_serial);
	m_texture_cache.DownloadImage(image, buffer, buf_offset, copy_size, levels);
	NoteUnboundWrite(image.info.data.address, copy_size);
	image.raw_sync_serial = image.gpu_write_serial;
	return true;
}

static bool ImageReadbackLogEnabled();
// KYTY_MERGE_SMALL_WRITEBACKS=1: a write-back of up to 64 KB writes only the bytes the GPU changed
// since its snapshot, so bytes the guest wrote meanwhile on the same pages are kept (PPSA15508: the
// whole-range write-back of an 80x45 tiled image overwrote ~140 guest bytes each frame).
static bool MergeSmallWriteBacks() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_MERGE_SMALL_WRITEBACKS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
// With KYTY_IMAGE_READBACK_LOG=1, small write-backs (up to 64 KB) log their first 8 bytes when
// they change, and whether the write-back overwrote bytes the guest changed after the snapshot.
static void LogSmallWriteBack(uint64_t address, const uint8_t* before, const uint8_t* data,
                              uint64_t size) {
	static std::mutex                                mutex;
	static std::unordered_map<uint64_t, uint64_t>    last;
	static uint32_t                                  value_lines = 0, clobber_lines = 0;
	std::vector<uint8_t> current(size);
	if (!LibKernel::Memory::TryReadBacking(address, current.data(), size)) {
		return;
	}
	uint64_t clobbered = 0, first = size;
	for (uint64_t i = 0; i < size; i++) {
		if (current[i] != before[i] && data[i] != current[i]) {
			clobbered++;
			first = std::min(first, i);
		}
	}
	uint64_t head = 0;
	std::memcpy(&head, data, std::min<uint64_t>(size, sizeof(head)));
	std::scoped_lock lock {mutex};
	if (auto [it, inserted] = last.try_emplace(address, head); (inserted || it->second != head) &&
	                                                          value_lines < 400) {
		it->second = head;
		value_lines++;
		float f[2] {};
		std::memcpy(f, &head, sizeof(f));
		LOGF("ImageWriteBack: value addr=0x%" PRIx64 " head=%016" PRIx64 " f=%g,%g\n", address, head,
		     static_cast<double>(f[0]), static_cast<double>(f[1]));
	}
	if (clobbered != 0 && clobber_lines < 200) {
		clobber_lines++;
		LOGF("ImageWriteBack: overwrote %" PRIu64 " guest-changed bytes addr=0x%" PRIx64
		     " size=0x%" PRIx64 " first=+0x%" PRIx64 "\n",
		     clobbered, address, size, first);
	}
}

// KYTY_SAFE_EVICTIONS=0: write evicted images back as before, without watching their pages.
static bool SafeEvictionsEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SAFE_EVICTIONS");
		return text == nullptr || *text != '0';
	}();
	return enabled;
}

void TextureCache::FinishEvictions() {
	for (auto it = m_evictions.begin(); it != m_evictions.end();) {
		const auto& eviction = *it->second;
		if (!eviction.ready.load(std::memory_order_acquire)) {
			++it;
			continue;
		}
		const auto  id    = it->first;
		const auto* image = m_slot_images.try_get(id);
		// Freed, replaced or used again since: the copy is of no use.
		if (image != nullptr && image->registered && !image->depth_id &&
		    image->info.data.address == eviction.range.address &&
		    image->info.data.size == eviction.range.size &&
		    image->tick_accessed_last == eviction.tick_accessed &&
		    image->heap_refs.load(std::memory_order_relaxed) == 0u) {
			if (image->SafeToDownload()) {
				// A guest write faults and waits for m_lock, so it lands after these bytes.
				LibKernel::Memory::WriteBacking(eviction.range.address, eviction.data.data(),
				                                eviction.range.size);
				FreeImage(id, "evict");
				Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			} else {
				// The collector frees it without a write-back.
				Common::FlightRecorder::NoteOne("evict-not-written-back", eviction.range.address,
				                                eviction.range.size);
				static uint32_t logged = 0;
				if (logged++ < 64) {
					LOGF("TextureCache: evicted image not written back, guest memory changed: "
					     "addr=0x%016" PRIx64 " size=0x%" PRIx64 " %s %ux%u cpu=%d buf=%d\n",
					     image->info.data.address, image->info.data.size,
					     vk::to_string(image->info.pixel_format).c_str(), image->info.extent.width,
					     image->info.extent.height, image->IsCpuDirty() ? 1 : 0,
					     image->IsBufferModified() ? 1 : 0);
				}
			}
		}
		m_eviction_bytes -= eviction.range.size;
		it = m_evictions.erase(it);
	}
}

bool TextureCache::DownloadImageMemory(ImageId id, std::shared_ptr<Eviction> eviction) {
	auto& image = m_slot_images[id];
	if (image.depth_id) {
		return false;
	}
	if (!image.SafeToDownload() || !CanDownload(image)) {
		return false;
	}
	const auto range = image.info.data;
	Common::FlightRecorder::Note("image-write-back", range.address, range.size,
	                             image.gpu_write_serial, 0, eviction ? 1 : 0);
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(range.size, std::max<uint64_t>(image.info.bytes_per_block, 4));
	{
		KYTY_HOST_SCOPE("copy.guest-memory");
		if (!Common::CopyPool::Run(range.size, [&](uint64_t offset, uint64_t bytes) {
			    return LibKernel::Memory::TryReadBacking(range.address + offset,
			                                             download.mapped + offset, bytes);
		    })) {
			return false;
		}
	}
	std::vector<uint8_t> before;
	if (!eviction &&
	    ((ImageReadbackLogEnabled() && range.size <= 0x10000) || MergeSmallWriteBacks())) {
		before.assign(download.mapped, download.mapped + range.size);
	}
	download.buffer->Flush(download.offset, range.size);

	DownloadImage(image, *download.buffer, download.offset, range.size,
	              image.info.resources.levels);
	Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureDownloadBytes, range.size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask = vk::AccessFlagBits::eMemoryWrite | vk::AccessFlagBits::eTransferWrite |
	                        vk::AccessFlagBits::eShaderWrite;
	barrier.dstAccessMask = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = range.size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0, nullptr,
	                                               1, &barrier, 0, nullptr);
	// With storage readback, guest accesses to its pages wait until the stored data lands.
	const bool trapped = m_readback_storage_images && !eviction;
	if (trapped) {
		{
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.push_back({range, m_scheduler.CurrentTick()});
		}
		m_page_manager.UpdatePageWatchers<true, true>(range.address, range.size);
	}
	auto touch = eviction ? GuestTouch::None() : GuestTouch::Only({range});
	m_scheduler.DeferPriorityOperation([this, download = std::move(download), range, trapped,
	                                    before   = std::move(before),
	                                    eviction = std::move(eviction)] {
		download.buffer->Invalidate(download.offset, range.size);
		if (eviction) {
			eviction->data.assign(download.mapped, download.mapped + range.size);
			eviction->ready.store(true, std::memory_order_release);
			return;
		}
		if (!before.empty() && ImageReadbackLogEnabled() && range.size <= 0x10000) {
			LogSmallWriteBack(range.address, before.data(), download.mapped, range.size);
		}
		std::vector<uint8_t> merged;
		if (!before.empty() && MergeSmallWriteBacks()) {
			merged.resize(range.size);
			if (LibKernel::Memory::TryReadBacking(range.address, merged.data(), range.size)) {
				for (uint64_t i = 0; i < range.size; i++) {
					if (download.mapped[i] != before[i]) {
						merged[i] = download.mapped[i];
					}
				}
			} else {
				merged.clear();
			}
		}
		LibKernel::Memory::WriteBacking(range.address, merged.empty() ? download.mapped : merged.data(),
		                                range.size);
		if (trapped) {
			m_page_manager.UpdatePageWatchers<false, true>(range.address, range.size);
			// Priority operations run in queue order, so this write-back is the oldest.
			std::scoped_lock write_back_lock {m_write_back_mutex};
			m_write_backs.erase(m_write_backs.begin());
		}
	}, std::move(touch));
	return true;
}

uint64_t TextureCache::WriteBackTick(uint64_t address, uint64_t size) {
	if (!m_readback_storage_images) {
		return 0;
	}
	const auto begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	uint64_t   tick  = 0;

	std::scoped_lock write_back_lock {m_write_back_mutex};
	for (const auto& write_back: m_write_backs) {
		if (write_back.range.address < end && begin < write_back.range.End()) {
			tick = std::max(tick, write_back.tick);
		}
	}
	return tick;
}

void TextureCache::InvalidateMemoryFromGPU(uint64_t address, uint64_t size, bool exact) {
	const auto       level   = PartialGpuWritesLevel();
	const bool       partial = level >= 2 || (level == 1 && exact);
	std::scoped_lock lock {m_lock};
	ForEachImageInRegion(address, size, [&](ImageId id, Image& image) {
		if (image.info.data.address != address) {
			if (image.IsBufferModified()) {
				return;
			}
			if (image.IsGpuModified()) {
				(exact ? g_partial_writes.gpu_image : g_partial_writes.shader_gpu_image)++;
				return;
			}
			if (image.depth_id || image.info.IsDepth() || image.info.samples > 1 ||
			    image.info.metadata.compression != VideoOutCompression::Uncompressed) {
				g_partial_writes.other++;
				return;
			}
			(exact ? g_partial_writes.exact : g_partial_writes.shader)++;
			static std::unordered_map<uint64_t, uint32_t> logged;
			const uint64_t key = image.info.data.address * 2u + (exact ? 1u : 0u);
			if ((logged.size() < 512u || logged.contains(key)) && ++logged[key] <= 2u) {
				LOGF("PartialGpuWrite: frame=%" PRIu64 " id=%u %s addr=0x%016" PRIx64 " size=0x%" PRIx64
				     " into image=0x%016" PRIx64 " size=0x%" PRIx64 " %s %ux%u mips=%u layers=%u "
				     "cpu=%d refresh=%d\n",
				     m_gc_tick, id.index, exact ? "copy" : "shader", address, size,
				     image.info.data.address, image.info.data.size,
				     vk::to_string(image.info.pixel_format).c_str(), image.info.extent.width,
				     image.info.extent.height, image.info.resources.levels,
				     image.info.resources.layers, image.IsCpuDirty() ? 1 : 0, partial ? 1 : 0);
			}
			if (partial) {
				image.MarkBufferModified();
			}
			return;
		}
		image.ClearGpuModified();
		image.MarkBufferModified();
	});
}

bool TextureCache::CopyToImage(uint64_t address, uint64_t source, uint64_t size) {
	std::scoped_lock lock {m_lock};
	Common::SmallVector<ImageId, 8> targets;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { targets.push_back(id); });
	if (targets.size() != 1) {
		return false;
	}
	auto&       image           = m_slot_images[targets.front()];
	const auto& info            = image.info;
	bool        source_modified = false;
	ForEachImageInRegion(source, size, [&](ImageId, Image& owner) {
		source_modified = owner.IsGpuModified();
		return source_modified;
	});
	if (image.depth_id || !image.SafeToDownload() || !CanDownload(image) || !info.IsTiled() ||
	    info.IsVolume() || info.IsDepth() || info.HasMetadata() || address < info.data.address ||
	    source_modified) {
		return false;
	}
	// Each layer holds its levels from the smallest up, and the tail levels share one block.
	const auto layers  = info.resources.layers;
	const auto stride  = info.data.size / layers;
	const auto offset  = address - info.data.address;
	const auto begin   = offset % stride;
	const auto end     = begin + size;
	uint64_t   covered = begin;
	uint32_t   first   = 0;
	uint32_t   count   = 0;
	for (uint32_t level = info.resources.levels; level-- > 0;) {
		const auto& mip     = info.mip_layout[level];
		const auto  mip_end = mip.offset + mip.size / layers;
		if (mip_end <= begin || mip.offset >= end) {
			continue;
		}
		if (mip.offset < begin) {
			return false;
		}
		covered = mip_end;
		first   = level;
		count++;
	}
	if (covered != end) {
		return false;
	}
	ImageInfo  part   = info;
	const auto extent = info.MipExtent(first);
	part.data.size    = size;
	part.extent       = {extent.width, extent.height, 1};
	part.resources    = {count, 1};
	part.pitch        = std::max(info.pitch >> first, 1u);
	part.first_tail_level -= std::min(first, info.first_tail_level);
	for (uint32_t level = 0; level < count; level++) {
		auto& mip = part.mip_layout[level] = info.mip_layout[first + level];
		mip.offset -= begin;
		mip.size /= layers;
	}
	const auto [buffer, source_offset] = m_buffer_cache.ObtainBuffer(source, size, false);
	const auto texels = m_tiler.Detile(buffer->Handle(), source_offset, part);
	auto       copies = part.BufferCopies(texels.offset);
	for (auto& copy: copies) {
		copy.imageSubresource.mipLevel += first;
		copy.imageSubresource.baseArrayLayer = static_cast<uint32_t>(offset / stride);
	}
	image.Upload(copies, texels.buffer, texels.offset, texels.size);
	return true;
}

void TextureCache::InvalidateMemory(uint64_t address, uint64_t size) {
	std::unique_lock lock {m_lock, std::defer_lock};
	{
		KYTY_HOST_SCOPE("tex.invalidate-lock");
		lock.lock();
	}
	const auto       page_begin = Common::AlignDown(address, TRACKER_PAGE_SIZE);
	const auto       page_end   = Common::AlignUp(address + size, TRACKER_PAGE_SIZE);
	Common::SmallVector<ImageId, 8> image_ids;
	ForEachImageInRegion(page_begin, page_end - page_begin,
	                     [&](ImageId id, Image&) { image_ids.push_back(id); });
	for (auto& [kept_address, kept]: m_kept_texels) {
		if (kept.source_watched && kept.source < page_end && page_begin < kept.source + kept.size) {
			ReleaseKeptSource(kept);
		}
	}
	if (image_ids.size() != 0) {
		::Common::FaultProfile::t_tags |= ::Common::FaultProfile::TagImage;
	}
	for (const auto id: image_ids) {
		auto& owner = m_slot_images[id];
		if (owner.Overlaps(address, size)) {
			// The bytes still hold what the faulting write replaces: hash them to find the layers
			// written while the image is untracked.
			if (m_track_layer_writes && !owner.IsCpuDirty() && owner.IsGpuModified() &&
			    !owner.info.IsBlock()) {
				owner.layer_hashes = HashImageLayers(owner.info);
			}
			owner.MarkCpuDirtyRange(address, size);
			UntrackImage(id);
			continue;
		}
		const auto image_begin = owner.info.data.address;
		const auto image_end   = owner.info.data.End();
		if (page_end < image_end) {
			UntrackImageHead(id);
		} else if (image_begin < page_begin) {
			UntrackImageTail(id);
		} else {
			MarkAsMaybeDirty(id, owner);
		}
	}
}

bool TextureCache::IsMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	return found != m_surface_metas.end();
}

bool TextureCache::IsMetaCleared(uint64_t address, uint32_t slice) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	return found->second.clear_mask.test(slice);
}

uint64_t TextureCache::MetaRangeSize(uint64_t address) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return 0;
	}
	const auto* owner = m_slot_images.try_get(found->second.owner);
	if (owner == nullptr || !owner->registered || owner->info.metadata.range.address != address) {
		return 0;
	}
	return owner->info.metadata.range.size;
}

bool TextureCache::ClaimMetaRange(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || size == 0) {
		return false;
	}
	auto&      meta    = found->second;
	const auto matches = [&](ImageId id) {
		const auto* image = m_slot_images.try_get(id);
		return image != nullptr && image->registered &&
		       image->info.metadata.kind == ImageMetadataKind::Htile &&
		       image->info.metadata.range.address == address &&
		       image->info.metadata.range.size == size;
	};
	if (meta.owner && matches(meta.owner)) {
		return true;
	}
	for (auto it = meta.users.rbegin(); it != meta.users.rend(); ++it) {
		if (matches(*it)) {
			static std::atomic_uint logged = 0;
			if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
				LOGF("TextureCache: HTile 0x%010" PRIx64 " clear goes to depth image %u (owner %u)\n",
				     address, static_cast<uint32_t>(it->index), static_cast<uint32_t>(meta.owner.index));
			}
			meta.owner = *it;
			NoteMetaChange();
			return true;
		}
	}
	return false;
}

ImageId TextureCache::HtileDepthImage(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || size == 0) {
		return {};
	}
	const auto matches = [&](ImageId id) {
		const auto* image = m_slot_images.try_get(id);
		return image != nullptr && image->registered && image->info.IsDepth() &&
		       image->info.metadata.kind == ImageMetadataKind::Htile &&
		       image->info.metadata.range.address == address &&
		       image->info.metadata.range.size == size;
	};
	if (found->second.owner && matches(found->second.owner)) {
		return found->second.owner;
	}
	for (auto it = found->second.users.rbegin(); it != found->second.users.rend(); ++it) {
		if (matches(*it)) {
			return *it;
		}
	}
	return {};
}

void TextureCache::ReleaseMeta(ImageId id, uint64_t address) {
	const auto found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return;
	}
	NoteMetaChange();
	auto& meta = found->second;
	std::erase(meta.users, id);
	if (meta.owner != id) {
		return;
	}
	// Hand the clear state to another live user of the range; only the last user drops it.
	for (auto it = meta.users.rbegin(); it != meta.users.rend(); ++it) {
		const auto* image = m_slot_images.try_get(*it);
		if (image != nullptr && image->info.metadata.kind == ImageMetadataKind::Htile &&
		    image->info.metadata.range.address == address) {
			meta.owner = *it;
			return;
		}
	}
	m_surface_metas.erase(found);
}

bool TextureCache::ClearMeta(uint64_t address) {
	std::scoped_lock lock {m_lock};
	m_meta_copies.erase(address);
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end()) {
		return false;
	}
	found->second.clear_mask.set();
	return true;
}

bool TextureCache::ClearMetaSlices(uint64_t address, uint64_t size, bool is_clear) {
	std::scoped_lock lock {m_lock};
	if (size == 0) {
		return false;
	}
	if (is_clear) {
		m_meta_copies.erase(address);
	}
	// The HTile range that starts at or before the address.
	auto layout = m_htile_layouts.upper_bound(address);
	if (layout == m_htile_layouts.begin()) {
		return false;
	}
	--layout;
	const uint64_t base       = layout->first;
	const uint64_t slice_size = layout->second.slice_size;
	if (slice_size == 0 || address + size > base + layout->second.size) {
		return false;
	}
	// HTile keeps the slices of an array one after another, each the same size.
	const uint64_t offset = address - base;
	if (offset % slice_size != 0 || size % slice_size != 0) {
		return false;
	}
	const uint64_t first = offset / slice_size;
	const uint64_t count = size / slice_size;
	if (first + count > layout->second.pending_clears.size()) {
		return false;
	}
	const auto meta = m_surface_metas.find(base);
	auto&      mask = meta != m_surface_metas.end() ? meta->second.clear_mask
	                                                : layout->second.pending_clears;
	for (uint64_t slice = first; slice < first + count; slice++) {
		mask.set(slice, is_clear);
	}
	return true;
}

bool TextureCache::NoteMetaCopy(uint64_t source, uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(source);
	if (found == m_surface_metas.end() || size == 0 || source == address) {
		return false;
	}
	const auto* image = m_slot_images.try_get(found->second.owner);
	if (image == nullptr || !image->registered || !image->info.IsDepth() ||
	    image->info.metadata.kind != ImageMetadataKind::Htile ||
	    image->info.metadata.range.address != source || image->info.metadata.range.size != size) {
		return false;
	}
	// A clear sets the flags of every possible slice, and draws only reset those of real layers.
	for (uint32_t slice = 0; slice < image->info.resources.layers; slice++) {
		if (slice >= found->second.clear_mask.size() || found->second.clear_mask.test(slice)) {
			return false;
		}
	}
	if (m_meta_copies.size() >= 256) {
		std::erase_if(m_meta_copies,
		              [&](const auto& entry) { return m_gc_tick - entry.second.tick > 1; });
	}
	m_meta_fills.erase(address);
	m_meta_copies[address] = {size, m_gc_tick};
	NoteMetaChange();
	return true;
}

void TextureCache::NoteMetaFill(uint64_t address, uint64_t size, uint32_t value) {
	std::scoped_lock lock {m_lock};
	m_meta_copies.erase(address);
	// ZMASK, the low four bits of an HTile word, is 0 for a cleared tile.
	if ((value & 0xfu) != 0 || size == 0) {
		m_meta_fills.erase(address);
		return;
	}
	if (m_meta_fills.size() >= 1024) {
		std::erase_if(m_meta_fills,
		              [&](const auto& entry) { return m_gc_tick - entry.second.tick > 1; });
	}
	m_meta_fills[address] = {size, m_gc_tick};
	NoteMetaChange();
}

void TextureCache::NoteTileClears(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	if (m_tile_clears.size() >= 256) {
		std::erase_if(m_tile_clears,
		              [&](const auto& entry) { return m_gc_tick - entry.second.tick > 1; });
	}
	m_tile_clears[address] = {size, m_gc_tick};
}

bool TextureCache::TakeTileClears(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_tile_clears.find(address);
	if (found == m_tile_clears.end()) {
		return false;
	}
	const auto clear = found->second;
	m_tile_clears.erase(found);
	return clear.size == size && m_gc_tick - clear.tick <= 1;
}

std::pair<ImageId, uint32_t> TextureCache::HtileSliceImage(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	auto             meta = m_surface_metas.upper_bound(address);
	if (meta == m_surface_metas.begin() || size == 0) {
		return {};
	}
	--meta;
	const uint64_t offset = address - meta->first;
	const auto*    image  = m_slot_images.try_get(meta->second.owner);
	uint32_t       slice  = 0;
	if (image == nullptr || !image->registered || image->depth_id || !image->info.IsDepth() ||
	    image->info.samples != 1 || image->info.metadata.kind != ImageMetadataKind::Htile ||
	    image->info.metadata.range.address != meta->first || !image->IsGpuModified() ||
	    image->IsCpuDirty() || image->IsBufferModified() || image->backing.image == nullptr ||
	    !TileGetHtileSliceSize(image->info.extent.width, image->info.extent.height, slice) ||
	    slice != size || offset % size != 0 ||
	    offset / size + image->metadata_layer >= image->info.resources.layers) {
		return {};
	}
	return {meta->second.owner, static_cast<uint32_t>(offset / size) + image->metadata_layer};
}

bool TextureCache::TouchMeta(uint64_t address, uint32_t slice, bool is_clear) {
	std::scoped_lock lock {m_lock};
	const auto       found = m_surface_metas.find(address);
	if (found == m_surface_metas.end() || slice >= found->second.clear_mask.size()) {
		return false;
	}
	found->second.clear_mask.set(slice, is_clear);
	return true;
}

bool TextureCache::IsRegionRegistered(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

bool TextureCache::HasGpuImageInRegion(uint64_t address, uint64_t size, bool* any_image) {
	std::scoped_lock lock {m_lock};
	bool             newer = false;
	*any_image             = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image& image) {
		*any_image = true;
		// A stencil plane's state is kept by its depth image.
		newer = image.IsGpuModified() || image.depth_id;
		return newer;
	});
	return newer;
}

bool TextureCache::HoldsRange(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	const auto       starts_inside = [&](const auto& map) {
		const auto found = map.lower_bound(address);
		return found != map.end() && found->first < address + size;
	};
	if (starts_inside(m_surface_metas) || starts_inside(m_htile_layouts) ||
	    starts_inside(m_meta_fills) || starts_inside(m_meta_copies)) {
		return true;
	}
	for (const auto& [kept_address, kept]: m_kept_texels) {
		if (kept.source_watched && kept.source < address + size && address < kept.source + kept.size) {
			return true;
		}
	}
	bool registered = false;
	ForEachImageInRegion(address, size, [&](ImageId, Image&) {
		registered = true;
		return true;
	});
	return registered;
}

bool TextureCache::UnmapMemory(uint64_t address, uint64_t size) {
	std::scoped_lock lock {m_lock};
	bool             written_back = false;
	NoteMetaChange();
	for (auto& [kept_address, kept]: m_kept_texels) {
		if (kept.source_watched && kept.source < address + size && address < kept.source + kept.size) {
			ReleaseKeptSource(kept);
		}
	}
	m_surface_metas.erase(m_surface_metas.lower_bound(address),
	                      m_surface_metas.lower_bound(address + size));
	m_htile_layouts.erase(m_htile_layouts.lower_bound(address),
	                      m_htile_layouts.lower_bound(address + size));
	m_meta_fills.erase(m_meta_fills.lower_bound(address),
	                   m_meta_fills.lower_bound(address + size));
	m_meta_copies.erase(m_meta_copies.lower_bound(address),
	                    m_meta_copies.lower_bound(address + size));
	Common::SmallVector<ImageId, 16> deleted_images;
	ForEachImageInRegion(address, size, [&](ImageId id, Image&) { deleted_images.push_back(id); });
	for (const auto id: deleted_images) {
		auto owner = m_slot_images.try_get(id);
		if (owner == nullptr) {
			continue;
		}
		// Unmapping a virtual range keeps its physical pages: a guest can fill pages through one
		// mapping, then map them at another address (PPSA31246 streams textures this way). Write
		// GPU-written data back before its mapping goes away.
		if (owner->registered && !owner->depth_id && owner->SafeToDownload() &&
		    DownloadImageMemory(id)) {
			written_back = true;
			static std::atomic<uint32_t> logged {0};
			if (logged.fetch_add(1, std::memory_order_relaxed) < 64) {
				LOGF("TextureCache: unmap writes back GPU image addr=0x%016" PRIx64
				     " size=0x%" PRIx64 " format=%u %ux%u\n",
				     owner->info.data.address, owner->info.data.size,
				     static_cast<uint32_t>(owner->info.pixel_format), owner->info.extent.width,
				     owner->info.extent.height);
			}
		}
		FreeImage(id, "unmap");
	}
	return written_back;
}

// True when images accessed after owner and written by the GPU cover owner's guest range: the game
// carved the same memory into new targets, so owner's contents are stale.
bool TextureCache::IsSuperseded(const Image& owner) {
	const auto begin = owner.info.data.address;
	const auto end   = owner.info.data.End();
	std::vector<std::pair<uint64_t, uint64_t>> covers;
	ForEachImageInRegion(begin, owner.info.data.size, [&](ImageId, Image& other) {
		if (&other == &owner || !other.registered || !other.IsGpuModified() ||
		    other.tick_accessed_last <= owner.tick_accessed_last) {
			return;
		}
		covers.emplace_back(std::max(begin, other.info.data.address),
		                    std::min(end, other.info.data.End()));
	});
	std::ranges::sort(covers);
	uint64_t reached = begin;
	for (const auto& [from, to]: covers) {
		if (from > reached) return false;
		reached = std::max(reached, to);
	}
	return reached >= end;
}

// KYTY_LATE_GC: free nothing while there is room, then the least recently used images until enough
// memory is on its way back. The driver's figure only drops once the GPU is done with an image, so
// images already freed or being written back count as gone.
// KYTY_GRADUAL_GC=1: while memory is only a little short, a frame frees less.
void TextureCache::CollectLate(uint64_t tick, const GcLevels& levels) {
	static const bool gradual = SwitchOn("KYTY_GRADUAL_GC");
	struct Stats {
		std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
		uint64_t frames = 0, pressured = 0, critical = 0, short_of = 0, freed = 0, freed_bytes = 0,
		         written_back = 0, superseded = 0, peak = 0, gentle = 0;
	};
	static Stats stats; // Under m_lock.
	const auto   underway = m_pending_free_bytes + m_eviction_bytes;
	const auto   used     = levels.used - std::min(levels.used, underway);
	const bool   critical = used >= levels.critical;
	stats.frames++;
	stats.peak = std::max(stats.peak, levels.used);
	if (used >= levels.pressure) {
		stats.pressured++;
		stats.critical += critical ? 1u : 0u;
		// A little below the level, so that not every frame collects.
		constexpr uint64_t Margin = uint64_t {128} << 20u;
		const uint64_t     wanted = used - (levels.pressure - Margin);
		// Images in use keep out of reach: recreating one every frame costs more than it frees.
		uint64_t idle = critical ? 8 : 16;
		if (Config::ImageGcIdleTicks() != 0u) {
			idle = std::min<uint64_t>(idle, Config::ImageGcIdleTicks());
		}
		uint64_t gained = 0;
		// Each image can cost a write-back, so one frame does not take them all.
		// Halfway to the critical level, small amounts were not enough.
		const bool gentle = gradual && !critical &&
		                    used < levels.pressure +
		                               (levels.critical - std::min(levels.critical, levels.pressure)) / 2;
		stats.gentle += gentle ? 1u : 0u;
		constexpr uint64_t   GentleFrees      = uint64_t {32} << 20u;
		constexpr uint64_t   GentleWriteBacks = uint64_t {8} << 20u;
		uint64_t             written          = 0;
		size_t               deletions = critical ? 256 : gentle ? 16 : 64;
		std::vector<ImageId> candidates;
		m_lru_cache.ForEachItemBelow(tick - std::min<uint64_t>(2, tick),
		                             [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0 || gained >= wanted || (gentle && gained >= GentleFrees)) {
				break;
			}
			auto* owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id || m_evictions.contains(id)) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			const auto  bytes = owner->AccountedSize();
			const char* why   = "gc-pressure";
			if (Config::ImageGcIdleTicks() != 0u && IsSuperseded(*owner)) {
				// Its guest memory now belongs to the newer images: nothing to write back.
				why = "gc-superseded";
				++m_superseded_frees;
				stats.superseded++;
			} else if (tick - owner->tick_accessed_last < idle) {
				continue;
			} else if (owner->SafeToDownload()) {
				if (owner->info.HasStencil()) {
					continue;
				}
				if (SafeEvictionsEnabled()) {
					constexpr uint64_t MaxEvictionBytes = uint64_t {512} << 20u;
					if (m_eviction_bytes != 0 &&
					    m_eviction_bytes + owner->info.data.size > MaxEvictionBytes) {
						continue;
					}
					// One of any size, so that a large image goes too.
					if (gentle && written != 0 &&
					    written + owner->info.data.size > GentleWriteBacks) {
						continue;
					}
					auto eviction           = std::make_shared<Eviction>();
					eviction->range         = owner->info.data;
					eviction->tick_accessed = owner->tick_accessed_last;
					if (DownloadImageMemory(id, eviction)) {
						// FinishEvictions frees it when the copy is there.
						written += eviction->range.size;
						m_eviction_bytes += eviction->range.size;
						m_evictions.emplace(id, std::move(eviction));
						--deletions;
						gained += bytes;
						stats.written_back++;
						continue;
					}
					if (Config::ImageGcIdleTicks() == 0u) {
						continue; // Only titles with an idle limit give up contents.
					}
				} else if (!DownloadImageMemory(id)) {
					continue;
				}
			}
			--deletions;
			gained += bytes;
			stats.freed++;
			stats.freed_bytes += bytes;
			FreeImage(id, why);
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
		}
		stats.short_of += gained < wanted ? 1u : 0u;
	}
	const auto now     = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - stats.last).count();
	if (seconds < 5.0 || !ImageChurn::Enabled()) {
		return;
	}
	LOGF("LateGc: budget %" PRIu64 " MiB, used %" PRIu64 " (peak %" PRIu64 ", block space %" PRIu64
	     "), frees from %" PRIu64 ", hard from %" PRIu64 ", on its way %" PRIu64 " MiB | frames %" PRIu64
	     ": pressure %" PRIu64 " (gentle %" PRIu64 "), hard %" PRIu64 ", not enough %" PRIu64
	     " | freed %.1f/s %.1f MiB/s (superseded %.1f/s), written back first %.1f/s\n",
	     levels.budget >> 20u, levels.used >> 20u, stats.peak >> 20u, levels.slack >> 20u,
	     levels.pressure >> 20u, levels.critical >> 20u, underway >> 20u, stats.frames, stats.pressured,
	     stats.gentle, stats.critical, stats.short_of, static_cast<double>(stats.freed) / seconds,
	     static_cast<double>(stats.freed_bytes) / 1048576.0 / seconds,
	     static_cast<double>(stats.superseded) / seconds,
	     static_cast<double>(stats.written_back) / seconds);
	stats = Stats {};
}

void TextureCache::RunGarbageCollector() {
	std::scoped_lock lock {m_lock};
	const uint64_t   tick = m_gc_tick++;
	{
		KYTY_HOST_SCOPE("gc.finish-write-backs");
		FinishEvictions();
	}
	m_graphics.UpdateMemoryRoom();
	if (!m_kept_texels.empty()) {
		CollectKeptTexels();
	}
	if (const auto frames = TextureTrace::g_frames.load(std::memory_order_relaxed); frames != 0) {
		TraceImageStatistics(tick);
		TextureTrace::g_frames.store(frames - 1, std::memory_order_relaxed);
		LOGF("TextureTrace ===== end of frame %" PRIu64 " (%u left) =====\n", tick, frames - 1);
	}
	if (const auto pending = TextureTrace::g_pending.exchange(0, std::memory_order_relaxed);
	    pending != 0) {
		TextureTrace::g_frames.store(pending, std::memory_order_relaxed);
		LOGF("TextureTrace ===== start of frame %" PRIu64 " =====\n", tick + 1);
	}
	const bool late = Config::LateGcEnabled() && m_graphics.CanReportMemoryUsage();
	GcLevels   levels;
	if (late) {
		levels               = m_graphics.GetGcLevels();
		m_trigger_gc_memory  = levels.pressure;
		m_pressure_gc_memory = levels.pressure;
		m_critical_gc_memory = levels.critical;
	} else if (Config::LiveBudgetEnabled() && m_graphics.CanReportMemoryUsage()) {
		// The driver budget shrinks when other programs take video memory, and single requests can
		// be gigabytes (TLOU Part II): collect hard early enough to leave room for the largest one.
		constexpr int64_t GiB    = 1024ll * 1024 * 1024;
		const auto        budget = static_cast<int64_t>(
            std::min<uint64_t>(m_graphics.GetTotalMemoryBudget(), INT64_MAX));
		const auto reserve = std::max<int64_t>(
		    static_cast<int64_t>(std::min<uint64_t>(GraphicContext::LargestRequest(), 4ull << 30u)) * 5 / 4,
		    GiB + GiB / 2);
		const auto threshold = std::min<int64_t>(budget, 8 * GiB);
		const auto critical  = static_cast<uint64_t>(std::max<int64_t>(
            std::min(budget - 2 * threshold / 10, budget - reserve), 3 * GiB));
		const auto pressure  = static_cast<uint64_t>(std::max<int64_t>(
            std::min<int64_t>(std::min(budget - 6 * threshold / 10, budget - GiB),
                              static_cast<int64_t>(critical) - GiB),
            GiB + GiB / 2));
		const auto trigger   = std::min<uint64_t>(
            static_cast<uint64_t>(std::max<int64_t>((budget - threshold) / 2, 0)), pressure);
		const auto moved = [](uint64_t a, uint64_t b) { return (a > b ? a - b : b - a) >= (uint64_t {256} << 20u); };
		if (moved(critical, m_critical_gc_memory) || moved(pressure, m_pressure_gc_memory)) {
			LOGF("GcBudget: budget %" PRId64 " MiB, room kept %" PRId64 " MiB: image gc %" PRIu64 "/%" PRIu64
			     "/%" PRIu64 " MiB\n",
			     budget >> 20, reserve >> 20, trigger >> 20u, pressure >> 20u, critical >> 20u);
		}
		m_trigger_gc_memory  = trigger;
		m_pressure_gc_memory = pressure;
		m_critical_gc_memory = critical;
	}
	if (m_graphics.CanReportMemoryUsage()) {
		const auto used     = m_graphics.GetDeviceMemoryUsage();
		m_total_used_memory = used - std::min<uint64_t>(used, m_graphics.GetPooledImageBytes());
	}
	// KYTY_MEM_LOG=1: every 120 collections, device memory use, the GC thresholds, and the cached
	// images (all, and those pinned by resident image heaps, which the collector never frees).
	static const bool mem_log = [] {
		const char* text = std::getenv("KYTY_MEM_LOG");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	if (mem_log && tick % 120u == 0u) {
		uint64_t images = 0, image_bytes = 0, pinned = 0, pinned_bytes = 0;
		// Groups by format and size: count, guest bytes, and how many went unused 160 ticks.
		struct Group {
			uint64_t count = 0, bytes = 0, idle = 0;
		};
		std::map<std::tuple<int, uint32_t, uint32_t, uint32_t>, Group> groups;
		std::vector<std::pair<uint64_t, uint64_t>>                     ranges;
		m_lru_cache.ForEachItemBelow(UINT64_MAX, [&](ImageId id) {
			const auto* image = m_slot_images.try_get(id);
			if (image == nullptr) return;
			++images;
			image_bytes += image->info.data.size;
			ranges.emplace_back(image->info.data.address, image->info.data.End());
			auto& group = groups[{static_cast<int>(image->info.pixel_format), image->info.extent.width,
			                      image->info.extent.height, image->info.resources.levels}];
			++group.count;
			group.bytes += image->info.data.size;
			if (image->heap_refs.load(std::memory_order_relaxed) != 0u) {
				++pinned;
				pinned_bytes += image->info.data.size;
			}
		});
		LOGF("MemLog: tick %" PRIu64 " used %" PRIu64 " MiB (gc %" PRIu64 "/%" PRIu64 "/%" PRIu64
		     " MiB), images %" PRIu64 " (%" PRIu64 " MiB guest), heap-pinned %" PRIu64 " (%" PRIu64
		     " MiB)\n",
		     tick, m_total_used_memory >> 20u, m_trigger_gc_memory >> 20u,
		     m_pressure_gc_memory >> 20u, m_critical_gc_memory >> 20u, images, image_bytes >> 20u,
		     pinned, pinned_bytes >> 20u);
		LOGF("MemLog:   superseded images freed: %" PRIu64 "\n", m_superseded_frees);
		{
			// How long ago images were last accessed, in ticks.
			std::array<uint64_t, 6> idle_counts {};
			m_lru_cache.ForEachItemBelow(UINT64_MAX, [&](ImageId id) {
				const auto* image = m_slot_images.try_get(id);
				if (image == nullptr) return;
				const auto idle = tick - std::min(tick, image->tick_accessed_last);
				idle_counts[idle < 2 ? 0 : idle < 4 ? 1 : idle < 8 ? 2 : idle < 16 ? 3 : idle < 160 ? 4 : 5]++;
			});
			LOGF("MemLog:   last access <2: %" PRIu64 ", 2-3: %" PRIu64 ", 4-7: %" PRIu64
			     ", 8-15: %" PRIu64 ", 16-159: %" PRIu64 ", 160+: %" PRIu64 " ticks ago\n",
			     idle_counts[0], idle_counts[1], idle_counts[2], idle_counts[3], idle_counts[4],
			     idle_counts[5]);
		}
		{
			// Guest memory the images cover once, and images that start where another does
			// (several host images aliasing one guest allocation).
			std::ranges::sort(ranges);
			uint64_t unique = 0, end = 0, shared = 0, run = 0, max_run = 0;
			for (size_t i = 0; i < ranges.size(); ++i) {
				const auto [begin, stop] = ranges[i];
				unique += stop > std::max(begin, end) ? stop - std::max(begin, end) : 0u;
				end = std::max(end, stop);
				const bool same = i != 0 && ranges[i - 1].first == begin;
				run             = same ? run + 1 : 1;
				shared += same ? (run == 2 ? 2 : 1) : 0;
				max_run = std::max(max_run, run);
			}
			LOGF("MemLog:   guest coverage %" PRIu64 " MiB; %" PRIu64
			     " images share a start address (up to %" PRIu64 " at one)\n",
			     unique >> 20u, shared, max_run);
			const auto largest = std::ranges::max_element(
			    ranges, {}, [](const auto& range) { return range.second - range.first; });
			if (largest != ranges.end()) {
				LOGF("MemLog:   largest image 0x%010" PRIx64 " %" PRIu64 " MiB guest\n",
				     static_cast<uint64_t>(largest->first),
				     static_cast<uint64_t>(largest->second - largest->first) >> 20u);
			}
		}
		if (tick > 160u) {
			m_lru_cache.ForEachItemBelow(tick - 160u, [&](ImageId id) {
				const auto* image = m_slot_images.try_get(id);
				if (image == nullptr) return;
				++groups[{static_cast<int>(image->info.pixel_format), image->info.extent.width,
				          image->info.extent.height, image->info.resources.levels}].idle;
			});
		}
		std::vector<std::pair<std::tuple<int, uint32_t, uint32_t, uint32_t>, Group>> top(groups.begin(),
		                                                                                groups.end());
		std::ranges::sort(top, [](const auto& a, const auto& b) { return a.second.bytes > b.second.bytes; });
		for (size_t i = 0; i < std::min<size_t>(top.size(), 6u); ++i) {
			const auto& [shape, group] = top[i];
			LOGF("MemLog:   images format=%d %ux%u mips=%u: %" PRIu64 " (%" PRIu64
			     " MiB), %" PRIu64 " idle 160+ ticks\n",
			     std::get<0>(shape), std::get<1>(shape), std::get<2>(shape), std::get<3>(shape),
			     group.count, group.bytes >> 20u, group.idle);
		}
		m_graphics.LogMemoryBudget();
	}
	if (late) {
		CollectLate(tick, levels);
		return;
	}
	if (m_total_used_memory < m_trigger_gc_memory) {
		return;
	}
	const auto collect = [&](bool allow_aggressive) {
		bool     pressured  = m_total_used_memory >= m_pressure_gc_memory;
		bool     aggressive = allow_aggressive && m_total_used_memory >= m_critical_gc_memory;
		uint64_t age        = 16;
		size_t   deletions  = 10;
		if (aggressive) {
			age       = 160;
			deletions = 40;
		} else if (pressured) {
			age       = 80;
			deletions = 20;
		}
		// Titles that move render targets through new memory every frame leave each old copy
		// idle for good; under pressure a per-title idle limit frees them sooner.
		uint64_t   idle_limit = 0;
		const bool supersede  = Config::ImageGcIdleTicks() != 0u && (pressured || aggressive);
		if (supersede) {
			idle_limit = std::min<uint64_t>(age, Config::ImageGcIdleTicks());
			// Images two ticks idle are candidates, but only those that newer GPU-written images
			// cover whole (superseded) are freed before idle_limit.
			age       = 2;
			deletions = std::max<size_t>(deletions, 256);
		}
		age = std::min(age, tick);
		std::vector<ImageId> candidates;
		// Deleting depth recursively deletes its stencil association, so finish LRU traversal
		// first.
		m_lru_cache.ForEachItemBelow(tick - age, [&](ImageId id) { candidates.push_back(id); });
		for (const auto id: candidates) {
			if (deletions == 0) {
				break;
			}
			auto owner = m_slot_images.try_get(id);
			if (owner == nullptr || !owner->registered || owner->depth_id) {
				continue;
			}
			if (owner->heap_refs.load(std::memory_order_relaxed) != 0u) {
				// Resident heaps sample it without touching it.
				TouchImage(*owner);
				continue;
			}
			if (supersede) {
				if (IsSuperseded(*owner)) {
					// Its guest memory now belongs to the newer images: nothing to write back.
					--deletions;
					FreeImage(id, "gc-superseded");
					Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
					++m_superseded_frees;
					continue;
				}
				if (tick - owner->tick_accessed_last < idle_limit) {
					continue;
				}
				// The copy lands frames later, and by then the guest may have put other data
				// there (Jedi: Survivor: a colour LUT over a pointer array, surv4). Keep the
				// image until then.
				if (SafeEvictionsEnabled() && owner->SafeToDownload() &&
				    !owner->info.HasStencil()) {
					constexpr uint64_t MaxEvictionBytes = uint64_t {512} << 20u;
					if (m_evictions.contains(id) ||
					    (m_eviction_bytes != 0 &&
					     m_eviction_bytes + owner->info.data.size > MaxEvictionBytes)) {
						continue;
					}
					auto eviction           = std::make_shared<Eviction>();
					eviction->range         = owner->info.data;
					eviction->tick_accessed = owner->tick_accessed_last;
					if (DownloadImageMemory(id, eviction)) {
						m_eviction_bytes += eviction->range.size;
						m_evictions.emplace(id, std::move(eviction));
						--deletions;
					} else {
						--deletions;
						FreeImage(id, "gc");
						Common::DebugCounters::Add(
						    Common::DebugCounters::Counter::TextureEvictions);
					}
					continue;
				}
			}
			if (owner->SafeToDownload() &&
			    (!pressured || owner->info.HasStencil() || !DownloadImageMemory(id))) {
				continue;
			}
			--deletions;
			FreeImage(id, "gc-pressure");
			Common::DebugCounters::Add(Common::DebugCounters::Counter::TextureEvictions);
			if (m_total_used_memory < m_critical_gc_memory && aggressive) {
				deletions >>= 2;
				aggressive = false;
			}
			if (m_total_used_memory < m_pressure_gc_memory && pressured) {
				deletions >>= 1;
				pressured = false;
			}
		}
	};
	collect(false);
	if (m_total_used_memory >= m_critical_gc_memory) {
		collect(true);
	}
}

void TextureCache::ProcessDownloadImages() {
	if (!m_readback_linear_images && !m_readback_tiled_images) {
		return;
	}
	(void)DownloadQueuedImages();
}

bool TextureCache::WriteBackImages() {
	return m_readback_storage_images && DownloadQueuedImages();
}

// KYTY_IMAGE_READBACK_LOG=1: log each image written back to guest memory the first time (address,
// format, extent, tiling, size), then every 10 s the images written back most, in bytes per
// second. KYTY_LINEAR_READBACK_MAX=<bytes>: write back only linear images up to that size.
static bool ImageReadbackLogEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_IMAGE_READBACK_LOG");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
static uint64_t LinearReadbackMax() {
	static const uint64_t max = [] {
		const char* text = std::getenv("KYTY_LINEAR_READBACK_MAX");
		return text == nullptr ? uint64_t {0} : static_cast<uint64_t>(std::strtoull(text, nullptr, 10));
	}();
	return max;
}
static void LogImageReadback(const Image& image) {
	struct Entry {
		std::string text;
		uint64_t    count = 0, bytes = 0;
	};
	static std::map<std::tuple<uint64_t, int, uint32_t, uint32_t>, Entry> seen;
	static auto start = std::chrono::steady_clock::now();
	const auto& info  = image.info;
	auto [it, inserted] = seen.try_emplace(
	    std::make_tuple(info.data.address, static_cast<int>(info.pixel_format), info.extent.width,
	                    info.extent.height));
	if (inserted) {
		it->second.text = fmt::format("addr=0x{:x} size=0x{:x} {} {}x{}x{} layers={} mips={} {} rt={}",
		                              info.data.address, info.data.size,
		                              vk::to_string(info.pixel_format), info.extent.width,
		                              info.extent.height, info.extent.depth, info.resources.layers,
		                              info.resources.levels, info.IsTiled() ? "tiled" : "linear",
		                              image.usage.render_target ? 1 : 0);
		if (seen.size() <= 500) LOGF("ImageReadback: new %s\n", it->second.text.c_str());
	}
	it->second.count++;
	it->second.bytes += info.data.size;
	const auto now = std::chrono::steady_clock::now();
	if (now - start < std::chrono::seconds(10)) return;
	const double secs = std::chrono::duration<double>(now - start).count();
	std::vector<const Entry*> top;
	for (const auto& [key, entry]: seen) {
		if (entry.count != 0) top.push_back(&entry);
	}
	std::ranges::sort(top, [](const Entry* a, const Entry* b) { return a->bytes > b->bytes; });
	for (size_t i = 0; i < top.size() && i < 15; i++) {
		LOGF("ImageReadback: top %.1f/s %.0f KB/s %s\n", static_cast<double>(top[i]->count) / secs,
		     static_cast<double>(top[i]->bytes) / secs / 1024.0, top[i]->text.c_str());
	}
	for (auto& [key, entry]: seen) {
		entry.count = 0;
		entry.bytes = 0;
	}
	start = now;
}

bool TextureCache::DownloadQueuedImages() {
	std::scoped_lock lock {m_lock};
	bool             downloaded = false;
	for (const auto id: m_download_images) {
		auto& image = m_slot_images[id];
		if (!image.IsGpuModified()) continue;
		if (LinearReadbackMax() != 0 && !image.info.IsTiled() &&
		    image.info.data.size > LinearReadbackMax()) {
			continue;
		}
		const bool done = DownloadImageMemory(id);
		if (done && ImageReadbackLogEnabled()) LogImageReadback(image);
		downloaded |= done;
	}
	m_download_images.clear();
	return downloaded;
}

// KYTY_CAPTURE_MIPS_2D=<width>x<height>:<format>[,...], with KYTY_CAPTURE_MIPS=1: in an F9 trace,
// every level and layer of each 2D image of that size and Vulkan format (e.g. 512x512:Bc4UnormBlock),
// as the host holds it, to check detiling of textures that are not cubes.
[[nodiscard]] static bool CaptureMips2DWanted(const Image& image) {
	static const std::string wanted = [] {
		const char* text = std::getenv("KYTY_CAPTURE_MIPS_2D");
		return std::string(text != nullptr ? text : "");
	}();
	if (wanted.empty() || image.info.IsDepth() || image.backing.image == nullptr ||
	    image.backing.image_type != vk::ImageType::e2D || image.backing.samples != 1) {
		return false;
	}
	const auto key = fmt::format("{}x{}:{}", image.backing.extent.width,
	                             image.backing.extent.height, vk::to_string(image.backing.format));
	size_t start = 0;
	while (start <= wanted.size()) {
		const auto end = std::min(wanted.find(',', start), wanted.size());
		if (wanted.compare(start, end - start, key) == 0) {
			return true;
		}
		start = end + 1;
	}
	return false;
}

// KYTY_CAPTURE_TEX=<hex address>[,...]: a trace also writes these block-compressed textures as the
// host image holds them (every level), and logs how much of the guest's copy is zero, to tell a
// texture uploaded before its data arrived from bad shader constants.
[[nodiscard]] static bool CaptureTextureWanted(uint64_t address) {
	static const std::vector<uint64_t> wanted = [] {
		std::vector<uint64_t> list;
		if (const char* text = std::getenv("KYTY_CAPTURE_TEX"); text != nullptr) {
			for (const char* cursor = text; *cursor != '\0';) {
				char*      end   = nullptr;
				const auto value = std::strtoull(cursor, &end, 16);
				if (end == cursor) {
					break;
				}
				list.push_back(value);
				cursor = *end == ',' ? end + 1 : end;
			}
		}
		return list;
	}();
	return std::ranges::find(wanted, address) != wanted.end();
}

static void TraceGuestTexture(uint64_t frame, uint32_t id, const Image& image) {
	const auto           address = image.info.data.address;
	const auto           size    = image.info.data.size;
	std::vector<uint8_t> bytes(static_cast<size_t>(size));
	const bool read = Libs::LibKernel::Memory::CopySparseMemory(address, bytes.data(), size);
	const auto zero = std::ranges::count(bytes, uint8_t {0});
	LOGF("CaptureTex: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s size=0x%" PRIx64
	     " read=%d zero=%" PRIu64 "%% guest=%016" PRIx64 " cpu_dirty=%d buffer=%d gpu=%d\n",
	     frame, id, address, vk::to_string(image.info.pixel_format).c_str(), size, read ? 1 : 0,
	     size != 0 ? static_cast<uint64_t>(zero) * 100u / size : 0,
	     static_cast<uint64_t>(XXH3_64bits(bytes.data(), bytes.size())), image.IsCpuDirty() ? 1 : 0,
	     image.IsBufferModified() ? 1 : 0, image.IsGpuModified() ? 1 : 0);
}

bool TextureCache::TraceSnapshotImage(ImageId id, uint64_t frame, const std::string& label,
                                      bool per_work) {
	static const bool mips_dump = [] {
		const char* text = std::getenv("KYTY_CAPTURE_MIPS");
		return text != nullptr && text[0] == '1';
	}();
	const auto* found = m_slot_images.try_get(id);
	if (found == nullptr || (!found->registered && !mips_dump)) {
		return true;
	}
	auto&       image   = m_slot_images[id];
	const auto& backing = image.backing;
	const bool  depth   = image.info.IsDepth();
	const bool  capture = TraceCapture::Enabled();
	static const bool mips_mode = [] {
		const char* text = std::getenv("KYTY_CAPTURE_MIPS");
		return text != nullptr && text[0] == '1';
	}();
	if (capture && mips_mode) {
		if (!per_work && !depth && !image.depth_id &&
		    backing.image_type == vk::ImageType::e2D &&
		    ((backing.layers >= 6 && backing.layers % 6 == 0) || CaptureMips2DWanted(image)) &&
		    backing.samples == 1 && backing.image != nullptr) {
			return TraceSnapshotBlockMips(id, frame, label);
		}
		return true;
	}
	if (capture && !per_work && image.info.IsBlock() && backing.image != nullptr &&
	    backing.image_type == vk::ImageType::e2D && backing.samples == 1 &&
	    CaptureTextureWanted(image.info.data.address)) {
		TraceGuestTexture(frame, id.index, image);
		return TraceSnapshotBlockMips(id, frame, label);
	}
	if (image.depth_id || (depth && !capture) || image.info.IsBlock() || backing.samples != 1 ||
	    (backing.image_type != vk::ImageType::e2D &&
	     !(capture && backing.image_type == vk::ImageType::e3D && !depth)) ||
	    backing.image == nullptr ||
	    (per_work && !TextureTrace::SnapshotPerWork(backing.format, backing.extent.width, depth))) {
		return true;
	}
	uint64_t texel = vk::blockSize(backing.format);
	if (depth) {
		switch (backing.format) {
			case vk::Format::eD16Unorm:
			case vk::Format::eD16UnormS8Uint: texel = 2; break;
			case vk::Format::eD32Sfloat:
			case vk::Format::eD32SfloatS8Uint:
			case vk::Format::eD24UnormS8Uint:
			case vk::Format::eX8D24UnormPack32: texel = 4; break;
			default: return true;
		}
	}
	// A volume is pictured as its slices stacked top to bottom; with the capture on, so are the
	// layers of an array.
	const uint32_t slices     = backing.image_type == vk::ImageType::e3D ? backing.extent.depth : 1u;
	const uint32_t layers =
	    capture && backing.image_type == vk::ImageType::e2D ? std::max(backing.layers, 1u) : 1u;
	const uint64_t texels =
	    uint64_t {backing.extent.width} * backing.extent.height * slices * layers;
	if (slices > 1 && texels * texel > (64ull << 20u)) {
		return true;
	}
	if (layers > 1 && texels * texel > (160ull << 20u)) {
		return true;
	}
	const uint64_t depth_size = texels * texel;
	// Depth-stencil images also picture the stencil plane, copied after the depth plane.
	const bool     stencil    = depth && capture &&
	                     (backing.format == vk::Format::eD32SfloatS8Uint ||
	                      backing.format == vk::Format::eD24UnormS8Uint ||
	                      backing.format == vk::Format::eD16UnormS8Uint);
	const uint64_t stencil_offset = (depth_size + 15) & ~uint64_t {15};
	const uint64_t size           = stencil ? stencil_offset + texels : depth_size;
	if (size == 0) {
		return true;
	}
	// Pictures only for formats the capture decodes; the budget keeps a long command buffer from
	// holding gigabytes of readbacks.
	const bool picture = capture && TraceCapture::FormatSupported(backing.format, depth);
	if (picture && !TraceCapture::Reserve(size)) {
		TextureTrace::g_capture_skipped.fetch_add(1, std::memory_order_relaxed);
		return false;
	}
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download)
	                    .MapDownload(size, std::max<uint64_t>(texel, 16));
	std::array<vk::BufferImageCopy, 2> copies {};
	copies[0].bufferOffset     = download.offset;
	copies[0].imageSubresource = {depth ? vk::ImageAspectFlagBits::eDepth
	                                    : vk::ImageAspectFlagBits::eColor,
	                              0, 0, layers};
	copies[0].imageExtent      = {backing.extent.width, backing.extent.height, slices};
	copies[1]                  = copies[0];
	copies[1].bufferOffset     = download.offset + stencil_offset;
	copies[1].imageSubresource.aspectMask = vk::ImageAspectFlagBits::eStencil;
	image.Download({copies.data(), stencil ? 2u : 1u}, download.buffer->Handle(), download.offset,
	               size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0,
	                                               nullptr, 1, &barrier, 0, nullptr);
	m_scheduler.DeferPriorityOperation(
	    [download = std::move(download), label, frame, index = id.index,
	     address = image.info.data.address, format = backing.format,
	     width = backing.extent.width, height = backing.extent.height * slices * layers, size, depth,
	     picture, depth_size, stencil, stencil_offset, texels, layers = layers * slices] {
		    download.buffer->Invalidate(download.offset, size);
		    if (layers > 1) {
			    // One short hash per layer (or volume slice), to tell which ones changed.
			    const uint64_t layer_size = depth_size / layers;
			    std::string    hashes;
			    for (uint32_t layer = 0; layer < layers; layer++) {
				    const uint8_t* bytes = download.mapped + layer * layer_size;
				    uint64_t       hash  = 0xcbf29ce484222325ull;
				    uint64_t       set   = 0;
				    for (uint64_t i = 0; i + 8 <= layer_size; i += 8) {
					    uint64_t word = 0;
					    std::memcpy(&word, bytes + i, 8);
					    hash = (hash ^ word) * 0x100000001b3ull;
					    set += word != 0 ? 1 : 0;
				    }
				    hashes += fmt::format(" {}:{:08x}/{}", layer, static_cast<uint32_t>(hash >> 32u), set);
			    }
			    LOGF("TraceLayers %s frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 "%s\n", label.c_str(),
			         frame, index, address, hashes.c_str());
		    }
		    if (!depth) {
			    TextureTrace::LogStatistics(label, frame, index, address, format, width, height,
			                                download.mapped, size);
		    }
		    if (picture) {
			    TraceCapture::Image(label, frame, index, address, format, width, height, depth,
			                        download.mapped, depth_size);
			    if (stencil) {
				    TraceCapture::Image(label, frame, index, address, vk::Format::eS8Uint, width,
				                        height, true, download.mapped + stencil_offset, texels);
			    }
			    if (size > depth_size + (stencil ? texels : 0)) {
				    TraceCapture::Release(size - depth_size - (stencil ? texels : 0));
			    }
		    }
	    });
	return true;
}

// KYTY_PROBE_CUBE: the probed pixel's cube, every tick; files only when its blocks change.
void TextureCache::ProbeCubeSnapshot(ImageId id, uint64_t tick) {
	if (!m_scheduler.Active() || m_slot_images.try_get(id) == nullptr) {
		LOGF("ProbeCube: tick=%" PRIu64 " id=%u skipped\n", tick, id.index);
		return;
	}
	TraceSnapshotBlockMips(id, tick, "probecube", true);
}

bool TextureCache::TraceSnapshotBlockMips(ImageId id, uint64_t frame, const std::string& label,
                                          bool changed_only) {
	auto&          image   = m_slot_images[id];
	const auto&    backing = image.backing;
	const uint32_t layers  = backing.layers;
	const uint32_t levels  = std::max(backing.mip_levels, 1u);
	// The blocks as the host image holds them (a copy to a buffer, valid for every block format);
	// the trace tools decode them, so a detiling error shows apart from the texture's content.
	std::vector<uint64_t> offsets;
	uint64_t              size = 0;
	for (uint32_t level = 0; level < levels; level++) {
		offsets.push_back(size);
		const auto     block = vk::blockExtent(backing.format);
		const uint64_t bw = (std::max(backing.extent.width >> level, 1u) + block[0] - 1) / block[0];
		const uint64_t bh = (std::max(backing.extent.height >> level, 1u) + block[1] - 1) / block[1];
		size += bw * bh * layers * vk::blockSize(backing.format);
	}
	if (size == 0 || !TraceCapture::Reserve(size)) {
		TextureTrace::g_capture_skipped.fetch_add(1, std::memory_order_relaxed);
		return size == 0;
	}
	auto download = m_buffer_cache.GetUtilityBuffer(MemoryUsage::Download).MapDownload(size, 16);
	std::vector<vk::BufferImageCopy> copies(levels);
	for (uint32_t level = 0; level < levels; level++) {
		copies[level].bufferOffset     = download.offset + offsets[level];
		copies[level].imageSubresource = {vk::ImageAspectFlagBits::eColor, level, 0, layers};
		copies[level].imageExtent      = vk::Extent3D {std::max(backing.extent.width >> level, 1u),
		                                               std::max(backing.extent.height >> level, 1u), 1};
	}
	image.Download(copies, download.buffer->Handle(), download.offset, size);
	vk::BufferMemoryBarrier barrier {};
	barrier.srcAccessMask       = vk::AccessFlagBits::eTransferWrite;
	barrier.dstAccessMask       = vk::AccessFlagBits::eHostRead;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.buffer              = download.buffer->Handle();
	barrier.offset              = download.offset;
	barrier.size                = size;
	m_scheduler.EndRendering();
	m_scheduler.Current().Handle().pipelineBarrier(vk::PipelineStageFlagBits::eTransfer,
	                                               vk::PipelineStageFlagBits::eHost, {}, 0,
	                                               nullptr, 1, &barrier, 0, nullptr);
	if (!changed_only) {
		LOGF("CaptureMips: frame=%" PRIu64 " id=%u addr=0x%016" PRIx64 " %s %ux%u layers=%u levels=%u "
		     "reg=%d serial=%" PRIu64 "\n",
		     frame, id.index, image.info.data.address, vk::to_string(backing.format).c_str(),
		     backing.extent.width, backing.extent.height, layers, levels, image.registered ? 1 : 0,
		     image.serial);
	}
	m_scheduler.DeferPriorityOperation(
	    [download = std::move(download), label, frame, index = id.index,
	     address = image.info.data.address, offsets, size, levels, layers,
	     format = backing.format, width = backing.extent.width, height = backing.extent.height,
	     changed_only, serial = image.serial] {
		    download.buffer->Invalidate(download.offset, size);
		    if (changed_only) {
			    static std::unordered_map<uint32_t, uint64_t> last;
			    const auto hash = XXH3_64bits(download.mapped, static_cast<size_t>(size));
			    const auto mip0 = XXH3_64bits(download.mapped, static_cast<size_t>(offsets.size() > 1 ? offsets[1] : size));
			    const bool same = last.contains(index) && last[index] == hash;
			    LOGF("ProbeCube: tick=%" PRIu64 " id=%u serial=%" PRIu64 " hash=%016" PRIx64
			         " mip0=%016" PRIx64 "%s\n",
			         frame, index, serial, hash, mip0, same ? "" : " written");
			    last[index] = hash;
			    if (same) {
				    TraceCapture::Release(size);
				    return;
			    }
		    }
		    for (uint32_t level = 0; level < levels; level++) {
			    const uint64_t next = level + 1 < levels ? offsets[level + 1] : size;
			    TraceCapture::RawFile(
			        fmt::format("{}_f{}_id{}_{:x}_mip{}_{}x{}x{}_{}.bin", label, frame, index, address,
			                    level, std::max(width >> level, 1u), std::max(height >> level, 1u),
			                    layers, vk::to_string(format)),
			        download.mapped + offsets[level], next - offsets[level]);
		    }
		    TraceCapture::Release(size);
	    });
	return true;
}

void TextureCache::TraceTakeSnapshots() {
	std::vector<std::pair<std::string, std::vector<uint32_t>>> snapshots;
	{
		std::scoped_lock lock {TextureTrace::g_work_mutex};
		snapshots = std::exchange(TextureTrace::g_snapshots, {});
	}
	if (snapshots.empty() || !m_scheduler.Active()) {
		return;
	}
	for (const auto& [label, ids]: snapshots) {
		for (const auto index: ids) {
			TraceSnapshotImage(ImageId {index}, m_gc_tick, label, true);
		}
	}
}

void TextureCache::TraceImageStatistics(uint64_t frame) {
	TraceTakeSnapshots();
	const auto written = std::exchange(TextureTrace::g_written, {});
	if (!m_scheduler.Active()) {
		LOGF("TextureTrace: no active command buffer; skipping image statistics\n");
		return;
	}
	for (const auto index: written) {
		TraceSnapshotImage(ImageId {index}, frame, "stats", false);
	}
	std::vector<uint32_t> sampled;
	{
		std::scoped_lock lock {TextureTrace::g_work_mutex};
		sampled = std::exchange(TextureTrace::g_sampled, {});
	}
	// KYTY_CAPTURE_MIPS=1: a heap keeps sampling a cube without looking it up again, so every
	// registered block-compressed cube is taken once, sampled this frame or not.
	static const bool mips_mode = [] {
		const char* text = std::getenv("KYTY_CAPTURE_MIPS");
		return text != nullptr && text[0] == '1';
	}();
	if (mips_mode && TraceCapture::Enabled()) {
		static std::unordered_set<uint32_t> taken;
		m_slot_images.ForEach([&](ImageId id, Image& image) {
			if (((!image.info.IsDepth() && image.backing.image != nullptr &&
			      image.backing.image_type == vk::ImageType::e2D && image.backing.layers >= 6 &&
			      image.backing.layers % 6 == 0) ||
			     CaptureMips2DWanted(image)) &&
			    taken.insert(id.index).second) {
				sampled.push_back(id.index);
			}
		});
	}
	// Textures skipped over the readback budget are tried again at the next traced frame.
	std::vector<uint32_t> retry;
	for (const auto index: sampled) {
		if (!TraceSnapshotImage(ImageId {index}, frame, "texture", false)) {
			retry.push_back(index);
		}
	}
	if (!retry.empty()) {
		std::scoped_lock lock {TextureTrace::g_work_mutex};
		TextureTrace::g_sampled.insert(TextureTrace::g_sampled.end(), retry.begin(), retry.end());
	}
	if (const auto skipped = TextureTrace::g_capture_skipped.exchange(0, std::memory_order_relaxed);
	    skipped != 0) {
		LOGF("Capture: frame %" PRIu64 " skipped %" PRIu64 " pictures over the readback budget\n",
		     frame, skipped);
	}
}

} // namespace Libs::Graphics
