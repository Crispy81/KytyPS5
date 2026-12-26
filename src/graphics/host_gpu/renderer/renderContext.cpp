#include "graphics/host_gpu/renderer/renderContext.h"

#include "common/alignment.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/flightRecorder.h"
#include "common/freezeTrace.h"
#include "common/hostException.h"
#include "common/hostProfile.h"
#include "loader/x64InstructionEmulator.h"
#include "common/logging/log.h"
#include "graphics/guest_gpu/graphicsRun.h"
#include "graphics/host_gpu/renderer/cache/bufferCache.h"
#include "graphics/presentation/videoOut.h"
#include "graphics/shader/recompiler/backend/spirv/SpirvEmitter.h"
#include "libs/errno.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <atomic>
#include <bit>
#include <cinttypes>
#include <chrono>
#include <cstdlib>
#include <fmt/format.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics {

RenderContext::RenderContext(GraphicContext& graphics, const std::filesystem::path& shader_store)
    : m_graphics(graphics), m_render_executor(*this), m_command_scheduler(*this, graphics, true),
      m_descriptor_heap(graphics, m_command_scheduler.GetMasterSemaphore()), m_sampler_cache(graphics),
      m_buffer_cache(graphics, m_command_scheduler, m_page_manager, m_texture_cache),
      m_resolve_cache(*this), m_texture_cache(graphics, m_command_scheduler, m_page_manager,
	                                          m_buffer_cache, m_resolve_cache),
      m_image_heap(*this, m_page_manager), m_pipeline_cache(graphics, &m_image_heap, shader_store),
      m_occlusion_queries(graphics, m_command_scheduler) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	if (graphics.ray_query_enabled) {
		m_ray_tracing = std::make_unique<RayTracing>(*this);
	}
	if (const char* text = std::getenv("KYTY_EXPORT_WATCH"); text != nullptr && *text != '\0' &&
	    *text != '0') {
		constexpr uint32_t words = ShaderRecompiler::Spirv::ExportWatchWords *
		                           ShaderRecompiler::Spirv::ExportWatchMaxSlots;
		m_export_watch_buffer = std::make_unique<Buffer>(
		    graphics, m_command_scheduler, MemoryUsage::Download, 0,
		    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
		    uint64_t {words} * 4u);
		auto* data = reinterpret_cast<uint32_t*>(m_export_watch_buffer->Mapped().data());
		std::fill_n(data, words, 0u);
		m_export_watch_buffer->Flush(0, uint64_t {words} * 4u);
		m_export_watch_reported.assign(ShaderRecompiler::Spirv::ExportWatchMaxSlots, 0u);
		ShaderRecompiler::Spirv::SetExportWatchAddress(m_export_watch_buffer->BufferDeviceAddress());
		LOGF("ExportWatch: enabled\n");
	}
	// KYTY_NAN_TRACE_SHADER=<hex hash>[,<hex hash>...] instruments those mesh and pixel shaders
	// to find the instruction that first creates a NaN.
	if (const char* text = std::getenv("KYTY_NAN_TRACE_SHADER"); text != nullptr) {
		ShaderRecompiler::Spirv::NanTraceTarget target {};
		uint32_t                                count = 0;
		for (const char* cursor = text; *cursor != '\0' && count < target.shader_hashes.size();) {
			char*      end  = nullptr;
			const auto hash = std::strtoull(cursor, &end, 16);
			if (end == cursor) {
				break;
			}
			if (hash != 0) {
				target.shader_hashes[count++] = hash;
			}
			cursor = *end == ',' ? end + 1 : end;
		}
		if (count != 0) {
			constexpr uint32_t capacity = 32768;
			const auto region_words = ShaderRecompiler::Spirv::NanTraceRegionWords(capacity);
			const auto words        = region_words * count;
			m_nan_trace_buffer      = std::make_unique<Buffer>(
			    graphics, m_command_scheduler, MemoryUsage::Download, 0,
			    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
			    uint64_t {words} * 4u);
			auto* data = reinterpret_cast<uint32_t*>(m_nan_trace_buffer->Mapped().data());
			std::fill_n(data, words, 0u);
			for (uint32_t region = 0; region < count; region++) {
				data[region * region_words] = UINT32_MAX;
			}
			m_nan_trace_buffer->Flush(0, uint64_t {words} * 4u);
			target.buffer_address = m_nan_trace_buffer->BufferDeviceAddress();
			target.capacity       = capacity;
			m_nan_trace_targets   = target.shader_hashes;
			m_nan_trace_count     = count;
			ShaderRecompiler::Spirv::SetNanTraceTarget(target);
			for (uint32_t region = 0; region < count; region++) {
				LOGF("NanTrace: region %u traces shader %016" PRIx64 "\n", region,
				     target.shader_hashes[region]);
			}
			// KYTY_PIXEL_PROBE=<x>,<y>: record the traced pixel shaders' values at that pixel.
			if (const char* probe = std::getenv("KYTY_PIXEL_PROBE"); probe != nullptr) {
				char*      end = nullptr;
				const auto x   = static_cast<uint32_t>(std::strtoul(probe, &end, 10));
				const auto y   = *end == ',' ? static_cast<uint32_t>(std::strtoul(end + 1, nullptr, 10)) : 0u;
				constexpr uint32_t probe_words = ShaderRecompiler::Spirv::PixelProbeWords();
				m_pixel_probe_buffer           = std::make_unique<Buffer>(
				    graphics, m_command_scheduler, MemoryUsage::Download, 0,
				    vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eShaderDeviceAddress,
				    uint64_t {probe_words} * 4u);
				auto* probe_data = reinterpret_cast<uint32_t*>(m_pixel_probe_buffer->Mapped().data());
				std::fill_n(probe_data, probe_words, 0u);
				m_pixel_probe_buffer->Flush(0, uint64_t {probe_words} * 4u);
				ShaderRecompiler::Spirv::SetPixelProbeTarget(
				    {m_pixel_probe_buffer->BufferDeviceAddress(), x, y});
				LOGF("PixelProbe: pixel %u,%u\n", x, y);
			}
		}
	}
}

void RenderContext::ReportExportWatch() {
	if (m_export_watch_buffer == nullptr || (++m_export_watch_tick % 120u) != 0u) {
		return;
	}
	using ShaderRecompiler::Spirv::ExportWatchWords;
	m_export_watch_buffer->Invalidate(0, m_export_watch_buffer->Size());
	const auto* base = reinterpret_cast<const uint32_t*>(m_export_watch_buffer->Mapped().data());
	for (uint32_t slot = 0; slot < ShaderRecompiler::Spirv::ExportWatchMaxSlots; slot++) {
		const auto* data = base + slot * ExportWatchWords;
		const auto  bad  = data[1] + data[2] + data[3];
		if (bad == 0 || bad == m_export_watch_reported[slot]) {
			continue;
		}
		m_export_watch_reported[slot] = bad;
		LOGF("ExportWatch: shader %016" PRIx64 " exports=%u inf=%u nan=%u over_64512=%u "
		     "bad_mrt_mask=0x%x\n",
		     ShaderRecompiler::Spirv::ExportWatchShader(slot), data[0], data[1], data[2], data[3],
		     data[4]);
	}
}

// Every 120 collections with a new hit: the latest hit's values, as index=bits.
void RenderContext::ReportPixelProbe() {
	// KYTY_PIXEL_PROBE_EVERY=<ticks>: report interval (default 120); 1 catches short shots.
	static const uint32_t interval = [] {
		const char* text  = std::getenv("KYTY_PIXEL_PROBE_EVERY");
		const auto  value = text != nullptr ? std::strtoul(text, nullptr, 10) : 0ul;
		return value != 0ul ? static_cast<uint32_t>(value) : 120u;
	}();
	if (m_pixel_probe_buffer == nullptr || (++m_pixel_probe_tick % interval) != 0u) {
		return;
	}
	using ShaderRecompiler::Spirv::PixelProbeCapacity;
	using ShaderRecompiler::Spirv::PixelProbeHeaderWords;
	m_pixel_probe_buffer->Invalidate(0, m_pixel_probe_buffer->Size());
	const auto* data = reinterpret_cast<const uint32_t*>(m_pixel_probe_buffer->Mapped().data());
	const auto  hits = data[0];
	if (hits == m_pixel_probe_reported) {
		return;
	}
	static const bool writers_mode = [] {
		const char* text = std::getenv("KYTY_PIXEL_WRITERS");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	if (writers_mode) {
		// Each entry: [sequence + 1, low 32 bits of the shader hash].
		std::string writers;
		const auto  first = hits - std::min(hits - m_pixel_probe_reported, PixelProbeCapacity);
		std::string values;
		std::string exports;
		for (uint32_t seq = first; seq != hits; seq++) {
			const auto slot = seq & (PixelProbeCapacity - 1u);
			if (data[PixelProbeHeaderWords + 2u * slot] != seq + 1u) {
				continue;
			}
			const auto entry = data[PixelProbeHeaderWords + 2u * slot + 1u];
			const auto tag   = entry & 0xfff00000u;
			if (tag == 0xff900000u) {
				// A colour export: shader hash and red bits follow.
				const auto at = [&](uint32_t n) {
					const auto s = (seq + n) & (PixelProbeCapacity - 1u);
					return data[PixelProbeHeaderWords + 2u * s] == seq + n + 1u
					           ? data[PixelProbeHeaderWords + 2u * s + 1u]
					           : 0xdeadbeefu;
				};
				const auto red = at(2u);
				exports += fmt::format(" mrt{}:{:08x}:{:g}", entry & 0xffu, at(1u),
				                       red == 0xffffffffu ? -1.0f : std::bit_cast<float>(red));
				for (uint32_t n = 0; n < 2u && seq + 1u != hits; n++) seq++;
				continue;
			}
			if (tag == 0xffa00000u || tag == 0xffe00000u) {
				// A tagged pair: the next entry belongs to it.
				const auto next = (seq + 1u) & (PixelProbeCapacity - 1u);
				if (tag == 0xffa00000u && seq + 1u != hits &&
				    data[PixelProbeHeaderWords + 2u * next] == seq + 2u) {
					values += fmt::format(" {}={:08x}", entry & 0xfffffu,
					                      data[PixelProbeHeaderWords + 2u * next + 1u]);
				}
				if (tag == 0xffa00000u && seq + 1u != hits) seq++;
				continue;
			}
			if (tag == 0xfff00000u) {
				// An image heap table index, then the element the shader loaded from it: in order
				// with the values, so each sample shows the descriptor it used.
				const auto next = (seq + 1u) & (PixelProbeCapacity - 1u);
				if (seq + 1u != hits) {
					values += data[PixelProbeHeaderWords + 2u * next] == seq + 2u
					              ? fmt::format(" H{}:{:x}", entry & 0xfffffu,
					                            data[PixelProbeHeaderWords + 2u * next + 1u])
					              : fmt::format(" H{}:lost", entry & 0xfffffu);
					seq++;
				}
				continue;
			}
			if (tag == 0xffd00000u || tag == 0xffc00000u) {
				continue;
			}
			writers += fmt::format(" {:08x}", entry);
		}
		if (!exports.empty()) {
			LOGF("PixelExports: tick=%u%s\n", m_pixel_probe_tick, exports.c_str());
		}
		static std::string last_values;
		if (!values.empty() && values != last_values) {
			LOGF("PixelValues: tick=%u%s\n", m_pixel_probe_tick, values.c_str());
			last_values = values;
		}
		LOGF("PixelWriters: tick=%u ms=%llu hits=%u:%s\n", m_pixel_probe_tick,
		     static_cast<unsigned long long>(
		         std::chrono::duration_cast<std::chrono::milliseconds>(
		             std::chrono::steady_clock::now().time_since_epoch())
		             .count()),
		     hits - m_pixel_probe_reported, writers.c_str());
		// KYTY_PIXEL_HEAP marks image heap slots with 0xfff00000: describe each one whose
		// descriptor, image or data changed since it was last described.
		static std::unordered_map<uint32_t, std::string> described;
		for (uint32_t seq = first; seq != hits; seq++) {
			const auto slot  = seq & (PixelProbeCapacity - 1u);
			const auto value = data[PixelProbeHeaderWords + 2u * slot + 1u];
			if (data[PixelProbeHeaderWords + 2u * slot] == seq + 1u) {
				// Skip the payload entries of tagged records.
				const auto tag  = value & 0xfff00000u;
				const auto skip = tag == 0xff900000u ? 2u : tag == 0xffa00000u ? 1u : 0u;
				if (tag == 0xfff00000u && seq + 1u != hits) {
					// The heap element after a table index.
					const auto next = (seq + 1u) & (PixelProbeCapacity - 1u);
					const auto gpu  = data[PixelProbeHeaderWords + 2u * next] == seq + 2u
					                      ? fmt::format(" gpu_entry={:x}",
					                                    data[PixelProbeHeaderWords + 2u * next + 1u])
					                      : std::string(" gpu_entry=lost");
					// KYTY_PROBE_CUBE=<hash of the first 64 KiB, as PixelHeapSlot shows it>: dump
					// that slot's image once a tick.
					static const uint64_t probe_cube = [] {
						const char* env = std::getenv("KYTY_PROBE_CUBE");
						return env != nullptr ? std::strtoull(env, nullptr, 16) : uint64_t {0};
					}();
					static uint32_t probed_tick = ~0u;
					if (probe_cube != 0 && probed_tick != m_pixel_probe_tick) {
						uint64_t   guest = 0;
						const auto image = m_image_heap.SlotImage(value & 0xfffffu, guest);
						if (guest == probe_cube && image) {
							probed_tick = m_pixel_probe_tick;
							m_texture_cache.ProbeCubeSnapshot(image, m_pixel_probe_tick);
						}
					}
					auto  text = m_image_heap.DescribeSlot(value & 0xfffffu) + gpu;
					auto& last = described[value & 0xfffffu];
					if (text != last) {
						LOGF("PixelHeapSlot: tick=%u slot=%u%s\n", m_pixel_probe_tick,
						     value & 0xfffffu, text.c_str());
						last = std::move(text);
					}
					seq++;
					continue;
				}
				if (skip != 0u) {
					for (uint32_t n = 0; n < skip && seq + 1u != hits; n++) seq++;
					continue;
				}
			}
			if (data[PixelProbeHeaderWords + 2u * slot] != seq + 1u ||
			    ((value & 0xfff00000u) != 0xfff00000u && (value & 0xfff00000u) != 0xffe00000u)) {
				continue;
			}
			if ((value & 0xfff00000u) == 0xffe00000u) {
				// A buffer atomic: the next entry holds its value.
				const auto next  = (seq + 1u) & (PixelProbeCapacity - 1u);
				const auto valid = seq + 1u != hits && data[PixelProbeHeaderWords + 2u * next] == seq + 2u;
				const auto word  = valid ? data[PixelProbeHeaderWords + 2u * next + 1u] : 0u;
				static std::string last_atomic;
				auto text = fmt::format("index={} value={} {}", value & 0xfffffu, word & 0xfffffu,
				                        !valid ? "lost" : (word & 0xfff00000u) == 0xffd00000u ? "in" : "OUT");
				if (text != last_atomic) {
					LOGF("PixelAtomic: tick=%u %s\n", m_pixel_probe_tick, text.c_str());
					last_atomic = std::move(text);
				}
				continue;
			}
			auto text = m_image_heap.DescribeSlot(value & 0xfffffu);
			auto& last = described[value & 0xfffffu];
			if (text != last) {
				LOGF("PixelHeapSlot: tick=%u slot=%u%s\n", m_pixel_probe_tick, value & 0xfffffu,
				     text.c_str());
				last = std::move(text);
			}
		}
		m_pixel_probe_reported = hits;
		return;
	}
	m_pixel_probe_reported = hits;
	uint32_t    count      = 0;
	std::string text;
	for (uint32_t index = 0; index < PixelProbeCapacity; index++) {
		if (data[PixelProbeHeaderWords + 2u * index] != hits) {
			continue;
		}
		text += fmt::format(" {}={:08x}", index, data[PixelProbeHeaderWords + 2u * index + 1u]);
		if (++count % 128u == 0u) {
			LOGF("PixelProbe: hit=%u values:%s\n", hits, text.c_str());
			text.clear();
		}
	}
	LOGF("PixelProbe: hit=%u values:%s (end, %u values)\n", hits, text.c_str(), count);
}

void RenderContext::ReportNanTrace() {
	if (m_nan_trace_buffer == nullptr) {
		return;
	}
	constexpr uint32_t header       = ShaderRecompiler::Spirv::NanTraceHeaderWords;
	constexpr uint32_t capacity     = 32768;
	const auto         region_words = ShaderRecompiler::Spirv::NanTraceRegionWords(capacity);
	m_nan_trace_buffer->Invalidate(0, m_nan_trace_buffer->Size());
	const auto* base = reinterpret_cast<const uint32_t*>(m_nan_trace_buffer->Mapped().data());
	for (uint32_t region = 0; region < m_nan_trace_count; region++) {
		const auto* data      = base + region * region_words;
		const auto  lanes     = data[1];
		const auto  heartbeat = data[8];
		auto&       reported  = m_nan_trace_reported[region];
		// Log new origins, the first time a traced shader reports at all, and NaN or infinite
		// writes whenever their count doubles (a NaN read in from memory has no origin).
		const auto special_exports = data[9] + data[11];
		auto&      exports_logged  = m_nan_trace_exports_logged[region];
		const bool exports_grew =
		    special_exports != 0 && (exports_logged == 0 || special_exports / 2u >= exports_logged);
		if (lanes == reported.first && (heartbeat == 0 || reported.second != 0) && !exports_grew) {
			continue;
		}
		if (exports_grew) {
			exports_logged = special_exports;
		}
		reported = {lanes, heartbeat};
		const auto top = [&](uint32_t table) {
			std::vector<std::pair<uint32_t, uint32_t>> histogram;
			const auto base = header + table * (capacity + 1u);
			for (uint32_t slot = 0; slot <= capacity; slot++) {
				if (data[base + slot] != 0) {
					histogram.emplace_back(data[base + slot], slot);
				}
			}
			std::sort(histogram.rbegin(), histogram.rend());
			std::string text;
			for (size_t i = 0; i < std::min<size_t>(histogram.size(), 10); i++) {
				text += fmt::format(" {}x{}", histogram[i].second, histogram[i].first);
			}
			return text;
		};
		const auto as_float = [](uint32_t bits) { return std::bit_cast<float>(bits); };
		LOGF("NanTrace: shader %016" PRIx64 " reports=%u with_origin=%u first_index=%u origins:%s | "
		     "sample index=%u inputs=%g,%g,%g (0x%08x,0x%08x,0x%08x) result=0x%08x | "
		     "nan_exports=%u (mrt mask 0x%x) latest_origin:%s first_origin:%s | inf_exports=%u "
		     "(mrt mask 0x%x) inf_origin:%s | exports=%u negative=%u (min %g) over_64512=%u (max %g) big_origin:%s\n",
		     m_nan_trace_targets[region], heartbeat, lanes, data[0], top(0).c_str(), data[3],
		     as_float(data[4]), as_float(data[5]), as_float(data[6]), data[4], data[5], data[6],
		     data[7], data[9], data[12], top(1).c_str(), top(2).c_str(), data[11], data[13],
		     top(3).c_str(), data[19], data[14], as_float(data[18]), data[16], as_float(data[17]), top(4).c_str());
	}
	// Operand samples of arithmetic that made a NaN or an infinity; free each slot after logging so
	// the next report samples again.
	using ShaderRecompiler::Spirv::NanTraceArithSampleSlots;
	using ShaderRecompiler::Spirv::NanTraceArithSampleWord;
	auto*      writable = reinterpret_cast<uint32_t*>(m_nan_trace_buffer->Mapped().data());
	bool       rearmed  = false;
	const auto bits     = [](uint32_t v) { return std::bit_cast<float>(v); };
	for (uint32_t region = 0; region < m_nan_trace_count; region++) {
		auto* data = writable + region * region_words;
		for (uint32_t table = 0; table < 2; table++) {
			for (uint32_t slot = 0; slot < NanTraceArithSampleSlots; slot++) {
				auto* sample =
				    data + NanTraceArithSampleWord + (table * NanTraceArithSampleSlots + slot) * 5u;
				if (sample[0] == 0) {
					continue;
				}
				// At most 16 samples per origin, so a hot origin cannot flood the log.
				static std::unordered_map<uint64_t, uint32_t> logged;
				const uint64_t key = (uint64_t {region} << 40u) | (uint64_t {table} << 32u) | sample[0];
				if (++logged[key] > 16u) {
					sample[0] = 0;
					rearmed   = true;
					continue;
				}
				LOGF("NanTraceOperands: shader %016" PRIx64 " made=%s index=%u inputs=%.9g,%.9g,%.9g "
				     "(0x%08x,0x%08x,0x%08x) result=0x%08x\n",
				     m_nan_trace_targets[region], table == 0 ? "nan" : "inf", sample[0] - 1u,
				     bits(sample[1]), bits(sample[2]), bits(sample[3]), sample[1], sample[2], sample[3],
				     sample[4]);
				sample[0] = 0;
				rearmed   = true;
			}
		}
	}
	// Write probe: VGPR writes in active lanes only. Log the pc tables when the NaN or infinite
	// write count doubles, and every sample (at most 16 per pc and kind).
	{
		using namespace ShaderRecompiler::Spirv;
		const auto half_to_float = [](uint32_t h) {
			const uint32_t sign = (h >> 15u) & 1u, exp = (h >> 10u) & 0x1fu, mant = h & 0x3ffu;
			float v = 0.0f;
			if (exp == 0) {
				v = std::ldexp(static_cast<float>(mant), -24);
			} else if (exp == 31) {
				v = mant != 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
			} else {
				v = std::ldexp(static_cast<float>(mant | 0x400u), static_cast<int>(exp) - 25);
			}
			return sign != 0 ? -v : v;
		};
		static std::array<uint32_t, NanTraceMaxTargets> logged_special {};
		static std::array<bool, NanTraceMaxTargets>     logged_once {};
		const auto area_word = NanWriteAreaWord(capacity);
		for (uint32_t region = 0; region < m_nan_trace_count; region++) {
			auto*      area    = writable + region * region_words + area_word;
			const auto special = area[1] + area[2];
			const bool grew    = special != 0 && (logged_special[region] == 0 || special / 2u >= logged_special[region]);
			if ((area[0] != 0 && !logged_once[region]) || grew) {
				logged_once[region] = true;
				if (special != 0) logged_special[region] = special;
				const auto top = [&](uint32_t t) {
					std::vector<std::pair<uint32_t, uint32_t>> histogram;
					const auto* slots = area + NanWriteHeaderWords + t * NanWritePcSlots;
					for (uint32_t slot = 0; slot < NanWritePcSlots; slot++) {
						if (slots[slot] != 0) histogram.emplace_back(slots[slot], slot);
					}
					std::sort(histogram.rbegin(), histogram.rend());
					std::string text;
					for (size_t i = 0; i < std::min<size_t>(histogram.size(), 16); i++) {
						text += fmt::format(" 0x{:x}x{}", histogram[i].second * 4u, histogram[i].first);
					}
					return text;
				};
				LOGF("NanWrites: shader %016" PRIx64 " active_writes=%u nan_writes=%u inf_writes=%u | nan_by_pc:%s | "
				     "made_nan_by_pc:%s | made_inf_by_pc:%s | first_made_nan_by_pc:%s\n",
				     m_nan_trace_targets[region], area[0], area[1], area[2], top(0).c_str(), top(1).c_str(),
				     top(2).c_str(), top(3).c_str());
			}
			auto* samples = area + NanWriteHeaderWords + 4u * NanWritePcSlots;
			for (uint32_t slot = 0; slot < NanWriteSampleSlots; slot++) {
				auto* sample = samples + slot * NanWriteSampleWords;
				if (sample[0] == 0) {
					continue;
				}
				static std::unordered_map<uint64_t, uint32_t> write_logged;
				const uint64_t key = (uint64_t {region} << 40u) | (uint64_t {sample[1]} << 32u) | sample[0];
				if (++write_logged[key] <= 16u) {
					const auto f = [](uint32_t v) { return static_cast<double>(std::bit_cast<float>(v)); };
					const auto h = [&](uint32_t v, uint32_t shift) {
						return static_cast<double>(half_to_float((v >> shift) & 0xffffu));
					};
					LOGF("NanWriteSample: shader %016" PRIx64 " pc=0x%x made=%s sources=0x%08x,0x%08x,0x%08x "
					     "(f32 %.9g,%.9g,%.9g; src0 f16 lo %.6g hi %.6g) value=0x%08x (f32 %.9g; f16 lo %.6g hi %.6g) "
					     "group=%u,%u local=%u half=%u exec=%u\n",
					     m_nan_trace_targets[region], (sample[0] - 1u) * 4u, sample[1] == 1 ? "nan" : "inf",
					     sample[2], sample[3], sample[4], f(sample[2]), f(sample[3]), f(sample[4]), h(sample[2], 0),
					     h(sample[2], 16), sample[5], f(sample[5]), h(sample[5], 0), h(sample[5], 16),
					     sample[6] & 0xffffu, sample[6] >> 16u, sample[7], sample[8], sample[9]);
				}
				sample[0] = 0;
				rearmed   = true;
			}
		}
	}
	if (rearmed) {
		m_nan_trace_buffer->Flush(0, m_nan_trace_buffer->Size());
	}
}

RenderContext::~RenderContext() {
	ShutdownGpu();
	m_command_scheduler.Shutdown();
}

void RenderContext::InitializeGpu(VideoOut::VideoOutDriver* video_out) {
	EXIT_IF(m_gpu != nullptr);
	m_video_out = video_out;
	m_gpu       = std::make_unique<GuestGpu>(*this);
}

void RenderContext::ShutdownGpu() {
	if (m_gpu != nullptr) {
		m_gpu->Shutdown();
		m_gpu.reset();
	}
	if (m_video_out != nullptr) {
		if (m_command_scheduler.Active()) {
			m_command_scheduler.Finish();
		}
		m_command_scheduler.DrainPriorityOperations();
		m_video_out = nullptr;
	}
}

GuestGpu& RenderContext::GetGpu() const {
	EXIT_IF(m_gpu == nullptr);
	return *m_gpu;
}

VideoOut::VideoOutDriver& RenderContext::GetVideoOut() const {
	EXIT_IF(m_video_out == nullptr);
	return *m_video_out;
}

bool RenderContext::HandleStep(void* native_context) noexcept {
	uint64_t vaddr = 0;
	uint64_t size  = 0;
	if (m_buffer_cache.EndSharedStep(native_context, vaddr, size)) {
		if (size != 0) {
			m_texture_cache.InvalidateMemory(vaddr, size);
			m_image_heap.InvalidateMemory(vaddr, size);
		}
		return true;
	}
	return m_buffer_cache.EndPreciseAccess();
}

bool RenderContext::HandleFault(PageFaultAccess access, uint64_t fault_vaddr,
                                void* native_context) noexcept {
	// The host reports the faulting byte, not the instruction's access width. Both caches
	// resolve its page; guessing a width can cross the end of a valid guest mapping.
	constexpr uint64_t fault_size = 1;
	if (!IsMapped(fault_vaddr, fault_size)) {
		return false;
	}
	// The access retries once the image write-backs over its page land.
	if (WaitWriteBacks(fault_vaddr, fault_size)) {
		return true;
	}
	// KYTY_SHARED_ACCESS: an access to a page with GPU-written bytes that does not need them is
	// made through the page's writable alias, and the page stays closed. What is left waits below.
	BufferCache::SharedWait shared_wait;
	if (native_context != nullptr && access != PageFaultAccess::Execute &&
	    !GuestGpu::IsGpuThread() && !CommandScheduler::InDeferredOperation() &&
	    BufferCache::SharedAccessWatched()) {
		if (m_buffer_cache.TrySharedAccess(
		        fault_vaddr, access == PageFaultAccess::Write, native_context, shared_wait,
		        [this](uint64_t vaddr, uint64_t size) {
			        m_texture_cache.InvalidateMemory(vaddr, size);
			        m_image_heap.InvalidateMemory(vaddr, size);
		        })) {
			return true;
		}
	}
	// KYTY_PRECISE_FAULTS=1: an access to bytes the GPU did not write runs with its page open
	// for one instruction, rather than waiting on the GPU for the page's other bytes.
	if (native_context != nullptr && access != PageFaultAccess::Execute &&
	    !GuestGpu::IsGpuThread() && BufferCache::PreciseFaultsEnabled()) {
		const bool is_write = access == PageFaultAccess::Write;
		if (is_write) {
			m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
			m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
		}
		uint32_t store_width = 0;
		bool     write_only  = false;
		if (is_write &&
		    !(Loader::X64InstructionEmulator::DecodeStore(native_context, store_width, write_only) &&
		      write_only)) {
			store_width = 0;
		}
		if (m_buffer_cache.BeginPreciseAccess(fault_vaddr, is_write, store_width)) {
			if (Common::HostException::RequestSingleStep(native_context)) {
				return true;
			}
			(void)m_buffer_cache.EndPreciseAccess();
		}
	}
	if (access == PageFaultAccess::Write) {
		WatchAddressLog("cpu-write-fault", fault_vaddr, fault_size, 0);
		{
			KYTY_HOST_SCOPE("fault.write.buffers");
			m_buffer_cache.InvalidateMemory(fault_vaddr, fault_size);
		}
		{
			KYTY_HOST_SCOPE("fault.write.textures");
			m_texture_cache.InvalidateMemory(fault_vaddr, fault_size);
		}
		KYTY_HOST_SCOPE("fault.write.heap");
		m_image_heap.InvalidateMemory(fault_vaddr, fault_size);
	} else {
		KYTY_HOST_SCOPE("fault.read");
		static const bool async_readbacks = [] {
			const char* text  = std::getenv("KYTY_ASYNC_READBACKS");
			const char* relax = std::getenv("KYTY_RELAXED_SYNC");
			return (text != nullptr && *text != '\0' && *text != '0') ||
			       (relax != nullptr && *relax != '\0' && *relax != '0');
		}();
		if (async_readbacks && !GuestGpu::IsGpuThread()) {
			m_buffer_cache.ReadMemoryAsync(fault_vaddr, fault_size);
		} else {
			m_buffer_cache.ReadMemory(fault_vaddr, fault_size, false, "fault");
		}
	}
	return true;
}

bool RenderContext::WaitWriteBacks(uint64_t vaddr, uint64_t size) {
	const auto tick = m_texture_cache.WriteBackTick(vaddr, size);
	if (tick == 0) {
		return false;
	}
	KYTY_HOST_SCOPE("fault.write-back-wait");
	// The GPU thread can fault inside a draw, so it submits without running deferred operations.
	if (GuestGpu::IsGpuThread()) {
		m_command_scheduler.Wait(tick);
	} else if (tick == m_command_scheduler.CurrentTick()) {
		GetGpu().SendCommandSync([this, tick] { m_command_scheduler.Wait(tick); });
	}
	m_command_scheduler.WaitPriorityOperations(tick);
	return true;
}

namespace {
bool BdaPrebackEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_BDA_PREBACK");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
} // namespace

bool RenderContext::InvalidateMemory(uint64_t vaddr, uint64_t size) {
	// Host I/O into the range, even one running past its mapping, would fail on its inaccessible
	// pages, and a later write-back would overwrite it.
	(void)WaitWriteBacks(vaddr, size);
	if (!IsMapped(vaddr, size)) {
		return false;
	}
	WatchAddressLog("host-write", vaddr, size, 0);
	LibKernel::Memory::NotePageHistory("host-write", vaddr, size);
	if (BdaPrebackEnabled()) {
		const auto begin = Common::AlignDown(vaddr, BufferCache::CACHING_PAGESIZE);
		const auto end   = Common::AlignUp(vaddr + size, BufferCache::CACHING_PAGESIZE);
		std::lock_guard lock(m_preback_mutex);
		m_preback.Add(begin, end - begin);
	}
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	return true;
}

bool RenderContext::IsMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Contains(vaddr, size);
}

bool RenderContext::IsAnyMapped(uint64_t vaddr, uint64_t size) const noexcept {
	if (!GuestRange {vaddr, size}.Valid()) {
		return false;
	}
	std::shared_lock lock(m_mapped_ranges_mutex);
	return m_mapped_ranges.Intersects(vaddr, size);
}

void RenderContext::MapMemory(uint64_t vaddr, uint64_t size) {
	::Common::FlightRecorder::NoteOne("map-pages", vaddr, size,
	                                  ::Common::FlightRecorder::Physical(vaddr));
	WatchAddressLog("map", vaddr, size, 0);
	LibKernel::Memory::NotePageHistory("map", vaddr, size);
	{
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Add(vaddr, size);
		m_buffer_cache.QueueBdaSync(vaddr, size);
		m_buffer_cache.QueueBdaFallback(vaddr, size);
	}
	// PPSA31246: streamed textures map their 64 KiB pages one by one. An image cached while
	// part of its range was unmapped holds zeros there; mapping the page changes what the
	// GPU reads at once, so the cached copy must be uploaded again.
	m_texture_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	m_image_heap.MapMemory(vaddr, size);
}

void RenderContext::RewatchMemory(uint64_t vaddr, uint64_t size) {
	LibKernel::Memory::NotePageHistory("protect", vaddr, size);
	const auto bytes = m_page_manager.Rewatch(vaddr, size);
	static std::atomic<uint32_t> logged {0};
	if (bytes != 0 && logged.fetch_add(1, std::memory_order_relaxed) < 16) {
		LOGF("Rewatch: guest protection change at 0x%016" PRIx64 "+0x%" PRIx64
		     " restored watches over 0x%" PRIx64 " bytes\n",
		     vaddr, size, bytes);
	}
}

bool RenderContext::UnmapLight() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_UNMAP_LIGHT");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

namespace {
// Why an unmap may have to wait, as bits.
constexpr uint32_t UnmapBuffer    = 1;  // A buffer holds part of the range.
constexpr uint32_t UnmapTexture   = 2;  // An image does.
constexpr uint32_t UnmapOperation = 4;  // Some completion is outstanding, of whatever range.
constexpr uint32_t UnmapInPlace   = 8;  // The card may read the range's guest bytes themselves.
constexpr uint32_t UnmapWriteBack = 16; // An image is written back first.
constexpr uint32_t UnmapWhole     = 32; // Waited for all work given to the card.

// Fresh mappings that needed no GPU thread and those that did, by any thread.
std::atomic<uint64_t> g_light_maps {0};
std::atomic<uint64_t> g_full_maps {0};

// The thread that runs the unmaps, since the last report.
struct UnmapStats {
	uint64_t unmaps = 0, bytes = 0;
	uint64_t buffers = 0, textures = 0, operations = 0, in_place = 0; // Those with a reason.
	uint64_t whole = 0, whole_ns = 0;     // Waits for all work.
	uint64_t ranged = 0, ranged_ns = 0;   // Waits for the last operation in the range.
	uint64_t none = 0;                    // Reasons that needed no wait.
	uint64_t write_backs = 0;
	uint64_t reads = 0, reads_ns = 0;     // Buffer bytes read back, 0.1 ms or more.
	uint64_t longest_ns = 0;
	uint32_t logged     = 0;
	std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();

	void Report() {
		const auto now     = std::chrono::steady_clock::now();
		const auto seconds = std::chrono::duration<double>(now - start).count();
		if (seconds < 5.0) {
			return;
		}
		const auto rate = [seconds](uint64_t value) { return static_cast<double>(value) / seconds; };
		LOGF("UnmapWait: %s, %.1f unmaps/s %.1f MiB/s | with a buffer %.1f/s, a texture %.1f/s, "
		     "completions outstanding %.1f/s, read in place %.1f/s | waited for the whole card %.1f/s "
		     "%.1f ms/s, for the range %.1f/s %.1f ms/s, not at all %.1f/s | image write-backs %.1f/s, "
		     "buffer reads %.1f/s %.1f ms/s | longest %.1f ms | fresh mappings without a trip %" PRIu64
		     ", with one %" PRIu64 "\n",
		     RenderContext::UnmapLight() ? "light" : "full", rate(unmaps), rate(bytes) / 1048576.0,
		     rate(buffers), rate(textures), rate(operations), rate(in_place), rate(whole),
		     rate(whole_ns) / 1e6, rate(ranged), rate(ranged_ns) / 1e6, rate(none), rate(write_backs),
		     rate(reads), rate(reads_ns) / 1e6, static_cast<double>(longest_ns) / 1e6,
		     g_light_maps.exchange(0, std::memory_order_relaxed),
		     g_full_maps.exchange(0, std::memory_order_relaxed));
		const auto lines = logged;
		*this            = {};
		logged           = lines;
	}
};
UnmapStats g_unmap_stats;

bool MapLight() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_MAP_LIGHT");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

uint64_t NanosecondsSince(std::chrono::steady_clock::time_point start) {
	return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
	                                 std::chrono::steady_clock::now() - start)
	                                 .count());
}
} // namespace

void RenderContext::UnmapMemory(uint64_t vaddr, uint64_t size) {
	if (CommandScheduler::InDeferredOperation()) {
		EXIT("unsupported memory unmap from an asynchronous GPU completion, "
		     "addr=0x%016" PRIx64 " size=0x%016" PRIx64 "\n",
		     vaddr, size);
	}
	::Common::FlightRecorder::NoteOne("unmap-pages", vaddr, size,
	                                  ::Common::FlightRecorder::Physical(vaddr));
	WatchAddressLog("unmap", vaddr, size, 0);
	LibKernel::Memory::NotePageHistory("unmap", vaddr, size);
	const auto unmap = [this, vaddr, size] {
		// Check cache ownership on the GPU thread. Guest-memory callbacks can still
		// access a range with no cached data, so they must finish before it is unmapped.
		auto&      stats    = g_unmap_stats;
		const bool active   = m_command_scheduler.Active();
		const bool in_place = m_buffer_cache.ReadInPlace(vaddr, size);
		const bool whole    = !UnmapLight() || in_place;
		uint32_t   reasons  = in_place ? UnmapInPlace : 0u;
		if (active) {
			reasons |= m_buffer_cache.IsRegionRegistered(vaddr, size) ? UnmapBuffer : 0u;
			reasons |= m_texture_cache.IsRegionRegistered(vaddr, size) ? UnmapTexture : 0u;
			reasons |= m_command_scheduler.HasPendingPriorityOperations() ? UnmapOperation : 0u;
		}
		stats.unmaps++;
		stats.bytes += size;
		stats.buffers += (reasons & UnmapBuffer) != 0 ? 1u : 0u;
		stats.textures += (reasons & UnmapTexture) != 0 ? 1u : 0u;
		stats.operations += (reasons & UnmapOperation) != 0 ? 1u : 0u;
		stats.in_place += in_place ? 1u : 0u;
		const auto note = [&](const char* what, uint64_t ns, uint32_t why) {
			stats.longest_ns = std::max(stats.longest_ns, ns);
			if (ns >= 2'000'000u) {
				::Common::FreezeTrace::NoteEvent(what, ns, size, why);
			}
			if (ns >= 1'000'000u && stats.logged < 200) {
				stats.logged++;
				LOGF("UnmapWait: %s addr=0x%016" PRIx64 " size=0x%" PRIx64 " %.1f ms, reasons 0x%x\n",
				     what, vaddr, size, static_cast<double>(ns) / 1e6, why);
			}
		};
		// The buffers and images over the range live on until the card is done with them. Without
		// work that reads or writes the guest's own bytes there, nothing else needs the mapping.
		const auto wait = [&](const char* what, uint32_t why) {
			const auto start = std::chrono::steady_clock::now();
			if (whole) {
				const auto tick = m_command_scheduler.CurrentTick();
				m_command_scheduler.Finish();
				m_command_scheduler.WaitPriorityOperations(tick);
				const auto ns = NanosecondsSince(start);
				stats.whole++;
				stats.whole_ns += ns;
				note(what, ns, why | UnmapWhole);
				return;
			}
			const auto tick = m_command_scheduler.LastPriorityTick(vaddr, size);
			if (tick == 0) {
				stats.none++;
				return;
			}
			m_command_scheduler.Wait(tick);
			m_command_scheduler.WaitPriorityOperations(tick);
			const auto ns = NanosecondsSince(start);
			stats.ranged++;
			stats.ranged_ns += ns;
			note(what, ns, why);
		};
		if ((reasons & (UnmapBuffer | UnmapTexture | UnmapOperation)) != 0) {
			wait("unmap-wait", reasons);
		}
		const auto read_start = std::chrono::steady_clock::now();
		m_buffer_cache.InvalidateMemory(vaddr, size);
		if (const auto ns = NanosecondsSince(read_start); ns >= 100'000u) {
			stats.reads++;
			stats.reads_ns += ns;
			note("unmap-buffer-read", ns, reasons);
		}
		m_buffer_cache.UnmapZeroCopy(vaddr, size);
		m_buffer_cache.ClearBdaFallback(vaddr, size);
		if (m_texture_cache.UnmapMemory(vaddr, size)) {
			stats.write_backs++;
			wait("unmap-write-back", reasons | UnmapWriteBack);
		}
		m_image_heap.UnmapMemory(vaddr, size);
		stats.Report();
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
	};
	// Shutdown still owns the GPU while queued rendering drains, but its command lane no
	// longer accepts external work. Use the guest GPU's state for the teardown route.
	if (m_gpu == nullptr || m_gpu->IsStopping()) {
		unmap();
		return;
	}
	m_gpu->SendCommandSync(unmap);
}

void RenderContext::PrepareMap(uint64_t vaddr, uint64_t size) {
	// No memory was mapped here, so no work reads or writes the guest's bytes. Buffers and images
	// can still reach over the range from mapped memory next to it: a buffer's pages only have to
	// be uploaded again and a descriptor table's to be read again, as after a CPU write, but an
	// image is freed.
	if (!MapLight() || !UnmapLight() || m_buffer_cache.MayReadGuestMemory() ||
	    m_buffer_cache.IsRegionGpuModified(vaddr, size) ||
	    m_texture_cache.HoldsRange(vaddr, size)) {
		g_full_maps.fetch_add(1, std::memory_order_relaxed);
		UnmapMemory(vaddr, size);
		return;
	}
	::Common::FlightRecorder::NoteOne("unmap-pages", vaddr, size,
	                                  ::Common::FlightRecorder::Physical(vaddr));
	WatchAddressLog("unmap", vaddr, size, 0);
	LibKernel::Memory::NotePageHistory("unmap", vaddr, size);
	m_buffer_cache.InvalidateMemory(vaddr, size);
	m_image_heap.InvalidateMemory(vaddr, size);
	{
		std::lock_guard lock(m_mapped_ranges_mutex);
		m_mapped_ranges.Subtract(vaddr, size);
	}
	g_light_maps.fetch_add(1, std::memory_order_relaxed);
	::Common::DebugCounters::Add(::Common::DebugCounters::Counter::GuestLightMaps);
}

void RenderContext::PrepareBda() {
	[[maybe_unused]] static const bool logged = [] {
		Log::WriteToConsoleAndLog("GPU: using buffer device address (BDA) shader memory access.\n");
		return true;
	}();
	std::shared_lock lock(m_mapped_ranges_mutex);
	m_buffer_cache.SynchronizeBda(m_mapped_ranges);
	m_fault_process_pending = true;
}

void RenderContext::PrebackBda() {
	if (!BdaPrebackEnabled()) {
		return;
	}
	const auto ranges = [this] {
		std::lock_guard lock(m_preback_mutex);
		return std::exchange(m_preback, {});
	}();
	// Shaders read runtime-addressed memory through the BDA page table; a page no buffer backs
	// reads as zero the first time. Data the game loads from files is backed before it is used.
	static constexpr uint64_t chunk = uint64_t {64} << 20u;
	ranges.ForEach([this](uint64_t start, uint64_t end) {
		for (auto at = start; at < end; at += chunk) {
			const auto size = std::min(chunk, end - at);
			if (!IsMapped(at, size)) {
				continue;
			}
			(void)m_buffer_cache.FindBuffer(at, size);
			m_buffer_cache.PinForBda(at, size);
			m_preback_bytes += size;
			m_preback_ranges++;
		}
	});
	if ((++m_preback_tick % 300u) == 0u && m_preback_ranges != m_preback_logged) {
		m_preback_logged = m_preback_ranges;
		LOGF("BdaPreback: %" PRIu64 " ranges, %" PRIu64 " MiB backed so far\n", m_preback_ranges,
		     m_preback_bytes >> 20u);
	}
}

void RenderContext::RunGarbageCollector() {
	ReportNanTrace();
	ReportPixelProbe();
	ReportExportWatch();
	PrebackBda();
	if (m_fault_process_pending) {
		m_fault_process_pending = false;
		m_buffer_cache.ProcessFaultBuffer();
	}
	m_image_heap.RunGarbageCollector();
	m_texture_cache.ProcessDownloadImages();
	{
		KYTY_HOST_SCOPE("gc.textures");
		m_texture_cache.RunGarbageCollector();
	}
	{
		KYTY_HOST_SCOPE("gc.buffers");
		m_buffer_cache.RunGarbageCollector();
	}
	if (m_ray_tracing) {
		m_ray_tracing->RunGarbageCollector();
	}
}

void RenderContext::AddInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it != m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.push_back({eq, event_id});
}

void RenderContext::DeleteInterruptEq(LibKernel::EventQueue::KernelEqueue eq, int event_id) {
	Common::LockGuard lock(m_interrupt_mutex);

	auto it = std::find_if(
	    m_interrupt_eqs.begin(), m_interrupt_eqs.end(),
	    [eq, event_id](const auto& entry) { return entry.eq == eq && entry.event_id == event_id; });
	if (it == m_interrupt_eqs.end()) {
		return;
	}

	m_interrupt_eqs.erase(it);
}

void RenderContext::TriggerInterrupt(int event_id, uint32_t context_id) {
	std::vector<InterruptEqRegistration> registrations;
	{
		Common::LockGuard lock(m_interrupt_mutex);
		for (const auto& registration: m_interrupt_eqs) {
			if (registration.event_id == event_id) {
				registrations.push_back(registration);
			}
		}
	}

	const auto ident = static_cast<uintptr_t>(event_id);
	auto*      data  = reinterpret_cast<void*>((static_cast<uintptr_t>(context_id) << 16u) | ident);
	for (const auto& registration: registrations) {
		const auto result = LibKernel::EventQueue::KernelTriggerEvent(
		    registration.eq, ident, LibKernel::EventQueue::KERNEL_EVFILT_GRAPHICS, data);
		if (result == LibKernel::KERNEL_ERROR_EBADF || result == LibKernel::KERNEL_ERROR_ENOENT) {
			DeleteInterruptEq(registration.eq, registration.event_id);
			continue;
		}
		EXIT_NOT_IMPLEMENTED(result != OK);
	}
}

} // namespace Libs::Graphics
