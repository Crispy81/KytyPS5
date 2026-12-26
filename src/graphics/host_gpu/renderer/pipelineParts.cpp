#include "graphics/host_gpu/renderer/pipelineParts.h"

#include "common/debugCounters.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/stringUtils.h"
#include "graphics/host_gpu/graphicContext.h"
#include "graphics/host_gpu/renderer/computePipeline.h"
#include "graphics/host_gpu/renderer/shaderPrepare.h"

#include <cinttypes>
#include <cstdlib>
#include <fmt/format.h>
#include <limits>
#include <optional>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto ReportInterval = std::chrono::seconds {5};
constexpr auto ChangeInterval = std::chrono::seconds {2};

std::atomic<bool>                    g_compare_joined {false};
std::array<std::atomic<uint64_t>, 2> g_compare_ns {};

using Clock = std::chrono::steady_clock;

uint64_t MicrosSince(Clock::time_point start) {
	return static_cast<uint64_t>(
	    std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count());
}

int RequestedLevel() {
	static const int level = [] {
		const char* text = std::getenv("KYTY_PIPELINE_HALVES");
		return text != nullptr && *text >= '1' && *text <= '3' ? *text - '0' : 0;
	}();
	return level;
}

std::string DriverCacheSignature(const vk::PhysicalDeviceProperties& properties) {
	constexpr char hex[] = "0123456789abcdef";
	std::string    uuid(VK_UUID_SIZE * 2, '0');
	for (size_t i = 0; i < VK_UUID_SIZE; i++) {
		uuid[i * 2]     = hex[properties.pipelineCacheUUID[i] >> 4u];
		uuid[i * 2 + 1] = hex[properties.pipelineCacheUUID[i] & 0xfu];
	}
	// Driver cache entries already distinguish shader code and pipeline state across builds.
	return fmt::format("KytyPC2:{:08x}:{:08x}:{:08x}:{}\n", properties.vendorID,
	                   properties.deviceID, properties.driverVersion, uuid);
}

} // namespace

namespace HalvesCompare {
bool Joined() { return g_compare_joined.load(std::memory_order_relaxed); }
void AddCardTime(bool joined, uint64_t ns) { g_compare_ns[joined ? 1 : 0] += ns; }
} // namespace HalvesCompare

std::shared_ptr<const std::vector<uint32_t>> KeepSpirv(const std::vector<uint32_t>& spirv) {
	static const bool keep = PreparedPipelines::Requested();
	return keep ? std::make_shared<const std::vector<uint32_t>>(spirv) : nullptr;
}

std::filesystem::path PreparedCachePath(const std::string& title_id) {
	return std::filesystem::path("_PipelineCache") / (title_id + ".prepared.bin");
}

std::vector<uint8_t> ReadDriverCacheFile(const GraphicContext&        graphics,
                                         const std::filesystem::path& path, std::string& problem) {
	problem.clear();
	Common::File file(path, Common::File::Mode::Read);
	const auto   file_size = file.IsInvalid() ? 0 : file.Size();
	const auto   signature = DriverCacheSignature(graphics.physical_device_properties);
	uint64_t     payload_hash = 0;
	if (file_size < signature.size() + sizeof(payload_hash) ||
	    file_size > std::numeric_limits<uint32_t>::max()) {
		file.Close();
		problem = "invalid file size";
		return {};
	}
	std::string          cached_signature(signature.size(), '\0');
	std::vector<uint8_t> payload(file_size - signature.size() - sizeof(payload_hash));
	uint32_t             signature_read = 0;
	uint32_t             hash_read      = 0;
	uint32_t             payload_read   = 0;
	file.Read(cached_signature.data(), static_cast<uint32_t>(cached_signature.size()),
	          &signature_read);
	file.Read(&payload_hash, sizeof(payload_hash), &hash_read);
	file.Read(payload.data(), static_cast<uint32_t>(payload.size()), &payload_read);
	file.Close();
	if (signature_read != cached_signature.size() || hash_read != sizeof(payload_hash) ||
	    payload_read != payload.size() || cached_signature != signature ||
	    XXH3_64bits(payload.data(), payload.size()) != payload_hash) {
		problem = "driver or data mismatch";
		return {};
	}
	return payload;
}

bool WriteDriverCacheFile(const GraphicContext& graphics, const std::filesystem::path& path,
                          std::span<const uint8_t> payload) {
	auto       prefix       = DriverCacheSignature(graphics.physical_device_properties);
	const auto payload_hash = XXH3_64bits(payload.data(), payload.size());
	prefix.append(reinterpret_cast<const char*>(&payload_hash), sizeof(payload_hash));
	if (payload.size() > std::numeric_limits<uint32_t>::max() ||
	    !Common::File::CreateDirectories(path.parent_path())) {
		return false;
	}
	auto temp_path = path;
	temp_path += ".tmp";
	Common::File file;
	uint32_t     prefix_written  = 0;
	uint32_t     payload_written = 0;
	if (file.Create(temp_path)) {
		file.Write(prefix.data(), static_cast<uint32_t>(prefix.size()), &prefix_written);
		file.Write(payload.data(), static_cast<uint32_t>(payload.size()), &payload_written);
	}
	const bool flushed = !file.IsInvalid() && file.Flush();
	file.Close();
	if (prefix_written != prefix.size() || payload_written != payload.size() || !flushed) {
		return false;
	}
	std::error_code error;
	std::filesystem::rename(temp_path, path, error);
	return !error;
}

size_t PreparedPipelines::KeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

bool PreparedPipelines::Requested() { return RequestedLevel() != 0 || ShaderPrepare::Enabled(); }

int PreparedPipelines::Level(const GraphicContext& graphics) {
	return graphics.pipeline_library_enabled && graphics.pipeline_library_fast_linking &&
	               graphics.pipeline_cache_control_enabled
	           ? RequestedLevel()
	           : 0;
}

bool MeshPartsEnabled(const GraphicContext& graphics) {
	static const bool off = [] {
		const char* text = std::getenv("KYTY_HALVES_MESH");
		return text != nullptr && *text == '0';
	}();
	return graphics.mesh_shader_enabled && !off;
}

vk::ShaderStageFlags PartPushStages(const GraphicContext& graphics) {
	vk::ShaderStageFlags stages =
	    vk::ShaderStageFlagBits::eVertex | vk::ShaderStageFlagBits::eFragment;
	if (MeshPartsEnabled(graphics)) stages |= vk::ShaderStageFlagBits::eMeshEXT;
	return stages;
}

PreparedPipelines::PreparedPipelines(GraphicContext& graphics, vk::PipelineCache driver_cache,
                                     const std::string&         title_id,
                                     ShaderPrepare::ListModules modules)
    : m_graphics(graphics), m_driver_cache(driver_cache), m_next_report(Clock::now()),
      m_modules(std::move(modules)) {
	LOGF("Pipeline halves: requested %d, level %d (libraries %d, fast joining %d, cache control %d, "
	     "geometry %d)\n",
	     RequestedLevel(), Level(graphics), graphics.pipeline_library_enabled ? 1 : 0,
	     graphics.pipeline_library_fast_linking ? 1 : 0,
	     graphics.pipeline_cache_control_enabled ? 1 : 0, MeshPartsEnabled(graphics) ? 1 : 0);
	const auto path = PreparedCachePath(title_id);
	if (title_id.empty() || !graphics.pipeline_cache_control_enabled ||
	    !Common::File::IsFileExisting(path)) {
		Log::WriteToConsoleAndLog("Prepared shaders: none for this game\n");
		return;
	}
	m_loader = std::jthread([this, path, title_id] { Load(path, title_id); });
}

PreparedPipelines::~PreparedPipelines() {
	if (m_loader.joinable()) m_loader.join();
	Report();
	const auto device = m_graphics.device;
	for (const auto& parts: m_parts) {
		for (const auto& [key, part]: parts) {
			device.destroyPipeline(part->pipeline, nullptr);
			device.destroyPipelineLayout(part->layout, nullptr);
			device.destroyDescriptorSetLayout(part->set, nullptr);
		}
	}
	for (const auto& [key, layout]: m_layouts) {
		device.destroyPipelineLayout(layout, nullptr);
	}
	device.destroyPipelineCache(vk::PipelineCache {m_prepared.load()}, nullptr);
}

void PreparedPipelines::Load(const std::filesystem::path& path, const std::string& title_id) {
	const auto  start = Clock::now();
	std::string problem;
	const auto  bytes = ReadDriverCacheFile(m_graphics, path, problem);
	if (bytes.empty()) {
		Log::WriteToConsoleAndLog(fmt::format("Prepared shaders: {} not used ({})\n",
		                                      Common::PathToString(path), problem));
		return;
	}
	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize   = bytes.size();
	create.pInitialData      = bytes.data();
	vk::PipelineCache cache  = nullptr;
	const auto        result = m_graphics.device.createPipelineCache(&create, nullptr, &cache);
	if (result != vk::Result::eSuccess) {
		Log::WriteToConsoleAndLog(
		    fmt::format("Prepared shaders: rejected by the driver ({})\n", vk::to_string(result)));
		return;
	}
	m_misses.Load(title_id); // Before anything can miss.
	m_prepared.store(static_cast<VkPipelineCache>(cache), std::memory_order_release);
	Log::WriteToConsoleAndLog(fmt::format("Prepared shaders: {:.0f} MB loaded in {:.1f} s\n",
	                                      static_cast<double>(bytes.size()) / 1e6,
	                                      static_cast<double>(MicrosSince(start)) / 1e6));
}

PreparedPipelines::Part* PreparedPipelines::GetPart(PipelinePart kind, const GraphicsPipelineKey& key,
                                                    const ShaderModule* module, bool compile,
                                                    bool wait) {
	const auto index = static_cast<size_t>(kind);
	Part*      part  = nullptr;
	{
		std::scoped_lock lock(m_mutex);
		auto&            entry = m_parts[index][key];
		if (entry == nullptr) entry = std::make_unique<Part>();
		part = entry.get();
	}
	std::unique_lock lock(part->mutex, std::defer_lock);
	if (wait) {
		lock.lock();
	} else if (!lock.try_lock()) {
		return nullptr; // Another thread is building it.
	}
	if (part->pipeline) return part;
	const bool shader = module != nullptr &&
	                    (kind == PipelinePart::Vertex || kind == PipelinePart::Pixel);
	if (!shader) {
		// Nothing to compile. The vertex input still needs `module` for its formats.
		if (kind == PipelinePart::Pixel) {
			if (!part->set) part->set = CreatePartSetLayout(m_graphics, nullptr);
			part->layout = CreatePartLayout(m_graphics, nullptr, part->set);
		}
		part->pipeline = CreatePipelinePart(m_graphics, kind, key, module, nullptr, part->layout,
		                                    nullptr, false);
		return part;
	}
	const vk::PipelineCache prepared {m_prepared.load(std::memory_order_acquire)};
	if ((part->missing && !compile) || module->spirv == nullptr) return nullptr;
	if (!part->layout) {
		part->set = CreatePartSetLayout(m_graphics, module);
		part->layout = kind == PipelinePart::Vertex
		                   ? CreatePartLayout(m_graphics, part->set, nullptr)
		                   : CreatePartLayout(m_graphics, nullptr, part->set);
	}
	const auto code   = CompileSPV(PartCode(kind, *module->spirv), m_graphics.device);
	const auto create = [&](vk::PipelineCache cache, bool cached_only) {
		return CreatePipelinePart(m_graphics, kind, key, module, code, part->layout, cache,
		                          cached_only);
	};
	auto& counts = m_counts[index];
	if (!part->missing) {
		if (prepared) part->pipeline = create(prepared, true);
		const bool miss = prepared && !part->pipeline;
		// A worker may have built it in an earlier run.
		if (!part->pipeline && m_driver_cache) part->pipeline = create(m_driver_cache, true);
		if (miss) {
			const auto& fixed = key.static_params;
			m_misses.Add(*module,
			             kind == PipelinePart::Pixel
			                 ? fmt::format("samples={},{},{}", fixed.samples,
			                               fixed.sample_shading_enable ? 1 : 0,
			                               fixed.alpha_to_coverage_enable ? 1 : 0)
			                 : fmt::format("raster={},{},{},{}", fixed.negative_one_to_one ? 1 : 0,
			                               fixed.depth_clip_enable ? 1 : 0,
			                               fixed.provoking_vtx_last ? 1 : 0,
			                               static_cast<uint32_t>(fixed.polygon_mode)),
			             static_cast<bool>(part->pipeline));
		}
		if (part->pipeline) {
			counts.cached++;
		} else {
			// Asked again once the prepared cache is there.
			part->missing = prepared || !m_loader.joinable();
			counts.missing++;
		}
	}
	if (!part->pipeline && compile) {
		part->pipeline = create(m_driver_cache, false);
		counts.compiled++;
	}
	m_graphics.device.destroyShaderModule(code, nullptr);
	return part->pipeline ? part : nullptr;
}

vk::PipelineLayout PreparedPipelines::GetLayout(const Part& vertex, const Part& pixel) {
	const std::array<VkDescriptorSetLayout, 2> sets {vertex.set, pixel.set};
	std::scoped_lock                           lock(m_mutex);
	auto& layout = m_layouts[XXH3_64bits(sets.data(), sizeof(sets))];
	if (!layout) layout = CreatePartLayout(m_graphics, vertex.set, pixel.set);
	return layout;
}

bool PreparedPipelines::Join(PipelineCache::Pipeline& pipeline, const GraphicsPipelineKey& key,
                             const std::array<const ShaderModule*, 4>& stages, Compile compile) {
	// Only plain vertex, geometry and pixel shaders are built apart.
	if (stages[0] == nullptr) return false;
	const bool mesh = stages[0]->info.stage == ShaderType::Mesh;
	if ((mesh ? stages[0]->mesh_task || !MeshPartsEnabled(m_graphics)
	          : stages[0]->info.stage != ShaderType::Vertex) ||
	    stages[1] != nullptr || stages[2] != nullptr || key.static_params.patch_control_points != 0) {
		return false;
	}
	const bool wait = compile != Compile::Never;
	const auto get  = [&](PipelinePart part, const ShaderModule* module, bool may_compile) {
		return GetPart(part, PartKey(part, key), module, may_compile, wait);
	};
	const auto* vertex = get(PipelinePart::Vertex, stages[0], compile == Compile::Always);
	if (vertex == nullptr) return false;
	const auto* pixel = get(PipelinePart::Pixel, stages[3], wait);
	if (pixel == nullptr) return false;
	const auto* input = mesh ? nullptr : get(PipelinePart::VertexInput, stages[0], true);
	if (input == nullptr && !mesh) return false;
	const auto* output = get(PipelinePart::Output, nullptr, true);
	if (output == nullptr) return false;

	const auto                        start = Clock::now();
	const auto                        layout = GetLayout(*vertex, *pixel);
	const std::array<vk::Pipeline, 4> parts {mesh ? nullptr : input->pipeline, vertex->pipeline,
	                                         pixel->pipeline, output->pipeline};
	pipeline                 = {};
	pipeline.pipeline        = JoinPipelineParts(
	    m_graphics, std::span<const vk::Pipeline>(parts).subspan(mesh ? 1u : 0u), layout);
	pipeline.pipeline_layout = layout;
	pipeline.push_stages     = PartPushStages(m_graphics);
	pipeline.uses_image_heap =
	    stages[0]->info.info.uses_image_heap ||
	    (stages[3] != nullptr && stages[3]->info.info.uses_image_heap);
	pipeline.part_sets = {vertex->set, pixel->set};
	pipeline.joined    = true;
	m_joined++;
	m_join_us += MicrosSince(start);
	return true;
}

vk::Pipeline PreparedPipelines::Compute(vk::PipelineLayout layout, const ShaderModule& module) {
	const vk::PipelineCache prepared {m_prepared.load(std::memory_order_acquire)};
	if (!prepared) return nullptr;
	const auto pipeline =
	    CreateComputePipeline(m_graphics, layout, ComputePipelineSource(module), prepared,
	                          vk::PipelineCreateFlagBits::eFailOnPipelineCompileRequired);
	(pipeline ? m_compute.cached : m_compute.missing)++;
	if (!pipeline) m_misses.Add(module, "", false);
	return pipeline;
}

void PreparedPipelines::NoteDraw(bool joined) {
	(joined ? m_joined_draws : m_whole_draws)++;
	if (((m_joined_draws + m_whole_draws) & 0xffu) != 0) return;
	const auto now = Clock::now();
	if (Level(m_graphics) == 3 && now >= m_next_change) {
		m_next_change = now + ChangeInterval;
		Alternate();
	}
	if (now >= m_next_report) {
		m_next_report = now + ReportInterval;
		Report();
	}
}

void PreparedPipelines::Alternate() {
	const bool joined = HalvesCompare::Joined();
	const auto flips  = Common::DebugCounters::Get(Common::DebugCounters::Counter::FlipsRequested);
	m_frames[joined ? 1 : 0] += m_flips != 0 ? flips - m_flips : 0;
	m_flips = flips;
	g_compare_joined.store(!joined, std::memory_order_relaxed);
	if (!joined) return;
	// A pair of turns is complete. The last few command buffers of a turn are counted late.
	const auto mean = [&](size_t kind) {
		const auto ns = g_compare_ns[kind].load() - m_card_ns[kind];
		return m_frames[kind] != 0 ? static_cast<double>(ns) / 1e6 / static_cast<double>(m_frames[kind])
		                           : 0.0;
	};
	LOGF("Pipeline halves: card time per frame: joined %.2f ms (%" PRIu64
	     " frames), whole %.2f ms (%" PRIu64 " frames)\n",
	     mean(1), m_frames[1], mean(0), m_frames[0]);
	for (size_t kind = 0; kind < 2u; kind++) m_card_ns[kind] = g_compare_ns[kind].load();
	m_frames = {};
}

void PreparedPipelines::Report() {
	m_misses.Write(m_modules);
	const auto part = [&](PipelinePart kind) {
		const auto& counts = m_counts[static_cast<size_t>(kind)];
		return fmt::format("{} cached {} missing {} built", counts.cached.load(),
		                   counts.missing.load(), counts.compiled.load());
	};
	const auto joined = m_joined.load();
	auto       text   = fmt::format(
        "Pipeline halves: joined {} ({:.2f} ms each), {} without a wait, {} changed to whole; "
	            "vertex {}; pixel {}; compute {} cached {} missing",
        joined, joined != 0 ? static_cast<double>(m_join_us.load()) / 1000.0 / joined : 0.0,
        m_instant, m_swapped, part(PipelinePart::Vertex), part(PipelinePart::Pixel),
        m_compute.cached.load(), m_compute.missing.load());
	if (text == m_last_report && m_joined_draws == 0) return;
	LOGF("%s; draws joined %" PRIu64 " whole %" PRIu64 "\n", text.c_str(), m_joined_draws,
	     m_whole_draws);
	m_last_report  = std::move(text);
	m_joined_draws = 0;
	m_whole_draws  = 0;
}

} // namespace Libs::Graphics
