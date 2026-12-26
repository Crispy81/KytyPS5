#include "graphics/host_gpu/renderer/pipeline/pipelineCache.h"

#include "common/liveSwitches.h"
#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/hostProfile.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/threads.h"
#include "graphics/guest_gpu/gpu_format.h"
#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/host_gpu/renderer/bindingMemo.h"
#include "graphics/host_gpu/renderer/computePipeline.h"
#include "graphics/host_gpu/renderer/srtFingerprint.h"
#include "graphics/host_gpu/renderer/debug.h"
#include "graphics/host_gpu/renderer/helperPass.h"
#include "graphics/host_gpu/renderer/image/imageView.h"
#include "graphics/host_gpu/renderer/image/textureCommon.h"
#include "graphics/host_gpu/renderer/cache/textureCache.h"
#include "graphics/host_gpu/renderer/cache/traceCapture.h"
#include "graphics/host_gpu/renderer/pipeline/blendMapping.h"
#include "graphics/host_gpu/renderer/pipelineParts.h"
#include "graphics/host_gpu/renderer/render.h"
#include "graphics/host_gpu/renderer/renderContext.h"
#include "graphics/host_gpu/renderer/shaderPrepare.h"
#include "graphics/shader/recompiler/ShaderRecompiler.h"
#include "graphics/shader/recompiler/ir/passes/ResourceMaterialization.h"
#include "graphics/shader/recompiler/ir/passes/SrtWalker.h"
#include "graphics/shader/recompiler/Tessellation.h"
#include "graphics/shader/recompiler/ir/Serialize.h"
#include "graphics/shader/shaderCompiler.h"
#include "kernel/memory.h"
#include "loader/systemContent.h"

#include <chrono>
#include <cinttypes>
#include <mutex>
#include <string>
#include <unordered_map>
#include <thread>
#include <type_traits>
#include <functional>
#include <deque>
#include <condition_variable>
#include <set>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fmt/format.h>
#include <limits>
#include <ranges>
#include <span>
#include <spirv-tools/libspirv.hpp>
#include <utility>
#include <vector>
#include <xxhash.h>

namespace Libs::Graphics {

namespace {

constexpr auto DriverCacheSaveInterval = std::chrono::minutes {1};

uint8_t RemapSourceAlphaFactor(uint8_t factor) {
	switch (static_cast<Prospero::BlendFactor>(factor)) {
		case Prospero::BlendFactor::kSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Alpha);
		case Prospero::BlendFactor::kOneMinusSrcAlpha:
			return static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
		default: return factor;
	}
}

vk::PolygonMode ResolvePolygonMode(const HW::ModeControl& mode, bool cull_front, bool cull_back) {
	// PA_SU_SC_MODE_CNTL.POLY_MODE disables both per-face modes when it is zero.
	if (mode.poly_mode == 0) {
		return vk::PolygonMode::eFill;
	}
	EXIT_NOT_IMPLEMENTED(mode.poly_mode != 1);
	if (cull_front && cull_back) {
		return vk::PolygonMode::eFill;
	}
	if (!cull_front && !cull_back && mode.polymode_front_ptype != mode.polymode_back_ptype) {
		EXIT("Pipeline: different polygon modes for two visible faces are unsupported\n");
	}
	// Vulkan has one polygon mode. A culled face does not constrain that mode.
	const auto polygon_mode = cull_front ? mode.polymode_back_ptype : mode.polymode_front_ptype;
	switch (polygon_mode) {
		case 0: return vk::PolygonMode::ePoint;
		case 1: return vk::PolygonMode::eLine;
		case 2: return vk::PolygonMode::eFill;
		default: EXIT("Pipeline: invalid polygon mode %u\n", polygon_mode);
	}
}

std::string PipelineCacheTitleId() {
	std::string title_id;
	if ((!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) &&
	    (!Loader::SystemContentParamSfoGetString("CONTENT_ID", &title_id) || title_id.empty())) {
		return {};
	}
	if (!std::ranges::all_of(title_id, [](unsigned char c) {
		    return std::isalnum(c) != 0 || c == '-' || c == '_';
	    })) {
		return {};
	}
	return title_id;
}

template <typename... Args>
void PipelineCacheLog(fmt::format_string<Args...> format, Args&&... args) {
	auto message = fmt::format(format, std::forward<Args>(args)...);
	message += '\n';
	Log::WriteToConsoleAndLog(message);
}

// KYTY_SKIP_SHADERS=<hex hash>[,...]: workaround for compute shaders the recompiler cannot
// translate yet; their dispatches are skipped, so that pass's output is missing.
bool SkipComputeShader(uint64_t hash) {
	static const std::vector<uint64_t> skip_hashes = [] {
		std::vector<uint64_t> hashes;
		if (const char* text = std::getenv("KYTY_SKIP_SHADERS"); text != nullptr) {
			for (const char* cursor = text; *cursor != '\0';) {
				char* end = nullptr;
				const auto value = std::strtoull(cursor, &end, 16);
				if (end == cursor) break;
				hashes.push_back(value);
				cursor = *end == ',' ? end + 1 : end;
			}
		}
		return hashes;
	}();
	return std::ranges::find(skip_hashes, hash) != skip_hashes.end();
}

bool ReadShaderGuestMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Scalar and unformatted buffer dependencies use the same backing as native raw loads.
	// Image synchronization belongs to formatted buffer bindings, not these reads.
	return !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBufferBacking(address, values.data(), values.size_bytes(),
	                                                     "shader-scalar-read");
}

bool ReadShaderCodeMemory(void*, uint64_t address, std::span<uint32_t> values) {
	// Callee code is CPU-written. A GPU-dirty mark on its pages comes from a writable binding that
	// covers the code, so the backing holds the code without a GPU sync (KYTY_SHADER_CODE_SYNC=1
	// restores the synchronized read).
	static const bool sync = [] {
		const char* value = std::getenv("KYTY_SHADER_CODE_SYNC");
		return value != nullptr && value[0] == '1';
	}();
	return !sync && !values.empty() &&
	       Libs::LibKernel::Memory::TryReadBacking(address, values.data(), values.size_bytes());
}

void DumpShader(std::span<const uint32_t> words, const std::string& name) {
	if (!Config::GraphicsDebugDumpEnabled()) {
		return;
	}
	const auto path = Config::GetShaderLogFolder() / name;
	Common::File::CreateDirectories(path.parent_path());
	Common::File file(path);
	if (file.IsInvalid()) {
		const auto path_text = Common::PathToString(path);
		LOGF_COLOR(Log::Color::BrightRed, "Can't create file: %s\n", path_text.c_str());
		return;
	}
	file.Write(words.data(), words.size_bytes());
}

void ValidateShaderSpirv(const char* stage, uint64_t shader_hash,
                         const std::vector<uint32_t>& spirv, bool maintenance8_enabled) {
	if (!Config::ShaderValidationEnabled()) {
		return;
	}
	spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
	std::string          messages;
	tools.SetMessageConsumer([&messages](spv_message_level_t, const char*,
	                                     const spv_position_t& position, const char* message) {
		messages += fmt::format("{}: {} ({}) {}\n", static_cast<int>(position.line),
		                        static_cast<int>(position.column), static_cast<int>(position.index),
		                        message);
	});
	spvtools::ValidatorOptions validator_options;
	validator_options.SetAllowOffsetTextureOperand(maintenance8_enabled);
	if (tools.Validate(spirv.data(), spirv.size(), validator_options)) {
		return;
	}
	spvtools::SpirvTools disassembler(SPV_ENV_VULKAN_1_2);
	std::string          text;
	disassembler.Disassemble(spirv, &text,
	                         static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_NO_HEADER) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_FRIENDLY_NAMES) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COMMENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_INDENT) |
	                             static_cast<uint32_t>(SPV_BINARY_TO_TEXT_OPTION_COLOR));
	LOGF("%s\n", text.c_str());
	EXIT("ShaderRecompiler %s SPIR-V validation failed hash=0x%016" PRIx64 ":\n%s", stage,
	     shader_hash, messages.c_str());
}

// KYTY_ASYNC_PIPELINES (on; =0 turns it off): new graphics pipelines are created on worker threads, and draws that
// need one skip until it is ready, instead of the GPU thread stalling on the driver compile.
// Resource specialization failures skip work; the first few of each go to the log users send.
// The shader whose resources are being materialized on this thread, for the failure log.
thread_local uint64_t t_materialize_hash = 0;

void LogSpecializationFailure(std::string_view message) {
	static std::mutex                               mutex;
	static std::unordered_map<std::string, uint32_t> counts;
	std::scoped_lock                                lock {mutex};
	const auto key = fmt::format("{:016x} {}", t_materialize_hash, message);
	if (counts.size() < 512 && ++counts[key] <= 3u) {
		LOGF("Warning: shader resource specialization failed: shader=%016" PRIx64 " %.*s\n",
		     t_materialize_hash, static_cast<int>(message.size()), message.data());
	}
	// Only the first three of each are logged above: this counts every failure (each one skips
	// work) and names the shaders that failed, every 5 s while failures continue.
	static uint64_t                                  failures = 0;
	static std::unordered_map<uint64_t, uint64_t>    by_shader;
	static auto last = std::chrono::steady_clock::now();
	failures++;
	if (by_shader.size() < 4096) by_shader[t_materialize_hash]++;
	const auto now     = std::chrono::steady_clock::now();
	const auto seconds = std::chrono::duration<double>(now - last).count();
	if (seconds >= 5.0) {
		std::vector<std::pair<uint64_t, uint64_t>> top(by_shader.begin(), by_shader.end());
		std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
		std::string names;
		for (size_t i = 0; i < top.size() && i < 8; i++) {
			names += fmt::format(" {:016x}={}", top[i].first, top[i].second);
		}
		LOGF("SpecFailures: %.1f/s over %.0f s from %zu shaders, top:%s\n",
		     static_cast<double>(failures) / seconds, seconds, by_shader.size(), names.c_str());
		failures = 0;
		by_shader.clear();
		last = now;
	}
}

bool AsyncPipelinesEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_ASYNC_PIPELINES");
		return text == nullptr || *text != '0'; // On unless set to 0.
	}();
	return enabled;
}

bool AsyncShadersEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_ASYNC_SHADERS");
		return text == nullptr || *text != '0'; // On unless set to 0.
	}();
	return enabled;
}

class PipelineWorkers {
public:
	// A queued job runs once, on a worker or, when a draw must not wait behind the queue, on the
	// thread that needs it (RunNow).
	struct Task {
		std::function<void()> run;
		std::atomic<bool>     claimed {false};
	};
	using Handle = std::shared_ptr<Task>;

	static PipelineWorkers& Get() {
		static PipelineWorkers workers;
		return workers;
	}
	Handle Submit(std::function<void()> job) {
		auto task = std::make_shared<Task>();
		task->run = std::move(job);
		{
			std::scoped_lock lock(m_mutex);
			m_jobs.push_back(task);
		}
		m_cv.notify_one();
		return task;
	}
	// A job that only improves on something a draw already has: it runs while a worker is left
	// for the others.
	Handle SubmitLow(std::function<void()> job) {
		auto task = std::make_shared<Task>();
		task->run = std::move(job);
		{
			std::scoped_lock lock(m_mutex);
			m_low.push_back(task);
		}
		m_cv.notify_one();
		return task;
	}
	// False when the job has started or run.
	static bool Cancel(const Handle& task) {
		if (task == nullptr || task->claimed.exchange(true)) {
			return false;
		}
		task->run = nullptr;
		return true;
	}
	// Runs a job that no worker has started yet on the calling thread; false when one has.
	static bool RunNow(const Handle& task) {
		if (task == nullptr || task->claimed.exchange(true)) {
			return false;
		}
		task->run();
		task->run = nullptr; // It may hold what holds the task.
		return true;
	}

private:
	PipelineWorkers() {
		const auto count = std::clamp(std::thread::hardware_concurrency() / 4u, 1u, 4u);
		m_low_limit      = std::max(1u, count / 2u);
		for (uint32_t i = 0; i < count; i++) {
			std::thread([this] { Run(); }).detach();
		}
	}
	void Run() {
		for (;;) {
			Handle task;
			bool   low = false;
			{
				std::unique_lock lock(m_mutex);
				m_cv.wait(lock, [this] {
					return !m_jobs.empty() || (!m_low.empty() && m_low_running < m_low_limit);
				});
				low         = m_jobs.empty();
				auto& queue = low ? m_low : m_jobs;
				task        = std::move(queue.front());
				queue.pop_front();
				if (low) m_low_running++;
			}
			RunNow(task);
			if (low) {
				{
					std::scoped_lock lock(m_mutex);
					m_low_running--;
				}
				m_cv.notify_one();
			}
		}
	}
	std::mutex         m_mutex;
	std::condition_variable m_cv;
	std::deque<Handle> m_jobs;
	std::deque<Handle> m_low;
	uint32_t           m_low_running = 0;
	uint32_t           m_low_limit   = 1;
};

// KYTY_FAST_COMPUTE=1: a compute shader met for the first time runs in a version compiled without
// optimization, which the driver delivers sooner, until a worker has made the full one.
class FastCompute {
public:
	[[nodiscard]] static bool Enabled() {
		static const bool enabled = [] {
			const char* text = std::getenv("KYTY_FAST_COMPUTE");
			return text != nullptr && *text != '\0' && *text != '0';
		}();
		return enabled;
	}

	// The pipeline to use now; the full one arrives with TakeFinished.
	vk::Pipeline Create(const GraphicContext& graphics, uint64_t id, vk::PipelineLayout layout,
	                    const ComputePipelineSource& source, vk::PipelineCache driver_cache) {
		const auto start = Clock::now();
		const auto quick = CreateComputePipeline(graphics, layout, source, driver_cache,
		                                         vk::PipelineCreateFlagBits::eDisableOptimization);
		m_quick_ms += MsSince(start);
		m_quick_count++;
		{
			std::scoped_lock lock(m_mutex);
			m_running++;
		}
		PipelineWorkers::Get().Submit([this, &graphics, id, layout, source, driver_cache] {
			const auto full_start = Clock::now();
			const auto full       = CreateComputePipeline(graphics, layout, source, driver_cache);
			const auto ms         = MsSince(full_start);
			// Notified under the lock: WaitIdle's caller may destroy the device afterwards.
			std::scoped_lock lock(m_mutex);
			m_finished.push_back({id, full, ms});
			m_finished_count.store(m_finished.size(), std::memory_order_release);
			m_running--;
			m_idle.notify_all();
		});
		return quick;
	}

	// Calls adopt(id, pipeline) for every full pipeline made since the last call; it returns the
	// one replaced, which submitted work may still use, so it is kept until the end.
	template <typename Adopt>
	void TakeFinished(Adopt&& adopt) {
		if (m_finished_count.load(std::memory_order_acquire) == 0) {
			return;
		}
		std::vector<Finished> finished;
		{
			std::scoped_lock lock(m_mutex);
			finished.swap(m_finished);
			m_finished_count.store(0, std::memory_order_relaxed);
		}
		for (const auto& full: finished) {
			m_replaced.push_back(adopt(full.id, full.pipeline));
			m_full_ms += full.ms;
			m_full_count++;
		}
		LOGF("FastCompute: quick %" PRIu64 " in %.0f ms, full %" PRIu64 " in %.0f ms\n",
		     m_quick_count, m_quick_ms, m_full_count, m_full_ms);
	}

	void WaitIdle() {
		std::unique_lock lock(m_mutex);
		m_idle.wait(lock, [this] { return m_running == 0; });
	}
	void DestroyReplaced(vk::Device device) {
		for (const auto pipeline: m_replaced) {
			device.destroyPipeline(pipeline, nullptr);
		}
		m_replaced.clear();
	}

private:
	using Clock = std::chrono::steady_clock;
	struct Finished {
		uint64_t     id = 0;
		vk::Pipeline pipeline;
		double       ms = 0;
	};
	static double MsSince(Clock::time_point start) {
		return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
	}

	std::mutex              m_mutex;
	std::condition_variable m_idle;
	uint32_t                m_running = 0;
	std::vector<Finished>   m_finished;
	std::atomic<size_t>     m_finished_count {0};
	// The GPU thread's.
	std::vector<vk::Pipeline> m_replaced;
	uint64_t                  m_quick_count = 0;
	uint64_t                  m_full_count  = 0;
	double                    m_quick_ms    = 0;
	double                    m_full_ms     = 0;
};

FastCompute& GetFastCompute() {
	// Never destroyed: a worker may still run while the process ends.
	static auto* const instance = new FastCompute;
	return *instance;
}

} // namespace

struct PipelineCache::PendingModule {
	Program*              program = nullptr;
	ProgramKey            key;
	uint64_t              job     = 0;
	ShaderModule          module;
	std::vector<uint32_t> spirv;
	PipelineWorkers::Handle task;
};

// Names one compile job: a program, its specialization, push-data window and callee code.
static uint64_t ModuleJob(const auto& program, const auto& key,
                          const ShaderRecompiler::IR::PushData::Window& push_data) {
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            0u, program.specialization);
	inputs.Raw(&push_data, sizeof(push_data));
	const auto function_code = program.FunctionCode();
	inputs.Raw(function_code.data(), function_code.size_bytes());
	const auto* const program_address = &program;
	inputs.Raw(&program_address, sizeof(program_address));
	return XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());
}

template <typename InputInfo>
ShaderModule* PipelineCache::CompileModuleAsync(Program& program, const ProgramKey& key,
                                                ShaderRecompiler::CompileOptions       options,
                                                ShaderRecompiler::TranslateResult      translated,
                                                ShaderRecompiler::IR::PushData::Window push_data,
                                                const InputInfo&                       input_info) {
	const auto function_code = program.FunctionCode();
	const auto job           = ModuleJob(program, key, push_data);
	if (const auto found = m_pending_modules.find(job); found != m_pending_modules.end()) {
		// A draw that must not be dropped compiles a still-queued job itself.
		if (m_sync_compile) {
			PipelineWorkers::RunNow(found->second->task);
		}
		return nullptr;
	}
	auto pending     = std::make_shared<PendingModule>();
	pending->program = &program;
	pending->key     = key;
	pending->job     = job;
	pending->module.specialization = program.specialization;
	pending->module.function_code  = {function_code.begin(), function_code.end()};
	m_pending_modules.emplace(job, pending);
	// The worker keeps its own copies of everything the compile reads.
	auto info_copy = std::make_shared<InputInfo>(input_info);
	auto user_data = std::make_shared<std::vector<uint32_t>>(options.user_data.begin(),
	                                                         options.user_data.end());
	auto source    = std::make_shared<ShaderRecompiler::TranslateResult>(std::move(translated));
	pending->task = PipelineWorkers::Get().Submit([this, pending, info_copy, user_data, source, options,
	                               push_data]() mutable {
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
		                                         Common::DebugCounters::Counter::ShaderCompileNs,
		                                         Common::DebugCounters::Peak::ShaderCompileNs);
		const auto profile = SpirvProfile(m_graphics);
		options.profile    = &profile;
		options.user_data  = *user_data;
		if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			options.input_info.pixel = info_copy.get();
		} else {
			options.input_info.vertex = info_copy.get();
		}
		const auto& key    = pending->key;
		auto&       module = pending->module;
		auto result = ShaderRecompiler::CompileProgram(std::move(*source), options,
		                                               module.specialization, push_data);
		module.info = std::move(result.program).TakeCompiledInfo();
		ShaderRecompiler::IR::Writer id_inputs;
		ShaderRecompiler::IR::IoAll(id_inputs, key.stage, key.hash, key.user_data_count,
		                            key.static_state, module.info.bindings.push_data_start_dword,
		                            module.specialization);
		id_inputs.Raw(module.function_code.data(), module.function_code.size() * sizeof(uint32_t));
		module.id = XXH3_64bits(id_inputs.bytes.data(), id_inputs.bytes.size());
		ValidateShaderSpirv(ShaderRecompiler::StageName(key.stage), key.hash, result.spirv,
		                    profile.maintenance8);
		module.module = CompileSPV(result.spirv, m_graphics.device);
		if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
			if (info_copy->parameter_mode == ShaderPixelParameterMode::Rectangle) {
				module.rect_parameters = RectListParameters(*info_copy, module.info);
			}
		} else {
			if (key.stage == ShaderType::Mesh) {
				module.mesh_task = info_copy->indirect_draw;
			}
		}
		pending->spirv = std::move(result.spirv);
		module.spirv   = KeepSpirv(pending->spirv);
		std::scoped_lock lock(m_finished_mutex);
		m_finished_modules.push_back(pending);
		m_finished_count.fetch_add(1, std::memory_order_release);
	});
	if (m_sync_compile) {
		PipelineWorkers::RunNow(pending->task);
	}
	return nullptr;
}

namespace {
using Specialization = ShaderRecompiler::IR::ResourceSpecialization;

// The fields of two versions of one shader that differ, as "name a->b" items.
void DiffSpecialization(const Specialization& a, const Specialization& b,
                        std::vector<std::string>& out) {
	const auto field = [&](std::string name, uint64_t x, uint64_t y) {
		if (x != y) out.push_back(fmt::format("{} {:x}->{:x}", name, x, y));
	};
	const auto count = [&](const char* name, size_t x, size_t y) {
		if (x != y) out.push_back(fmt::format("{}.size {}->{}", name, x, y));
	};
	count("buffers", a.buffers.size(), b.buffers.size());
	for (size_t i = 0; i < std::min(a.buffers.size(), b.buffers.size()); i++) {
		const auto& x = a.buffers[i];
		const auto& y = b.buffers[i];
		const auto  n = fmt::format("buffers[{}].", i);
		field(n + "packed_stride", x.packed_stride, y.packed_stride);
		field(n + "descriptor_format", static_cast<uint64_t>(x.descriptor_format),
		      static_cast<uint64_t>(y.descriptor_format));
		field(n + "descriptor_swizzle", x.descriptor_swizzle, y.descriptor_swizzle);
		field(n + "zero_stride_oob", x.zero_stride_oob, y.zero_stride_oob);
		field(n + "scalar_empty", x.scalar_empty, y.scalar_empty);
		field(n + "indirect_root", x.indirect_root, y.indirect_root);
		field(n + "indirect_mapping_offset", x.indirect_mapping_offset, y.indirect_mapping_offset);
		field(n + "indirect_search_iterations", x.indirect_search_iterations,
		      y.indirect_search_iterations);
	}
	count("images", a.images.size(), b.images.size());
	for (size_t i = 0; i < std::min(a.images.size(), b.images.size()); i++) {
		const auto& x = a.images[i];
		const auto& y = b.images[i];
		const auto  n = fmt::format("images[{}].", i);
		field(n + "numeric_class", static_cast<uint64_t>(x.numeric_class),
		      static_cast<uint64_t>(y.numeric_class));
		field(n + "dimension", static_cast<uint64_t>(x.dimension), static_cast<uint64_t>(y.dimension));
		field(n + "mip_count", x.mip_count, y.mip_count);
		field(n + "conversion_format", static_cast<uint64_t>(x.conversion_format),
		      static_cast<uint64_t>(y.conversion_format));
		field(n + "shader_swizzle", x.shader_swizzle, y.shader_swizzle);
		field(n + "srgb_decode", static_cast<uint64_t>(x.srgb_decode),
		      static_cast<uint64_t>(y.srgb_decode));
		field(n + "indirect_root", x.indirect_root, y.indirect_root);
		field(n + "indirect_mapping_offset", x.indirect_mapping_offset, y.indirect_mapping_offset);
		field(n + "indirect_search_iterations", x.indirect_search_iterations,
		      y.indirect_search_iterations);
		field(n + "cube", x.cube, y.cube);
		field(n + "skip_degamma", x.skip_degamma, y.skip_degamma);
		field(n + "fmask", x.fmask, y.fmask);
		field(n + "heap", x.heap, y.heap);
	}
	count("samplers", a.samplers.size(), b.samplers.size());
	for (size_t i = 0; i < std::min(a.samplers.size(), b.samplers.size()); i++) {
		const auto& x = a.samplers[i];
		const auto& y = b.samplers[i];
		const auto  n = fmt::format("samplers[{}].", i);
		field(n + "indirect_root", x.indirect_root, y.indirect_root);
		field(n + "indirect_mapping_offset", x.indirect_mapping_offset, y.indirect_mapping_offset);
		field(n + "indirect_search_iterations", x.indirect_search_iterations,
		      y.indirect_search_iterations);
	}
}

bool ShaderVersionReportEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_PERF_LOG");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}
} // namespace

void PipelineCache::ReportShaderVersion(const ProgramKey& key, const ShaderModule& module) const {
	if (!ShaderVersionReportEnabled()) {
		return;
	}
	static uint32_t logged = 0;
	if (logged >= 4000u) {
		return;
	}
	// Every other version of this shader: other static states are other programs in the bucket.
	size_t                   versions = 0;
	std::vector<std::string> best;
	bool                     have_best = false;
	const auto bucket = m_program_cache.bucket(key);
	for (auto it = m_program_cache.begin(bucket); it != m_program_cache.end(bucket); ++it) {
		const auto& [other_key, other] = *it;
		if (other_key.hash != key.hash || other_key.stage != key.stage) {
			continue;
		}
		for (const auto& candidate: other.modules) {
			if (&candidate == &module) {
				continue;
			}
			versions++;
			std::vector<std::string> diff;
			if (other_key.user_data_count != key.user_data_count) {
				diff.push_back(fmt::format("user_data_count {}->{}", other_key.user_data_count,
				                           key.user_data_count));
			}
			const auto& xs = other_key.static_state;
			const auto& ys = key.static_state;
			if (xs.size() != ys.size()) {
				diff.push_back(fmt::format("static_state.size {}->{}", xs.size(), ys.size()));
			}
			for (size_t i = 0; i < std::min(xs.size(), ys.size()); i++) {
				if (xs[i] != ys[i]) {
					diff.push_back(fmt::format("static_state[{}] {:x}->{:x}", i, xs[i], ys[i]));
				}
			}
			const auto px = candidate.info.bindings.push_data_start_dword;
			const auto py = module.info.bindings.push_data_start_dword;
			if (px != py) diff.push_back(fmt::format("push_data_start {}->{}", px, py));
			if (candidate.function_code != module.function_code) diff.push_back("function_code");
			DiffSpecialization(candidate.specialization, module.specialization, diff);
			if (!have_best || diff.size() < best.size()) {
				best      = std::move(diff);
				have_best = true;
			}
		}
	}
	if (!have_best) {
		return;
	}
	logged++;
	std::string text;
	for (size_t i = 0; i < best.size() && i < 12u; i++) {
		text += (i == 0 ? "" : ", ") + best[i];
	}
	if (best.size() > 12u) {
		text += fmt::format(", +{} more", best.size() - 12u);
	}
	LOGF("ShaderVersion: %s %016" PRIx64 " version %zu, closest differs in %zu: %s\n",
	     ShaderRecompiler::StageName(key.stage), key.hash, versions + 1, best.size(),
	     best.empty() ? "nothing (same inputs)" : text.c_str());
}

void PipelineCache::AdoptFinishedModules() {
	if (m_finished_count.load(std::memory_order_acquire) == 0) {
		return;
	}
	std::vector<std::shared_ptr<PendingModule>> finished;
	{
		std::scoped_lock lock(m_finished_mutex);
		finished.swap(m_finished_modules);
		m_finished_count.store(0, std::memory_order_relaxed);
	}
	for (auto& pending: finished) {
		auto& program = *pending->program;
		auto& module  = program.modules.emplace_back(std::move(pending->module));
		ReportShaderVersion(pending->key, module);
		m_compiled[static_cast<size_t>(pending->key.stage)]++;
		if (program.call_source == nullptr) {
			StoreModule(pending->key, program, module, pending->spirv);
		}
		m_pending_modules.erase(pending->job);
	}
}

struct PipelineCache::PendingPipeline {
	std::mutex              mutex;
	std::condition_variable cv;
	bool                    done = false;
	Pipeline                result;
	PipelineWorkers::Handle task;
	// With a joined result: its stages, and the whole pipeline that takes over.
	std::array<std::shared_ptr<const ShaderModule>, 4> stages;
	std::atomic<bool>                                  whole_done {false};
	Pipeline                                           whole;
	PipelineWorkers::Handle                            whole_task;

	[[nodiscard]] std::array<const ShaderModule*, 4> Stages() const {
		std::array<const ShaderModule*, 4> result {};
		for (size_t i = 0; i < stages.size(); i++) result[i] = stages[i].get();
		return result;
	}
};

void PipelineCache::SubmitWhole(GraphicContext& graphics, vk::PipelineCache cache,
                                const std::shared_ptr<PendingPipeline>& pending,
                                const GraphicsPipelineKey&              key) {
	pending->whole_task = PipelineWorkers::Get().SubmitLow([pending, key, &graphics, cache] {
		CreatePipelineInternal(graphics, pending->whole, key, pending->Stages(), cache);
		pending->whole_done.store(true, std::memory_order_release);
	});
}

void PipelineCache::AdoptPendingPipeline(Pipeline& pipeline, bool wait) {
	const auto it = m_pending_pipelines.find(&pipeline);
	if (it == m_pending_pipelines.end()) {
		return;
	}
	auto& pending = *it->second;
	if (!pipeline.joined) {
		if (wait) {
			// A job no worker has started yet runs here rather than behind the queue.
			PipelineWorkers::RunNow(pending.task);
		}
		std::unique_lock lock(pending.mutex);
		if (!pending.done) {
			if (!wait) {
				return;
			}
			pending.cv.wait(lock, [&] { return pending.done; });
		}
		pipeline = pending.result;
		if (pipeline.joined && pending.whole_task != nullptr) {
			return; // The whole one follows.
		}
	} else {
		if (!pending.whole_done.load(std::memory_order_acquire)) {
			return;
		}
		if (PreparedPipelines::Level(m_graphics) == 3) {
			m_pairs.emplace(&pipeline, Pair {pipeline, pending.whole});
		} else {
			m_replaced.push_back(pipeline.pipeline);
			pipeline = pending.whole;
		}
		m_prepared->NoteSwap();
	}
	m_pending_pipelines.erase(it);
}

ShaderRecompiler::Spirv::Profile SpirvProfile(const GraphicContext& graphics) {
	// AMD GPUs (vendor 0x1002) run NMin/NMax as v_min/v_max, which give the guest's NaN and
	// signed-zero results; GLSL.std.450 alone does not order -0 below +0.
	return {.maintenance8           = graphics.maintenance8_enabled,
	        .native_float_min_max   = graphics.physical_device_properties.vendorID == 0x1002u,
	        .device_clock_period_ps = graphics.device_clock_period_ps,
	        .robust_buffer_access   = graphics.robust_buffer_access_enabled,
	        .r8_srgb_views          = graphics.r8_srgb_views,
	        .r8g8_srgb_views        = graphics.r8g8_srgb_views,
	        .relaxed_float          = Config::RelaxedShaderFloatEnabled(),
	        .invariant_position     = Config::InvariantVertexPositionEnabled(),
	        .shared_memory_fences   = Config::SharedMemoryFencesEnabled(),
	        .ray_query              = graphics.ray_query_enabled};
}

std::filesystem::path ShaderStorePath() {
	// A NaN trace bakes its buffer address into the traced shader, which must not be stored.
	if (KYTY_BUILD != KYTY_BUILD_RELEASE || !Config::ShaderCacheEnabled() ||
	    Config::GraphicsDebugDumpEnabled() || std::getenv("KYTY_NAN_TRACE_SHADER") != nullptr || std::getenv("KYTY_DUMP_SHADER_IR") != nullptr ||
	    std::getenv("KYTY_EXPORT_WATCH") != nullptr) {
		return {};
	}
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return {};
	}
	// Shaders compiled with a forced image-table row count are stored apart, so changing it
	// recompiles them.
	std::string name = title_id;
	if (const auto rows = Config::UnboundedImageTableRows(); rows != 0u) {
		name += ".rows" + std::to_string(rows);
	}
	if (Config::BranchPhiDescriptorsEnabled()) name += ".phi";
	if (Config::InvariantVertexPositionEnabled()) name += ".inv";
	if (Config::SharedMemoryFencesEnabled()) name += ".ldsf";
	return std::filesystem::path("_PipelineCache") / (name + ".shaders");
}

bool GraphicsPipelineKey::operator==(const GraphicsPipelineKey& other) const {
	return std::memcmp(this, &other, sizeof(*this)) == 0;
}

std::size_t PipelineCache::GraphicsPipelineKeyHash::operator()(const GraphicsPipelineKey& key) const {
	return XXH3_64bits(&key, sizeof(key));
}

std::span<const uint32_t> PipelineCache::Program::FunctionCode() const {
	return call_source
	    ? std::span<const uint32_t>(call_source->linked->code).subspan(call_source->code.size())
	    : std::span<const uint32_t>{};
}

bool PipelineCache::Program::RefreshCallSource(const ShaderRecompiler::IR::SrtRuntime& runtime) {
	const auto revision = call_source->revision;
	ShaderRecompiler::RefreshShaderSource(*call_source, runtime);
	resource_plan.source_reads = call_source->reads;
	return revision != call_source->revision;
}

namespace {

// KYTY_TRACE_SRT=<hex hash>[,...]: during a trace, log the values the CPU walker read from guest
// memory for those shaders' dispatches and draws (TraceSrt), which the shader sees as constants.
// KYTY_TRACE_SRT_ALWAYS=1: log those values on every dispatch and draw, not only during a trace
// (follows a value over time, e.g. a light direction that drifts).
bool TraceSrtWanted(uint64_t hash, bool any_time = false) {
	static thread_local LiveSwitches::HashList hashes("KYTY_TRACE_SRT");
	static thread_local LiveSwitches::Flag     always("KYTY_TRACE_SRT_ALWAYS");
	return !hashes.Empty() && (TextureCacheTraceActive() || (any_time && always.Value())) &&
	       hashes.Contains(hash);
}

// While set, the walker logs which path serves each word it reads (TraceWalk lines).
struct WalkerTraceScope {
	explicit WalkerTraceScope(bool enabled): active(enabled) {
		if (active) Libs::LibKernel::Memory::SetWalkerTrace(true);
	}
	~WalkerTraceScope() {
		if (active) Libs::LibKernel::Memory::SetWalkerTrace(false);
	}
	bool active;
};

void TraceSrtValues(uint64_t hash, const ShaderRecompiler::IR::ResourceSnapshot& resources) {
	if (!TraceSrtWanted(hash, true)) {
		return;
	}
	static const auto start = std::chrono::steady_clock::now();
	const auto        ms    = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start)
	                    .count();
	std::string words;
	words.reserve(resources.flattened_srt.size() * 9u);
	for (const auto word: resources.flattened_srt) {
		words += fmt::format(" {:08x}", word);
	}
	LOGF("TraceSrt shader=%016" PRIx64 " n=%zu t=%lld:%s\n", hash, resources.flattened_srt.size(),
	     static_cast<long long>(ms), words.c_str());
	std::string reads;
	for (const auto& [address, size]: resources.specialization_reads) {
		reads += fmt::format(" {:x}+{:x}", address, size);
	}
	if (!reads.empty()) {
		LOGF("TraceSrt shader=%016" PRIx64 " reads:%s\n", hash, reads.c_str());
	}
	// With KYTY_PAGE_HISTORY: the history of each constant block the shader points to in that
	// range, for empty blocks (the bug) and a few filled ones (for comparison).
	static std::vector<uint64_t> dumped;
	static uint32_t              empty_dumps = 0, filled_dumps = 0;
	const auto&                  flat = resources.flattened_srt;
	for (size_t i = 0; i + 1u < flat.size(); i++) {
		constexpr uint64_t BlockBytes = 0x110;
		const auto address = (uint64_t {flat[i + 1u]} << 32u) | flat[i];
		if ((address & 3u) != 0u || !Libs::LibKernel::Memory::PageHistoryCovers(address, BlockBytes) ||
		    std::ranges::find(dumped, address) != dumped.end()) {
			continue;
		}
		std::array<uint32_t, BlockBytes / 4u> block {};
		const bool mapped = Libs::LibKernel::Memory::TryReadBacking(address, block.data(), BlockBytes);
		const bool empty  = !mapped || std::ranges::all_of(block, [](uint32_t word) { return word == 0u; });
		auto&      dumps  = empty ? empty_dumps : filled_dumps;
		if (dumps >= (empty ? 24u : 6u)) {
			continue;
		}
		dumps++;
		dumped.push_back(address);
		LOGF("PageHistory: shader=%016" PRIx64 " word=%zu block 0x%" PRIx64 " is %s\n", hash, i, address,
		     empty ? "EMPTY" : "filled");
		Libs::LibKernel::Memory::DumpPageHistory(address, BlockBytes);
	}
}

} // namespace

namespace {
// KYTY_SRT_MEMO=1: reuse a program's last resource materialization when its inputs are unchanged
// (speed project item 3a). Off by default until the fixed games are rechecked with it.
bool SrtMemoEnabled() {
	static const bool enabled = [] {
		const char* text = std::getenv("KYTY_SRT_MEMO");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return enabled;
}

// Only programs whose result depends on nothing but the user data, the shader base and the words
// the table walk reads. Indirect descriptor tables (image heaps, selector keys, material tables)
// read more memory after the walk, and their image heap has state of its own: those always
// materialize in full.
int8_t SrtMemoEligible(const ShaderRecompiler::IR::ResourcePlan& plan) {
	if (!plan.resource_tracking_complete) return 1;
	if (!plan.srt_plan_complete) return 2;
	if (plan.capture_specialization_reads) return 3;
	if (!plan.source_reads.empty()) return 4;
	if (!plan.selector_keys.empty()) return 5;
	const bool indirect = std::ranges::any_of(plan.descriptor_sources, [](const auto& source) {
		return source.indirect_descriptor.has_value();
	});
	return indirect ? 6 : 0;
}

// Why a memo lookup did not reuse the last result, logged every 5 s (KYTY_SRT_MEMO=1).
enum MemoOutcome : uint32_t {
	MemoHit, MemoCalls, MemoIndirectArgs, MemoNotTracked, MemoPlanIncomplete, MemoCaptureReads,
	MemoSourceReads, MemoSelectorKeys, MemoIndirectTable, MemoFirst, MemoBase, MemoUserData,
	MemoWorkgroups, MemoWalkFailed, MemoWalkDiffers, MemoOutcomeCount
};
constexpr const char* kMemoOutcomeNames[MemoOutcomeCount] = {
	"hit", "calls", "indirect-args", "not-tracked", "plan-incomplete", "capture-reads",
	"source-reads", "selector-keys", "indirect-table", "first", "shader-base", "user-data",
	"workgroups", "walk-failed", "walk-differs"};
constexpr size_t kMemoWords = 128;

struct MemoStats {
	std::atomic<uint64_t> outcomes[MemoOutcomeCount] {};
	std::atomic<uint64_t> first_word[kMemoWords] {};  // First user-data word that changed.
	std::atomic<uint64_t> changed_words[kMemoWords] {}; // How many words changed (capped).
	std::atomic<uint64_t> since_check {};
	std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
	std::mutex mutex;

	void Note(MemoOutcome outcome) {
		outcomes[outcome].fetch_add(1, std::memory_order_relaxed);
		if ((since_check.fetch_add(1, std::memory_order_relaxed) & 1023u) == 0u) Report();
	}
	void NoteUserData(std::span<const uint32_t> now, std::span<const uint32_t> before) {
		size_t first = kMemoWords - 1, changed = 0;
		for (size_t i = 0; i < std::min(now.size(), before.size()); i++) {
			if (now[i] != before[i]) {
				if (changed++ == 0) first = std::min(i, kMemoWords - 1);
			}
		}
		if (now.size() != before.size()) changed++;
		first_word[first].fetch_add(1, std::memory_order_relaxed);
		changed_words[std::min(changed, kMemoWords - 1)].fetch_add(1, std::memory_order_relaxed);
	}
	void Report() {
		std::unique_lock lock(mutex, std::try_to_lock);
		if (!lock.owns_lock()) return;
		const auto now     = std::chrono::steady_clock::now();
		const auto seconds = std::chrono::duration<double>(now - last).count();
		if (seconds < 5.0) return;
		last = now;
		uint64_t total = 0, counts[MemoOutcomeCount];
		for (size_t i = 0; i < MemoOutcomeCount; i++) {
			counts[i] = outcomes[i].exchange(0, std::memory_order_relaxed);
			total += counts[i];
		}
		std::string text;
		for (size_t i = 0; i < MemoOutcomeCount; i++) {
			if (counts[i] != 0) {
				text += fmt::format(" {}={:.0f}/s({:.1f}%)", kMemoOutcomeNames[i],
				                    static_cast<double>(counts[i]) / seconds,
				                    100.0 * static_cast<double>(counts[i]) / static_cast<double>(total));
			}
		}
		const auto top = [&](std::atomic<uint64_t>* array, const char* name) {
			std::vector<std::pair<uint64_t, size_t>> items;
			for (size_t i = 0; i < kMemoWords; i++) {
				if (const auto n = array[i].exchange(0, std::memory_order_relaxed); n != 0) items.emplace_back(n, i);
			}
			std::ranges::sort(items, std::greater<>());
			std::string out = fmt::format(" {}:", name);
			for (size_t i = 0; i < items.size() && i < 8u; i++) {
				out += fmt::format(" [{}]={:.0f}/s", items[i].second,
				                   static_cast<double>(items[i].first) / seconds);
			}
			return out;
		};
		LOGF("SrtMemo: %.0f lookups/s%s\n", static_cast<double>(total) / seconds, text.c_str());
		LOGF("SrtMemo: user-data misses%s%s\n", top(first_word, "first changed word").c_str(),
		     top(changed_words, "words changed").c_str());
	}
};
MemoStats g_memo_stats;

// KYTY_MATCH_MEMO: the module a program's tables selected, by the hash of what selects it. Programs
// and their modules stay in place until the cache goes. GPU thread.
struct KnownMatch {
	const void*                            program     = nullptr;
	uint64_t                               fingerprint = 0;
	ShaderRecompiler::IR::PushData::Window push_data {};
	ShaderModule*                          module = nullptr;
};
std::array<KnownMatch, 4096> g_known_matches {};

KnownMatch& KnownMatchSlot(const void* program, uint64_t fingerprint) {
	const auto key = fingerprint ^ (reinterpret_cast<uintptr_t>(program) >> 4u);
	return g_known_matches[(key * 0x9e3779b97f4a7c15ull) >> 52u];
}
} // namespace

template <bool HasCalls>
ShaderModule* PipelineCache::Program::FindModule(const ShaderRecompiler::IR::SrtRuntime& runtime,
                                                 ShaderRecompiler::IR::PushData::Window push_data) {
	uint64_t fingerprint = 0;
	{
		KYTY_HOST_SCOPE("prog.materialize");
		bool memo = false;
		bool reuse = false;
		if (SrtMemoEnabled()) {
			MemoOutcome outcome = MemoHit;
			if constexpr (HasCalls) {
				outcome = MemoCalls;
			} else {
				if (memo_eligible < 0) {
					memo_eligible = SrtMemoEligible(resource_plan);
				}
				if (runtime.indirect_args_address != 0u) {
					outcome = MemoIndirectArgs;
				} else if (memo_eligible > 0) {
					outcome = static_cast<MemoOutcome>(MemoNotTracked + memo_eligible - 1);
				} else {
					memo = true;
					if (!memo_valid) {
						outcome = MemoFirst;
					} else if (runtime.shader_base != memo_base) {
						outcome = MemoBase;
					} else if (!std::ranges::equal(runtime.user_data, memo_user_data)) {
						outcome = MemoUserData;
						g_memo_stats.NoteUserData(runtime.user_data, memo_user_data);
					} else if (!std::ranges::equal(runtime.workgroup_counts, memo_workgroups)) {
						outcome = MemoWorkgroups;
					} else {
						KYTY_HOST_SCOPE("prog.memo-walk");
						// The walk's addresses follow from what it read, so equal words mean an equal walk.
						if (!ShaderRecompiler::IR::WalkSrt(resource_plan, runtime, memo_flat, nullptr)) {
							outcome = MemoWalkFailed;
						} else if (memo_flat != resources.flattened_srt) {
							outcome = MemoWalkDiffers;
						} else {
							reuse = true;
						}
					}
				}
			}
			g_memo_stats.Note(outcome);
		}
		bool adopted = false;
		if constexpr (!HasCalls) {
			if (!reuse && SrtAhead::Enabled()) {
				adopted = ahead != nullptr && SrtAhead::Adopt(*ahead, runtime, resources, specialization);
				if (!adopted && ahead != nullptr) {
					SrtAhead::Detach(*ahead);
				}
			}
		}
		if (reuse) {
			KYTY_HOST_SCOPE("prog.memo-hit");
		} else if (adopted) {
			materialize_failed = false;
			memo_valid         = false;
			if (BindingMemo::MatchLevel() != 0) {
				fingerprint = SrtAhead::AttachedFingerprint(*ahead);
			}
		} else {
			// A resource table the walker cannot read (Uncharted: Legacy of Thieves) skips this work
			// instead of stopping the emulator; the reason is logged by the materializer.
			materialize_failed = !ShaderRecompiler::IR::MaterializeResources(resource_plan, runtime,
			                                                                 resources, specialization);
			memo_valid = memo && !materialize_failed;
			if (memo_valid) {
				memo_base = runtime.shader_base;
				memo_user_data.assign(runtime.user_data.begin(), runtime.user_data.end());
				memo_workgroups.assign(runtime.workgroup_counts.begin(), runtime.workgroup_counts.end());
			}
			if (materialize_failed) {
				return nullptr;
			}
			if constexpr (!HasCalls) {
				if (SrtAhead::Enabled()) {
					if (ahead == nullptr) {
						ahead = std::make_unique<SrtAhead::ProgramInfo>();
					}
					SrtAhead::Publish(*ahead, resource_plan, runtime);
				}
			}
		}
	}
	KYTY_HOST_SCOPE("prog.match");
	ShaderModule* known = nullptr;
	if (fingerprint != 0) {
		const auto& slot = KnownMatchSlot(this, fingerprint);
		if (slot.program == this && slot.fingerprint == fingerprint &&
		    slot.push_data.begin == push_data.begin && slot.push_data.end == push_data.end) {
			known = slot.module;
			if (BindingMemo::MatchLevel() == 1) {
				BindingMemo::g_stats.matches_kept++;
				return known;
			}
		} else {
			BindingMemo::g_stats.matches_full++;
		}
	} else {
		BindingMemo::g_stats.matches_unmarked++;
	}
	for (auto& candidate: modules) {
		const auto& layout = candidate.info.bindings;
		if (layout.push_data_start_dword !=
		        push_data.StartFor(layout.ShaderDataDwords(), candidate.info.stage) ||
		    candidate.specialization != specialization) {
			continue;
		}
		if constexpr (HasCalls) {
			if (!std::ranges::equal(candidate.function_code, FunctionCode())) continue;
		}
		if (known != nullptr) {
			(known == &candidate ? BindingMemo::g_stats.matches_kept
			                     : BindingMemo::g_stats.matches_wrong)++;
		}
		if (fingerprint != 0) {
			KnownMatchSlot(this, fingerprint) = {this, fingerprint, push_data, &candidate};
		}
		return &candidate;
	}
	if (known != nullptr) {
		BindingMemo::g_stats.matches_wrong++;
	}
	return nullptr;
}

ShaderModule& PipelineCache::CompileModule(Program& program, const ProgramKey& key,
                                           ShaderRecompiler::CompileOptions       options,
                                           ShaderRecompiler::TranslateResult      translated,
                                           ShaderRecompiler::IR::PushData::Window push_data) {
	Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::ShadersCompiled,
	                                         Common::DebugCounters::Counter::ShaderCompileNs,
	                                         Common::DebugCounters::Peak::ShaderCompileNs);
	const auto profile = SpirvProfile(m_graphics);
	options.profile    = &profile;
	auto result = ShaderRecompiler::CompileProgram(std::move(translated), options,
	                                               program.specialization, push_data);
	auto info = std::move(result.program).TakeCompiledInfo();

	// The same inputs give the same module id across runs.
	const auto function_code = program.FunctionCode();
	ShaderRecompiler::IR::Writer inputs;
	ShaderRecompiler::IR::IoAll(inputs, key.stage, key.hash, key.user_data_count, key.static_state,
	                            info.bindings.push_data_start_dword, program.specialization);
	inputs.Raw(function_code.data(), function_code.size_bytes()); // Last, so it needs no size.
	const auto id = XXH3_64bits(inputs.bytes.data(), inputs.bytes.size());

	const auto* stage = ShaderRecompiler::StageName(key.stage);
	DumpShader(result.spirv, fmt::format("{}_{:016x}_{:016x}.spv", stage, key.hash, id));
	ValidateShaderSpirv(stage, key.hash, result.spirv, profile.maintenance8);
	auto& module = program.modules.emplace_back(ShaderModule {
	    .id             = id,
	    .module         = CompileSPV(result.spirv, m_graphics.device),
	    .info           = std::move(info),
	    .specialization = program.specialization,
	    .function_code  = {function_code.begin(), function_code.end()},
	    .spirv          = KeepSpirv(result.spirv),
	});
	ReportShaderVersion(key, module);
	m_compiled[static_cast<size_t>(key.stage)]++;
	// Guest geometry shaders are compiled through the host mesh stage.
	std::printf("Shaders: VS %u | PS %u | CS %u | GS %u | LS %u | HS %u | TES %u\n",
	            m_compiled[static_cast<size_t>(ShaderType::Vertex)],
	            m_compiled[static_cast<size_t>(ShaderType::Pixel)],
	            m_compiled[static_cast<size_t>(ShaderType::Compute)],
	            m_compiled[static_cast<size_t>(ShaderType::Mesh)],
	            m_compiled[static_cast<size_t>(ShaderType::Local)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationControl)],
	            m_compiled[static_cast<size_t>(ShaderType::TessellationEvaluation)]);
	// The inputs of these come from the stage's static key.
	if (key.stage == ShaderType::Pixel &&
	    options.input_info.pixel->parameter_mode == ShaderPixelParameterMode::Rectangle) {
		module.rect_parameters = RectListParameters(*options.input_info.pixel, module.info);
	} else if (key.stage == ShaderType::Mesh) {
		module.mesh_task = options.input_info.vertex->indirect_draw;
	}
	// Programs with GPU-selected calls depend on their callees' current code.
	if (program.call_source == nullptr) {
		StoreModule(key, program, module, result.spirv);
	}
	return module;
}

template <typename InputInfo>
const ShaderModule* PipelineCache::GetProgram(const ShaderParams& params, InputInfo& input_info,
                                              ShaderRecompiler::IR::PushData::Window& push_data) {
	const auto user_data = std::span(params.user_data).first(params.user_data_count);
	const WalkerTraceScope walker_trace {TraceSrtWanted(params.hash)};
	ShaderRecompiler::IR::SrtRuntime runtime {
	    .user_data                  = user_data,
	    .shader_base                = params.Base(),
	    .read_specialization_memory = ReadShaderGuestMemory,
	    .read_code_memory           = ReadShaderCodeMemory,
	    .image_heap                 = m_image_heap,
	};
	ShaderRecompiler::CompileOptions options {.wave_size = input_info.wave_size};
	if constexpr (std::is_same_v<InputInfo, ShaderVertexInputInfo>) {
		options.stage            = input_info.logical_stage;
		options.input_info.vertex = &input_info;
		options.user_data_base   = 8;
		if (options.stage == ShaderType::Mesh ||
		    options.stage == ShaderType::TessellationControl) {
			options.user_data_base = 0;
		}
		if (options.stage == ShaderType::Mesh) {
			options.wave_size = input_info.mesh.wave_size;
		}
	} else if constexpr (std::is_same_v<InputInfo, ShaderPixelInputInfo>) {
		options.stage            = ShaderType::Pixel;
		options.input_info.pixel = &input_info;
	} else {
		static_assert(std::is_same_v<InputInfo, ShaderComputeInputInfo>);
		options.stage              = ShaderType::Compute;
		options.input_info.compute = &input_info;
		runtime.workgroup_counts   = input_info.workgroup_counts;
		runtime.indirect_args_address = input_info.indirect_args_address;
	}
	m_lookup_key.stage           = options.stage;
	m_lookup_key.hash            = params.hash;
	t_materialize_hash           = params.hash;
	BufferCache::NoteReader(params.hash);
	m_lookup_key.user_data_count = params.user_data_count;
	// Trace capture: the decoded code of every shader the traced frames use.
	if (TextureCacheTraceActive() && TraceCapture::Enabled() && !params.code.empty() &&
	    TraceCapture::WantShader(static_cast<int>(options.stage), params.hash)) {
		auto dump_options      = options;
		dump_options.back_code = params.back_code;
		const auto dump_source = ShaderRecompiler::PrepareShaderSource(params.code, dump_options);
		TraceCapture::Shader(ShaderRecompiler::StageName(options.stage), params.hash,
		                     ShaderRecompiler::Decoder::ProgramToString(dump_source.decoded));
	}
	AdoptFinishedModules();
	decltype(m_program_cache)::iterator entry;
	{
		KYTY_HOST_SCOPE("prog.find");
		BuildStageStaticKey(input_info, m_lookup_key.static_state);
		entry = m_program_cache.find(m_lookup_key);
	}
	const auto bind = [&](const ShaderModule& module) {
		TraceSrtValues(entry->first.hash, entry->second.resources);
		input_info.stage = {.module = &module, .resources = &entry->second.resources};
		module.info.bindings.AdvancePushData(push_data, module.info.stage);
		return &module;
	};
	bool source_changed = false;
	if (entry != m_program_cache.end()) {
		auto& cached = entry->second;
		// A program loaded from the disk cache is skipped too.
		if (!cached.skip_dispatch && SkipComputeShader(params.hash)) {
			PipelineCacheLog("Compute shader 0x{:016x} skipped (KYTY_SKIP_SHADERS); rendering is incomplete",
			                 params.hash);
			cached.skip_dispatch = true;
		}
		if (cached.skip_dispatch) return nullptr;
		ShaderModule* module = nullptr;
		if (cached.call_source) {
			{
				KYTY_HOST_SCOPE("prog.refresh-calls");
				source_changed = cached.RefreshCallSource(runtime);
			}
			if (!source_changed) module = cached.FindModule<true>(runtime, push_data);
		} else {
			module = cached.FindModule<false>(runtime, push_data);
		}
		if (module != nullptr) return bind(*module);
		if (cached.materialize_failed) return nullptr;
		// A worker is compiling this very module: skip the draw without translating again.
		if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
			if (!m_sync_compile && !source_changed && !m_pending_modules.empty() &&
			    m_pending_modules.contains(ModuleJob(cached, entry->first, push_data))) {
				return nullptr;
			}
		}
	}

	options.shader_hash     = params.hash;
	options.user_data       = user_data;
	options.back_code       = params.back_code;
	// KYTY_DUMP_SHADER_IR=<hex hash>[,...]: log those shaders' decoded code and IR.
	static const std::vector<uint64_t> dump_hashes = [] {
		std::vector<uint64_t> hashes;
		if (const char* text = std::getenv("KYTY_DUMP_SHADER_IR"); text != nullptr) {
			for (const char* cursor = text; *cursor != '\0';) {
				char* end = nullptr;
				const auto hash = std::strtoull(cursor, &end, 16);
				if (end == cursor) break;
				hashes.push_back(hash);
				cursor = *end == ',' ? end + 1 : end;
			}
		}
		return hashes;
	}();
	options.dump_ir = Config::GetShaderLogDirection() != Config::LogDirection::Silent ||
	                  std::ranges::find(dump_hashes, params.hash) != dump_hashes.end();
	options.emit_debug_info = Config::GraphicsDebugDumpEnabled();
	ShaderRecompiler::ShaderSource source;
	if (entry == m_program_cache.end() && SkipComputeShader(params.hash)) {
		PipelineCacheLog("Compute shader 0x{:016x} skipped (KYTY_SKIP_SHADERS); rendering is incomplete",
		                 params.hash);
		m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
		return nullptr;
	}
	if (entry == m_program_cache.end()) {
		DumpShader(params.code, fmt::format("original/{}_{:016x}.bin",
		                                    ShaderRecompiler::StageName(options.stage), params.hash));
		// The raw words too, to check an instruction's encoding against the decoded listing.
		if (std::ranges::find(dump_hashes, params.hash) != dump_hashes.end()) {
			std::string line;
			for (size_t i = 0; i < params.code.size(); i++) {
				if (i % 8 == 0) line += fmt::format("{}0x{:08x}:", i == 0 ? "" : "\n", i * 4);
				line += fmt::format(" {:08x}", params.code[i]);
			}
			LOGF("ShaderRaw 0x%016" PRIx64 " (%zu words):\n%s\n", params.hash, params.code.size(),
			     line.c_str());
		}
		source = ShaderRecompiler::PrepareShaderSource(params.code, options);
		if (source.unsupported_call_pc != UINT32_MAX) {
			PipelineCacheLog("!!! TEMPORARY COMPUTE DISPATCH SKIP !!! shader=0x{:016x} pc=0x{:08x} "
			                 "reason=unsupported GPU-selected callable target; rendering is incomplete",
			                 params.hash, source.unsupported_call_pc);
			m_program_cache.emplace(m_lookup_key, Program {.skip_dispatch = true});
			return nullptr;
		}
	}
	auto* current = entry == m_program_cache.end() ? &source : entry->second.call_source.get();
	ShaderRecompiler::TranslateResult translated;
	if (current != nullptr) {
		if (!current->calls.empty()) {
			if (entry == m_program_cache.end()) ShaderRecompiler::RefreshShaderSource(*current, runtime);
			translated = ShaderRecompiler::TranslateProgram(current->linked->decoded, options);
			translated.program.source_reads = current->reads;
		} else {
			translated = ShaderRecompiler::TranslateProgram(current->decoded, options);
		}
	} else {
		translated = ShaderRecompiler::TranslateProgram(params.code, options);
	}
	if (entry == m_program_cache.end()) {
		auto retained = !source.calls.empty()
		                    ? std::make_unique<ShaderRecompiler::ShaderSource>(std::move(source))
		                    : nullptr;
		entry = m_program_cache.emplace(m_lookup_key, Program {
		    .call_source   = std::move(retained),
		    .resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program),
		}).first;
		auto& program = entry->second;
		program.materialize_failed = !ShaderRecompiler::IR::MaterializeResources(
		    program.resource_plan, runtime, program.resources, program.specialization);
		if (program.materialize_failed) {
			return nullptr;
		}
	} else if (source_changed) {
		entry->second.resource_plan = ShaderRecompiler::IR::ExtractResourcePlan(translated.program);
		entry->second.memo_eligible = -1;
		entry->second.memo_valid    = false;
		if (const auto* module = entry->second.FindModule<true>(runtime, push_data)) {
			return bind(*module);
		}
		if (entry->second.materialize_failed) return nullptr;
	}
	if constexpr (!std::is_same_v<InputInfo, ShaderComputeInputInfo>) {
		if (AsyncShadersEnabled()) {
			auto* module = CompileModuleAsync(entry->second, entry->first, options,
			                                  std::move(translated), push_data, input_info);
			if (!m_sync_compile) {
				return module;
			}
			// A draw that must not be dropped waits for the worker (also when an earlier draw
			// already queued this compile), within a safety limit.
			auto& program  = entry->second;
			const auto end = std::chrono::steady_clock::now() + std::chrono::seconds {60};
			for (;;) {
				AdoptFinishedModules();
				const auto* found = program.call_source ? program.FindModule<true>(runtime, push_data)
				                                        : program.FindModule<false>(runtime, push_data);
				if (found != nullptr) {
					return bind(*found);
				}
				if (program.materialize_failed) {
					return nullptr;
				}
				if (std::chrono::steady_clock::now() >= end) {
					return nullptr;
				}
				std::this_thread::sleep_for(std::chrono::microseconds {200});
			}
		}
	}
	return bind(CompileModule(entry->second, entry->first, options, std::move(translated),
	                          push_data));
}

PipelineCache::PipelineCache(GraphicContext&                         graphics,
                             ShaderRecompiler::IR::ImageHeapSource* image_heap,
                             const std::filesystem::path&           shader_store)
    : m_graphics(graphics), m_image_heap(image_heap),
      m_next_driver_cache_save(std::chrono::steady_clock::now() + DriverCacheSaveInterval) {
	EXIT_NOT_IMPLEMENTED(!Common::Thread::IsMainThread());
	ShaderRecompiler::IR::SetUnboundedImageTableRows(Config::UnboundedImageTableRows());
	ShaderRecompiler::IR::SetBranchPhiDescriptors(Config::BranchPhiDescriptorsEnabled());
	InitializeDriverCache();
	if (ShaderPrepare::Enabled()) {
		ShaderPrepare::Source source;
		source.used = [this](const ShaderPrepare::UsedVisitor& visit) {
			for (const auto& [key, program]: m_program_cache) {
				for (const auto& module: program.modules) {
					visit(key.stage, key.hash, key.user_data_count, key.static_state, module);
				}
			}
		};
		source.finished  = [this] { UsePrepared(); };
		source.build_key = ShaderBuildKey(m_graphics);
		ShaderPrepare::SetSource(m_graphics, PipelineCacheTitleId(), std::move(source));
	}
	if (!ShaderPrepare::Needed()) {
		UsePrepared();
	}
	ShaderRecompiler::IR::SetSpecializationFailureSink(LogSpecializationFailure);
	WarmUp(shader_store);
	for (const auto& pipeline: m_graphics_pipelines | std::views::values) {
		NoteStoredPipeline(pipeline.pipeline);
	}
	for (const auto& pipeline: m_compute_pipelines | std::views::values) {
		NoteStoredPipeline(pipeline.pipeline);
	}
}

void PipelineCache::UsePrepared() {
	if (PreparedPipelines::Requested()) {
		m_prepared = std::make_unique<PreparedPipelines>(
		    m_graphics, m_driver_cache, PipelineCacheTitleId(),
		    [this](const ShaderPrepare::ModuleVisitor& visit) {
			    for (const auto& [key, program]: m_program_cache) {
				    for (const auto& module: program.modules) {
					    visit(module.id, key.user_data_count, key.static_state);
				    }
			    }
		    });
	}
}

PipelineCache::~PipelineCache() {
	SrtAhead::Stop(); // Its threads read the programs' plans.
	g_known_matches.fill({});
	// Workers still compiling use the device: let them finish.
	while (!m_pending_modules.empty()) {
		AdoptFinishedModules();
		std::this_thread::sleep_for(std::chrono::milliseconds(1));
	}
	for (auto& pipeline: m_graphics_pipelines | std::views::values) {
		AdoptPendingPipeline(pipeline, true);
	}
	// What is left are whole pipelines to come for joined ones.
	for (const auto& pending: m_pending_pipelines | std::views::values) {
		if (!PipelineWorkers::Cancel(pending->whole_task)) {
			while (!pending->whole_done.load(std::memory_order_acquire)) {
				std::this_thread::sleep_for(std::chrono::milliseconds(1));
			}
			DestroyPipeline(pending->whole);
		}
	}
	m_pending_pipelines.clear();
	GetFastCompute().WaitIdle();
	GetFastCompute().TakeFinished([this](uint64_t id, vk::Pipeline full) {
		return std::exchange(m_compute_pipelines.at(id).pipeline, full);
	});
	GetFastCompute().DestroyReplaced(m_graphics.device);
	Save();
	for (const auto& [pipeline, pair]: m_pairs) {
		DestroyPipeline(pipeline->joined ? pair.whole : pair.joined);
	}
	m_prepared.reset(); // Its parts; the joined pipelines go with the others.
	for (const auto pipeline: m_replaced) {
		m_graphics.device.destroyPipeline(pipeline, nullptr);
	}
	auto destroy = [this](const auto& pipelines) {
		for (const auto& pipeline: pipelines | std::views::values) {
			DestroyPipeline(pipeline);
		}
	};
	destroy(m_graphics_pipelines);
	destroy(m_compute_pipelines);
	for (const auto& program: m_program_cache | std::views::values) {
		for (const auto& module: program.modules) {
			m_graphics.device.destroyShaderModule(module.module, nullptr);
		}
	}
	m_graphics.device.destroyPipelineCache(m_driver_cache, nullptr);
}

void PipelineCache::DestroyPipeline(const Pipeline& pipeline) const {
	m_graphics.device.destroyPipeline(pipeline.pipeline, nullptr);
	if (pipeline.joined) return;
	m_graphics.device.destroyPipelineLayout(pipeline.pipeline_layout, nullptr);
	TableCheck::ForgetLayout(pipeline.descriptor_set_layout);
	m_graphics.device.destroyDescriptorSetLayout(pipeline.descriptor_set_layout, nullptr);
}

void PipelineCache::InitializeDriverCache() {
	const auto title_id = PipelineCacheTitleId();
	if (title_id.empty()) {
		return;
	}
	if (KYTY_BUILD != KYTY_BUILD_RELEASE) {
		PipelineCacheLog("Vulkan pipeline cache: disabled (non-Release build)");
		return;
	}
	// Pipelines made for a test of prepared shaders, joined halves or bound tables stay out of the
	// file normal runs use: they have other layouts, and a card error followed runs that shared it.
	const std::string test = std::string(PreparedPipelines::Requested() ? ".parts" : "") +
	                         (BoundTablesEnabled() ? ".bound" : "");
	m_driver_cache_path = std::filesystem::path("_PipelineCache") / (title_id + test + ".bin");
	const auto path         = Common::PathToString(m_driver_cache_path);
	const bool cache_exists = Common::File::IsFileExisting(m_driver_cache_path);
	if (cache_exists) {
		PipelineCacheLog("Vulkan pipeline cache: loading {}", path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initializing {}", path);
	}
	std::vector<uint8_t> initial_data;
	if (cache_exists) {
		std::string problem;
		initial_data = ReadDriverCacheFile(m_graphics, m_driver_cache_path, problem);
		if (!problem.empty()) {
			PipelineCacheLog("Vulkan pipeline cache: invalidating {} ({})", path, problem);
		}
	}

	vk::PipelineCacheCreateInfo create {};
	create.initialDataSize = initial_data.size();
	create.pInitialData    = initial_data.empty() ? nullptr : initial_data.data();
	auto result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	if (result != vk::Result::eSuccess && !initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: driver rejected {} ({}); starting empty", path,
		                 vk::to_string(result));
		initial_data.clear();
		create.initialDataSize = 0;
		create.pInitialData    = nullptr;
		result = m_graphics.device.createPipelineCache(&create, nullptr, &m_driver_cache);
	}
	if (result != vk::Result::eSuccess) {
		PipelineCacheLog("Vulkan pipeline cache: disabled ({})", vk::to_string(result));
		m_driver_cache = nullptr;
		return;
	}
	if (!initial_data.empty()) {
		PipelineCacheLog("Vulkan pipeline cache: loaded {:.2f} MB from {}",
		                 static_cast<double>(initial_data.size()) / 1'000'000.0, path);
	} else {
		PipelineCacheLog("Vulkan pipeline cache: initialized empty");
	}
}

void PipelineCache::CheckpointDriverCache() {
	if (m_driver_cache == nullptr) {
		return;
	}
	m_driver_cache_dirty = true;
	if (const auto now = std::chrono::steady_clock::now(); now >= m_next_driver_cache_save) {
		m_driver_cache_dirty     = false;
		m_next_driver_cache_save = now + DriverCacheSaveInterval;
		// The cache object is internally synchronized, so pipelines may be created meanwhile.
		m_store.Post([this] { WriteDriverCache(); });
	}
}

void PipelineCache::Save() {
	m_store.Finish();
	if (m_driver_cache_dirty) {
		m_driver_cache_dirty = false;
		WriteDriverCache();
	}
}

void PipelineCache::WriteDriverCache() const {
	size_t               size = 0;
	vk::Result           result;
	std::vector<uint8_t> payload;
	for (uint32_t attempt = 0; attempt < 3; attempt++) {
		size   = 0;
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, nullptr);
		if (result != vk::Result::eSuccess || size == 0 ||
		    size > std::numeric_limits<uint32_t>::max()) {
			break;
		}
		payload.resize(size);
		result = m_graphics.device.getPipelineCacheData(m_driver_cache, &size, payload.data());
		if (result != vk::Result::eIncomplete) {
			break;
		}
	}
	if (result != vk::Result::eSuccess || size == 0 ||
	    size > std::numeric_limits<uint32_t>::max()) {
		PipelineCacheLog("Vulkan pipeline cache: save failed ({}, {:.2f} MB)",
		                 vk::to_string(result), static_cast<double>(size) / 1'000'000.0);
		return;
	}
	payload.resize(size);
	if (!WriteDriverCacheFile(m_graphics, m_driver_cache_path, payload)) {
		PipelineCacheLog("Vulkan pipeline cache: failed to write {}",
		                 Common::PathToString(m_driver_cache_path));
		return;
	}
	PipelineCacheLog("Vulkan pipeline cache: saved {:.2f} MB to {}",
	                 static_cast<double>(payload.size()) / 1'000'000.0,
	                 Common::PathToString(m_driver_cache_path));
}

void PipelineCache::GetGraphicsPrograms(const CommandBuffer& command, DrawRenderState& state) {
	const auto& context           = command.GetRegisters();
	const auto& user_config       = command.GetUserConfig();
	const auto& sh                = context.GetShaderRegisters();
	const auto& vertex_regs       = command.GetShaders().GetVs();
	const auto& pixel_regs        = command.GetShaders().GetPs();
	auto&       vertex_info       = state.vertex_info;
	auto&       pixel_info        = state.ps_input_info;
	const bool  object_primitive_id = context.HasObjectPrimitiveIdOutput();
	const auto  write_mask          = context.GetRenderTargetMask() & sh.m_cbShaderMask;
	uint32_t    color_output_mask   = object_primitive_id ? 1u << 7u : 0;
	bool        shader_colors       = false; // The bound shader writes a bound target.
	for (uint32_t index = 0; index < RENDER_COLOR_ATTACHMENTS_MAX; index++) {
		const auto slot = ShaderPixelExportTarget(sh.m_cbShaderMask, index);
		if (slot >= RENDER_COLOR_ATTACHMENTS_MAX) {
			break;
		}
		if (sh.target_output_mode[index] != 0 && render_target_mask_slot(write_mask, slot) != 0) {
			color_output_mask |= 1u << slot;
			shader_colors |= context.GetRenderTarget(slot).base.addr != 0;
		}
	}
	const auto& db = sh.db_shader_control;
	// The hardware makes the IDs itself. With no other reason to run a pixel shader, the one in
	// the registers is left over from an earlier draw; its discards and inputs are not part of
	// this one.
	const bool id_only =
	    object_primitive_id && !shader_colors && !db.shader_kill_enable &&
	    !db.shader_z_export_enable && !db.shader_mask_export_enable &&
	    !db.shader_dual_export_enable && !db.shader_stencil_test_export_enable &&
	    !db.shader_stencil_op_export_enable && !db.shader_execute_on_noop && !sh.AlphaToMask() &&
	    Config::IdPassEmptyPixelShaderEnabled();
	if (object_primitive_id) {
		static std::mutex         id_mutex;
		static std::set<uint64_t> id_logged;
		const uint64_t state_key = (uint64_t {context.GetRenderTargetMask()} << 32u) ^
		                           sh.m_cbShaderMask ^ (uint64_t {db.shader_kill_enable} << 1u) ^
		                           (uint64_t {id_only} << 2u);
		std::scoped_lock lock {id_mutex};
		if (id_logged.size() < 64 && id_logged.insert(state_key).second) {
			LOGF("IdPass: target_mask=0x%08x shader_mask=0x%08x ps=0x%" PRIx64
			     " z_behavior=%u kill=%u noop=%u early=%u empty_ps=%u\n",
			     context.GetRenderTargetMask(), sh.m_cbShaderMask, pixel_regs.ps_regs.data_addr,
			     static_cast<uint32_t>(db.shader_z_behavior),
			     static_cast<uint32_t>(db.shader_kill_enable),
			     static_cast<uint32_t>(db.shader_execute_on_noop),
			     static_cast<uint32_t>(db.depth_before_shader), static_cast<uint32_t>(id_only));
		}
	}
	if (id_only) {
		color_output_mask = 1u << 7u;
	}
	// Without color outputs, a pixel shader still runs for its depth or coverage side effects.
	const bool pixel_active =
	    id_only || (pixel_regs.ps_regs.data_addr != 0 &&
	    (color_output_mask != 0 || db.shader_kill_enable || db.shader_z_export_enable ||
	     db.shader_mask_export_enable || db.shader_dual_export_enable ||
	     db.shader_stencil_test_export_enable || db.shader_stencil_op_export_enable ||
	     db.shader_execute_on_noop || sh.AlphaToMask()));
	state.ps_active = pixel_active;
	const bool tess_active = user_config.GetPrimType() == Prospero::PrimitiveType::kPatch;
	std::array<ShaderParams, 3> vertex_params;
	if (tess_active) {
		// Guest geometry shaders run as host mesh shaders, which cannot follow tessellation.
		if ((context.GetShaderStages() & 0x20u) != 0) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(
				    "Warning: dropping tessellation draws with a geometry shader.\n");
			}
			return;
		}
		vertex_params = PrepareTessellationPrograms(vertex_regs, context, vertex_info);
		// Reflection decodes both programs; the key also covers the VGT fields in tess.
		const uint64_t layout_key[] = {vertex_params[0].hash, vertex_params[1].hash,
		                               uint64_t {sh.m_vgtLsHsConfig & 0xfff00u} << 32u |
		                                   sh.m_vgtTfParam};
		const auto [layout, inserted] = m_tess_layouts.try_emplace(
		    XXH3_64bits(layout_key, sizeof(layout_key)), vertex_info[0].tess);
		if (inserted) {
			ShaderRecompiler::AnalyzeTessellationPrograms(vertex_params[0].code,
			                                              vertex_params[1].code, layout->second);
			StoreLayout(layout->first, layout->second);
		}
		for (auto& stage: vertex_info) {
			stage.tess = layout->second;
		}
	} else {
		KYTY_HOST_SCOPE("prog.prepare");
		vertex_params[0] = PrepareProgram(vertex_regs, context, user_config, vertex_info[0]);
	}
	const bool mesh_active = vertex_info[0].logical_stage == ShaderType::Mesh;
	if (!tess_active && !mesh_active) {
		vertex_info[0].indirect_offsets = state.indirect_offsets;
		vertex_info[0].indirect_draw    = state.indirect_draw;
	}
	if (object_primitive_id) {
		// PA_CL_OBJPRIM_ID_CNTL = 2: VGT_OBJECT_ID plus the pipelined 32-bit primitive ID.
		EXIT_NOT_IMPLEMENTED(sh.m_paClObjprimIdCntl != 2u || !pixel_active ||
		                     (sh.m_vgtDrawPayloadCntl & 8u) == 0 ||
		                     (!mesh_active && user_config.GetPrimType() != Prospero::PrimitiveType::kTriList));
		const auto& target = context.GetRenderTarget(7);
		EXIT_NOT_IMPLEMENTED(Prospero::ResolveRenderTargetFormat(target.info.format,
		                                                       target.info.channel_type)
		                         .buffer_format != Prospero::BufferFormat::k32UInt);
	}
	if (mesh_active) {
		EXIT_NOT_IMPLEMENTED(!m_graphics.mesh_shader_enabled);
		auto& mesh              = vertex_info[0].mesh;
		mesh.output_primitive_id = object_primitive_id;
		mesh.host_subgroup_size = m_graphics.subgroup_size;
		const auto& limits      = m_graphics.mesh_shader_properties;
		const auto  logical_threads =
		    mesh.threads_num[0] * mesh.threads_num[1] * mesh.threads_num[2];
		const auto host_threads = ((logical_threads + mesh.wave_size - 1u) / mesh.wave_size) *
		                          std::min(mesh.host_subgroup_size, mesh.wave_size);
		if (host_threads > limits.maxMeshWorkGroupInvocations ||
		    host_threads > limits.maxMeshWorkGroupSize[0] ||
		    mesh.max_vertices > limits.maxMeshOutputVertices ||
		    mesh.max_primitives > limits.maxMeshOutputPrimitives ||
		    mesh.lds_size_dwords * sizeof(uint32_t) > limits.maxMeshSharedMemorySize) {
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: dropping mesh draws the host does not support (shader 0x{:016x}).\n",
				    vertex_params[0].hash));
			}
			return;
		}
		// A task shader launches each record's groups and passes its draw parameters in a
		// payload beside the LDS, the allocation pair and the Layer array; without room for
		// it, the CPU reads the records. KYTY_MESH_DIRECT=<hex hash>[,...]: the CPU reads them
		// for those shaders, so they launch without a task shader.
		static thread_local LiveSwitches::HashList direct_shaders("KYTY_MESH_DIRECT");
		const bool direct = !direct_shaders.Empty() && direct_shaders.Contains(vertex_params[0].hash);
		if (state.indirect_draw && !direct &&
		    (mesh.lds_size_dwords + 2u + mesh.max_vertices +
		     ShaderRecompiler::IR::PushData::MeshTaskPayloadDwordCount) * sizeof(uint32_t) <=
		        limits.maxMeshPayloadAndSharedMemorySize) {
			vertex_info[0].indirect_offsets = state.indirect_offsets;
			vertex_info[0].indirect_draw    = true;
		}
	}
	ShaderParams pixel_params;
	if (pixel_active) {
		std::array<Prospero::ColorComponentMapping, RENDER_COLOR_ATTACHMENTS_MAX>
		    target_export_mapping {};
		for (uint32_t slot = 0; slot < RENDER_COLOR_ATTACHMENTS_MAX; slot++) {
			const auto& rt = context.GetRenderTarget(slot);
			if ((color_output_mask & (1u << slot)) != 0 && rt.base.addr != 0) {
				target_export_mapping[slot] =
				    TextureGetRenderTargetFormat(m_graphics, rt.info.format, rt.info.channel_type,
				                                 rt.info.channel_order)
				        .export_mapping;
			}
		}
		if (id_only) {
			static constexpr uint32_t EmptyPixelShader[] = {0xbf810000u}; // s_endpgm
			pixel_params.code     = EmptyPixelShader;
			pixel_params.hash     = XXH3_64bits(EmptyPixelShader, sizeof(EmptyPixelShader));
			pixel_info.ps_early_z = true;
		} else {
			KYTY_HOST_SCOPE("prog.prepare");
			pixel_params = PrepareProgram(pixel_regs, sh, target_export_mapping, pixel_info);
		}
		pixel_info.object_primitive_id = object_primitive_id;
		// Exports skip targets that CB_SHADER_MASK leaves out; log each shader where a hole
		// below an output target moves its exports.
		{
			const auto mask  = pixel_info.target_shader_mask;
			uint32_t   slots = 0;
			for (uint32_t s = 0; s < 8u; s++) {
				if (((mask >> (s * 4u)) & 0xfu) != 0u) slots |= 1u << s;
			}
			if (slots != 0u && (slots & (slots + 1u)) != 0u) {
				static std::mutex         hole_mutex;
				static std::set<uint64_t> hole_logged;
				std::scoped_lock          lock {hole_mutex};
				if (hole_logged.emplace(pixel_params.hash ^ (uint64_t {mask} << 32u)).second) {
					std::string routes;
					for (uint32_t e = 0; e < 8u; e++) {
						routes += fmt::format(" {}:{}->{}", e, sh.target_output_mode[e],
						                      static_cast<int32_t>(ShaderPixelExportTarget(mask, e)));
					}
					LOGF("MrtHole: ps %016" PRIx64 " cb_shader_mask=0x%08x target_mask=0x%08x "
					     "export:mode->slot%s\n",
					     pixel_params.hash, mask, context.GetRenderTargetMask(), routes.c_str());
				}
			}
		}
		for (uint32_t export_index = 0; export_index < 8u; export_index++) {
			const auto slot = ShaderPixelExportTarget(pixel_info.target_shader_mask, export_index);
			if (slot >= 8u || pixel_info.target_output_mode[export_index] == 0u) continue;
			const auto& rt = context.GetRenderTarget(slot);
			const auto target_mask = render_target_mask_slot(context.GetRenderTargetMask(), slot);
			if (rt.base.addr == 0 || target_mask == 0u) continue;
			if (rt.info.channel_type == Prospero::ChannelType::kUInt) {
				pixel_info.target_uint_mask |= 1u << export_index;
			} else if (rt.info.channel_type == Prospero::ChannelType::kSInt) {
				pixel_info.target_sint_mask |= 1u << export_index;
			}
			const auto format = Prospero::ResolveRenderTargetFormat(rt.info.format, rt.info.channel_type);
			if (rt.info.round_mode && rt.info.channel_type == Prospero::ChannelType::kUNorm &&
			    format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm &&
			    !(context.GetBlendControl(slot).enable && !rt.info.blend_bypass)) {
				pixel_info.target_truncate_format[export_index] = format.buffer_format;
				static std::mutex                               truncate_mutex;
				static std::set<std::pair<uint64_t, uint32_t>> truncate_logged;
				std::scoped_lock                                lock {truncate_mutex};
				if (truncate_logged.emplace(pixel_params.hash, slot).second) {
					LOGF("PixelExport: ps %016" PRIx64 " slot=%u truncates UNorm export to format %u "
					     "at 0x%" PRIx64 "\n",
					     pixel_params.hash, slot, static_cast<uint32_t>(format.buffer_format),
					     rt.base.addr);
				}
			}
			if (format.buffer_format == Prospero::BufferFormat::k11_11_10Float ||
			    format.buffer_format == Prospero::BufferFormat::k10_11_11Float) {
				// The target cannot hold NaN, infinity or negatives, and the CB clamps every blend
				// result to its range; the blend source is clamped here too, since Vulkan leaves
				// the conversion of those values undefined.
				pixel_info.target_ufloat_clamp_mask |= 1u << export_index;
				const auto& bc = context.GetBlendControl(slot);
				static std::mutex                      logged_mutex;
				static std::set<std::pair<uint64_t, uint32_t>> logged;
				std::scoped_lock                       lock {logged_mutex};
				if (logged.emplace(pixel_params.hash, slot).second) {
					LOGF("PixelExport: ps %016" PRIx64 " slot=%u export=%u addr=0x%" PRIx64
					     " format=%u channel_type=%u mode=%u mapping=0x%02x target_mask=0x%x "
					     "blend=%u bypass=%u clamp=%u color=%u/%u/%u alpha=%u/%u/%u separate=%u\n",
					     pixel_params.hash, slot, export_index, rt.base.addr,
					     static_cast<uint32_t>(rt.info.format),
					     static_cast<uint32_t>(rt.info.channel_type),
					     pixel_info.target_output_mode[export_index],
					     pixel_info.target_export_mapping[export_index].packed, target_mask,
					     static_cast<uint32_t>(bc.enable), static_cast<uint32_t>(rt.info.blend_bypass),
					     static_cast<uint32_t>(rt.info.blend_clamp), bc.color_srcblend,
					     bc.color_comb_fcn, bc.color_destblend, bc.alpha_srcblend, bc.alpha_comb_fcn,
					     bc.alpha_destblend, static_cast<uint32_t>(bc.separate_alpha_blend));
				}
			}
			if (format.buffer_format != Prospero::BufferFormat::k11_11_10UNorm) continue;
			const auto mapping = pixel_info.target_export_mapping[export_index];
			const auto shader_mask = render_target_mask_slot(pixel_info.target_shader_mask, slot);
			const bool blend = context.GetBlendControl(slot).enable && !rt.info.blend_bypass;
			if (blend || (mapping.ApplyMask(target_mask) & 7u) != 7u ||
			    (mapping.ApplyMask(shader_mask) & 7u) != 7u ||
			    pixel_info.target_output_mode[export_index] != 9u) {
				EXIT("unsupported packed UNorm render-target export: slot=%u export=%u mode=%u "
				     "target_mask=0x%x shader_mask=0x%x mapping=0x%02x blend=%u\n",
				     slot, export_index, pixel_info.target_output_mode[export_index], target_mask,
				     shader_mask, mapping.packed, static_cast<uint32_t>(blend));
			}
			pixel_info.target_packed_unorm_mask |= 1u << export_index;
			pixel_info.target_round_mode |= static_cast<uint8_t>(rt.info.round_mode) << export_index;
		}
		if (!mesh_active && !tess_active && Prospero::IsRectList(user_config.GetPrimType())) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::Rectangle;
		} else if (context.GetModeControl().provoking_vtx_last) {
			pixel_info.parameter_mode = ShaderPixelParameterMode::LastVertex;
		} else {
			pixel_info.parameter_mode = ShaderPixelParameterMode::FirstVertex;
		}
		const auto& blend = context.GetBlendControl(0);
		pixel_info.dual_source_blending =
		    !id_only && blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		    (BlendFactorIsDualSource(blend.color_srcblend) ||
		     BlendFactorIsDualSource(blend.color_destblend) ||
		     (blend.separate_alpha_blend && (BlendFactorIsDualSource(blend.alpha_srcblend) ||
		                                     BlendFactorIsDualSource(blend.alpha_destblend))));
		if (pixel_info.dual_source_blending) {
			// MRT1 supplies the second blend source for target 0; blended targets are not integer.
			pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
			pixel_info.target_export_mapping[1] = pixel_info.target_export_mapping[0];
			pixel_info.target_uint_mask &= ~2u;
			pixel_info.target_sint_mask &= ~2u;
		} else if (blend.enable && !context.GetRenderTarget(0).info.blend_bypass &&
		           pixel_info.target_output_mode[0] != 0 && pixel_info.target_output_mode[0] != 7 &&
		           std::all_of(std::begin(pixel_info.target_output_mode) + 1,
		                       std::end(pixel_info.target_output_mode),
		                       [](uint8_t mode) { return mode == 0; })) {
			switch (ClassifyBlendMapping(blend, pixel_info.target_export_mapping[0])) {
				case BlendMappingSupport::SourceAlpha:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlpha;
					break;
				case BlendMappingSupport::SourceAlphaOne:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaOne;
					break;
				case BlendMappingSupport::SourceAlphaZero:
					pixel_info.alpha_blend_source = ShaderAlphaBlendSource::SourceAlphaZero;
					break;
				default: break;
			}
			if (pixel_info.alpha_blend_source != ShaderAlphaBlendSource::None) {
				pixel_info.dual_source_blending     = true;
				pixel_info.target_output_mode[1]    = pixel_info.target_output_mode[0];
				pixel_info.target_export_mapping[1] = {};
			}
		}
	}
	auto&       last_stage   = vertex_info[tess_active ? 2u : 0u];
	const auto& clip_control = context.GetClipControl();
	if (clip_control.clip_disable) {
		const auto& viewport = context.GetScreenViewport().viewports[0];
		const auto& limits   = m_graphics.GetPhysicalDeviceProperties().limits;
		auto&       clip     = last_stage.clip_space;
		clip.scale[0]        = viewport.xscale;
		clip.scale[1]        = viewport.yscale;
		clip.offset[0]       = viewport.xoffset;
		clip.offset[1]       = viewport.yoffset;
		clip.half_extent[0] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[0], 16384u)) * 0.5f;
		clip.half_extent[1] =
		    static_cast<float>(std::min(limits.maxViewportDimensions[1], 16384u)) * 0.5f;
		clip.enabled = true;
	} else if (clip_control.user_clip_planes != 0) {
		// CLIP_DISABLE also disables user planes. How they combine with shader clip and cull
		// distances is unverified; draw push constants only reach VS/mesh and PS, and the
		// generated RECTLIST stages do not forward clip distances.
		EXIT_NOT_IMPLEMENTED((last_stage.pa_cl_vs_out_cntl & 0xffffu) != 0 || tess_active ||
		                     Prospero::IsRectList(user_config.GetPrimType()));
		last_stage.user_clip_planes = clip_control.user_clip_planes;
	}
	auto push_data = ShaderRecompiler::IR::PushData::GraphicsWindow(
	    mesh_active, object_primitive_id, last_stage.user_clip_planes);
	if (pixel_active) {
		const auto* pixel_program = GetProgram(pixel_params, pixel_info, push_data);
		if (pixel_program == nullptr) {
			// KYTY_ASYNC_SHADERS: still compiling; with no vertex module the draw is dropped.
			return;
		}
		const auto& pixel_module = *pixel_program;
		for (const auto& output: pixel_module.info.info.outputs) {
			if (output.kind == ShaderRecompiler::IR::StageOutputKind::Mrt ||
			    output.kind == ShaderRecompiler::IR::StageOutputKind::ObjectPrimitiveId) {
				state.mrt_mask |= 1u << output.location;
			}
		}
		state.mrt_mask &= color_output_mask;
	}
	for (uint32_t i = 0; i < (tess_active ? 3u : 1u); i++) {
		if (GetProgram(vertex_params[i], vertex_info[i], push_data) == nullptr) {
			vertex_info[0].stage = {};
			return;
		}
	}
}

const ShaderModule* PipelineCache::GetComputeProgram(const HW::ComputeShaderInfo& regs,
                                                     ShaderComputeInputInfo&      input_info) {
	input_info.host_subgroup_size = m_graphics.SupportsComputeWave64() ? 64u : 32u;
	const auto        params      = PrepareProgram(regs, input_info);
	input_info.lds_storage = input_info.lds_size_dwords * 4u >
	    m_graphics.GetPhysicalDeviceProperties().limits.maxComputeSharedMemorySize;
	ShaderRecompiler::IR::PushData::Window push_data;
	const auto* module = GetProgram(params, input_info, push_data);
	// HW_ID2 reads are translated with the graphics compute queue's values.
	EXIT_NOT_IMPLEMENTED(module != nullptr && input_info.async_compute &&
	                     module->info.info.reads_queue_id);
	return module;
}

PipelineCache::Pipeline& PipelineCache::GetGraphicsPipeline(const CommandBuffer&   command,
                                                            const DrawRenderState& state,
                                                            const DrawTargets&     targets) {
	const auto* colors        = targets.colors;
	const auto& depth         = targets.depth;
	const auto  vertex_info   = state.VertexStages();
	const auto& ps_input_info = state.ps_input_info;
	const auto& vs_input_info = vertex_info.front();
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Gfx)", profiler::colors::DeepOrangeA200);

	const bool ps_active    = state.ps_active;
	const bool tessellation = vertex_info.size() == 3;
	std::array<const ShaderModule*, 4> stages {};
	for (uint32_t i = 0; i < vertex_info.size(); i++) {
		stages[i] = vertex_info[i].stage.module;
	}
	if (ps_active) {
		stages[3] = ps_input_info.stage.module;
	}
	const bool mesh        = stages[0]->info.stage == ShaderType::Mesh;
	const auto color_count = targets.color_count;

	auto&             ctx = command.GetRegisters();

	const HW::ModeControl& mc = ctx.GetModeControl();

	GraphicsPipelineKey key {};
	for (uint32_t i = 0; i < stages.size(); i++) {
		if (stages[i] != nullptr) {
			key.stage_ids[i] = stages[i]->id;
		}
	}
	auto&    static_params      = key.static_params;
	auto&    rendering          = key.rendering;
	uint32_t attachment_samples = 0;
	for (uint32_t i = 0; i < color_count; i++) {
		const auto slot = colors[i].target_slot;
		EXIT_IF(slot >= RENDER_COLOR_ATTACHMENTS_MAX);
		rendering.color_count = std::max(rendering.color_count, slot + 1);
		EXIT_IF(!colors[i].image_id || colors[i].desc.view_info.format == vk::Format::eUndefined);
		static_params.color_mask[slot] = colors[i].export_mapping.ApplyMask(
		    render_target_mask_slot(ctx.GetRenderTargetMask(), colors[i].target_slot));
		if (colors[i].desc.info.guest_format == Prospero::BufferFormat::k11_11_10UNorm) {
			static_params.color_mask[slot] = 1u;
		}
		rendering.color_formats[slot] = colors[i].desc.view_info.format;
		if (attachment_samples == 0) {
			attachment_samples = colors[i].desc.info.samples;
		} else if (attachment_samples != colors[i].desc.info.samples) {
			EXIT("mixed color attachment sample counts are unsupported: %u and %u\n",
			     attachment_samples, colors[i].desc.info.samples);
		}
		const auto& rt                        = ctx.GetRenderTarget(colors[i].target_slot);
		const auto& bc                        = ctx.GetBlendControl(colors[i].target_slot);
		auto alpha_source = ShaderAlphaBlendSource::None;
		if (slot == 0 && ps_active) {
			alpha_source = ps_input_info.alpha_blend_source;
		}
		static_params.blend_enable[slot] = bc.enable && !rt.info.blend_bypass;
		if (static_params.blend_enable[slot] && alpha_source == ShaderAlphaBlendSource::None &&
		    ClassifyBlendMapping(bc, colors[i].export_mapping) != BlendMappingSupport::Direct) {
			static_params.blend_enable[slot] = false;
			static std::atomic_bool warned = false;
			if (!warned.exchange(true, std::memory_order_relaxed)) {
				Log::WriteToConsoleAndLog(fmt::format(
				    "Warning: blending disabled for unsupported color mapping "
				    "(slot={} mapping=0x{:02x} color={}/{} alpha={}/{} separate={}).\n",
				    slot, colors[i].export_mapping.packed, bc.color_srcblend, bc.color_destblend,
				    bc.alpha_srcblend, bc.alpha_destblend, bc.separate_alpha_blend ? 1 : 0));
			}
		}
		if (static_params.blend_enable[slot]) {
			auto blend = bc;
			switch (alpha_source) {
				case ShaderAlphaBlendSource::SourceAlpha:
					blend.color_srcblend  = RemapSourceAlphaFactor(blend.color_srcblend);
					blend.color_destblend = RemapSourceAlphaFactor(blend.color_destblend);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::SourceAlphaOne:
				case ShaderAlphaBlendSource::SourceAlphaZero:
					// The second source carries the mapped source factor; its alpha stays logical Sa.
					blend.color_srcblend = static_cast<uint8_t>(Prospero::BlendFactor::kSrc1Color);
					blend.color_destblend =
					    static_cast<uint8_t>(Prospero::BlendFactor::kOneMinusSrc1Alpha);
					blend.separate_alpha_blend = false;
					break;
				case ShaderAlphaBlendSource::None: break;
			}
			static_params.color_srcblend[slot]       = blend.color_srcblend;
			static_params.color_comb_fcn[slot]       = blend.color_comb_fcn;
			static_params.color_destblend[slot]      = blend.color_destblend;
			static_params.separate_alpha_blend[slot] = blend.separate_alpha_blend;
			if (blend.separate_alpha_blend) {
				static_params.alpha_srcblend[slot]  = blend.alpha_srcblend;
				static_params.alpha_comb_fcn[slot]  = blend.alpha_comb_fcn;
				static_params.alpha_destblend[slot] = blend.alpha_destblend;
			}
		}
	}
	const bool with_depth =
	    depth.desc.view_info.format != vk::Format::eUndefined && static_cast<bool>(depth.image_id);
	if (with_depth) {
		const auto aspects       = depth.desc.view_info.aspect;
		rendering.depth_format   = aspects & vk::ImageAspectFlagBits::eDepth
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		rendering.stencil_format = aspects & vk::ImageAspectFlagBits::eStencil
		                               ? depth.desc.view_info.format
		                               : vk::Format::eUndefined;
		if (attachment_samples == 0) {
			attachment_samples = depth.desc.info.samples;
		} else if (attachment_samples != depth.desc.info.samples) {
			EXIT("mixed color/depth sample counts are unsupported: %u and %u\n", attachment_samples,
			     depth.desc.info.samples);
		}
	}
	if (color_count == 0 && !with_depth) {
		attachment_samples = render_sample_count(ctx.GetAaConfig().msaa_num_samples);
		EXIT_IF(!static_cast<bool>(
		    m_graphics.GetPhysicalDeviceProperties().limits.framebufferNoAttachmentsSampleCounts &
		    vulkan_sample_count(attachment_samples)));
	}
	EXIT_IF(attachment_samples == 0 ||
	        vulkan_sample_count(attachment_samples) == vk::SampleCountFlagBits {});

	const auto& clip_control               = ctx.GetClipControl();
	static_params.negative_one_to_one      = !clip_control.dx_clip_space;
	static_params.depth_clip_enable        = clip_control.IsZClipEnabled();
	static_params.topology                 = state.topology;
	static_params.primitive_restart_enable = state.primitive_restart_enable;
	static_params.samples                  = attachment_samples;
	static_params.sample_shading_enable =
	    ps_active && attachment_samples > 1 && ps_input_info.ps_sample_shading;
	static_params.alpha_to_coverage_enable = ps_active && ctx.GetShaderRegisters().AlphaToMask();
	const bool rect_list = Prospero::IsRectList(command.GetUserConfig().GetPrimType());
	static_params.provoking_vtx_last = mc.provoking_vtx_last;
	static_params.polygon_mode =
	    ResolvePolygonMode(mc, !rect_list && mc.cull_front, !rect_list && mc.cull_back);
	if (tessellation) {
		static_params.patch_control_points = vs_input_info.tess.input_control_points;
	} else if (!mesh && static_params.topology == vk::PrimitiveTopology::ePatchList) {
		// Rectangle lists expand through generated tessellation stages.
		static_params.patch_control_points = 3;
	}

	if (!mesh) {
		EXIT_IF(vs_input_info.buffers_num < 0 ||
		        vs_input_info.buffers_num > ShaderVertexInputInfo::RES_MAX ||
		        vs_input_info.resources_num < 0 ||
		        vs_input_info.resources_num > ShaderVertexInputInfo::RES_MAX);
		key.vertex_input.binding_count   = static_cast<uint8_t>(vs_input_info.buffers_num);
		key.vertex_input.attribute_count = static_cast<uint8_t>(vs_input_info.resources_num);
		for (int binding = 0; binding < vs_input_info.buffers_num; binding++) {
			const auto& buffer = vs_input_info.buffers[binding];
			key.vertex_input.bindings[binding] = {.stride   = buffer.stride,
			                                      .instance = buffer.fetch_index != 0};
		}
		for (int attribute = 0; attribute < vs_input_info.resources_num; attribute++) {
			const auto binding = vs_input_info.resources_dst[attribute].buffer_index;
			EXIT_IF(binding < 0 || binding >= vs_input_info.buffers_num);
			key.vertex_input.attributes[attribute] = {
			    .offset = static_cast<uint32_t>(vs_input_info.resources[attribute].Base48() -
			                                    vs_input_info.buffers[binding].addr),
			    .binding = static_cast<uint8_t>(binding),
			    .format  = vs_input_info.resources[attribute].RawFormat(),
			};
		}
	}

	auto [iter, inserted] = m_graphics_pipelines.try_emplace(key);
	auto& pipeline        = iter->second;
	if (!inserted) {
		if (pipeline.pipeline == nullptr || pipeline.joined) {
			AdoptPendingPipeline(pipeline, m_sync_compile);
		}
		if (!m_pairs.empty() && pipeline.joined != HalvesCompare::Joined()) {
			if (const auto pair = m_pairs.find(&pipeline); pair != m_pairs.end()) {
				pipeline = pipeline.joined ? pair->second.whole : pair->second.joined;
			}
		}
		if (m_prepared != nullptr) {
			m_prepared->NoteDraw(pipeline.joined);
		}
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(vs_input_info);
		if (ps_active) {
			ShaderDbgDumpInputInfo(ps_input_info);
		}
	}

	const int  halves = m_prepared != nullptr ? PreparedPipelines::Level(m_graphics) : 0;
	const bool async  = AsyncPipelinesEnabled() && !m_sync_compile;
	// The worker gets copies: a program's module list can grow and move its modules.
	const auto make_pending = [&] {
		auto pending = std::make_shared<PendingPipeline>();
		for (size_t i = 0; i < stages.size(); i++) {
			if (stages[i] != nullptr) {
				pending->stages[i] = std::make_shared<const ShaderModule>(*stages[i]);
			}
		}
		m_pending_pipelines.emplace(&pipeline, pending);
		return pending;
	};
	if (halves != 0 && !async &&
	    m_prepared->Join(pipeline, key, stages,
	                     halves >= 2 ? PreparedPipelines::Compile::Always
	                                 : PreparedPipelines::Compile::Never)) {
		m_prepared->NoteInstant();
		if (halves != 2) {
			SubmitWhole(m_graphics, m_driver_cache, make_pending(), key);
		}
		StorePipeline(key);
		CheckpointDriverCache();
		return pipeline;
	}

	if (async) {
		auto pending  = make_pending();
		pending->task = PipelineWorkers::Get().Submit([pending, key, &graphics = m_graphics, halves,
		                               prepared = m_prepared.get(), cache = m_driver_cache] {
			Pipeline result;
			{
				Common::DebugCounters::ScopedTimer timer(
				    Common::DebugCounters::Counter::PipelinesCreated,
				    Common::DebugCounters::Counter::PipelineCreateNs,
				    Common::DebugCounters::Peak::PipelineCreateNs);
				if (halves == 0 ||
				    !prepared->Join(result, key, pending->Stages(),
				                    halves >= 2 ? PreparedPipelines::Compile::Always
				                                : PreparedPipelines::Compile::Pixel)) {
					CreatePipelineInternal(graphics, result, key, pending->Stages(), cache);
				} else if (halves != 2) {
					SubmitWhole(graphics, cache, pending, key);
				}
			}
			std::scoped_lock lock(pending->mutex);
			pending->result = result;
			pending->done   = true;
			pending->cv.notify_all();
		});
		StorePipeline(key);
		CheckpointDriverCache();
		return pipeline;
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		const auto begin = std::chrono::steady_clock::now();
		CreatePipelineInternal(m_graphics, pipeline, key, stages, m_driver_cache);
		// The GPU thread waited for this one: say what was drawn, to tell which passes stall.
		const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
		                    std::chrono::steady_clock::now() - begin).count();
		static uint32_t logged = 0;
		if (ms >= 20 && logged < 1000) {
			logged++;
			const auto& rt = ctx.GetRenderTarget(0);
			LOGF("SyncPipeline: %u ms, target=0x%016" PRIx64 " %ux%u z_test=%d zfunc=%u mask=0x%08x ps=0x%016" PRIx64 "\n",
			     static_cast<uint32_t>(ms), static_cast<uint64_t>(rt.base.addr),
			     static_cast<uint32_t>(rt.attrib2.width) + 1u,
			     static_cast<uint32_t>(rt.attrib2.height) + 1u, ctx.GetDepthControl().z_enable ? 1 : 0,
			     static_cast<uint32_t>(ctx.GetDepthControl().zfunc),
			     static_cast<uint32_t>(ctx.GetRenderTargetMask()),
			     ps_active ? ps_input_info.stage.module->info.shader_hash : uint64_t {0});
		}
	}
	StorePipeline(key);
	CheckpointDriverCache();

	return pipeline;
}

bool PipelineCache::HasComputePipeline(const ShaderComputeInputInfo& input_info) const {
	return m_compute_pipelines.contains(input_info.stage.module->id);
}

PipelineCache::Pipeline& PipelineCache::GetComputePipeline(const ShaderComputeInputInfo& input_info) {
	KYTY_PROFILER_BLOCK("PipelineCache::CreatePipeline(Compute)", profiler::colors::RedA100);

	const auto& module = *input_info.stage.module;

	if (FastCompute::Enabled()) {
		GetFastCompute().TakeFinished([this](uint64_t id, vk::Pipeline full) {
			return std::exchange(m_compute_pipelines.at(id).pipeline, full);
		});
	}
	auto [iter, inserted] = m_compute_pipelines.try_emplace(module.id);
	auto& pipeline        = iter->second;
	if (!inserted) {
		return pipeline;
	}

	if (graphics_debug_dump_enabled()) {
		ShaderDbgDumpInputInfo(input_info);
	}

	{
		Common::DebugCounters::ScopedTimer timer(Common::DebugCounters::Counter::PipelinesCreated,
		                                         Common::DebugCounters::Counter::PipelineCreateNs,
		                                         Common::DebugCounters::Peak::PipelineCreateNs);
		if (FastCompute::Enabled()) {
			CreateComputeLayouts(m_graphics, pipeline, module);
			pipeline.pipeline =
			    GetFastCompute().Create(m_graphics, module.id, pipeline.pipeline_layout,
			                            ComputePipelineSource(module), m_driver_cache);
		} else {
			CreateComputeLayouts(m_graphics, pipeline, module);
			if (m_prepared != nullptr) {
				pipeline.pipeline = m_prepared->Compute(pipeline.pipeline_layout, module);
			}
			if (!pipeline.pipeline) {
				pipeline.pipeline = CreateComputePipeline(m_graphics, pipeline.pipeline_layout,
				                                          ComputePipelineSource(module),
				                                          m_driver_cache);
			}
		}
	}
	CheckpointDriverCache();

	return pipeline;
}
} // namespace Libs::Graphics
