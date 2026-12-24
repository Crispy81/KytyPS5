#include "common/emulatorConfig.h"

#include "common/assert.h"
#include "common/debugCounters.h"
#include "common/liveSwitches.h"

#include <algorithm>
#include <cstdlib>
#include <memory>

namespace Config {

static std::unique_ptr<ConfigOptions> g_config;

void Initialize() {
	EXIT_IF(g_config != nullptr);

	g_config = std::make_unique<ConfigOptions>();
}

void Shutdown() {
	Common::DebugCounters::SetEnabled(false);
	g_config.reset();
}

void Load(const ConfigOptions& cfg) {
	EXIT_IF(g_config == nullptr);
	EXIT_IF(cfg.user_name.empty() || cfg.user_name.size() > MAX_USER_NAME_LENGTH);
	EXIT_IF(!IsConfiguredUserIdValid(cfg.user_id));
	EXIT_IF(cfg.controller_speaker_volume > 100 || cfg.controller_vibration_intensity > 100);
	EXIT_IF(cfg.keyboard_player > static_cast<uint32_t>(MAX_PLAYERS));

	*g_config = cfg;
	Common::DebugCounters::SetEnabled(cfg.perf_overlay_enabled);
}

uint32_t GetScreenWidth() {
	return g_config->screen_width;
}

uint32_t GetScreenHeight() {
	return g_config->screen_height;
}

const std::string& GetUserName() {
	return g_config->user_name;
}

int32_t GetUserId() {
	return g_config->user_id;
}

const std::string& GetAudioInputDevice() {
	return g_config->audio_input_device;
}

AudioOutput GetAudioOutput() {
	return g_config->audio_output;
}

bool Audio3dEnabled() {
	return g_config->audio_3d_enabled;
}

const std::optional<ControllerColor>& GetControllerColor() {
	return g_config->controller_color;
}

uint32_t GetControllerSpeakerVolume() {
	return g_config->controller_speaker_volume;
}

uint32_t GetControllerVibrationIntensity() {
	return g_config->controller_vibration_intensity;
}

uint32_t GetKeyboardPlayer() {
	return g_config->keyboard_player;
}

int32_t GetPlayerUserId(int player) {
	return g_config->user_id + player * PLAYER_USER_ID_STEP;
}

int GetPlayerFromUserId(int32_t user_id) {
	for (int player = 0; player < MAX_PLAYERS; player++) {
		if (user_id == GetPlayerUserId(player)) {
			return player;
		}
	}
	return -1;
}

bool IsGuestUserId(int32_t user_id) {
	return GetPlayerFromUserId(user_id) > 0;
}

PresentMode GetPresentMode() {
	return g_config->present_mode;
}

int32_t GetGpuIndex() {
	return g_config->gpu_index;
}

bool FullscreenEnabled() {
	return g_config->fullscreen_enabled;
}

bool HdrEnabled() {
	return g_config->hdr_enabled;
}

bool HideCursorEnabled() {
	return g_config->hide_cursor_enabled;
}

bool StretchEnabled() {
	return g_config->stretch_enabled;
}

bool VrEnabled() {
	return g_config->vr_enabled;
}

bool Ps5ProEnabled() {
	return g_config->pro_enabled;
}

PssrUpscaler GetPssrUpscaler() {
	return g_config->pssr_upscaler;
}

const std::filesystem::path& GetDlssFolder() {
	return g_config->dlss_folder;
}

uint32_t GetDlssPreset() {
	return g_config->dlss_preset;
}

const std::filesystem::path& GetFsrFolder() {
	return g_config->fsr_folder;
}

bool AmdCpuEnabled() {
	return g_config->amd_cpu_enabled;
}

bool GuestTscEnabled() {
	// The time scale works on the presented counter, so it needs the guest RDTSC rewrite too.
	return g_config->guest_tsc_enabled || GuestTimeScale() != 1.0;
}

// KYTY_GUEST_TIME_SCALE=0.25: the guest's counters advance at a quarter of real time while their
// reported rate stays the same. A game at 13 fps then sees the frame times of 52 fps, in slow
// motion, which tells faults caused by a low frame rate from others. A test switch; 1 is off.
double GuestTimeScale() {
	static const double scale = [] {
		const char*  text  = std::getenv("KYTY_GUEST_TIME_SCALE");
		const double value = text != nullptr ? std::strtod(text, nullptr) : 1.0;
		return value >= 0.05 && value <= 4.0 ? value : 1.0;
	}();
	return scale;
}

uint32_t GetVblankFrequency() {
	return std::clamp(g_config->vblank_frequency, 30u, 360u);
}

uint32_t GetConsoleLanguage() {
	return g_config->console_language;
}

bool VulkanValidationEnabled() {
	return g_config->vulkan_validation_enabled;
}

bool IsNetworkConnected() {
	return g_config->network_connected;
}

bool PsnEmulationEnabled() {
	return g_config->psn_emulation_enabled;
}

bool ShaderValidationEnabled() {
	return g_config->shader_validation_enabled;
}

bool ShaderCacheEnabled() {
	return g_config->shader_cache_enabled;
}

LogDirection GetShaderLogDirection() {
	return g_config->shader_log_direction;
}

std::filesystem::path GetShaderLogFolder() {
	return g_config->shader_log_folder;
}

bool CommandBufferDumpEnabled() {
	return g_config->command_buffer_dump_enabled;
}

std::filesystem::path GetCommandBufferDumpFolder() {
	return g_config->command_buffer_dump_folder;
}

bool GraphicsDebugDumpEnabled() {
	return g_config->graphics_debug_dump_enabled;
}

LogDirection GetPrintfDirection() {
	return g_config->printf_direction;
}

std::filesystem::path GetPrintfOutputFile() {
	return g_config->printf_output_file;
}

bool ProfilerEnabled() {
	return g_config->profiler_enabled;
}

bool SpirvDebugPrintfEnabled() {
	return g_config->spirv_debug_printf_enabled;
}

bool GpuAssistedValidationEnabled() {
	return g_config->gpu_assisted_validation_enabled && g_config->vulkan_validation_enabled;
}

bool RenderDocEnabled() {
	return g_config->renderdoc_enabled;
}

bool ReadbackLinearImagesEnabled() {
	return g_config->readback_linear_images;
}

void ForceReadbackLinearImages() {
	g_config->readback_linear_images = true;
}

bool TrackArrayLayerWritesEnabled() {
	// KYTY_TRACK_LAYER_WRITES=1 turns it on for any title, =0 off. Read once, at start-up.
	const int env = LiveSwitches::Tristate("KYTY_TRACK_LAYER_WRITES");
	return env >= 0 ? env == 1 : g_config->track_array_layer_writes;
}

void ForceTrackArrayLayerWrites() {
	g_config->track_array_layer_writes = true;
}

bool ReadbackTiledImagesEnabled() {
	return g_config->readback_tiled_images;
}

bool ReadbackStorageImagesEnabled() {
	return g_config->readback_storage_images;
}

void ForceReadbackTiledImages() {
	g_config->readback_tiled_images = true;
}

void ForceReadbackStorageImages() {
	g_config->readback_storage_images = true;
}

bool StencilFromR8WritesEnabled() {
	// KYTY_STENCIL_FROM_R8=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_STENCIL_FROM_R8");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->stencil_from_r8_writes;
}

void ForceStencilFromR8Writes() {
	g_config->stencil_from_r8_writes = true;
}

bool RewatchAfterMprotectEnabled() {
	// KYTY_REWATCH_MPROTECT=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_REWATCH_MPROTECT");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->rewatch_after_mprotect;
}

void ForceRewatchAfterMprotect() {
	g_config->rewatch_after_mprotect = true;
}

bool StencilRawReadsEnabled() {
	// KYTY_STENCIL_RAW_READ=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_STENCIL_RAW_READ");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->stencil_raw_reads;
}

bool IdPassEmptyPixelShaderEnabled() {
	// KYTY_ID_PASS_EMPTY_PS=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_ID_PASS_EMPTY_PS");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->id_pass_empty_pixel_shader;
}

void ForceIdPassEmptyPixelShader() {
	g_config->id_pass_empty_pixel_shader = true;
}

bool HtilePendingFillsEnabled() {
	// KYTY_HTILE_PENDING_CLEAR=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_HTILE_PENDING_CLEAR");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->htile_pending_fills;
}

void ForceHtilePendingFills() {
	g_config->htile_pending_fills = true;
}

bool HtileClearWritesEnabled() {
	// KYTY_HTILE_CLEAR_WRITES=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_HTILE_CLEAR_WRITES");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->htile_clear_writes;
}

void ForceHtileClearWrites() {
	g_config->htile_clear_writes = true;
}

bool HtileFromDepthEnabled() {
	// KYTY_HTILE_FROM_DEPTH=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_HTILE_FROM_DEPTH");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->htile_from_depth;
}

void ForceHtileFromDepth() {
	g_config->htile_from_depth = true;
}

bool HtileTileClearsEnabled() {
	// KYTY_HTILE_TILE_CLEARS=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_HTILE_TILE_CLEARS");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->htile_tile_clears;
}

void ForceHtileTileClears() {
	g_config->htile_tile_clears = true;
}

bool SameBaseImageFirstEnabled() {
	// KYTY_SAME_BASE_IMAGE_FIRST=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_SAME_BASE_IMAGE_FIRST");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->same_base_image_first;
}

void ForceSameBaseImageFirst() {
	g_config->same_base_image_first = true;
}

bool ArrayViewOffsetEnabled() {
	// KYTY_ARRAY_VIEW_OFFSET=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_ARRAY_VIEW_OFFSET");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->array_view_offset;
}

void ForceArrayViewOffset() {
	g_config->array_view_offset = true;
}

bool AlphaViewReadsRedEnabled() {
	// KYTY_ALPHA_VIEW_READS_RED=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_ALPHA_VIEW_READS_RED");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->alpha_view_reads_red;
}

void ForceAlphaViewReadsRed() {
	g_config->alpha_view_reads_red = true;
}

bool HtileCopyKeepsDepthEnabled() {
	// KYTY_HTILE_COPY_KEEPS_DEPTH=1 turns it on for any title, =0 off.
	static thread_local LiveSwitches::Cached<int> env([] {
		return LiveSwitches::Tristate("KYTY_HTILE_COPY_KEEPS_DEPTH");
	});
	return env.Value() >= 0 ? env.Value() == 1 : g_config->htile_copy_keeps_depth;
}

void ForceHtileCopyKeepsDepth() {
	g_config->htile_copy_keeps_depth = true;
}

void ForceStencilRawReads() {
	g_config->stencil_raw_reads = true;
}

uint32_t UnboundedImageTableRows() {
	// KYTY_IMAGE_TABLE_ROWS=N sets it for any title (0 = off).
	if (const char* text = std::getenv("KYTY_IMAGE_TABLE_ROWS"); text != nullptr && *text != '\0') {
		return static_cast<uint32_t>(std::strtoul(text, nullptr, 10));
	}
	return g_config->unbounded_image_table_rows;
}

void ForceUnboundedImageTableRows(uint32_t rows) {
	g_config->unbounded_image_table_rows = rows;
}

bool BranchPhiDescriptorsEnabled() {
	// KYTY_BRANCH_PHI=1/0 overrides the title default.
	if (const char* text = std::getenv("KYTY_BRANCH_PHI"); text != nullptr && *text != '\0') {
		return *text != '0';
	}
	return g_config->branch_phi_descriptors;
}

void ForceBranchPhiDescriptors() {
	g_config->branch_phi_descriptors = true;
}

bool InvariantVertexPositionEnabled() {
	// KYTY_INVARIANT_POSITION=1/0 overrides the title default.
	if (const char* text = std::getenv("KYTY_INVARIANT_POSITION"); text != nullptr && *text != '\0') {
		return *text != '0';
	}
	return g_config->invariant_vertex_position;
}

void ForceInvariantVertexPosition() {
	g_config->invariant_vertex_position = true;
}

bool SharedMemoryFencesEnabled() {
	// KYTY_SHARED_FENCES=1/0 overrides the title default.
	if (const char* text = std::getenv("KYTY_SHARED_FENCES"); text != nullptr && *text != '\0') {
		return *text != '0';
	}
	return g_config->shared_memory_fences;
}

void ForceSharedMemoryFences() {
	g_config->shared_memory_fences = true;
}

bool GrowStencilDepthEnabled() {
	// KYTY_GROW_STENCIL_DEPTH=1: a texture array that starts at a depth/stencil target grows the
	// depth image to the whole array instead of moving it to a colour copy every draw (off by
	// default; TLOU Part II rebuilt a 413 MB copy 15 times in one frame and ran out of memory).
	static const bool on = [] {
		const char* text = std::getenv("KYTY_GROW_STENCIL_DEPTH");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return on;
}

bool LiveBudgetEnabled() {
	// KYTY_LIVE_BUDGET=1: cache collection levels follow the current driver budget (off by default).
	static const bool on = [] {
		const char* text = std::getenv("KYTY_LIVE_BUDGET");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return on;
}

bool LateGcEnabled() {
	// KYTY_LATE_GC=1: the caches free nothing until device memory is nearly full, and then only as
	// much as is needed (off by default).
	static const bool on = [] {
		const char* text = std::getenv("KYTY_LATE_GC");
		return text != nullptr && *text != '\0' && *text != '0';
	}();
	return on;
}

uint32_t ImageGcIdleTicks() {
	// KYTY_IMAGE_GC_IDLE=N sets it for any title (0 = default ages).
	static const uint32_t value = [] {
		const char* text = std::getenv("KYTY_IMAGE_GC_IDLE");
		return text != nullptr && *text != '\0' ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10))
		                                         : UINT32_MAX;
	}();
	return value != UINT32_MAX ? value : g_config->image_gc_idle_ticks;
}

void ForceImageGcIdleTicks(uint32_t ticks) {
	g_config->image_gc_idle_ticks = ticks;
}

uint32_t DedicatedImageTexels() {
	static const uint32_t value = [] {
		const char* text = std::getenv("KYTY_DEDICATED_IMAGE_TEXELS");
		return text != nullptr && *text != '\0' ? static_cast<uint32_t>(std::strtoul(text, nullptr, 10))
		                                         : UINT32_MAX;
	}();
	return value != UINT32_MAX ? value : g_config->dedicated_image_texels;
}

void ForceDedicatedImageTexels(uint32_t texels) {
	g_config->dedicated_image_texels = texels;
}

bool ImageOverBudgetFallback() {
	static const int value = [] {
		const char* text = std::getenv("KYTY_IMAGE_OVER_BUDGET");
		return text != nullptr && *text != '\0' ? (*text != '0' ? 1 : 0) : -1;
	}();
	return value >= 0 ? value == 1 : g_config->image_over_budget_fallback;
}

void ForceImageOverBudgetFallback() {
	g_config->image_over_budget_fallback = true;
}

bool SyncRawImageBuffersEnabled() {
	return g_config->sync_raw_image_buffers;
}

uint32_t GetFlushDraws() {
	return g_config->flush_draws;
}

bool TessellationEnabled() {
	return g_config->tessellation_enabled;
}

bool OcclusionQueriesEnabled() {
	return g_config->occlusion_queries_enabled;
}

void ForceOcclusionQueriesOff() {
	g_config->occlusion_queries_enabled = false;
}

bool RelaxedShaderFloatEnabled() {
	return g_config->relaxed_shader_float;
}

bool NativeRtEnabled() {
	return g_config->native_rt;
}

bool LodStatsEnabled() {
	return g_config->lod_stats_enabled;
}

bool TrophyEnabled() {
	return g_config->trophy_enabled;
}

uint32_t GetTrophyDurationSeconds() {
	return std::clamp(g_config->trophy_duration_seconds, 5u, 10u);
}

// KYTY_PLAYGO_HACK=1 (environment or kyty_switches.txt) does the same as --playgo-hack, for
// dumps without PlayGo chunk data started from the launcher.
bool PlayGoHackEnabled() {
	const char* text = std::getenv("KYTY_PLAYGO_HACK");
	return g_config->playgo_hack_enabled || (text != nullptr && *text != '0');
}

bool SkipNoticeScreen() {
	return g_config->skip_notice_screen;
}

const std::string& GetLaunchActivity() {
	return g_config->launch_activity;
}

#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
bool RedZoneProtectionEnabled() {
	return g_config->red_zone_protection_enabled;
}
#endif

const Keymap& GetKeymap() {
	return g_config->keymap;
}

const std::vector<std::string>& GetGuestArguments() {
	return g_config->guest_arguments;
}

} // namespace Config
