#include "emulator.h"

#include "common/abi.h"
#include "common/assert.h"
#include "common/emulatorConfig.h"
#include "common/file.h"
#include "common/logging/log.h"
#include "common/profiler.h"
#include "common/singleton.h"
#include "common/stringUtils.h"
#include "common/subsystems.h"
#include "common/systemInfo.h"
#include "common/threads.h"
#include "common/titleGroups.h"
#include "graphics/host_gpu/renderer/shaderPrepare.h"
#include "graphics/presentation/systemOverlay.h"
#include "graphics/presentation/window.h"
#include "kernel/fileSystem.h"
#include "kernel/memory.h"
#include "kernel/pthread.h"
#include "kytyGitVersion.h"
#include "libs/agc.h"
#include "libs/audio.h"
#include "libs/controller.h"
#include "libs/libs.h"
#include "libs/network.h"
#include "loader/additionalContent.h"
#include "loader/runtimeLinker.h"
#include "loader/systemContent.h"

#include <cstdlib>
#include <filesystem>
#include <thread>

#ifdef KYTY_PGO_RECORD
#include <chrono>
#include <cinttypes>
#include <mutex>
#include <process.h>
#include <string>
#include <system_error>

// The profile runtime clang links in with -fprofile-generate.
extern "C" {
int  __llvm_profile_write_file(void);
void __llvm_profile_set_filename(const char* name);
}
#endif

namespace Emulator {

#ifdef KYTY_PGO_RECORD
// The emulator ends with quick_exit, which skips the runtime's own write, and may end in a crash:
// the counts so far are saved every minute and when the window closes. Each save is complete
// before it replaces the one before.
static std::mutex            g_profile_mutex;
static std::filesystem::path g_profile_file;
static std::filesystem::path g_profile_part;

static void SaveProfile() {
	std::scoped_lock lock(g_profile_mutex);
	const auto       start = std::chrono::steady_clock::now();
	std::error_code  error;
	// The runtime appends to a file that is already there.
	std::filesystem::remove(g_profile_part, error);
	const int result = __llvm_profile_write_file();
	if (result == 0) {
		std::filesystem::rename(g_profile_part, g_profile_file, error);
	}
	const auto size = result == 0 && !error ? std::filesystem::file_size(g_profile_file, error) : 0;
	const auto ms =
	    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
	LOGF("ProfileRecording: %s, %" PRIu64 " bytes in %.0f ms\n",
	     result == 0 && !error ? "saved" : "NOT SAVED", static_cast<uint64_t>(size), ms);
}

static void StartProfileRecording() {
	std::error_code error;
	const auto      name = "kyty_pgo_" + std::to_string(_getpid());
	// Relative names: the runtime takes a narrow path, which the folder's own name may not fit.
	g_profile_file = name + ".profraw";
	g_profile_part = name + ".part";
	std::filesystem::remove(g_profile_part, error);
	__llvm_profile_set_filename((name + ".part").c_str());
	LOGF("ProfileRecording: on, %s.profraw\n", name.c_str());
	EXIT_NOT_IMPLEMENTED(at_quick_exit(SaveProfile) != 0);
	std::thread([] {
		for (;;) {
			std::this_thread::sleep_for(std::chrono::minutes(1));
			SaveProfile();
		}
	}).detach();
}
#endif

static void PrintSystemInfo() {
	const Common::SystemInfo info = Common::GetSystemInfo();

#if defined(__APPLE__)
	static constexpr auto platform_name = "macOS";
#elif KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
	static constexpr auto platform_name = "Windows";
#elif KYTY_PLATFORM == KYTY_PLATFORM_LINUX
	static constexpr auto platform_name = "Linux";
#else
	static constexpr auto platform_name = "Unknown";
#endif

	LOGF("Build\n"
	     "  version: %s\n\n"
	     "Host\n"
	     "  os:      %s\n"
	     "  cpu:     %s\n"
	     "  threads: %u\n\n",
	     KYTY_BUILD_LABEL, platform_name, info.ProcessorName.c_str(),
	     std::thread::hardware_concurrency());
}

static void KytyClose() {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	rt->Clear();

	LOGF("done!\n");

	Common::Subsystems::EmergencyShutdownActive();
}

static void MountOrCreateDir(const std::filesystem::path& dir, const std::string& point) {
	if (!Common::File::IsDirectoryExisting(dir)) {
		Common::File::CreateDirectories(dir);
	}

	EXIT_NOT_IMPLEMENTED(!Common::File::IsDirectoryExisting(dir));

	Libs::LibKernel::FileSystem::Mount(dir, point);
	auto dir_text = Common::PathToString(dir);
	LOGF("Mounted %s -> %s\n", point.c_str(), dir_text.c_str());
}

static void MountSandboxDirs() {
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) {
		title_id = "UNKNOWN";
	}

	MountOrCreateDir("_DownloadData/" + title_id, "/download0");
	MountOrCreateDir("_TempData/" + title_id, "/temp0");
	MountOrCreateDir("_TempData/" + title_id, "/temp");
}

// Settings a title needs to render correctly, applied whatever the launcher chose, for that title
// only. KYTY_NO_TITLE_DEFAULTS=1 turns them off (to check a title without them).
static void ApplyTitleDefaults() {
	if (const char* off = std::getenv("KYTY_NO_TITLE_DEFAULTS");
	    off != nullptr && *off != '\0' && *off != '0') {
		return;
	}
	std::string title_id;
	if (!Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id) || title_id.empty()) {
		std::string content_id;
		if (Loader::SystemContentParamSfoGetString("CONTENT_ID", &content_id) &&
		    content_id.size() == 36 && content_id[6] == '-' && content_id[16] == '_') {
			title_id = content_id.substr(7, 9);
		}
	}
	// Dead Space (PPSA03845) reads small GPU-written linear images on the CPU (1x1 exposure
	// targets, 16x16 cube probes) to compute its lighting probes. Without readback its CPU sees
	// stale memory and the probes blow up into green, red or blue tints.
	if (title_id == "PPSA03845" && !Config::ReadbackLinearImagesEnabled()) {
		Config::ForceReadbackLinearImages();
		Log::WriteToConsoleAndLog("Title defaults: linear image readback on for PPSA03845\n");
	}
	// Star Wars Jedi: Survivor (PPSA07783, Unreal Engine 4) copies its 1x1 exposure to a linear
	// image every frame and reads it on the CPU; stale values made the picture flash black and
	// blown out (surv1, 2026-12-19).
	// Star Wars Jedi: Fallen Order (PPSA02199) is Unreal Engine 4 too; characters flashed too bright
	// for a moment in a cutscene (jfo1, 2026-12-19).
	if ((title_id == "PPSA07783" || title_id == "PPSA02199") &&
	    !Config::ReadbackLinearImagesEnabled()) {
		Config::ForceReadbackLinearImages();
		Log::WriteToConsoleAndLog("Title defaults: linear image readback on for " + title_id + "\n");
	}
	// Fallen Order's CPU reads the sky's ambient light from the last level of a tiled 32x32 half-float
	// cube (UE4's sky light). It got -65504 in every term, as if it read all ones because the cube is
	// never written back, which lit surfaces facing one way far too bright (jfo6). Six faces are 6144 texels, over the usual 64x64 limit. Storage
	// readback makes the CPU wait for the data, as in Callisto.
	if (title_id == "PPSA02199") {
		Config::ForceReadbackTiledImages();
		Config::ForceReadbackStorageImages();
		if (std::getenv("KYTY_TILED_READBACK_MAX_TEXELS") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
			_putenv_s("KYTY_TILED_READBACK_MAX_TEXELS", "6144");
#else
			setenv("KYTY_TILED_READBACK_MAX_TEXELS", "6144", 0);
#endif
		}
		Log::WriteToConsoleAndLog("Title defaults: tiled + storage image readback up to 6144 texels for PPSA02199\n");
	}
	// Fallen Order's gameplay music stuttered (jfo5, fix confirmed jfo6): its Wwise reads the consumed
	// byte count right after the result, where the format block was written, so it never moved on to
	// the next 32 KB of a music stream.
	if (title_id == "PPSA02199" && std::getenv("KYTY_AJM_STREAM_FIRST") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_AJM_STREAM_FIRST", "1");
#else
		setenv("KYTY_AJM_STREAM_FIRST", "1", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: stream info first in audio results for PPSA02199\n");
	}
	// Survivor's streamed textures filled video memory in a cutscene until image creation failed (surv2);
	// with these memory use stayed inside the budget (surv3).
	if (title_id == "PPSA07783") {
		Config::ForceImageGcIdleTicks(8);
		Config::ForceDedicatedImageTexels(1920u * 1080u);
		Config::ForceImageOverBudgetFallback();
		Log::WriteToConsoleAndLog("Title defaults: image memory kept inside the budget for PPSA07783\n");
	}
	// The Callisto Protocol (PPSA03352) writes each reflection capture into its cube array on the
	// CPU, one face after another. Only the first face's page faults before the image stops being
	// tracked, so the other five faces kept stale bytes and the reflections glared.
	// PPSA03351 is the US release, PPSA03352 the European one.
	if ((title_id == "PPSA03351" || title_id == "PPSA03352") &&
	    !Config::TrackArrayLayerWritesEnabled()) {
		Config::ForceTrackArrayLayerWrites();
		Log::WriteToConsoleAndLog("Title defaults: array layer write tracking on for " + title_id +
		                          "\n");
	}
	// With occlusion queries on, its lights flicker on and off; with them off (the launcher
	// checkbox, tested 2026-12-13) the lights stay solid.
	if ((title_id == "PPSA03351" || title_id == "PPSA03352") && Config::OcclusionQueriesEnabled()) {
		Config::ForceOcclusionQueriesOff();
		Log::WriteToConsoleAndLog("Title defaults: occlusion queries off for " + title_id + "\n");
	}
	// Its CPU reads back small GPU-written images (1x1 RGBA32F, linear and tiled) to compute the
	// sky light's average brightness. Without readback that reads 0, the reflection pass divides
	// by its 1e-4 floor and the walls turn white (tiled + storage fixes that). The opening
	// cutscene also flickers badly unless linear readback is on, so all three (tested 2026-12-13).
	if (title_id == "PPSA03351" || title_id == "PPSA03352") {
		Config::ForceReadbackLinearImages();
		Config::ForceReadbackTiledImages();
		Config::ForceReadbackStorageImages();
		Log::WriteToConsoleAndLog("Title defaults: linear + tiled + storage image readback on for " + title_id + "\n");
		// Its distortion pass writes the particle depth buffer's stencil plane from a compute
		// shader as an R8Uint image. Without carrying that into the depth target, stale stencil
		// gates the stochastic refraction pass over big blocks: speckles (2026-12-13).
		Config::ForceStencilFromR8Writes();
		Log::WriteToConsoleAndLog("Title defaults: stencil plane from R8 compute writes on for " + title_id + "\n");
	}
	// Resident Evil Requiem (PPSA31246): its reflection denoiser fills groupshared memory and reads
	// the neighbours' texels without a barrier, relying on the wave's lockstep. Reordered reads
	// gave garbage and NaN texels: coloured speckles over the picture (2026-12-17). Pragmata
	// showed speckles too without this set and none with it (prag2, prag5), so the whole RE
	// Engine list gets it.
	if (TitleGroups::IsReEngine(title_id)) {
		Config::ForceSharedMemoryFences();
		Log::WriteToConsoleAndLog("Title defaults: groupshared memory fences for " + title_id + "\n");
	}
	// Uncharted: Legacy of Thieves Collection (PPSA05389): shader b48b2f95 samples a bindless
	// table that holds cube probes beside 2D textures. The 2D entries failed specialization and
	// the draw was skipped every frame (ull_11, 2026-12-18). Bind them as null instead.
	// The Last of Us Part II Remastered (PPSA15508): materials without a texture use key -1, which
	// skipped the draws of 14 shaders after the first cutscene (tlou2_28, 2026-12-18).
	if ((title_id == "PPSA05389" || title_id == "PPSA15508") && std::getenv("KYTY_NULL_MISMATCHED_IMAGES") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_NULL_MISMATCHED_IMAGES", "1");
#else
		setenv("KYTY_NULL_MISMATCHED_IMAGES", "1", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: mismatched indirect image entries bound as null for " + title_id + "\n");
	}
	// Uncharted: Legacy of Thieves Collection (PPSA05389) ran out of video memory with 3.3 GB of it
	// free inside half-empty 256 MiB blocks (ull_32, 2026-12-21).
	if (title_id == "PPSA05389" && std::getenv("KYTY_VMA_BLOCK_MB") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_VMA_BLOCK_MB", "64");
#else
		setenv("KYTY_VMA_BLOCK_MB", "64", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: 64 MiB video memory blocks for " + title_id + "\n");
	}
	// Uncharted: Legacy of Thieves Collection (PPSA05389) froze underwater: its HUD jobs waited for
	// the one worker that was spinning on a lock held until they finish (ull_21, 2026-12-19).
	if (title_id == "PPSA05389" && std::getenv("KYTY_UNPIN_FLASH_JOBS") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_UNPIN_FLASH_JOBS", "1");
#else
		setenv("KYTY_UNPIN_FLASH_JOBS", "1", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: HUD jobs run on any worker for " + title_id + "\n");
	}
	// The Last of Us Part I (PPSA03396) draws the truck's rear-view mirror, a whole scene, into a
	// small target. The GPU thread compiled its materials one by one: 40 s freezes (tlou56,
	// 2026-12-19). Let them pop in from the background like the main view.
	if (title_id == "PPSA03396" && std::getenv("KYTY_ASYNC_SMALL_SCENES") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_ASYNC_SMALL_SCENES", "1");
#else
		setenv("KYTY_ASYNC_SMALL_SCENES", "1", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: small scene views compile in the background for " + title_id + "\n");
	}
	// The Last of Us Part I (PPSA03396) changes the protection of memory holding indirect
	// dispatch arguments (sceKernelMtypeprotect) after the GPU caches started watching it. The
	// host protection change dropped their write watches, so the CPU's later writes of the group
	// counts never reached the GPU copy: stale counts, a runaway dispatch, device lost.
	// The Last of Us Part II Remastered (PPSA15508) runs on the same engine, so it starts with
	// the same set (2026-12-17); split it if a fix turns out to hurt Part II.
	// Uncharted: Legacy of Thieves Collection (PPSA05389) is the same engine too: dark characters
	// and a device lost after a burst of dispatches at the end of the first cutscene (ull_3,
	// 2026-12-18), as in Part I before this set.
	if (title_id == "PPSA03396" || title_id == "PPSA15508" || title_id == "PPSA05389") {
		Config::ForceRewatchAfterMprotect();
		Log::WriteToConsoleAndLog("Title defaults: page watches restored after mprotect for " + title_id + "\n");
		// It updates material constants and object tables with a compute shader that copies up to
		// eight blocks per dispatch through addresses it reads at run time. A source page no
		// buffer backed yet read as zeros, and the copy kept them: black characters and missing
		// pieces, different on every run. Read the guest's bytes in place instead.
		if (std::getenv("KYTY_BDA_FALLBACK") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
			_putenv_s("KYTY_BDA_FALLBACK", "1");
#else
			setenv("KYTY_BDA_FALLBACK", "1", 0);
#endif
			Log::WriteToConsoleAndLog("Title defaults: unbacked shader addresses read guest memory for " + title_id + "\n");
		}
		// It clears its stencil with a compute fill, draws into it, then copies it with a compute
		// shader. The copy read the fill, so character pixels lost their surface type in the
		// lighting passes: black skin and clothes (2026-12-17).
		Config::ForceStencilRawReads();
		Log::WriteToConsoleAndLog("Title defaults: stencil copies read the drawn stencil for " + title_id + "\n");
		// Characters go through a depth pass that outputs only triangle IDs. It ran whatever pixel
		// shader an earlier pass left bound; one that discards punched holes into the characters.
		Config::ForceIdPassEmptyPixelShader();
		Log::WriteToConsoleAndLog("Title defaults: empty pixel shader in ID passes for " + title_id + "\n");
		// Its depth targets move every frame and are cleared by a compute fill of their HTile,
		// usually before the depth image exists; the lost clear kept depth of other surfaces.
		Config::ForceHtilePendingFills();
		Log::WriteToConsoleAndLog("Title defaults: early HTile fills clear depth for " + title_id + "\n");
		// Its volumetric fog reads each tile's farthest depth from the HTile of the main depth
		// target, to skip fog cells behind it. Its HTile clear was consumed without writing, so
		// stale words left most cells unwritten, and the fog drew the leftover memory: flashing
		// colored blocks over the picture. Words of "any depth" instead made the fog skip nearly
		// every cell (2026-12-17). Running the clear gives the fog the game's own clear words.
		Config::ForceHtileClearWrites();
		Log::WriteToConsoleAndLog("Title defaults: HTile clears also write the HTile for " + title_id + "\n");
		// Nothing here updates the HTile as depth is drawn, so the fog still saw the clear words,
		// not the scene: black flashes, and wrong colors in some rooms (2026-12-17). Before a
		// compute shader reads the HTile, it is built from the depth image.
		Config::ForceHtileFromDepth();
		Log::WriteToConsoleAndLog("Title defaults: HTile built from depth before compute reads for " + title_id + "\n");
		// Every frame it clears its sun shadow map tile by tile: a compute shader writes the HTile
		// from a mask of the tiles in use. That clear never reached the depth image, so the map
		// kept the nearest depth of every earlier frame: sunlight switching off and on as the
		// camera sways (ull_14, 2026-12-18).
		Config::ForceHtileTileClears();
		Log::WriteToConsoleAndLog("Title defaults: per-tile HTile clears reach the depth for " + title_id + "\n");
		// Its decal pixel shaders pick a texture from a table at a raw address by an index read
		// from vertex data; nothing in the shader bounds it, so resource tracking stopped.
		Config::ForceUnboundedImageTableRows(4096);
		// Others build a sampler word from a value loaded only when a uniform branch is taken.
		Config::ForceBranchPhiDescriptors();
		// Characters and props looked shattered: a later pass whose vertex shader rounds the
		// position differently from the depth pass fails the depth test triangle by triangle.
		Config::ForceInvariantVertexPosition();
		Log::WriteToConsoleAndLog("Title defaults: invariant vertex positions for " + title_id + "\n");
		// Its cutscenes put full-screen render targets at new addresses every frame; the old
		// copies filled video memory (thousands of 2560x1440 images) until image creation failed.
		Config::ForceImageGcIdleTicks(8);
		// Freed full-screen targets left sub-allocated blocks sparse (12.3 GiB of blocks for
		// 5 GiB in use); give images of 1920x1080 and up their own memory, and let an image
		// that still does not fit go past the budget.
		Config::ForceDedicatedImageTexels(1920u * 1080u);
		Config::ForceImageOverBudgetFallback();
		Log::WriteToConsoleAndLog("Title defaults: dedicated memory for large images, over-budget fallback for " + title_id + "\n");
		Log::WriteToConsoleAndLog("Title defaults: image GC frees images idle 8 ticks under pressure for " + title_id + "\n");
		Log::WriteToConsoleAndLog("Title defaults: branch-selected descriptor words for " + title_id + "\n");
		Log::WriteToConsoleAndLog("Title defaults: unbounded image tables get 4096 heap rows for " + title_id + "\n");
	}
	// The Last of Us Part II sets a sampler's minimum LOD from a value its pixel shader computes
	// under the live lanes' EXEC mask and reads with V_READFIRSTLANE after S_WQM widened the mask;
	// resource tracking could not evaluate the sampler and stopped (tlou2_2, 2026-12-17).
	if (title_id == "PPSA15508" && std::getenv("KYTY_WQM_LANE_SELECTS") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_WQM_LANE_SELECTS", "1");
#else
		setenv("KYTY_WQM_LANE_SELECTS", "1", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: selects on the pre-WQM lane mask read live lanes for " + title_id + "\n");
	}
	// The Last of Us Part II writes a downsampled depth from compute, then marks its HTile expanded
	// with a fill shader whose value the fill recognizer cannot read; taken for a clear, it emptied
	// the depth the sun glow is tested against and the sun shone through roofs (tlou2_5, 2026-12-17).
	// Uncharted: Legacy of Thieves Collection (PPSA05389) uses the same shader: its half-resolution
	// smoke was drawn in front of characters and buildings (ull_17, 2026-12-18).
	if ((title_id == "PPSA15508" || title_id == "PPSA05389") &&
	    std::getenv("KYTY_HTILE_FILL_VALUE_SGPR") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_HTILE_FILL_VALUE_SGPR", "fb68de356391dd7a:4");
#else
		setenv("KYTY_HTILE_FILL_VALUE_SGPR", "fb68de356391dd7a:4", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: HTile fills read their value from s4 for " + title_id + "\n");
	}
	// tlou2_10: with tiled readback the forest sun lighting showed for a second, then the write-back
	// of an 80x45 image's whole 64 KB range kept overwriting ~140 bytes the game had just written.
	if (title_id == "PPSA15508" && std::getenv("KYTY_MERGE_SMALL_WRITEBACKS") == nullptr) {
#if KYTY_PLATFORM == KYTY_PLATFORM_WINDOWS
		_putenv_s("KYTY_MERGE_SMALL_WRITEBACKS", "1");
#else
		setenv("KYTY_MERGE_SMALL_WRITEBACKS", "1", 0);
#endif
		Log::WriteToConsoleAndLog("Title defaults: small image write-backs keep guest-written bytes for " + title_id + "\n");
	}
	// Its mask of the shadow-map tiles in use moves by one layer now and then; the near cascade's
	// part was then drawn into the old image, every near tile read as unused and the forest sun
	// went out for good (tlou2_22, 2026-12-18).
	if (title_id == "PPSA15508") {
		Config::ForceSameBaseImageFirst();
		Log::WriteToConsoleAndLog("Title defaults: image arrays matched by their base address for " + title_id + "\n");
	}
	// Uncharted (PPSA05389): its sun shadow map went from four cascades to three, starting one layer further on. Kyty found
	// the new array inside the old image and drew all three cascades into the same layer, so a large
	// shadow moved along with the player (ull_25, 2026-12-20). The Last of Us Part I (PPSA03396) and
	// Part II (PPSA15508) run on the same engine.
	if (title_id == "PPSA05389" || title_id == "PPSA03396" || title_id == "PPSA15508") {
		Config::ForceArrayViewOffset();
		Log::WriteToConsoleAndLog("Title defaults: array views keep their layer inside a larger image for " + title_id + "\n");
	}
	// The soft shadow behind its text is an 8-bit one-channel atlas viewed as alpha only; a missing
	// alpha reads as 1 on the host, which made a solid dark box of every letter (tlou2_24).
	if (title_id == "PPSA15508") {
		Config::ForceAlphaViewReadsRed();
		Log::WriteToConsoleAndLog("Title defaults: alpha-only views read one-channel textures for " + title_id + "\n");
	}
	// Copies its scene depth, stencil and HTile by compute, then draws water into the copy. When the
	// copy's HTile moved to a new address the copied depth was cleared: unlit tiles (tlou2_23).
	if (title_id == "PPSA15508") {
		Config::ForceHtileCopyKeepsDepth();
		Log::WriteToConsoleAndLog("Title defaults: copied HTile keeps depth for " + title_id + "\n");
	}
}

static void Init(const Config::ConfigOptions& cfg, const std::filesystem::path& param_json,
                 Common::Subsystems& subsystems) {
	EXIT_IF(!Common::Thread::IsMainThread());

	subsystems.Initialize<Config::Lifecycle>();
	Config::Load(cfg);
	subsystems.Initialize<Log::Lifecycle>();

	if (Common::File::IsFileExisting(param_json)) {
		Loader::SystemContentLoadParamSfo(param_json);
	}
	ApplyTitleDefaults();
	if (cfg.splash_enabled) {
		Libs::Graphics::InitializeSplashScreen(param_json.parent_path());
	}

	// Initialization order is explicit; destruction is automatic and reversed.
	subsystems.Initialize<Libs::LibKernel::PthreadLifecycle>();
	subsystems.Initialize<Profiler::Lifecycle>();
	subsystems.Initialize<Libs::Network::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::Memory::Lifecycle>();
	subsystems.Initialize<Libs::LibKernel::FileSystem::Lifecycle>();
	subsystems.Initialize<Libs::Controller::Lifecycle>();
	subsystems.Initialize<Libs::Audio::Lifecycle>();
	subsystems.Initialize<Libs::Graphics::Lifecycle>();
}

static void LoadElf(const std::filesystem::path& elf, bool dbg_print_reloc = false,
                    const std::filesystem::path& save_name = {}) {
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();

	auto* program = rt->LoadProgram(
	    Libs::LibKernel::FileSystem::GetRealFilename(Common::PathToGenericString(elf)));

	if (dbg_print_reloc) {
		program->dbg_print_reloc = true;
	}

	if (!save_name.empty()) {
		rt->SaveProgram(program, Libs::LibKernel::FileSystem::GetRealFilename(
		                             Common::PathToGenericString(save_name)));
	}
}

static void Execute(const RunOptions& options, const std::string& title_id) {
	std::thread([game = options.app0_dir, game_patch = options.game_patch, title_id] {
		// Here the window already answers, and shows how far it is.
		if (Libs::Graphics::ShaderPrepare::Needed() &&
		    !Libs::Graphics::ShaderPrepare::Run(game, title_id)) {
			std::quick_exit(0);
		}
		Common::Singleton<Loader::RuntimeLinker>::Instance()->Execute(game_patch);
	}).detach();
	Libs::Graphics::WindowRun();
	std::quick_exit(0);
}

void Run(const RunOptions& options) {
	if (options.app0_dir.empty()) {
		EXIT("app0 directory is required\n");
	}

	if (options.elf.empty()) {
		EXIT("ELF is required\n");
	}

	const auto         param_json = options.app0_dir / "sce_sys" / "param.json";
	Common::Subsystems subsystems(true);
	Init(options.config, param_json, subsystems);

	PrintSystemInfo();
	std::string title_id;
	Loader::SystemContentParamSfoGetString("TITLE_ID", &title_id);
	if (title_id.empty()) {
		std::string content_id;
		if (Loader::SystemContentParamSfoGetString("CONTENT_ID", &content_id) &&
		    content_id.size() == 36 && content_id[6] == '-' && content_id[16] == '_') {
			title_id = content_id.substr(7, 9);
		}
	}
	if (!title_id.empty()) {
		Log::WriteToConsoleAndLog(fmt::format("Title ID: {}\n", title_id));
	}

	int ok = atexit(KytyClose);
	EXIT_NOT_IMPLEMENTED(ok != 0);

	// Guest threads are still running, so skip KytyClose() and only flush emergency state.
	ok = at_quick_exit(Common::Subsystems::EmergencyShutdownActive);
	EXIT_NOT_IMPLEMENTED(ok != 0);
#ifdef KYTY_PGO_RECORD
	StartProfileRecording();
#endif

	// /hostapp mounts the same folder writable.
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/app0", true);
	Libs::LibKernel::FileSystem::Mount(options.app0_dir, "/hostapp");

	MountSandboxDirs();

	Loader::AddContentLoad(options.addcont_dir, options.addcont, title_id);
	auto* rt = Common::Singleton<Loader::RuntimeLinker>::Instance();
	Libs::InitAll(rt->Symbols());

	LoadElf(options.elf);

	Execute(options, title_id);
}

} // namespace Emulator
