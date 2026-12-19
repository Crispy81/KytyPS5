# Resident Evil Requiem (PPSA31246): handoff notes

Branch `fix/requiem-tiles` (PR #4 on Crispy81/KytyPS5). These notes hand the work over to a
Claude Code session. Everything below was measured on the user's PC (Ryzen 7 7700X, RX 9070 XT,
Windows) in the opening street scene, loaded from the AUTO 01 save ("Wrenwood / Main Street").

## Current goals

1. **Framerate.** About 16–17 fps in the street scene with the defaults (11.4 at the start of the
   2026-12-01 session, 8–9 with no switches). The single GPU thread is the limit; what is left
   there is a few percent per change.
2. **Hair flicker.** Unsolved; next after the defaults below.
3. **Before merging:** remove the diagnostics, or keep them behind their environment variables.

## How a test runs

- **CI build:** every push to `fix/requiem-tiles` builds on Windows (clang-cl). It publishes
  `kyty-test.zip` and `kyty-map.zip` (the linker map) to the `requiem-test` prerelease.
  - The shell's `gh release download` fails because GraphQL is blocked. Download assets through REST
    instead: `gh api -H "Accept: application/octet-stream" repos/Crispy81/KytyPS5/releases/assets/<id>`.
- **Test folder:** `C:\Users\Home\Downloads\kytyTest` on the user's PC.
  - `update_build.bat` fetches and extracts the latest `kyty-test.zip`.
  - `run_test.bat` calls `test_env.cmd`, which sets the environment variables, then runs:
    `kyty_emulator.exe --game "D:\Resident Evil Requiem [PPSA31246].zar" --hdr --occlusion-queries --printf-direction File --printf-output-file _kyty.txt`
  - Log: `_kyty.txt`.
- **In game:** Cross is mapped to J. Main Story → Continue (→ press Cross on "Next" if shown).
  The street loads in about 40 s.
- **Remote testing gotcha:** when the remote file tools wrote `test_env.cmd` right after
  creating it, a blank copy landed twice. Write the file, wait a few seconds, then copy it over.

## Automated test runs

Every push to `fix/requiem-tiles` builds on GitHub, then the `requiem-autotest` job runs the game on
the test PC through a self-hosted runner (`tools/requiem/autotest.ps1`).

- **What a run does:**
  1. Copies the build over the test folder.
  2. Runs each configuration in `tools/requiem/autotest-configs.json`.
  3. For each one, taps Cross (J) through the menus into the AUTO 01 save.
  4. Records `KYTY_PERF_LOG` for 60 s in the street.
  5. Uploads the `requiem-autotest` artifact: `summary.md`/`summary.json`, and per configuration
     the perf lines, errors, log tail, the full log when under 100 MB, and `menu.png`/`street.png`
     screenshots.
- **Changing what runs:** edit `autotest-configs.json` (switches and timings). A manual run of the
  build workflow on `fix/requiem-tiles` takes `autotest_configs` to run only some of them.
- **Test PC needs:**
  - A runner with the labels `self-hosted, Windows, requiem`, started with `run.cmd` in the
    signed-in desktop session (not as a service, which has no desktop to send keys to).
  - The screen unlocked during runs.
  - `KYTY_TEST_DIR` and `KYTY_REQUIEM_GAME` set if the folder or the game path differ from the
    defaults.
- **One-time setup:** paste into PowerShell on the test PC:
  `irm https://raw.githubusercontent.com/Crispy81/KytyPS5/fix/requiem-tiles/tools/requiem/setup_autotest.ps1 | iex`
  It installs and signs in the GitHub CLI, registers the runner, starts it at every sign-in and
  sets the fork-approval rule below. The manual steps it replaces:
- **Manual setup on GitHub:**
  - Settings → Actions → Runners → New self-hosted runner (Windows x64): follow its commands in
    e.g. `C:\actions-runner`, add the label `requiem` when `config.cmd` asks, decline running as a
    service, then start `run.cmd`.
  - Settings → Actions → General → "Fork pull request workflows from outside collaborators" →
    *Require approval for all external contributors*. The repository is public, and this keeps
    other people's pull requests off the test PC.
- **If the runner is offline,** the job waits in the queue until the PC comes back.

## Default configuration

`src/main.cpp` turns these on unless the environment already sets them (set one to `0` to turn it
off): `KYTY_PRECISE_FAULTS=1`, `KYTY_GUEST_BARRIERS=1`, `KYTY_BAR_READBACK=1`,
`KYTY_IMAGE_POOL=1`, `KYTY_OFFTHREAD_READBACK=1`, `KYTY_SPEC_SRT=3`. These also default on in
code: `KYTY_WALKER_MEMO=1`, `KYTY_DCC_GATE`, `KYTY_ASYNC_SHADERS`, `KYTY_ASYNC_PIPELINES`.

`KYTY_SPEC_SRT=3` is unchecked speculation: about 3 fps more, with occasional wrong frames (a
washed-out street, coloured blocks). `KYTY_SPEC_SRT=0` trades those frames for the speed.

| Setup (street scene) | fps |
|---|---|
| No switches | 8–9 |
| Precise faults + guest barriers + BAR readback | 11.6–12.4 |
| + image pool, off-thread readback, `KYTY_SPEC_SRT=3` (start of 2026-12-01) | 11.4 |
| + walker memo (`KYTY_WALKER_MEMO`) | 14.0 |
| + DCC gate (`KYTY_DCC_GATE`) | 15.4 |
| + walker alias memo (current defaults) | 16–17 |

Identical runs differ by about ±1.5 fps, so compare alternating A/B configurations in one run
(autotest), and ignore the first configuration after a build (`warmup`): it rebuilds shaders.

## Switches added on this branch

Off by default unless listed under "Default configuration".

Switches set in PowerShell before starting `kyty_launcher.exe` do not reliably reach the emulator. Put them in `kyty_switches.txt` next to `kyty_emulator.exe` instead, one `NAME=VALUE` per line (`#` starts a comment). The autotest ignores the file (`KYTY_NO_SWITCH_FILE=1`).

The diagnostic switches listed in `src/common/liveSwitches.cpp` follow the file while the game runs: save it and they apply within about a second (the log prints `kyty_switches.txt changed`). `KYTY_INSPECT_SHADERS=<hash>` logs everything a shader is given during an F9 trace (`KYTY_INSPECT_ALWAYS=1`: on every use), `KYTY_SKIP_WORK=<hash>` drops its draws and dispatches, `KYTY_FRESH_SHADERS=<hash>` uploads its CPU-owned inputs again before each use, and `KYTY_DEPTH_FUNC=<hash>:<0-7>` and `KYTY_DEPTH_BIAS_SHADERS=<hash>` change the depth state of its draws.

| Variable | What it does | Status |
|---|---|---|
| `KYTY_PRECISE_FAULTS=1` | When a CPU access faults on bytes the GPU did not write, in a page it did write, the faulting instruction runs single-stepped with the page open. The CPU bytes are diffed and uploaded as patches (`ApplyCpuPatches`) instead of a full GPU drain. Windows only (trap flag in `hostException.cpp`, `PageManager::OpenPage/ClosePage`). | Works, small gain. About 35–50k faults/s still go through two exceptions each. |
| `KYTY_PRECISE_STORES=1` (commit `2d7a3d8`, switch added later) | Zydis decodes the store (`X64InstructionEmulator::DecodeStore`). A plain write-only store may then overwrite GPU-written bytes without a readback; this targets the ~2–4k `cpu-write` readbacks/s. | **Built but never tested.** |
| `KYTY_GUEST_BARRIERS=1` | Drops the conservative barriers around every writing draw and dispatch (`ShaderWriteHazardBarrier` / `ShaderAccessBarrier`). A full barrier goes in only at guest sync points: partial flushes, cache events, ReleaseMem, AcquireMem, WaitRegMem, and each new command buffer (`renderer/guestSync.h`). Async compute keeps the old barriers. | GPU time per frame fell from ~59 to ~45 ms. No visual problems seen. |
| `KYTY_BAR_READBACK=1` | Guest buffers go in mappable VRAM (resizable BAR). A readback waits only for the buffer's last writing tick (`Buffer::gpu_write_tick`, committed in `TraceGpuWork`) and copies with MOVNTDQA. The window is one page instead of 512 KiB. A host-read barrier ends each command buffer. | Verified correct against the copy path: 0 stale out of 409k reads (`KYTY_BAR_VERIFY=1`). Best fps. |
| `KYTY_BAR_VERIFY=1` | Runs the copy-and-drain download as well and compares the bytes. | Diagnostic only (slow). |
| `KYTY_IMAGE_POOL=1` | Deleted images wait 10 s (up to 1 GiB) to be reused by new images with the same creation parameters (`vma.cpp`). | About 28% reuse. Effect on fps not measured cleanly. **Check whether it causes the black pavement patches (see the bug list below).** |
| `KYTY_HELD_FILTER=1` | Image-heap elements "held" by another extent at their address retry only when an image registration, unregistration or heap release overlaps their data, plus once per suspend point. Without it, every held element retries `ResolveTexture` on every image creation (`ImageHeap::Rebind`). | **Built but never tested.** Compare `ImageHeap::Rebind` in the sampler, and watch for missing textures. |
| `KYTY_BDA_FALLBACK=1` | Each mapped page that no buffer backs gets a BDA page-table entry tagged with bit 0, pointing into the guest backing store imported through `VK_EXT_external_memory_host` (64 MiB chunks). Shaders read the real bytes and still report the page, so a pinned buffer takes over. Before this, a first read returned zeros. | Default on. Fixed pedestrians missing pieces, black faces and walls, missing cars and stair landings (different on every run). |
| `KYTY_OFFTHREAD_READBACK=1` | A game thread that faults on GPU-written bytes waits for and copies its own readback (needs BAR readback). | Default on. |
| `KYTY_SPEC_SRT=1/2/3` | SRT walker words that held their value are speculated. 1 guarded by a GPU compare and conditional rendering (**device lost, unsolved**), 2 dry run (counts mispredictions: 0.03%), 3 unchecked. | 3 is the default. |
| `KYTY_WALKER_MEMO=0/1/2` | SRT walker loads read memoized clean pages straight from the backing alias, and remember pages that need the buffer path. 2 also memoizes speculated words and keeps pages across rebinds (measured no faster). | 1 is the default: 11.4 → 14 fps, then 17 with the alias memo. |
| `KYTY_DCC_GATE=0` | Turns off the gate: image-heap DCC elements re-resolve on every draw instead of only when watched metadata or images changed. | Gate on by default: 14.0 → 15.4 fps (heap rebind 125 → 3 ms/s). |
| `KYTY_SHADER_CODE_SYNC=1` | Reads shader call targets' code through the synchronized path instead of the backing. | Diagnostic; no fps change either way. |
| `KYTY_EAGER_FLUSH=1` | Submits right after a dispatch writes a range the GPU thread had to wait for. | Slower (submits ×4); off. |
| `KYTY_ASYNC_SHADERS=0`, `KYTY_ASYNC_PIPELINES=0` | Turn off asynchronous graphics shader modules and pipelines (workers compile; draws that need one are dropped until it is ready). Compute stays synchronous. | On by default. Walking with an empty cache: worst frame 2.5 s → 217 ms. |
| `KYTY_DIRTY_ORIGIN=1` | Records write bindings and logs which cover a readback (`DirtyOrigin:` lines). | Diagnostic. |
| `KYTY_GPU_PROFILE=1` | Logs GPU time per draw/dispatch kind and shader, from timestamps. | Diagnostic. |
| `KYTY_PERF_LOG=1` | Logs counters every 5 s: flips, GPU-thread busy time, waits, submits, faults, compile time, worst frame and frames over 50/100 ms. | Diagnostic. |
| `KYTY_HOST_PROFILE=1` | Logs per-phase GPU-thread time (`common/hostProfile.h`, `KYTY_HOST_SCOPE`). Needs `KYTY_PERF_LOG`. | Diagnostic. |
| `KYTY_SAMPLE_THREAD=gpu\|busiest` | Stack sampler for the GPU thread or the busiest thread (`common/threadSampler.cpp`). Symbolize with `tools/requiem/symbolize.py <map> <log> <blocks> <thread>`; the map is the `kyty-map.zip` release asset. | Stable since the SEH guard. |
| Trace capture (`KYTY_CAPTURE=0` turns it off) | Every F9 / `KYTY_TRACE_AT` trace also writes, to `KYTY_CAPTURE_DIR` (default `_capture`): a PNG of each colour and depth target (with its stencil plane) at the end of every pass that writes it, or after every draw and dispatch with `KYTY_CAPTURE_EVERY=1` / `=<from>-<to>` work numbers (`traceN/<work#>_<kind>_f<frame>_id<id>_<w>x<h>.png`, plus `_alpha.png` when alpha varies), every decodable texture the traced frames sample (`texture_...`), the decoded code of every shader used (`shaders/`), and `index.txt` tying each picture to the log's `TextureTrace work #N` and `TraceDraw` lines. Pictures over 1600 px wide are halved (`KYTY_CAPTURE_FULL=1` keeps them), at most `KYTY_CAPTURE_MAX` (600) per trace, readback budget `KYTY_CAPTURE_BUDGET_MB` (768). HDR is compressed, NaN shows magenta, infinity cyan, integer targets as hashed colours, depth normalised. The autotest packs it into `capture.zip` and the trace lines into `trace.txt`. | Diagnostic; one capture answers most rendering questions without a new build. |
| Earlier switches | `KYTY_NAN_TRACE_SHADER`, `KYTY_EXPORT_WATCH`, `KYTY_PROBE_CS`, `KYTY_WATCH_ADDR`, `KYTY_FULL_BARRIERS`, `KYTY_ASYNC_READBACKS`, `KYTY_RELAXED_SYNC` | `KYTY_RELAXED_SYNC` causes device lost. |

## Findings: where the GPU thread's time goes

Measured at ~11–12 fps with the best configuration. The GPU thread is **87–97% busy, so it is the
bottleneck**. The GPU is only ~45% busy and the CPU is ~18% of 16 threads.

**Host profile, per second of the GPU thread:**

| Phase | Cost | Notes |
|---|---|---|
| `draw.programs` (`GetGraphicsPrograms`) | ~190 ms (9 µs/draw) | Includes SRT-walker readbacks. |
| Draw bindings | ~125 ms | |
| Draw targets | ~70 ms | |
| `dispatch.program` | ~160 ms | |
| `dispatch.bind` | ~85 ms | |
| GPU-thread readbacks | ~200 ms | |

**Sampler results, as inclusive share of GPU-thread samples:**

- **Readbacks: ~30%.**
  - BAR copy loop: 12% self. That is ~270 MB/s reading uncached BAR memory.
  - Timeline waits (`MasterSemaphore::Wait`): ~15%.
  - SRT-walker faults on the GPU thread (`ExceptionFilter` → `TryReadBufferBacking`): ~18%.
- **Image create/destroy churn: ~11%.**
  - `vmaCreateImage` and `vkAllocateMemory` from `TextureCache::FindImage`.
  - Deferred `DeleteImage`.
  - About 50 images are created per second while streaming BC textures.
  - `KYTY_IMAGE_POOL` targets this.
- **Texture lookup:** `FindImage` 15%, `ResolveTexture` 12%, `ImageHeap::Rebind` 6%.
  - Rebind retries every "held" element whenever any image is created.
- **Protection changes:** `ProtectMappedUnlocked` 4% (`VirtualProtect`).

**Top readback window:**

- `0x2112a00000` holds 4-byte SRT-walker reads of GPU-written data: about 35/s at ~2 ms each.
- It is a GPU-written table that the walker needs, so the wait is real.

## What didn't work

- **Reading SRT-walker bytes straight from BAR without changing tracking** (`TryReadMappedBytes`,
  still in `bufferCache.cpp` but unused). The pages stay GPU-dirty, so every walker read faults
  again, and fps fell to ~7. Commit `2d7a3d8` reverted the call.
- **The first BAR version used the 512 KiB download window.** Readbacks took ~30 ms each, which
  led to the page-window fix.

- **Zero copy** (`KYTY_ZERO_COPY`, guest memory imported with `VK_EXT_external_memory_host`):
  stable after 64 MiB chunked imports, but GPU time doubled over PCIe.
- **A direct-mapped speculation stability table:** collisions reset word stability; GPU waits
  doubled and fps fell 17.4 → 13.3. Reverted.
- **Eager flush** (`KYTY_EAGER_FLUSH`): submits ×4 and more waits; off.
- **Walker memo level 2:** no faster than level 1.

## Known bugs and open questions

- **Guest crash after 11–16 minutes idle in the street.**
  - Seen in both long BAR runs.
  - Error: `Unhandled host exception ... pc=0x00000009056d1f40 access=1 address=0x800/0x1400`.
  - This is a guest write through a near-null pointer.
  - Not yet checked without BAR, without precise faults, or on baseline.
- **Black blocky patches on the pavement.**
  - Seen in BAR runs and in the image-pool run.
  - The earlier guest-barriers-only run looked clean.
  - Bisect: BAR alone vs pool alone.
- **The sampler crashed the emulator twice.**
  - One crash: no error in the log.
  - The other: an access violation at a system-DLL `pc` (0x7ffc…) writing 0x4817.
- **Device-lost crash.** Seen earlier around tick 73k; it hasn't reappeared since.
- **Hair flicker (parked 2026-12-02).**
  - Shows only in the New Game intro cutscene (the autotest reaches it: `newgame` configs,
    `backup_saves`). Short hair shows white specks (e.g. the bald man at ~108 s).
  - The specks are finite over-bright values (up to ~6e4; the scene is ~1-150), not NaN/Inf:
    the bloom downsample `07aa704cbd1ebe08` exports values up to 62464 with almost no NaN/Inf,
    and they arrive already big from its scene-colour IMAGE_LOAD (NaN trace origin 32768).
  - Ruled out: SRT speculation (same with `KYTY_SPEC_SRT=0`), the scale constants of
    `c8716bc9bbe108e9` (1920x1080, 1/1920, 1/1080), `V_CVT_PKRTZ_F16_F32` (RTZ), NaN->int
    conversion (0), DPP inactive-lane reads (0), the clamp modifier (NClamp, NaN->0).
  - `c8716bc9bbe108e9` makes NaN at 0x130 (`vcc_hi * rcp(depth term)` = 0 * inf on far pixels),
    but its stores go through `.clamp` ops, so it looks hardware-accurate; the F9 snapshot's 72%
    NaN for its target is likely a format mismatch in the trace's decode.
  - The earlier lead, the ambient-probe shader `bfe7841f1e299378`, had no NaN inputs in the
    cutscene.
  - Next: snapshot every image each pass writes in the speck frame, decoded in its real format,
    and find the first holding values over 1000 (`KYTY_TRACE_EXTREME=1000`, `KYTY_TRACE_AT`).
    Tools: `KYTY_NAN_TRACE_SHADER`, `KYTY_NAN_TRACE_BIG`, `KYTY_DUMP_SHADER_IR`,
    `KYTY_PROBE_PATHS`.

## What the 2026-12 profiles show

- The busiest game thread spins in `PthreadYield` (96%): the GPU thread is the limit.
- GPU thread (~820 ms/s busy): shader resource materialization ~16%, buffer/texture lookups
  ~15%, waits for GPU-written specialization tables (`shader-scalar-read`, material keys) ~11%,
  page protection ~5%. GPU time is ~28 ms/frame.
- Compute queues are ~165 of the ~820 ms/s, and the hot work is stateful cache lookups, so a
  per-queue or recorder-thread split would gain little (measured, not built).

## Suggested next steps

1. **Hair flicker** (see Known bugs).
2. **Guarded speculation device lost** (`KYTY_SPEC_SRT=1`): bisect draws / dispatches / mesh.
3. **Asynchronous compute shaders**, if compute compiles still hitch (a skipped dispatch can lose
   data, so it needs waiting rather than skipping).
4. **GPU-thread costs** above, a few percent each.

## Stutter

Done: asynchronous graphics shader modules and pipelines (default on), and stutter measurement
(PerfLog worst frame and hitches; autotest `cold_cache` and `walk` options). Remaining: compute
shaders compile synchronously; a ~200 ms hitch while walking that is not shader compiling (left
alone on request); read-ahead at `ShaderMapUserData` and `VK_EXT_graphics_pipeline_library` were
not needed so far.

The persistent shader store is keyed by a hash of the recompiler code, so it survives builds
that do not change that code.

## Dead Space (PPSA03845) fixes, 2026-12

- Missing text runs: `v_mbcnt` counted lanes 32-63 of wave32 shaders as wave64 lanes on 64-lane
  AMD vertex waves, so NGG vertex shaders skipped half their exports. Fixed, and ballots, first
  lane, read/write lane, lane tests and reductions now treat a 64-lane host subgroup as two
  wave32 waves (`Translator::WaveWord`, `spirvEmitter*`).
- Black dotted triangle edges (cockpit glass, diagonal crack): EXEC restored from a mask word
  (V_WRITELANE/V_READLANE spills of a WQM mask) dropped helper lanes; `ExecThreadBit` keeps
  helpers of active quads.
- White blow-out on first play: draws into targets up to 1024x1024 compile synchronously instead
  of being dropped (exposure/luminance chains feed back).
- Cheats N/A: the cheat file anchor matched a common instruction; every placement is now tried.
- Green/red/white tints seen by the user came from a damaged ProfileOptions save, not the build.
- Very large pixel shaders (~1M SPIR-V words) make first-play compiles slow: worth investigating.

### Shader shrinking (paused 2026-12-03)

- Done: `ForwardPredicatedValues` (ir/passes/PredicatedForwarding.cpp): -22% IR, -13% SPIR-V on
  Dead Space's largest pixel shaders, rendering verified unchanged.
- Next: most remaining SelectU32 conditions are `ExecThreadBit`'s LogicalOr(ThreadBit(word),
  helper && quadAny(word)) (2345 distinct conditions in the largest shader). Wrapping the
  ThreadBit blocks ConstantPropagation's mask-word projection, so selects that used to fold no
  longer do (SPIR-V grew ~4% with the helper-lane fix). Teach the projection to see through it
  (project to the ballot predicate OR helper term) or apply the helper term only where a
  derivative/implicit-LOD sample follows.
- Retyping whole U32 select/phi webs to F32 does not pay: registers mix int and float values.
