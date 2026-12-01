# Resident Evil Requiem (PPSA31246): handoff notes

Branch `fix/requiem-tiles` (PR #4 on Crispy81/KytyPS5). These notes hand the work over to a
Claude Code session. Everything below was measured on the user's PC (Ryzen 7 7700X, RX 9070 XT,
Windows) in the opening street scene, loaded from the AUTO 01 save ("Wrenwood / Main Street").

## Current goals

1. **Framerate.** This is the active task: cut the GPU thread's waits and its CPU cost.
2. **Hair flicker.** Unsolved and parked behind framerate.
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

## Best configuration so far

Use these switches in `test_env.cmd`:

```
set KYTY_PRECISE_FAULTS=1
set KYTY_GUEST_BARRIERS=1
set KYTY_BAR_READBACK=1
```

| Setup | fps (title / overlay) |
|---|---|
| Baseline (no switches) | 8–9 |
| + precise faults | ~9 |
| + guest barriers | 10–11 |
| + BAR readback | 11.6–12.4 |

## Switches added on this branch

All of these are off by default.

| Variable | What it does | Status |
|---|---|---|
| `KYTY_PRECISE_FAULTS=1` | When a CPU access faults on bytes the GPU did not write, in a page it did write, the faulting instruction runs single-stepped with the page open. The CPU bytes are diffed and uploaded as patches (`ApplyCpuPatches`) instead of a full GPU drain. Windows only (trap flag in `hostException.cpp`, `PageManager::OpenPage/ClosePage`). | Works, small gain. About 35–50k faults/s still go through two exceptions each. |
| `KYTY_PRECISE_STORES=1` (commit `2d7a3d8`, switch added later) | Zydis decodes the store (`X64InstructionEmulator::DecodeStore`). A plain write-only store may then overwrite GPU-written bytes without a readback; this targets the ~2–4k `cpu-write` readbacks/s. | **Built but never tested.** |
| `KYTY_GUEST_BARRIERS=1` | Drops the conservative barriers around every writing draw and dispatch (`ShaderWriteHazardBarrier` / `ShaderAccessBarrier`). A full barrier goes in only at guest sync points: partial flushes, cache events, ReleaseMem, AcquireMem, WaitRegMem, and each new command buffer (`renderer/guestSync.h`). Async compute keeps the old barriers. | GPU time per frame fell from ~59 to ~45 ms. No visual problems seen. |
| `KYTY_BAR_READBACK=1` | Guest buffers go in mappable VRAM (resizable BAR). A readback waits only for the buffer's last writing tick (`Buffer::gpu_write_tick`, committed in `TraceGpuWork`) and copies with MOVNTDQA. The window is one page instead of 512 KiB. A host-read barrier ends each command buffer. | Verified correct against the copy path: 0 stale out of 409k reads (`KYTY_BAR_VERIFY=1`). Best fps. |
| `KYTY_BAR_VERIFY=1` | Runs the copy-and-drain download as well and compares the bytes. | Diagnostic only (slow). |
| `KYTY_IMAGE_POOL=1` | Deleted images wait 10 s (up to 1 GiB) to be reused by new images with the same creation parameters (`vma.cpp`). | About 28% reuse. Effect on fps not measured cleanly. **Check whether it causes the black pavement patches (see the bug list below).** |
| `KYTY_HELD_FILTER=1` | Image-heap elements "held" by another extent at their address retry only when an image registration, unregistration or heap release overlaps their data, plus once per suspend point. Without it, every held element retries `ResolveTexture` on every image creation (`ImageHeap::Rebind`). | **Built but never tested.** Compare `ImageHeap::Rebind` in the sampler, and watch for missing textures. |
| `KYTY_GPU_PROFILE=1` | Logs GPU time per draw/dispatch kind and shader, from timestamps. | Diagnostic. |
| `KYTY_PERF_LOG=1` | Logs counters every 5 s: flips, GPU-thread busy time, waits, submits, faults. | Diagnostic. |
| `KYTY_HOST_PROFILE=1` | Logs per-phase GPU-thread time (`common/hostProfile.h`, `KYTY_HOST_SCOPE`). Needs `KYTY_PERF_LOG`. | Diagnostic. |
| `KYTY_SAMPLE_THREAD=gpu` | Stack sampler for the GPU thread (`common/threadSampler.cpp`). Symbolize with `tools/requiem/symbolize.py <map> <log> <blocks>`. | **The emulator crashed twice with it enabled.** Treat as suspect. |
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
- **Hair flicker.**
  - The ambient-probe compute shader `bfe7841f1e299378` writes garbage into a 16×16 image on about
    1 frame in 4.
  - The first NaN comes from a scalar load (pc 0x9c) returning 0xffffffff.
  - The V# tables it reads may be GPU-written, so the probed addresses may be stale.

## Suggested next steps

1. **Test commit `2d7a3d8`** with precise faults, guest barriers, BAR and the image pool. Watch
   `ReadbackProfile` `cpu-write` and the fps.
2. **Bisect the black pavement patches** (BAR vs `KYTY_IMAGE_POOL`) and the 0x9056d1f40 crash.
3. **Cut image churn at its source.** Find out why `FindImage` keeps creating images: descriptor
   mismatches, or real streaming. Stop `ImageHeap::Rebind` retrying held elements on every new
   image.
4. **Make each readback cheaper on the GPU thread.**
   - Option: do the BAR copy for other threads' faults off the GPU thread. This needs buffer
     lifetime safety.
   - Option: use a second (transfer) queue for page downloads that waits only on the writer tick.
5. **Look for per-draw CPU savings** in `GetGraphicsPrograms` / `PrepareBindings` /
   `ResolveTexture`. Use `KYTY_HOST_PROFILE` to measure.

## Queued: shader-compile stutter

To do once the frame-rate work is finished, in this order:

1. **Asynchronous compilation.** A draw whose pipeline is not ready queues the compile on a worker
   thread and is skipped until the pipeline is ready. Draws whose writes the guest reads back keep
   waiting.
2. **Read-ahead at shader registration.** `ShaderMapUserData` (`graphics/shader/shader.cpp`) sees a
   shader binary as soon as the game loads it, usually during level loading. Workers translate it
   there, and build the pipelines the persistent store saw it use in earlier sessions.
3. **`VK_EXT_graphics_pipeline_library`.** Precompile shader stages, then link a pipeline at draw
   time.

Already done: the persistent shader store is keyed by a hash of the recompiler code, so it
survives builds that do not change that code.
