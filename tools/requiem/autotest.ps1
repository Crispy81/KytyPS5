<#
Runs Resident Evil Requiem (PPSA31246) in a build of KytyPS5, once per test configuration, and
collects each run's perf counters, a screenshot and its log.

Runs on the test PC, in a signed-in desktop session (the game needs a window to focus and to send
keys to). The self-hosted GitHub Actions runner calls it after each build of fix/requiem-tiles; it
can also run by hand:

  powershell -ExecutionPolicy Bypass -File autotest.ps1 -Build kyty-build -Results results

Each configuration starts the emulator, presses Cross (J) to get from the title through
Main Story -> Continue (-> Next) into the AUTO 01 save, waits for the street to load, then records
KYTY_PERF_LOG lines for the measurement window. The script copies the build over the test folder,
so saves and settings stay where update_build.bat keeps them.
#>
param(
	[Parameter(Mandatory = $true)] [string] $Build,   # Folder holding the built install tree.
	[Parameter(Mandatory = $true)] [string] $Results, # Folder to write results to.
	[string] $Configs = "", # Defaults to autotest-configs.json beside this script.
	[string] $Only = "",                              # Comma-separated configuration names.
	[string] $TestDir = $(if ($env:KYTY_TEST_DIR) { $env:KYTY_TEST_DIR } else { "C:\Users\Home\Downloads\kytyTest" }),
	[string] $Game = $(if ($env:KYTY_REQUIEM_GAME) { $env:KYTY_REQUIEM_GAME } else { "D:\Resident Evil Requiem [PPSA31246].zar" })
)

$ErrorActionPreference = "Stop"
# Windows PowerShell 5.1 leaves $PSScriptRoot empty in parameter defaults.
if (-not $Configs) { $Configs = Join-Path (Split-Path -Parent $MyInvocation.MyCommand.Path) "autotest-configs.json" }

Add-Type -AssemblyName System.Drawing
Add-Type -ReferencedAssemblies System.Drawing @"
using System;
using System.Runtime.InteropServices;
public static class KytyInput {
	[StructLayout(LayoutKind.Sequential)] struct KEYBDINPUT { public ushort wVk; public ushort wScan; public uint dwFlags; public uint time; public IntPtr dwExtraInfo; }
	[StructLayout(LayoutKind.Explicit, Size = 40)] struct INPUT { [FieldOffset(0)] public uint type; [FieldOffset(8)] public KEYBDINPUT ki; }
	[DllImport("user32.dll")] static extern uint SendInput(uint count, INPUT[] inputs, int size);
	[DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hwnd);
	[DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hwnd, int cmd);
	[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
	[DllImport("user32.dll")] static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
	[StructLayout(LayoutKind.Sequential)] struct RECT { public int Left, Top, Right, Bottom; }
	[DllImport("user32.dll")] static extern bool GetClientRect(IntPtr hwnd, out RECT rect);
	[DllImport("user32.dll")] static extern bool PrintWindow(IntPtr hwnd, IntPtr hdc, uint flags);
	// The window's client area at half size; PW_RENDERFULLCONTENT reads GPU-presented content.
	public static bool CaptureWindow(IntPtr hwnd, string path) {
		RECT rect;
		if (!GetClientRect(hwnd, out rect)) return false;
		int width = rect.Right - rect.Left, height = rect.Bottom - rect.Top;
		if (width <= 0 || height <= 0) return false;
		using (var bitmap = new System.Drawing.Bitmap(width, height)) {
			using (var graphics = System.Drawing.Graphics.FromImage(bitmap)) {
				var hdc = graphics.GetHdc();
				bool ok = PrintWindow(hwnd, hdc, 1u | 2u); // PW_CLIENTONLY | PW_RENDERFULLCONTENT
				graphics.ReleaseHdc(hdc);
				if (!ok) return false;
			}
			using (var small = new System.Drawing.Bitmap(bitmap, width / 2, height / 2)) {
				small.Save(path, System.Drawing.Imaging.ImageFormat.Png);
			}
		}
		return true;
	}
	// Grabs `count` client-area pictures back to back (kept in memory, saved afterwards) so
	// consecutive presented frames can be compared; returns how many were saved.
	public static int CaptureBurst(IntPtr hwnd, string prefix, int count) {
		RECT rect;
		if (!GetClientRect(hwnd, out rect)) return 0;
		int width = rect.Right - rect.Left, height = rect.Bottom - rect.Top;
		if (width <= 0 || height <= 0) return 0;
		// Half-size pictures kept in memory; a picture equal to the one before (the game has not
		// presented a new frame yet) is dropped, so long bursts keep only distinct frames.
		var shots = new System.Collections.Generic.List<System.Drawing.Bitmap>();
		var times = new System.Collections.Generic.List<long>();
		var clock = System.Diagnostics.Stopwatch.StartNew();
		byte[] previous = null;
		using (var full = new System.Drawing.Bitmap(width, height)) {
			for (int i = 0; i < count; i++) {
				using (var graphics = System.Drawing.Graphics.FromImage(full)) {
					var hdc = graphics.GetHdc();
					bool ok = PrintWindow(hwnd, hdc, 1u | 2u);
					graphics.ReleaseHdc(hdc);
					if (!ok) continue;
				}
				var small = new System.Drawing.Bitmap(full, width / 2, height / 2);
				var area = new System.Drawing.Rectangle(0, 0, small.Width, small.Height);
				var data = small.LockBits(area, System.Drawing.Imaging.ImageLockMode.ReadOnly,
				                          System.Drawing.Imaging.PixelFormat.Format32bppArgb);
				var bytes = new byte[data.Stride * data.Height];
				Marshal.Copy(data.Scan0, bytes, 0, bytes.Length);
				small.UnlockBits(data);
				bool same = previous != null && previous.Length == bytes.Length;
				if (same) {
					for (int b = 0; b < bytes.Length; b += 4) {
						if (bytes[b] != previous[b] || bytes[b + 1] != previous[b + 1] || bytes[b + 2] != previous[b + 2]) { same = false; break; }
					}
				}
				if (same) { small.Dispose(); continue; }
				previous = bytes;
				shots.Add(small);
				times.Add(clock.ElapsedMilliseconds);
			}
		}
		// JPEG (quality 92): long bursts in PNG pushed the results past the 2 GB release asset limit.
		System.Drawing.Imaging.ImageCodecInfo jpeg = null;
		foreach (var codec in System.Drawing.Imaging.ImageCodecInfo.GetImageEncoders()) {
			if (codec.FormatID == System.Drawing.Imaging.ImageFormat.Jpeg.Guid) jpeg = codec;
		}
		using (var parameters = new System.Drawing.Imaging.EncoderParameters(1)) {
			parameters.Param[0] = new System.Drawing.Imaging.EncoderParameter(System.Drawing.Imaging.Encoder.Quality, 92L);
			for (int i = 0; i < shots.Count; i++) {
				var name = prefix + "_" + i.ToString("000") + "_" + times[i].ToString("00000") + "ms";
				if (jpeg != null) shots[i].Save(name + ".jpg", jpeg, parameters);
				else shots[i].Save(name + ".png", System.Drawing.Imaging.ImageFormat.Png);
				shots[i].Dispose();
			}
		}
		return shots.Count;
	}
	static void Key(ushort vk, ushort scan, bool up, bool extended = false) {
		var input = new INPUT[1];
		input[0].type = 1;
		input[0].ki.wVk = vk;
		input[0].ki.wScan = scan;
		input[0].ki.dwFlags = (up ? 2u : 0u) | (extended ? 1u : 0u);
		SendInput(1, input, Marshal.SizeOf(typeof(INPUT)));
	}
	public static void Press(ushort vk, ushort scan) { Key(vk, scan, false); }
	public static void Release(ushort vk, ushort scan) { Key(vk, scan, true); }
	// Holds a key for `ms` milliseconds (arrow keys are extended keys).
	public static void Hold(ushort vk, ushort scan, bool extended, int ms) {
		Key(vk, scan, false, extended);
		System.Threading.Thread.Sleep(ms);
		Key(vk, scan, true, extended);
	}
	public static void Tap(ushort vk, ushort scan) {
		Key(vk, scan, false);
		System.Threading.Thread.Sleep(120);
		Key(vk, scan, true);
	}
	delegate bool EnumWindowsProc(IntPtr hwnd, IntPtr lparam);
	[DllImport("user32.dll")] static extern bool EnumWindows(EnumWindowsProc proc, IntPtr lparam);
	[DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr hwnd, out uint pid);
	[DllImport("user32.dll")] static extern bool IsWindowVisible(IntPtr hwnd);
	// The process's largest visible top-level window: tool windows (no task-bar button, as in
	// KYTY_HIDDEN_WINDOW) never become Process.MainWindowHandle.
	public static IntPtr FindProcessWindow(int pid) {
		IntPtr best = IntPtr.Zero;
		long bestArea = 0;
		EnumWindows((hwnd, lparam) => {
			uint owner;
			GetWindowThreadProcessId(hwnd, out owner);
			if (owner != (uint)pid || !IsWindowVisible(hwnd)) return true;
			RECT rect;
			if (!GetClientRect(hwnd, out rect)) return true;
			long area = (long)(rect.Right - rect.Left) * (rect.Bottom - rect.Top);
			if (area > bestArea) { bestArea = area; best = hwnd; }
			return true;
		}, IntPtr.Zero);
		return best;
	}
	// Windows lets a process take the foreground only after input; a tapped Alt counts.
	public static void Focus(IntPtr hwnd) {
		if (GetForegroundWindow() == hwnd) return;
		keybd_event(0x12, 0, 0, UIntPtr.Zero);
		keybd_event(0x12, 0, 2, UIntPtr.Zero);
		ShowWindow(hwnd, 9);
		SetForegroundWindow(hwnd);
	}
}
"@

# Captures only the emulator window's own content (PrintWindow), never the desktop around it, so
# other windows can't end up in published results.
function Save-Screenshot([System.Diagnostics.Process] $Process, [string] $Path) {
	$Process.Refresh()
	$hwnd = $Process.MainWindowHandle
	if ($hwnd -eq [IntPtr]::Zero) { $hwnd = [KytyInput]::FindProcessWindow($Process.Id) }
	if ($hwnd -eq [IntPtr]::Zero) { Write-Warning "No window to capture"; return }
	try {
		if (-not [KytyInput]::CaptureWindow($hwnd, $Path)) { Write-Warning "Window capture failed" }
	} catch {
		Write-Warning "Window capture failed: $_"
	}
}

# Keyboard keys a config's "inputs" can name: default Kyty bindings (Cross J, Circle L,
# Square K, Triangle I, Options Return, D-pad arrows).
$KeyCodes = @{
	"Cross" = @(0x4A, 0x24, $false); "Circle" = @(0x4C, 0x26, $false); "Square" = @(0x4B, 0x25, $false)
	"Triangle" = @(0x49, 0x17, $false); "Options" = @(0x0D, 0x1C, $false)
	"F9" = @(0x78, 0x43, $false)
	"Up" = @(0x26, 0x48, $true); "Down" = @(0x28, 0x50, $true); "Left" = @(0x25, 0x4B, $true); "Right" = @(0x27, 0x4D, $true)
}

function Send-ConfigInput([System.Diagnostics.Process] $Process, $Step) {
	$code = $KeyCodes[[string]$Step.key]
	if ($null -eq $code) { Write-Warning "Unknown input key $($Step.key)"; return }
	$Process.Refresh()
	if ($Process.MainWindowHandle -eq [IntPtr]::Zero) { return }
	[KytyInput]::Focus($Process.MainWindowHandle)
	$ms = if ($Step.hold_ms) { [int]$Step.hold_ms } else { 120 }
	[KytyInput]::Hold([uint16]$code[0], [uint16]$code[1], [bool]$code[2], $ms)
	Write-Host ("  input {0} at {1}s" -f $Step.key, $Step.at)
}

function Get-Median([double[]] $Values) {
	if ($Values.Count -eq 0) { return $null }
	$sorted = $Values | Sort-Object
	$mid = [int][math]::Floor($sorted.Count / 2)
	if ($sorted.Count % 2) { return $sorted[$mid] }
	return ($sorted[$mid - 1] + $sorted[$mid]) / 2
}

# Every switch the branch reads; each run clears them all first so runs don't inherit settings.
$KnownSwitches = @(
	"KYTY_PRECISE_FAULTS", "KYTY_GUEST_BARRIERS", "KYTY_BAR_READBACK", "KYTY_BAR_VERIFY",
	"KYTY_IMAGE_POOL", "KYTY_HELD_FILTER", "KYTY_PRECISE_STORES", "KYTY_HOT_SYSMEM", "KYTY_RESOLVE_MEMO", "KYTY_OFFTHREAD_READBACK", "KYTY_READBACK_CHANGE", "KYTY_ZERO_COPY", "KYTY_SPEC_SRT", "KYTY_WALKER_MEMO", "KYTY_DCC_GATE", "KYTY_DIRTY_ORIGIN", "KYTY_ASYNC_PIPELINES", "KYTY_EAGER_FLUSH", "KYTY_ASYNC_SHADERS", "KYTY_HIDDEN_WINDOW", "KYTY_INPUT_SCRIPT", "KYTY_TRACE_AT", "KYTY_DUMP_SHADER_IR", "KYTY_NAN_TRACE_BIG", "KYTY_TRACE_EXTREME", "KYTY_PROBE_PATHS", "KYTY_TRACE_DRAWS", "KYTY_SHADER_CODE_SYNC", "KYTY_GPU_PROFILE", "KYTY_PERF_LOG", "KYTY_HOST_PROFILE",
	"KYTY_SAMPLE_THREAD", "KYTY_NAN_TRACE_SHADER", "KYTY_EXPORT_WATCH", "KYTY_PROBE_CS", "KYTY_PROBE_CS_SYNC",
	"KYTY_WATCH_ADDR", "KYTY_RAW_IMAGE_SYNC", "KYTY_FULL_BARRIERS", "KYTY_ASYNC_READBACKS", "KYTY_RELAXED_SYNC",
	"KYTY_CAPTURE", "KYTY_CAPTURE_DIR", "KYTY_CAPTURE_MAX", "KYTY_CAPTURE_FULL", "KYTY_CAPTURE_BUDGET_MB",
	"KYTY_FRAME_DIFF", "KYTY_RECORD_AT", "KYTY_RECORD_SECONDS", "KYTY_RECORD_WIDTH", "KYTY_RECORD_QUALITY",
	"KYTY_RECORD_DIR", "KYTY_INDIRECT_SKIP", "KYTY_STREAM_COPY", "KYTY_TRACE_GPU_HASH", "KYTY_TRACE_SRT", "KYTY_CAPTURE_SHADERS", "KYTY_CAPTURE_ONLY", "KYTY_CAPTURE_BUDGET_MB", "KYTY_CAPTURE_MAX", "KYTY_WALKER_MEMO", "KYTY_CAPTURE_EVERY", "KYTY_OVERLAY_HIDDEN"
)

# A config's "game" (a path or wildcard pattern, e.g. "D:\*PPSA03845*") overrides -Game for it.
function Resolve-ConfigGame($Config) {
	if (-not $Config.game) { return $Game }
	# Alternatives separated by ';' are tried in order.
	foreach ($pattern in ([string]$Config.game).Split(";")) {
		$match = Get-Item -Path $pattern.Trim() -ErrorAction SilentlyContinue | Select-Object -First 1
		if ($null -ne $match) { return $match.FullName }
	}
	return $null
}
if (-not (Test-Path $TestDir)) { throw "Test folder not found: $TestDir (set KYTY_TEST_DIR)" }
New-Item -ItemType Directory -Force -Path $Results | Out-Null
$Results = (Resolve-Path $Results).Path

# Only emulators started from the test folder are ours to stop. One running from anywhere else is
# the user playing: wait for it (up to 10 minutes), then give up rather than compete for memory.
$testExe = [IO.Path]::GetFullPath((Join-Path $TestDir "kyty_emulator.exe"))
function Get-UserEmulators {
	@(Get-Process kyty_emulator -ErrorAction SilentlyContinue | Where-Object {
		$path = $null
		try { $path = $_.Path } catch { }
		$null -eq $path -or [IO.Path]::GetFullPath($path) -ne $testExe
	})
}
Get-Process kyty_emulator -ErrorAction SilentlyContinue | Where-Object {
	try { [IO.Path]::GetFullPath($_.Path) -eq $testExe } catch { $false }
} | Stop-Process -Force
$waited = 0
while ((Get-UserEmulators).Count -gt 0 -and $waited -lt 600) {
	if ($waited -eq 0) { Write-Host "The emulator is running outside the test folder (the user is playing); waiting." }
	Start-Sleep -Seconds 30
	$waited += 30
}
if ((Get-UserEmulators).Count -gt 0) {
	Write-Host "Still in use after 10 minutes; skipping this test run."
	"| Config | result |`n|---|---|`n| all | skipped: the emulator was in use on the PC |" | Set-Content (Join-Path $Results "summary.md")
	exit 0
}
Start-Sleep -Seconds 2
Write-Host "Copying build into $TestDir"
try {
	Copy-Item -Path (Join-Path $Build "*") -Destination $TestDir -Recurse -Force -ErrorAction Stop
} catch {
	# The launcher open from the test folder locks its files (e.g. qsvgicon.dll).
	Write-Host "The test folder is in use (launcher open?); skipping this test run: $_"
	"| Config | result |`n|---|---|`n| all | skipped: the test folder was in use (launcher open) |" | Set-Content (Join-Path $Results "summary.md")
	exit 0
}

$spec = Get-Content $Configs -Raw | ConvertFrom-Json
$timing = $spec.timing
$selected = @($spec.configs)
if ($Only) {
	$names = $Only.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ }
	$selected = @($selected | Where-Object { $names -contains $_.name })
}
if ($selected.Count -eq 0) { throw "No configurations selected" }
if (@($selected | Where-Object { -not $_.game }).Count -gt 0 -and -not (Test-Path -LiteralPath $Game)) {
	throw "Game not found: $Game (set KYTY_REQUIEM_GAME)"
}

$summary = @()
foreach ($config in $selected) {
	$name = $config.name
	$out = Join-Path $Results $name
	New-Item -ItemType Directory -Force -Path $out | Out-Null
	Write-Host "=== $name"

	foreach ($switch in $KnownSwitches) { Remove-Item "Env:$switch" -ErrorAction SilentlyContinue }
	$env:KYTY_PERF_LOG = "1"
	$config.env.PSObject.Properties | ForEach-Object { Set-Item "Env:$($_.Name)" ([string]$_.Value) }
	$measure = if ($config.measure_seconds) { [int]$config.measure_seconds } else { [int]$timing.measure_seconds }
	# Background (default): the window opens off-screen without focus or a task-bar button, and
	# the emulator plays the inputs itself (KYTY_INPUT_SCRIPT), so the PC stays usable.
	# "foreground": true keeps the old focus-and-SendInput way.
	$background = -not [bool]$config.foreground
	# The config may set KYTY_TRACE_AT itself; F9 inputs add to it.
	$configTraces = @()
	if ($env:KYTY_TRACE_AT) { $configTraces = @($env:KYTY_TRACE_AT.Split(",")) }
	Remove-Item Env:KYTY_HIDDEN_WINDOW, Env:KYTY_INPUT_SCRIPT -ErrorAction SilentlyContinue
	if ($background) {
		$culture = [Globalization.CultureInfo]::InvariantCulture
		$entries = @()
		$traces = @($configTraces)
		$scripted = @($config.inputs | Where-Object { $null -ne $_ })
		if ($scripted.Count -gt 0) {
			foreach ($step in $scripted) {
				$at = ([double]$step.at).ToString($culture)
				if ([string]$step.key -eq "F9") { $traces += $at; continue }
				$entry = "${at}:$($step.key)"
				if ($step.hold_ms) { $entry += "@$([int]$step.hold_ms)" }
				$entries += $entry
			}
		} else {
			for ($t = [int]$timing.menu_start_seconds; $t -lt [int]$timing.menu_end_seconds; $t += [int]$timing.menu_tap_interval_seconds) {
				$entries += "${t}:Cross"
			}
		}
		if ([bool]$config.walk) {
			# Forward for the whole measurement, turning right and left in turn every 6 s.
			$from = [int]$timing.settle_until_seconds
			$entries += "${from}:LeftY=0@$((($measure) * 1000))"
			for ($t = $from + 6; $t -lt $from + $measure; $t += 6) {
				$value = if ((($t - $from) / 6) % 2) { 255 } else { 0 }
				$entries += "${t}:RightX=$value@700"
			}
		}
		# On screen and above other windows (without taking the keyboard) unless the config sets
		# "hidden": true.
		$env:KYTY_HIDDEN_WINDOW = if ([bool]$config.hidden) { "1" } else { "2" }
		$env:KYTY_INPUT_SCRIPT = $entries -join ";"
		if ($traces.Count -gt 0) { $env:KYTY_TRACE_AT = $traces -join "," }
	}

	$log = Join-Path $TestDir "_kyty.txt"
	Remove-Item $log -ErrorAction SilentlyContinue
	# Trace captures (pictures of every render target per draw, shader code) land here and are
	# packed into the results.
	$capture = Join-Path $TestDir "_capture"
	Remove-Item -LiteralPath $capture -Recurse -Force -ErrorAction SilentlyContinue
	$env:KYTY_CAPTURE_DIR = $capture
	# Videos of KYTY_RECORD_AT recordings are copied into the results.
	$videos = Join-Path $TestDir "_videos"
	Remove-Item -LiteralPath $videos -Recurse -Force -ErrorAction SilentlyContinue
	$env:KYTY_RECORD_DIR = $videos
	# "cold_cache": true runs with an empty shader and pipeline cache (to measure compile
	# stutter); the kept cache comes back afterwards.
	$cache = Join-Path $TestDir "_PipelineCache"
	$cacheBackup = Join-Path $TestDir "_PipelineCache.autotest-kept"
	$cold = [bool]$config.cold_cache -and (Test-Path -LiteralPath $cache)
	# "backup_saves": true keeps the saves (a new game autosaves over AUTO 01) and restores
	# them after the run.
	$saves = Join-Path $TestDir "_SaveData"
	$savesBackup = Join-Path $TestDir "_SaveData.autotest-kept"
	$backupSaves = [bool]$config.backup_saves -and (Test-Path -LiteralPath $saves)
	if ($backupSaves) {
		$savesOriginal = Join-Path $TestDir "_SaveData.autotest-original"
		if (-not (Test-Path -LiteralPath $savesOriginal)) {
			Copy-Item -LiteralPath $saves -Destination $savesOriginal -Recurse
		}
		Remove-Item -LiteralPath $savesBackup -Recurse -Force -ErrorAction SilentlyContinue
		Copy-Item -LiteralPath $saves -Destination $savesBackup -Recurse
		# "fresh_saves": true starts without saves (a new game from the start); the saves come
		# back afterwards.
		if ([bool]$config.fresh_saves) {
			Remove-Item -LiteralPath $saves -Recurse -Force -ErrorAction SilentlyContinue
			New-Item -ItemType Directory -Force -Path $saves | Out-Null
		}
	}
	if ($cold) {
		Remove-Item -LiteralPath $cacheBackup -Recurse -Force -ErrorAction SilentlyContinue
		Move-Item -LiteralPath $cache -Destination $cacheBackup
	}
	$configGame = Resolve-ConfigGame $config
	if ($null -eq $configGame) {
		Write-Warning "$($name): game not found for pattern $($config.game)"
		$summary += New-Object PSObject -Property ([ordered]@{ name = $name; crashed = $true; samples = 0; first_error = "game not found: $($config.game)" })
		continue
	}
	Write-Host "Game: $configGame"
	# 1920x1080 unless the config sets "screen": [width, height].
	$screen = if ($config.screen) { @($config.screen) } else { @(1920, 1080) }
	$arguments = @("--game", "`"$configGame`"", "--hdr", "--occlusion-queries", "--shader-cache",
	               "--screen-width", [string]$screen[0], "--screen-height", [string]$screen[1],
	               "--printf-direction", "File", "--printf-output-file", "_kyty.txt")
	$started = Get-Date
	$process = Start-Process -FilePath (Join-Path $TestDir "kyty_emulator.exe") -ArgumentList $arguments `
		-WorkingDirectory $TestDir -PassThru
	$null = $process.Handle # Keeps the exit code readable after exit.

	$elapsed = { ((Get-Date) - $started).TotalSeconds }
	$crashed = $false
	# "inputs": [{at, key, hold_ms}] replaces the menu taps; "shots_every"/"shots_from"/
	# "shots_until" save timed screenshots (to learn a menu path's timing).
	$inputs = @($config.inputs | Where-Object { $null -ne $_ })
	$nextInput = 0
	$shotEvery = if ($config.shots_every) { [double]$config.shots_every } else { 0 }
	$nextShot = if ($shotEvery -gt 0) { [double]$config.shots_from } else { [double]::MaxValue }
	$shotUntil = if ($config.shots_until) { [double]$config.shots_until } else { 0 }
	# "bursts": [seconds, ...] grab "burst_count" (default 30) pictures back to back at each
	# time, to see whether something alternates from one presented frame to the next.
	$bursts = [System.Collections.ArrayList]@($config.bursts | Where-Object { $null -ne $_ } | ForEach-Object { [double]$_ })
	$burstCount = if ($config.burst_count) { [int]$config.burst_count } else { 30 }
	$timedShots = {
		$now = & $elapsed
		if ($bursts.Count -gt 0 -and $now -ge $bursts[0]) {
			$process.Refresh()
			$hwnd = $process.MainWindowHandle
			if ($hwnd -eq [IntPtr]::Zero) { $hwnd = [KytyInput]::FindProcessWindow($process.Id) }
			if ($hwnd -ne [IntPtr]::Zero) {
				try {
					$saved = [KytyInput]::CaptureBurst($hwnd, (Join-Path $out ("burst{0:000}" -f [int]$bursts[0])), $burstCount)
					Write-Host "Burst at $([int]$now) s: $saved pictures"
				} catch { Write-Warning "Burst capture failed: $_" }
			}
			$bursts.RemoveAt(0)
		}
		if ($now -ge $nextShot -and $now -le $shotUntil) {
			Save-Screenshot $process (Join-Path $out ("t{0:000}.png" -f [int]$now))
			# Dot-sourced, so this updates the caller's variable.
			$nextShot = $nextShot + $shotEvery
		}
	}
	# Title and menus: tap Cross until the save loads, or follow the config's inputs.
	while ((& $elapsed) -lt [int]$timing.menu_end_seconds) {
		if ($process.HasExited) { $crashed = $true; break }
		if ($background) {
			# The emulator plays the inputs itself.
			. $timedShots
			Start-Sleep -Milliseconds 250
			continue
		}
		if ($inputs.Count -gt 0) {
			while ($nextInput -lt $inputs.Count -and (& $elapsed) -ge [double]$inputs[$nextInput].at) {
				Send-ConfigInput $process $inputs[$nextInput]
				$nextInput++
			}
			. $timedShots
			Start-Sleep -Milliseconds 250
			continue
		}
		if ((& $elapsed) -ge [int]$timing.menu_start_seconds) {
			$process.Refresh()
			if ($process.MainWindowHandle -ne [IntPtr]::Zero) {
				[KytyInput]::Focus($process.MainWindowHandle)
				[KytyInput]::Tap(0x4A, 0x24)
			}
		}
		. $timedShots
		Start-Sleep -Seconds ([int]$timing.menu_tap_interval_seconds)
	}
	if (-not $crashed) { Save-Screenshot $process (Join-Path $out "menu.png") }
	# Street loading, then the measurement window.
	$measureStart = [int]$timing.settle_until_seconds
	$end = $measureStart + $measure
	$shot = $false
	# "walk": true holds W (left stick forward) through the measurement and turns the camera
	# (H, F) every few seconds, so new scenery and shaders appear while it is measured.
	$walk = [bool]$config.walk
	$turns = 0
	while (-not $crashed -and (& $elapsed) -lt $end) {
		if ($process.HasExited) { $crashed = $true; break }
		while (-not $background -and $nextInput -lt $inputs.Count -and (& $elapsed) -ge [double]$inputs[$nextInput].at) {
			Send-ConfigInput $process $inputs[$nextInput]
			$nextInput++
		}
		. $timedShots
		if ($walk -and -not $background -and (& $elapsed) -ge $measureStart -and -not $shot) {
			$process.Refresh()
			if ($process.MainWindowHandle -ne [IntPtr]::Zero) {
				[KytyInput]::Focus($process.MainWindowHandle)
				[KytyInput]::Press(0x57, 0x11)
				$turns++
				if ($turns % 3 -eq 0) {
					$turn = if ($turns % 6 -eq 0) { @(0x46, 0x21) } else { @(0x48, 0x23) }
					[KytyInput]::Press($turn[0], $turn[1])
					Start-Sleep -Milliseconds 700
					[KytyInput]::Release($turn[0], $turn[1])
				}
			}
		}
		if (-not $shot -and (& $elapsed) -ge $end - 10) {
			$process.Refresh()
			if (-not $background -and $process.MainWindowHandle -ne [IntPtr]::Zero) { [KytyInput]::Focus($process.MainWindowHandle) }
			Start-Sleep -Seconds 1
			Save-Screenshot $process (Join-Path $out "street.png")
			$shot = $true
		}
		Start-Sleep -Seconds 2
	}
	if ($walk -and -not $background) { [KytyInput]::Release(0x57, 0x11) }
	$runSeconds = [int](& $elapsed)
	$exitCode = $null
	if ($process.HasExited) {
		$exitCode = $process.ExitCode
	} else {
		Stop-Process -Id $process.Id -Force
		$process.WaitForExit(15000) | Out-Null
	}
	Start-Sleep -Seconds 2
	if ($cold) {
		Remove-Item -LiteralPath $cache -Recurse -Force -ErrorAction SilentlyContinue
		Move-Item -LiteralPath $cacheBackup -Destination $cache
	}
	if ($backupSaves) {
		Remove-Item -LiteralPath $saves -Recurse -Force -ErrorAction SilentlyContinue
		Move-Item -LiteralPath $savesBackup -Destination $saves
	}

	# Results: perf lines by time since start (the log has no timestamps, so PerfLog lines are
	# five seconds apart from the first).
	$perf = @()
	$fps = @()
	$worstFrame = 0.0
	$hitches50 = 0
	$hitches100 = 0
	$compileMs = 0.0
	if (Test-Path $log) {
		# Full logs can reach gigabytes; keep only ones small enough to upload.
		if ((Get-Item $log).Length -lt 100MB) { Copy-Item $log (Join-Path $out "_kyty.txt") }
		# Logs can be gigabytes, so they stream through Select-String instead of loading whole.
		$perf = @(Select-String -Path $log -Pattern "^(PerfLog|HostProfile|ReadbackProfile|GpuTime|GpuProfile):" |
			ForEach-Object { $_.Line })
		$perfLines = @($perf | Where-Object { $_ -match "^PerfLog:" })
		$count = $perfLines.Count
		# The last measure/5 PerfLog lines fall in the measurement window.
		$window = [math]::Min($count, [math]::Max(1, [int]($measure / 5)))
		$perfLines | Select-Object -Last $window | ForEach-Object {
			if ($_ -match "flips ([0-9.]+)/s") { $fps += [double]$Matches[1] }
		}
		# Hitches in the measurement window (loading screens would swamp them).
		foreach ($line in @($perfLines | Select-Object -Last $window)) {
			if ($line -match "worst frame ([0-9.]+) ms, hitches ([0-9]+) over 50 ms, ([0-9]+) over 100 ms") {
				$worstFrame = [math]::Max($worstFrame, [double]$Matches[1])
				$hitches50 += [int]$Matches[2]
				$hitches100 += [int]$Matches[3]
			}
			if ($line -match "compile ([0-9.]+) ms/s") { $compileMs += 5 * [double]$Matches[1] }
		}
		Get-Content $log -Tail 300 | Set-Content (Join-Path $out "tail.txt")
		# The lines after "--- Error ---" hold the message.
		$errors = @(Select-String -Path $log -Pattern "--- Error ---|Unhandled host exception|[Dd]evice lost|DeviceLost" -Context 0, 6 |
			Select-Object -First 5 | ForEach-Object { $_.Line; $_.Context.PostContext })
		$errors | Set-Content (Join-Path $out "errors.txt")
	} else {
		$errors = @("no log written")
	}
	$perf | Set-Content (Join-Path $out "perf.txt")
	if (Test-Path $log) {
		# Every trace line, kept even when the full log is too large to upload.
		Select-String -Path $log -Pattern "^(TextureTrace|TraceDraw|TraceDepth|TraceBuf|TraceGpuBuf|TraceSrt|TraceLayers|TraceHeap|TraceWalk|Capture|Key:|Input script|FrameDiff|FrameKey|FrameOrder|Video recording)" |
			ForEach-Object { $_.Line } | Set-Content (Join-Path $out "trace.txt")
	}
	if (Test-Path $videos) {
		Get-ChildItem -LiteralPath $videos -File | Copy-Item -Destination $out -Force
		Remove-Item -LiteralPath $videos -Recurse -Force -ErrorAction SilentlyContinue
	}
	if (Test-Path $capture) {
		Compress-Archive -Path (Join-Path $capture "*") -DestinationPath (Join-Path $out "capture.zip") -Force
		Remove-Item -LiteralPath $capture -Recurse -Force -ErrorAction SilentlyContinue
	}

	$median = Get-Median $fps
	$row = [ordered]@{
		name        = $name
		env         = ($config.env.PSObject.Properties | ForEach-Object { "$($_.Name)=$($_.Value)" }) -join " "
		fps_median  = if ($null -ne $median) { [math]::Round($median, 2) } else { $null }
		fps_min     = if ($fps.Count) { ($fps | Measure-Object -Minimum).Minimum } else { $null }
		fps_max     = if ($fps.Count) { ($fps | Measure-Object -Maximum).Maximum } else { $null }
		samples     = $fps.Count
		worst_frame_ms = [math]::Round($worstFrame)
		hitches_50ms   = $hitches50
		hitches_100ms  = $hitches100
		compile_ms     = [math]::Round($compileMs)
		cold_cache     = $cold
		crashed     = $crashed
		exit_code   = $exitCode
		run_seconds = $runSeconds
		first_error = if ($errors.Count) { ($errors | Select-Object -First 3) -join " / " } else { "" }
	}
	$summary += New-Object PSObject -Property $row
	Write-Host ("{0}: fps median {1} ({2} samples), crashed={3}" -f $name, $row.fps_median, $row.samples, $crashed)
	if ($crashed -and (Test-Path $log)) {
		Write-Host "--- errors"
		$errors | Select-Object -First 30 | ForEach-Object { Write-Host "  $_" }
		Write-Host "--- last log lines"
		Get-Content $log -Tail 60 | ForEach-Object { Write-Host "  $_" }
	}
	Start-Sleep -Seconds 5
}

$summary | ConvertTo-Json -Depth 4 | Set-Content (Join-Path $Results "summary.json")
$md = @("| Config | fps median | min-max | samples | worst frame ms | hitches >50/>100 ms | compile ms | crashed | first error |", "|---|---|---|---|---|---|---|---|---|")
foreach ($row in $summary) {
	$md += "| $($row.name) | $($row.fps_median) | $($row.fps_min)-$($row.fps_max) | $($row.samples) | $($row.worst_frame_ms) | $($row.hitches_50ms)/$($row.hitches_100ms) | $($row.compile_ms) | $($row.crashed) | $($row.first_error -replace '\|', '/') |"
}
$md | Set-Content (Join-Path $Results "summary.md")
$md | Write-Host
if ($env:GITHUB_STEP_SUMMARY) { $md | Add-Content $env:GITHUB_STEP_SUMMARY }
# A crash fails the job, so the check shows it.
if (@($summary | Where-Object { $_.crashed }).Count -gt 0) { exit 2 }
