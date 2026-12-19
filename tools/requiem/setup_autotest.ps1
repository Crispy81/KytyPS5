<#
One-time setup of the Requiem test PC. Run once in PowerShell:

  irm https://raw.githubusercontent.com/Crispy81/KytyPS5/fix/requiem-tiles/tools/requiem/setup_autotest.ps1 | iex

It:
  1. Installs the GitHub CLI if it is missing, and signs in to GitHub (one browser prompt).
  2. Downloads the GitHub Actions runner into C:\actions-runner and registers it for
     Crispy81/KytyPS5 with the label "requiem".
  3. Starts the runner now and at every sign-in (a shortcut in the Startup folder), in the desktop
     session, so test runs can show the game window and press keys in it.
  4. Requires approval before pull requests from outside contributors run workflows, so other
     people's code never runs on this PC.

Running it again is safe: it skips what is already done.
#>
$ErrorActionPreference = "Stop"
$Repo   = "Crispy81/KytyPS5"
$Root   = "C:\actions-runner"
$Name   = "$env:COMPUTERNAME-requiem"

function Step([string] $Text) { Write-Host "`n==> $Text" -ForegroundColor Cyan }

Step "GitHub CLI"
if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
	winget install --id GitHub.cli -e --accept-source-agreements --accept-package-agreements
	$env:Path = [Environment]::GetEnvironmentVariable("Path", "Machine") + ";" +
	            [Environment]::GetEnvironmentVariable("Path", "User")
}
gh auth status *> $null
if ($LASTEXITCODE -ne 0) {
	Write-Host "A browser window opens: sign in to GitHub and approve."
	gh auth login --web --git-protocol https --hostname github.com
}

Step "Keep other people's pull requests off this PC"
gh api -X PUT "repos/$Repo/actions/permissions/fork-pr-contributor-approval" `
	-f approval_policy=all_external_contributors | Out-Null

Step "Actions runner in $Root"
New-Item -ItemType Directory -Force -Path $Root | Out-Null
Set-Location $Root
if (-not (Test-Path (Join-Path $Root "config.cmd"))) {
	$version = (gh api repos/actions/runner/releases/latest --jq .tag_name).TrimStart("v")
	$zip = "actions-runner-win-x64-$version.zip"
	Invoke-WebRequest "https://github.com/actions/runner/releases/download/v$version/$zip" -OutFile $zip
	Expand-Archive $zip -DestinationPath $Root -Force
	Remove-Item $zip
}
if (-not (Test-Path (Join-Path $Root ".runner"))) {
	$token = gh api -X POST "repos/$Repo/actions/runners/registration-token" --jq .token
	& .\config.cmd --unattended --url "https://github.com/$Repo" --token $token `
		--name $Name --labels requiem --work _work --replace
	if ($LASTEXITCODE -ne 0) { throw "Runner registration failed" }
}

Step "Start the runner at every sign-in"
$startup  = [Environment]::GetFolderPath("Startup")
$shortcut = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $startup "KytyPS5 test runner.lnk"))
$shortcut.TargetPath       = Join-Path $Root "run.cmd"
$shortcut.WorkingDirectory = $Root
$shortcut.WindowStyle      = 7 # Minimized.
$shortcut.Save()

if (-not (Get-Process Runner.Listener -ErrorAction SilentlyContinue)) {
	Start-Process -FilePath (Join-Path $Root "run.cmd") -WorkingDirectory $Root -WindowStyle Minimized
}

Write-Host "`nDone. Test runs start by themselves after each build. Leave the PC signed in and unlocked." -ForegroundColor Green
