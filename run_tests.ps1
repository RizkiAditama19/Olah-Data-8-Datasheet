# E-NOSE SIGNAL LAB V2.0 — Full Automated Verification Script
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$PyExe = "C:\Users\LOQ\AppData\Roaming\uv\python\cpython-3.14.6-windows-x86_64-none\python.exe"
if (-not (Test-Path $PyExe)) { $PyExe = "python" }

$env:PYTHONPATH = "$Root\.pylibs;$Root\python"
$env:MPLCONFIGDIR = "$env:TEMP\enose_mpl_cache"

Write-Host "=== [1/3] Running Python DSP & 8-Dataset pytest Suite ===" -ForegroundColor Cyan
& $PyExe -m pytest -v tests/test_enose_lab.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Auto-detect MSVC + Windows SDK for Cargo linking
$MsvcBase = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC"
if (Test-Path $MsvcBase) {
    $MsvcVer = (Get-ChildItem $MsvcBase -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
    $SdkBase = "C:\Program Files (x86)\Windows Kits\10\Lib"
    $SdkVer = (Get-ChildItem $SdkBase -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
    $env:PATH = "$MsvcVer\bin\Hostx64\x64;$env:USERPROFILE\.cargo\bin;$env:PATH"
    $env:LIB = "$MsvcVer\lib\x64;$SdkVer\um\x64;$SdkVer\ucrt\x64"
} else {
    $env:PATH = "$env:USERPROFILE\.cargo\bin;$env:PATH"
}
$env:CARGO_HOME = "$env:TEMP\enose_cargo_home"

$LocalReg = "$env:TEMP\enose_cargo_reg"
$CargoArgs = @()
if (Test-Path $LocalReg) {
    $RegPosix = $LocalReg -replace '\\','/'
    $CargoArgs = @("--offline", "--config", "source.crates-io.replace-with='local'", "--config", "source.local.local-registry='$RegPosix'")
}

Write-Host "=== [2/3] Running Rust GUI Unit Tests (cargo test) ===" -ForegroundColor Cyan
Push-Location "$Root\rust_gui"
cargo test @CargoArgs
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

Write-Host "=== [3/3] Running Rust Clippy Lint (-D warnings) ===" -ForegroundColor Cyan
cargo clippy --all-targets @CargoArgs -- -D warnings
$ClippyCode = $LASTEXITCODE
Pop-Location
if ($ClippyCode -ne 0) { exit $ClippyCode }

Write-Host "ALL PYTHON & RUST TESTS PASSED!" -ForegroundColor Green
