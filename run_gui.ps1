# E-NOSE SIGNAL LAB V2.0 — Launch Native Rust Desktop Workstation
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$ExePath = Join-Path $Root "rust_gui\target\release\enose_signal_lab.exe"
if (-not (Test-Path $ExePath)) {
    Write-Host "Release executable not found; building first..." -ForegroundColor Yellow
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
    Push-Location "$Root\rust_gui"
    cargo build --release @CargoArgs
    $Code = $LASTEXITCODE
    Pop-Location
    if ($Code -ne 0) { exit $Code }
}

Write-Host "Launching E-NOSE SIGNAL LAB V2.0 ($ExePath)..." -ForegroundColor Cyan
Start-Process -FilePath $ExePath -WorkingDirectory $Root
