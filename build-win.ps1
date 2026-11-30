param(
    [int]$Jobs = 2
)

$ErrorActionPreference = 'Stop'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) {
    Write-Error "Visual Studio 2022 Build Tools not found."
    exit 1
}

$devCmd = Join-Path $vsInstall 'Common7\Tools\VsDevCmd.bat'
$buildCmd = "call " + [char]34 + $devCmd + [char]34 + " -arch=x64 -host_arch=x64 && cmake --build build-win -j $Jobs -- -k 0 > build-win.log 2>&1"

cmd /c $buildCmd
$exit = $LASTEXITCODE

$lines = Get-Content build-win.log | Select-String -Pattern 'error C[0-9]+|fatal error|LNK[0-9]+|FAILED'
$distinct = $lines | ForEach-Object { $_.Line.Trim() } | Sort-Object -Unique
foreach ($l in $distinct) { Write-Host $l }
Write-Host "=== exit code: $exit ==="
exit $exit
