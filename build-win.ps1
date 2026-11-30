param(
    [int]$Jobs = 2,
    [switch]$Configure
)

$ErrorActionPreference = 'Stop'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) {
    Write-Error "Visual Studio 2022 Build Tools not found."
    exit 1
}

$devCmd = Join-Path $vsInstall 'Common7\Tools\VsDevCmd.bat'

$pythonexe = 'C:\Users\owner\AppData\Local\Programs\Python\Python310\python.exe'
$pybinddir = 'C:\Users\owner\AppData\Local\Programs\Python\Python310\lib\site-packages\pybind11\share\cmake\pybind11'

$configureCmd = "call $([char]34)$devCmd$([char]34) -arch=x64 -host_arch=x64 && cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DSHIFTER_BUILD_CUDA=ON -DPython3_EXECUTABLE=$pythonexe -Dpybind11_DIR=$pybinddir"
$buildCmd = "call $([char]34)$devCmd$([char]34) -arch=x64 -host_arch=x64 && cmake --build build-win -j $Jobs -- -k 0 > build-win.log 2>&1"

if ($Configure -or -not (Test-Path 'build-win')) {
    Write-Host '=== cmake configure ==='
    cmd /c $configureCmd
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '=== cmake --build build-win ==='
cmd /c $buildCmd
$exit = $LASTEXITCODE

$lines = Get-Content build-win.log | Select-String -Pattern 'error C[0-9]+|fatal error|LNK[0-9]+|FAILED'
$distinct = $lines | ForEach-Object { $_.Line.Trim() } | Sort-Object -Unique
foreach ($l in $distinct) { Write-Host $l }
Write-Host "=== exit code: $exit ==="
exit $exit
