param(
    [int]$Jobs = 2,
    [switch]$Configure
)

$ErrorActionPreference = 'Stop'

# Force MSVC (cl.exe) messages to English so build-win.log is ASCII and not mojibake.
$env:VSLANG = '1033'
$vsLangSet = 'set VSLANG=1033 && '

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) {
    Write-Error "Visual Studio 2022 Build Tools not found."
    exit 1
}

$devCmd = Join-Path $vsInstall 'Common7\Tools\VsDevCmd.bat'

# Detect Python 3.11 (required for cp311 wheel compatibility) via py launcher.
$pythonexe = 'py -3.11'
try {
    $pybinddir = & py -3.11 -c "import pybind11,sys; sys.stdout.write(pybind11.get_cmake_dir())" 2>$null
    if (-not $pybinddir -or -not (Test-Path $pybinddir)) {
        Write-Error "pybind11 not found in Python 3.11. Install it with: py -3.11 -m pip install pybind11"
        exit 1
    }
} catch {
    Write-Error "Python 3.11 not found. Install it from python.org or via 'py -3.11'."
    exit 1
}

$configureCmd = "call $([char]34)$devCmd$([char]34) -arch=x64 -host_arch=x64 && $vsLangSet cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DSHIFTER_BUILD_CUDA=ON -DPython3_EXECUTABLE=$pythonexe -Dpybind11_DIR=$pybinddir"
$buildCmd = "call $([char]34)$devCmd$([char]34) -arch=x64 -host_arch=x64 && $vsLangSet cmake --build build-win -j $Jobs -- -k 0 > build-win.raw.log 2>&1"

if ($Configure -or -not (Test-Path 'build-win')) {
    Write-Host '=== cmake configure ==='
    cmd /c $configureCmd
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host '=== cmake --build build-win ==='
cmd /c $buildCmd
$exit = $LASTEXITCODE

# Raw log is written by cmd in the system ANSI codepage (CP932). Convert it to UTF-8
# so the log is readable and greppable regardless of VSLANG effectiveness.
$cp932 = [System.Text.Encoding]::GetEncoding(932)
[System.IO.File]::WriteAllLines(
    (Join-Path (Get-Location) 'build-win.log'),
    ([System.IO.File]::ReadAllLines((Join-Path (Get-Location) 'build-win.raw.log'), $cp932)),
    (New-Object System.Text.UTF8Encoding($false)))

$lines = Get-Content build-win.log -Encoding UTF8 | Select-String -Pattern 'error C[0-9]+|fatal error|LNK[0-9]+|FAILED'
$distinct = $lines | ForEach-Object { $_.Line.Trim() } | Sort-Object -Unique
foreach ($l in $distinct) { Write-Host $l }
Write-Host "=== exit code: $exit ==="
exit $exit
