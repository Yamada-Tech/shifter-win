<#
.SYNOPSIS
  Build the self-contained Windows distribution of Shifter as a zip.

.DESCRIPTION
  One command, reproducible:
    1. import the Visual Studio developer environment into this session
    2. build the combined wheel (CUDA on, explicit architectures)
    3. unpack the CPython 3.11 embeddable runtime into the staging folder
    4. install the wheel plus its base requirements into python\Lib\site-packages
    5. copy the CUDA runtime DLLs that the engine really imports, plus the MSVC CRT
    6. compile tools\win_launcher.cpp into shifter.exe at the package root
    7. add licenses and README-win.txt, then zip the staging folder
  The result needs no Python and no CUDA Toolkit; only an NVIDIA driver.

.PARAMETER Architectures
  CMAKE_CUDA_ARCHITECTURES for the native backend. Default: 80;86;89

.PARAMETER Venv
  Python used for building and for pip. Must be CPython 3.11 (the wheel is cp311).

.PARAMETER EmbedUrl
  CPython embeddable archive to unpack.

.PARAMETER Fresh
  Delete the staging folder and the release build trees, then rebuild everything.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\make_release.ps1
#>
param(
    [string]$Architectures = '80;86;89',
    [string]$Venv = '',
    [string]$EmbedUrl = 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip',
    [switch]$Fresh
)

$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$version = (Select-String -LiteralPath (Join-Path $root 'pyproject.toml') `
    -Pattern '^\s*version\s*=\s*"([^"]+)"' | Select-Object -First 1).Matches[0].Groups[1].Value
$packageName = "shifter-win-x64-$version"
$stage = Join-Path $root "dist\$packageName"
$dist = Join-Path $root 'dist'
$log = Join-Path $root 'make-release.log'

function Say([string]$message) { Write-Host ('[release] ' + $message) -ForegroundColor Cyan }
function Fail([string]$what, $code) {
    Write-Host ('[release] FAILED: ' + $what) -ForegroundColor Red
    if ($null -ne $code) { Write-Host ('[release] exit code: ' + $code) -ForegroundColor Red }
    exit 1
}

# Run a native command, append its combined output to the log, and return the exit code.
function Invoke-Logged($executable, [string[]]$arguments) {
    Add-Content -LiteralPath $log -Value ('---- ' + $executable + ' ' + ($arguments -join ' '))
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    (& $executable @arguments 2>&1 | ForEach-Object { Add-Content -LiteralPath $log -Value ($_ | Out-String).TrimEnd() })
    $code = $LASTEXITCODE
    $ErrorActionPreference = $previous
    return $code
}

# ---------------------------------------------------------------- toolchain
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Fail 'vswhere.exe not found (install VS 2022 Build Tools)' 1 }
$vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) { Fail 'Visual Studio 2022 Build Tools not found' 1 }
$devCmd = Join-Path $vsInstall 'Common7\Tools\VsDevCmd.bat'

$cudaRoot = $env:CUDA_PATH
if (-not $cudaRoot -and (Test-Path "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13.3")) {
    $cudaRoot = "$env:ProgramFiles\NVIDIA GPU Computing Toolkit\CUDA\v13.3"
}
if (-not $cudaRoot) { Fail 'CUDA_PATH is not set and CUDA 13.3 was not found' 1 }

# Detect Python 3.11 venv if not explicitly provided.
if (-not $Venv) {
    $pyCmd = Get-Command py -ErrorAction SilentlyContinue
    if ($pyCmd) {
        $py311 = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($py311 -and (Test-Path $py311)) {
            # Check if it's a venv (has Scripts\python.exe sibling) or system Python.
            $scriptDir = Split-Path -Parent $py311
            if (Test-Path (Join-Path $scriptDir 'pip.exe')) {
                $Venv = $py311
            }
        }
    }
    if (-not $Venv) {
        Fail 'Python 3.11 with pip not found. Provide -Venv parameter or install Python 3.11.' 1
    }
}
Say "toolchain: VS=$vsInstall CUDA=$cudaRoot python=$Venv"

New-Item -ItemType Directory -Force -Path $dist | Out-Null
if (Test-Path $log) { Remove-Item -Force $log }
if ($Fresh) {
    if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
    Get-ChildItem -LiteralPath $root -Directory -Filter 'build-wheel-release-*' |
        ForEach-Object { Remove-Item -Recurse -Force $_.FullName }
}
New-Item -ItemType Directory -Force -Path $stage, (Join-Path $stage 'licenses') | Out-Null

# Import the Visual Studio developer environment (cl, VS CMake, SDK) into this
# session, so later steps run natively without re-quoting a cmd command line.
Say 'importing the VS developer environment'
# VsDevCmd.bat prints a harmless vswhere notice on stderr, which PowerShell would
# turn into a terminating error record when it is merged into the output stream.
$ErrorActionPreference = 'Continue'
$environment = cmd /c ('"' + $devCmd + '" -arch=x64 -host_arch=x64 && set') 2>&1
$ErrorActionPreference = 'Stop'
foreach ($line in $environment) {
    $text = ('' + $line)
    if ($text -match '^([^=]+)=(.*)$') { Set-Item -LiteralPath ('env:' + $matches[1]) -Value $matches[2] }
}
# Ninja comes from the build venv; VS CMake (3.31.6, CUDA-capable) is what VsDevCmd added.
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_BUILD_PARALLEL_LEVEL = '4'
$env:PATH = (Split-Path -Parent $Venv) + ';' + $env:PATH
if (-not (Get-Command cmake.exe -ErrorAction SilentlyContinue)) { Fail 'cmake not found after importing the VS environment' 1 }
Say ('cmake: ' + ((& cmake.exe --version | Select-Object -First 1)))

# ---------------------------------------------------------------- 1. wheel
Say 'step 1: build the combined wheel'
# Keep one build tree per architecture list so rebuilding is incremental but never stale.
$buildDir = Join-Path $root ('build-wheel-release-' + ($Architectures -replace '[^0-9a-fA-F;]', '' -replace ';', '-'))
$pybindDir = & $Venv -c "import pybind11,sys;sys.stdout.write(pybind11.get_cmake_dir())"
if (-not (Test-Path $pybindDir)) { Fail 'pybind11 is required in the build venv (pip install pybind11)' 1 }
# The cuda extra (nvidia-cublas wheels) stays off: --no-deps plus the copied system DLLs.
# Every concatenation is parenthesized: a comma in an array literal binds more
# tightly than +, so 'name=' + $value would otherwise split into two arguments.
$code = Invoke-Logged $Venv @('-m', 'pip', 'wheel', '.', '--no-build-isolation', '--no-deps', '-w', 'dist',
    ('-Cbuild-dir=' + (Split-Path $buildDir -Leaf)),
    '-Ccmake.define.SHIFTER_BUILD_CUDA=ON',
    '-Ccmake.define.CMAKE_BUILD_TYPE=Release',
    ('-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=' + $Architectures),
    ('-Ccmake.define.Python3_EXECUTABLE=' + $Venv),
    ('-Ccmake.define.pybind11_DIR=' + $pybindDir))
if ($code -ne 0) { Get-Content $log -Tail 30 | ForEach-Object { Write-Host $_ }; Fail 'pip wheel' $code }
$wheel = Get-ChildItem -LiteralPath $dist -Filter "shifter_runtime-$version-cp311-*-win_amd64.whl" |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $wheel) { Fail 'no shifter_runtime wheel found in dist\' 1 }
Say ('wheel: ' + $wheel.Name + ' (' + [math]::Round($wheel.Length / 1MB, 1) + ' MB)')

# ---------------------------------------------------------------- 2. embeddable python
Say 'step 2: unpack the embeddable Python runtime'
$pythonDir = Join-Path $stage 'python'
$embedZip = Join-Path $env:TEMP ('shifter-embed-' + [System.IO.Path]::GetFileName($EmbedUrl))
if (-not (Test-Path $embedZip)) {
    Say ('download ' + $EmbedUrl)
    & curl.exe -sSfL -o $embedZip $EmbedUrl
    if ($LASTEXITCODE -ne 0) { Fail 'downloading the embeddable archive' $LASTEXITCODE }
}
if (Test-Path $pythonDir) { Remove-Item -Recurse -Force $pythonDir }
Expand-Archive -LiteralPath $embedZip -DestinationPath $pythonDir -Force
$pth = Get-ChildItem -LiteralPath $pythonDir -Filter 'python3*._pth' | Select-Object -First 1
if (-not $pth) { Fail 'no python3x._pth in the embeddable archive' 1 }
# The archive ships with site.main() disabled, which would hide Lib\site-packages.
# Search that folder and run site.main() so the installed wheel is importable.
[System.IO.File]::WriteAllLines($pth.FullName, @(
    'python311.zip', '.', '.\Lib\site-packages', '', 'import site'),
    (New-Object System.Text.UTF8Encoding($false)))
Say ('embed: ' + $pth.Name + ' -> site-packages enabled')

# ---------------------------------------------------------------- 3. wheels into site-packages
Say 'step 3: install the wheel and its base requirements'
$sitePackages = Join-Path $pythonDir 'Lib\site-packages'
New-Item -ItemType Directory -Force -Path $sitePackages | Out-Null
# Resolve by name so pip does not record the local wheel path in direct_url.json.
$code = Invoke-Logged $Venv @('-m', 'pip', 'install', '--no-deps', '--no-index', '--no-compile',
    '--target', $sitePackages, '--upgrade', '--find-links', $dist, "shifter-runtime==$version")
if ($code -ne 0) { Get-Content $log -Tail 20 | ForEach-Object { Write-Host $_ }; Fail 'installing the wheel' $code }
# The base requirements only: the CUDA extras would pull a second cuBLAS into the zip.
$code = Invoke-Logged $Venv @('-m', 'pip', 'install', '--only-binary=:all:', '--upgrade', '--no-compile',
    '--target', $sitePackages,
    'numpy>=1.26,<3', 'pydantic>=2.11,<3', 'PyYAML>=6,<7', 'huggingface-hub>=1.1,<3',
    'tokenizers>=0.21,<1', 'tiktoken>=0.9,<1', 'jinja2>=3.1.6,<4')
if ($code -ne 0) { Get-Content $log -Tail 20 | ForEach-Object { Write-Host $_ }; Fail 'installing base requirements' $code }
# pip's console wrappers embed the build interpreter path. The portable launcher
# invokes shifter.cli directly, so none of these wrappers belongs in the ZIP.
$wrappers = Join-Path $sitePackages 'bin'
if (Test-Path -LiteralPath $wrappers) { Remove-Item -LiteralPath $wrappers -Recurse -Force }

# ---------------------------------------------------------------- 4. native DLLs
Say 'step 4: copy the CUDA and MSVC runtime DLLs'
# dumpbin /imports shows the engine only imports cublas and cublasLt; cudart and
# nvrtc are not imported at all, so they are deliberately not shipped.
foreach ($dll in @('cublas64_13.dll', 'cublasLt64_13.dll')) {
    $source = Join-Path (Join-Path $cudaRoot 'bin\x64') $dll
    if (-not (Test-Path $source)) { Fail "missing $source" 1 }
    Copy-Item -Force $source $pythonDir
}
$crtRoot = Join-Path $vsInstall 'VC\Redist\MSVC'
$crt = Get-ChildItem -LiteralPath $crtRoot -Directory | Where-Object { $_.Name -match '^\d+\.' } |
    Sort-Object Name -Descending | Select-Object -First 1
$crtDir = Join-Path $crt.FullName 'x64\Microsoft.VC143.CRT'
if (-not (Test-Path $crtDir)) { Fail "missing $crtDir" 1 }
foreach ($dll in @('msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll')) {
    Copy-Item -Force (Join-Path $crtDir $dll) $pythonDir
}

# ---------------------------------------------------------------- 5. launcher
Say 'step 5: compile shifter.exe'
$code = Invoke-Logged cl @('/nologo', '/EHsc', '/W3', '/O2', '/MT',
    ('/Fe:' + (Join-Path $stage 'shifter.exe')), (Join-Path $root 'tools\win_launcher.cpp'))
if ($code -ne 0) { Get-Content $log -Tail 20 | ForEach-Object { Write-Host $_ }; Fail 'compiling the launcher' $code }
Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $root 'win_launcher.obj')

# ---------------------------------------------------------------- 6. licenses and notes
Say 'step 6: licenses and README-win.txt'
# The repository keeps NOTICE per component, not at the root.
Copy-Item -Force (Join-Path $root 'LICENSE') (Join-Path $stage 'LICENSE')
Copy-Item -Force (Join-Path $root 'components\shifter-runtime\NOTICE') (Join-Path $stage 'NOTICE')
Copy-Item -Force (Join-Path $root 'README-win.txt') (Join-Path $stage 'README-win.txt')
Copy-Item -Force (Join-Path $root 'test-win.ps1') (Join-Path $stage 'test-win.ps1')
Copy-Item -Force (Join-Path $root 'components\shifter-quant\NOTICE') (Join-Path $stage 'licenses\shifter-quant-NOTICE')
Copy-Item -Force (Join-Path $cudaRoot 'EULA.txt') (Join-Path $stage 'licenses\CUDA-EULA.txt')
Copy-Item -Force (Join-Path $root 'components\shifter-runtime\third_party\attribution\cutlass-LICENSE') (Join-Path $stage 'licenses\CUTLASS-LICENSE')
Copy-Item -Force (Join-Path $root 'components\shifter-runtime\third_party\attribution\native-cuda-LICENSE') (Join-Path $stage 'licenses\shifter-native-cuda-LICENSE')
Copy-Item -Force (Join-Path $pythonDir 'LICENSE.txt') (Join-Path $stage 'licenses\PYTHON-LICENSE.txt')

# ---------------------------------------------------------------- 7. zip
Say 'step 7: zip'
$zip = Join-Path $dist ($packageName + '.zip')
if (Test-Path $zip) { Remove-Item -Force $zip }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($stage, $zip,
    [System.IO.Compression.CompressionLevel]::Optimal, $true)
$unpacked = (Get-ChildItem -LiteralPath $stage -Recurse | Measure-Object Length -Sum).Sum
Say ('staged  ' + [math]::Round($unpacked / 1MB, 1) + ' MB unpacked')
Say ('written ' + $zip + '  ' + [math]::Round((Get-Item $zip).Length / 1MB, 1) + ' MB')
Say ('log     ' + $log)
