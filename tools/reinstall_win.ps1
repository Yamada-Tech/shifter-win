<#
.SYNOPSIS
  Reinstall the runtime package into the build venv after changing Python sources.

.DESCRIPTION
  Imports the Visual Studio developer environment (the VS-bundled CMake 3.31.6 is the
  only CMake that detects the CUDA toolset here), then runs pip install against the
  existing build tree so the CUDA compile step stays incremental. Use this after
  editing Python sources; a full native rebuild is not needed.

.PARAMETER Architectures
  CMAKE_CUDA_ARCHITECTURES. Keep it equal to what the installed wheel was built with.

.PARAMETER BuildDir
  Reused build tree (incremental). Default: build-wheel-win

.PARAMETER Venv
  Path to Scripts\python.exe. Defaults to the active venv, then the repository .venv.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File tools\reinstall_win.ps1
#>
param(
    [string]$Architectures = '86',
    [string]$BuildDir = 'build-wheel-win',
    [string]$Venv = ''
)

$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$log = Join-Path $root 'reinstall-win.log'

function Say([string]$message) { Write-Host ('[reinstall] ' + $message) -ForegroundColor Cyan }
function Fail([string]$what, $code) {
    Write-Host ('[reinstall] FAILED: ' + $what) -ForegroundColor Red
    if ($null -ne $code) { Write-Host ('[reinstall] exit code: ' + $code) -ForegroundColor Red }
    exit 1
}

if (-not $Venv) {
    $venvRoot = if ($env:VIRTUAL_ENV) { $env:VIRTUAL_ENV } else { Join-Path $root '.venv' }
    $Venv = Join-Path $venvRoot 'Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $Venv -PathType Leaf)) {
    Fail 'Build Python not found. Specify -Venv with the path to Scripts\python.exe.' 1
}
$Venv = (Resolve-Path -LiteralPath $Venv).ProviderPath
$venvRoot = Split-Path -Parent (Split-Path -Parent $Venv)
if (-not (Test-Path -LiteralPath (Join-Path $venvRoot 'pyvenv.cfg') -PathType Leaf)) {
    Fail 'Specify a virtual environment interpreter with -Venv.' 1
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { Fail 'vswhere.exe not found (install VS 2022 Build Tools)' 1 }
$vsInstall = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vsInstall) { Fail 'Visual Studio 2022 Build Tools not found' 1 }
$devCmd = Join-Path $vsInstall 'Common7\Tools\VsDevCmd.bat'
Say "VS=$vsInstall python=$Venv arch=$Architectures build=$BuildDir"

# VsDevCmd.bat prints a harmless vswhere notice on stderr, which PowerShell would turn
# into a terminating error record when the streams are merged.
Say 'importing the VS developer environment'
$ErrorActionPreference = 'Continue'
$environment = cmd /c ('"' + $devCmd + '" -arch=x64 -host_arch=x64 && set') 2>&1
$ErrorActionPreference = 'Stop'
foreach ($line in $environment) {
    $text = ('' + $line)
    if ($text -match '^([^=]+)=(.*)$') { Set-Item -LiteralPath ('env:' + $matches[1]) -Value $matches[2] }
}
$env:CMAKE_GENERATOR = 'Ninja'
$env:CMAKE_BUILD_PARALLEL_LEVEL = '4'
$env:PATH = (Split-Path -Parent $Venv) + ';' + $env:PATH
$cmake = Get-Command cmake.exe -ErrorAction SilentlyContinue
if (-not $cmake) { Fail 'cmake not found after importing the VS environment' 1 }
Say ('cmake: ' + ((& cmake.exe --version | Select-Object -First 1)))

# Concatenations inside an array literal must be parenthesized: a comma binds more
# tightly than + in PowerShell, which would split one argument into two.
Add-Content -LiteralPath $log -Value ('---- pip install ' + $Architectures)
$previous = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
(& $Venv -m pip install . --force-reinstall --no-deps --no-build-isolation `
    ('-Cbuild-dir=' + $BuildDir) `
    '-Ccmake.define.SHIFTER_BUILD_CUDA=ON' `
    ('-Ccmake.define.CMAKE_CUDA_ARCHITECTURES=' + $Architectures) 2>&1 |
    ForEach-Object { Add-Content -LiteralPath $log -Value ($_ | Out-String).TrimEnd() })
$code = $LASTEXITCODE
$ErrorActionPreference = $previous
if ($code -ne 0) { Get-Content $log -Tail 25 | ForEach-Object { Write-Host $_ }; Fail 'pip install' $code }
Say 'installed. Verifying the template fix inside site-packages'
$target = Join-Path (Split-Path -Parent (Split-Path -Parent $Venv)) 'Lib\site-packages\shifter\processing\templates.py'
if (-not (Test-Path $target)) { Fail "missing installed file: $target" 1 }
$hits = Select-String -LiteralPath $target -Pattern 'tool_calls'
if (-not $hits) { Fail "the installed templates.py has no tool_calls fix: $target" 1 }
Say "patched copy: $target"
Say ('sha256 source   : ' + (Get-FileHash (Join-Path $root 'components\shifter-runtime\src\shifter\processing\templates.py')).Hash)
Say ('sha256 installed: ' + (Get-FileHash $target).Hash)
Say ('log ' + $log)
