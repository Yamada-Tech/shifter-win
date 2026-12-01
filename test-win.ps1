<#
.SYNOPSIS
  Manual smoke test for the native Windows build of Shifter (run by hand on the server PC).

.DESCRIPTION
  Step 1  python import checks only (no GPU work): import shifter, then import shifter._cuda.
  Step 2  nvidia-smi: show free VRAM.
  Step 3  start `shifter serve hif1000/Qwen3.8-27B-SQ2-GGUF`, wait until /health answers,
          send one POST to /v1/chat/completions, print the reply, then stop the server.

  Every step prints the raw error text and stops on failure.
  GPU work happens only in step 3, and only when this script is started with -Serve.

.PARAMETER Serve
  Required to run step 3. Without it only steps 1 and 2 run (no GPU, no download).

.PARAMETER Model
  Hugging Face repository ID or local GGUF path. Default: hif1000/Qwen3.8-27B-SQ2-GGUF

.PARAMETER Port
  Server port. Default: 8000

.PARAMETER ReadyTimeoutSeconds
  How long to wait for /health. Default: 900 (first launch also downloads the GGUF).

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File test-win.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File test-win.ps1 -Serve
#>
param(
    [switch]$Serve,
    [string]$Model = 'hif1000/Qwen3.8-27B-SQ2-GGUF',
    [int]$Port = 8000,
    [int]$ReadyTimeoutSeconds = 900,
    [string]$PythonPath = 'C:\Users\owner\shifter-venv\Scripts\python.exe'
)

$ErrorActionPreference = 'Stop'
$Python = $PythonPath
$ShifterExe = Join-Path (Split-Path $Python) 'shifter.exe'
$ServerLog = Join-Path (Get-Location) 'test-win.serve.log'

function Write-Step([string]$title) {
    Write-Host ''
    Write-Host ('===== ' + $title + ' =====') -ForegroundColor Cyan
}

function Fail([string]$what, $nativeExit) {
    Write-Host ''
    Write-Host ('FAILED: ' + $what) -ForegroundColor Red
    if ($null -ne $nativeExit) { Write-Host ('exit code: ' + $nativeExit) -ForegroundColor Red }
    exit 1
}

# ---------------------------------------------------------------- step 1
Write-Step 'step 1: python import (no GPU)'

& $Python -c "import shifter; print('shifter', shifter.__version__)"
if ($LASTEXITCODE -ne 0) { Fail 'import shifter' $LASTEXITCODE }

# Importing the extension also proves that _cuda.cp310-win_amd64.pyd and its
# import library chain (core / cpu / ops / pquant_e0) resolve at runtime.
& $Python -c "from shifter import _cuda; print('shifter._cuda ok:', _cuda.__file__)"
if ($LASTEXITCODE -ne 0) { Fail 'import shifter._cuda' $LASTEXITCODE }

& $Python -c "import shifter_quant; print('shifter_quant', shifter_quant.__version__)"
if ($LASTEXITCODE -ne 0) { Fail 'import shifter_quant' $LASTEXITCODE }

Write-Host 'step 1 passed.'

# ---------------------------------------------------------------- step 2
Write-Step 'step 2: free VRAM (nvidia-smi)'

$nvidiaSmi = Join-Path $env:ProgramFiles 'NVIDIA Corporation\NVSMI\nvidia-smi.exe'
if (-not (Test-Path $nvidiaSmi)) { $nvidiaSmi = 'nvidia-smi' }

& $nvidiaSmi --query-gpu=name,memory.total,memory.free,memory.used --format=csv
if ($LASTEXITCODE -ne 0) { Fail 'nvidia-smi' $LASTEXITCODE }
Write-Host 'step 2 passed.'

if (-not $Serve) {
    Write-Host ''
    Write-Host 'step 3 skipped: rerun with -Serve to start the server (uses the GPU).' -ForegroundColor Yellow
    exit 0
}

# ---------------------------------------------------------------- step 3
Write-Step ('step 3: shifter serve ' + $Model)

Remove-Item -Force -ErrorAction SilentlyContinue $ServerLog

# The launcher prints progress to stdout/stderr; capture both into one log file.
if (-not (Test-Path $ShifterExe)) { Fail "shifter.exe not found: $ShifterExe (pip install . first)" 1 }
$server = Start-Process -FilePath $ShifterExe `
    -ArgumentList @('serve', $Model, '--port', "$Port", '--log-level', 'info') `
    -RedirectStandardOutput $ServerLog -RedirectStandardError "$ServerLog.err.txt" `
    -PassThru -NoNewWindow
if (-not $server) { Fail 'starting shifter serve' $null }

Write-Host ('server pid: ' + $server.Id + '  log: ' + $ServerLog)

function Stop-Server([string]$reason) {
    Write-Host ('stopping server (' + $reason + ')') -ForegroundColor Yellow
    # shifter may spawn children; kill the whole tree.
    & taskkill /PID $server.Id /T /F 2>&1 | ForEach-Object { Write-Host $_ }
}

try {
    $health = "http://127.0.0.1:$Port/health"
    $deadline = (Get-Date).AddSeconds($ReadyTimeoutSeconds)
    $ready = $false
    while ((Get-Date) -lt $deadline) {
        if ($server.HasExited) {
            Write-Host 'server exited early; log follows:' -ForegroundColor Red
            Get-Content -ErrorAction SilentlyContinue $ServerLog | ForEach-Object { Write-Host $_ }
            Get-Content -ErrorAction SilentlyContinue "$ServerLog.err.txt" | ForEach-Object { Write-Host $_ }
            Fail ('server exited with code ' + $server.ExitCode) $server.ExitCode
        }
        try {
            $response = Invoke-WebRequest -Uri $health -UseBasicParsing -TimeoutSec 5
            if ($response.StatusCode -eq 200) { $ready = $true; break }
        } catch {
            Start-Sleep -Seconds 5
        }
    }
    if (-not $ready) {
        Write-Host 'server not ready in time; last log lines:' -ForegroundColor Red
        Get-Content -ErrorAction SilentlyContinue $ServerLog -Tail 60 | ForEach-Object { Write-Host $_ }
        Get-Content -ErrorAction SilentlyContinue "$ServerLog.err.txt" -Tail 60 | ForEach-Object { Write-Host $_ }
        Fail "health check timeout after $ReadyTimeoutSeconds s" $null
    }
    Write-Host 'server is ready.'

    # curl is curl.exe on Windows 10+; -sS keeps errors visible. PowerShell 5.1
    # can strip double quotes from arguments handed to curl.exe, so the JSON body
    # goes through a UTF-8 (no BOM) file with --data-binary instead.
    $body = '{"model":"' + $Model + '","messages":[{"role":"user","content":"Say OK."}],"max_tokens":16,"temperature":0}'
    Write-Host 'curl request body:'
    Write-Host $body
    $bodyFile = Join-Path (Get-Location) 'test-win.request.json'
    [System.IO.File]::WriteAllText($bodyFile, $body, (New-Object System.Text.UTF8Encoding($false)))
    $requestStarted = Get-Date
    $raw = & curl.exe -sS -X POST "http://127.0.0.1:$Port/v1/chat/completions" `
        -H 'Content-Type: application/json' --data-binary "@$bodyFile" -w "`n%{http_code}"
    $curlExit = $LASTEXITCODE
    $elapsedSeconds = ((Get-Date) - $requestStarted).TotalSeconds
    Remove-Item -Force -ErrorAction SilentlyContinue $bodyFile
    Write-Host ''
    if ($curlExit -ne 0) { Fail 'curl /v1/chat/completions' $curlExit }
    # -w appends the status code as the final line; everything above is the body.
    $lines = @($raw) -split "`r?`n"
    if ($lines.Count -lt 2) { Fail 'curl returned no HTTP status line' 1 }
    $httpCode = ($lines[-1]).Trim()
    $payload = (($lines[0..($lines.Count - 2)]) -join "`n")
    Write-Host ('HTTP status: ' + $httpCode + '  elapsed: ' + ('{0:F1}' -f $elapsedSeconds) + ' s')
    if ($httpCode -ne '200') {
        Write-Host 'response body:'
        Write-Host $payload
        Fail "chat completion returned HTTP $httpCode" 1
    }
    if ($payload -notmatch '"choices"') {
        Write-Host 'response body:'
        Write-Host $payload
        Fail 'chat completion response has no "choices" (treated as failure)' 1
    }
    Write-Host 'step 3 request succeeded; response follows.'
    Write-Host $payload
    try {
        $json = $payload | ConvertFrom-Json
        $choice = $json.choices[0]
        Write-Host ''
        Write-Host ('choices[0].message.content: ' + $choice.message.content)
        if ($json.usage) {
            Write-Host ('usage: prompt_tokens=' + $json.usage.prompt_tokens +
                ' completion_tokens=' + $json.usage.completion_tokens +
                ' total_tokens=' + $json.usage.total_tokens)
            if ($json.usage.completion_tokens -gt 0) {
                Write-Host ('completion tok/s (client-side, first request incl. warmup): ' +
                    ('{0:F1}' -f ($json.usage.completion_tokens / $elapsedSeconds)))
            }
        }
    } catch {
        Write-Host ('(response was not valid JSON: ' + $_.Exception.Message + ')') -ForegroundColor Yellow
    }
    # The server reports measured rates in its own log; show them if present.
    $rates = @()
    foreach ($file in @($ServerLog, "$ServerLog.err.txt")) {
        $rates += @(Get-Content -ErrorAction SilentlyContinue $file | Select-String -SimpleMatch 'tok/s')
    }
    if ($rates.Count) {
        Write-Host ''
        Write-Host 'server reported rates:'
        $rates | ForEach-Object { Write-Host ('  ' + $_.Line.Trim()) }
    }
    Write-Host 'step 3 passed.'
} finally {
    Stop-Server 'cleanup'
    Remove-Item -Force -ErrorAction SilentlyContinue "$ServerLog.err.txt"
}
