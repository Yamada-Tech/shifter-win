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

.PARAMETER Prompt
  Prompt for the single request of step 3. Default: Say OK.

.PARAMETER MaxTokens
  max_tokens for the single request of step 3. Default: 16

.PARAMETER Quality
  With -Serve: ask three fixed questions (max_tokens=128, temperature=0) and print every
  reply in full.

.PARAMETER Bench
  With -Serve: send the same prompt three times with max_tokens=256, printing each elapsed
  time and the generation rate derived from usage. The first run is a warmup and is left
  out of the average.

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File test-win.ps1
  powershell -NoProfile -ExecutionPolicy Bypass -File test-win.ps1 -Serve
  powershell -NoProfile -ExecutionPolicy Bypass -File test-win.ps1 -Serve -Quality
  powershell -NoProfile -ExecutionPolicy Bypass -File test-win.ps1 -Serve -Bench
#>
param(
    [switch]$Serve,
    [switch]$Quality,
    [switch]$Bench,
    [string]$Model = 'hif1000/Qwen3.8-27B-SQ2-GGUF',
    [int]$Port = 8000,
    [int]$ReadyTimeoutSeconds = 900,
    [string]$PythonPath = '',
    [string]$Prompt = 'Say OK.',
    [int]$MaxTokens = 16
)

$ErrorActionPreference = 'Stop'
# Default to the bundled interpreter of an unpacked release folder, then detect Python 3.11.
if (-not $PythonPath) {
    $here = Split-Path -Parent $MyInvocation.MyCommand.Path
    $bundled = Join-Path $here 'python\python.exe'
    if (Test-Path $bundled) {
        $PythonPath = $bundled
    } else {
        # Detect Python 3.11 via py launcher.
        $py311 = & py -3.11 -c "import sys; print(sys.executable)" 2>$null
        if ($py311 -and (Test-Path $py311)) {
            $PythonPath = $py311
        } else {
            Write-Error 'Python 3.11 not found. Install it or provide -PythonPath parameter.'
            exit 1
        }
    }
}
$Python = $PythonPath
# In a venv shifter.exe sits next to python.exe; in an unpacked release it sits one
# level above the bundled python folder.
$ShifterExe = Join-Path (Split-Path -Parent $Python) 'shifter.exe'
if (-not (Test-Path $ShifterExe)) {
    $ShifterExe = Join-Path (Split-Path -Parent (Split-Path -Parent $Python)) 'shifter.exe'
}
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

    # curl is curl.exe on Windows 10+; -sS keeps errors visible. PowerShell 5.1 can
    # strip double quotes from arguments handed to curl.exe, so the JSON body goes
    # through a UTF-8 (no BOM) file with --data-binary, and the reply is read back from
    # a UTF-8 file so non-ASCII answers survive regardless of the console code page.
    $bodyFile = Join-Path (Get-Location) 'test-win.request.json'
    $replyFile = Join-Path (Get-Location) 'test-win.response.json'

    function ConvertTo-JsonLiteral([string]$text) {
        $escaped = $text.Replace('\', '\\').Replace('"', '\"')
        $escaped = $escaped.Replace("`r", '\r').Replace("`n", '\n').Replace("`t", '\t')
        return '"' + $escaped + '"'
    }

    function Send-Chat([string]$ask, [int]$tokens) {
        $body = '{"model":' + (ConvertTo-JsonLiteral $Model) +
            ',"messages":[{"role":"user","content":' + (ConvertTo-JsonLiteral $ask) +
            '}],"max_tokens":' + $tokens + ',"temperature":0}'
        [System.IO.File]::WriteAllText($bodyFile, $body, (New-Object System.Text.UTF8Encoding($false)))
        $started = Get-Date
        $status = & curl.exe -sS -X POST "http://127.0.0.1:$Port/v1/chat/completions" `
            -H 'Content-Type: application/json' --data-binary "@$bodyFile" `
            -o $replyFile -w '%{http_code}'
        $curlExit = $LASTEXITCODE
        $elapsed = ((Get-Date) - $started).TotalSeconds
        $payload = ''
        if (Test-Path $replyFile) {
            $payload = [System.IO.File]::ReadAllText($replyFile, [System.Text.Encoding]::UTF8)
            Remove-Item -Force -ErrorAction SilentlyContinue $replyFile
        }
        Remove-Item -Force -ErrorAction SilentlyContinue $bodyFile
        Write-Host ''
        if ($curlExit -ne 0) { Fail 'curl /v1/chat/completions' $curlExit }
        $code = ('' + $status).Trim()
        if ($code -ne '200') {
            Write-Host 'response body:'
            Write-Host $payload
            Fail "chat completion returned HTTP $code" 1
        }
        if ($payload -notmatch '"choices"') {
            Write-Host 'response body:'
            Write-Host $payload
            Fail 'chat completion response has no "choices" (treated as failure)' 1
        }
        $parsed = $null
        try { $parsed = $payload | ConvertFrom-Json }
        catch { Fail ('response was not valid JSON: ' + $_.Exception.Message) 1 }
        return [pscustomobject]@{
            elapsed          = $elapsed
            finishReason     = [string]$parsed.choices[0].finish_reason
            content          = [string]$parsed.choices[0].message.content
            promptTokens     = [int]$parsed.usage.prompt_tokens
            completionTokens = [int]$parsed.usage.completion_tokens
            totalTokens      = [int]$parsed.usage.total_tokens
        }
    }

    function Write-Answer($answer) {
        Write-Host ('HTTP status: 200  elapsed: ' + ('{0:F1}' -f $answer.elapsed) +
            ' s  finish_reason: ' + $answer.finishReason)
        Write-Host ('usage: prompt_tokens=' + $answer.promptTokens +
            ' completion_tokens=' + $answer.completionTokens +
            ' total_tokens=' + $answer.totalTokens)
        if ($answer.completionTokens -gt 0) {
            Write-Host ('generation rate from usage: ' +
                ('{0:F1}' -f ($answer.completionTokens / $answer.elapsed)) + ' tok/s')
        }
        Write-Host 'choices[0].message.content (full):'
        Write-Host $answer.content
    }

    # Built from code points so this file stays ASCII-only: PowerShell 5.1 decodes a
    # .ps1 without a BOM in the ANSI code page, which would corrupt literal Japanese.
    # "Where is the capital of Japan? Answer in one sentence."
    $japaneseQuestion = -join @(
        [char]0x65E5, [char]0x672C, [char]0x306E, [char]0x9996, [char]0x90FD, [char]0x306F,
        [char]0x3069, [char]0x3053, [char]0x3067, [char]0x3059, [char]0x304B, [char]0x3F,
        [char]0x4E00, [char]0x6587, [char]0x3067, [char]0x7B54, [char]0x3048, [char]0x3066,
        [char]0x304F, [char]0x3060, [char]0x3051, [char]0x3066, [char]0x3002
    )

    Write-Host ('single request: max_tokens=' + $MaxTokens + '  temperature=0')
    Write-Host ('prompt: ' + $Prompt)
    $answer = Send-Chat $Prompt $MaxTokens
    Write-Host 'step 3 request succeeded; response follows.'
    Write-Answer $answer

    if ($Quality) {
        Write-Step 'step 3q: quality questions (max_tokens=128, temperature=0)'
        $questions = @(
            'What is the capital of France?',
            'Write a Python function that returns the nth Fibonacci number.',
            $japaneseQuestion
        )
        foreach ($question in $questions) {
            Write-Host ''
            Write-Host ('--- question: ' + $question)
            $reply = Send-Chat $question 128
            Write-Answer $reply
        }
        Write-Host ''
        Write-Host 'step 3q passed.'
    }

    if ($Bench) {
        Write-Step 'step 3b: bench (same prompt 3x, max_tokens=256, temperature=0)'
        Write-Host ('prompt: ' + $Prompt)
        $samples = @()
        for ($run = 1; $run -le 3; $run++) {
            $reply = Send-Chat $Prompt 256
            $rate = if ($reply.completionTokens -gt 0) { $reply.completionTokens / $reply.elapsed } else { 0 }
            $note = if ($run -eq 1) { '   <- warmup, excluded from the average' } else { '' }
            Write-Host ('run ' + $run + ': elapsed ' + ('{0:F1}' -f $reply.elapsed) +
                ' s  completion_tokens=' + $reply.completionTokens +
                '  finish_reason=' + $reply.finishReason +
                '  ' + ('{0:F1}' -f $rate) + ' tok/s' + $note)
            if ($run -gt 1) {
                $samples += [pscustomobject]@{elapsed = $reply.elapsed; tokens = $reply.completionTokens}
            }
            if ($reply.completionTokens -lt 256) {
                Write-Host ('  note: stopped after ' + $reply.completionTokens +
                    ' tokens (< 256), so this sample is short; pass -Prompt with a request that' +
                    ' needs a longer answer to fill 256 tokens')
            }
        }
        $totalTokens = [double](($samples | Measure-Object -Property tokens -Sum).Sum)
        $totalSeconds = [double](($samples | Measure-Object -Property elapsed -Sum).Sum)
        Write-Host ('average over runs 2-3 (warmup excluded): ' +
            ('{0:F1}' -f ($totalTokens / $totalSeconds)) + ' tok/s from ' +
            ([int]$totalTokens) + ' tokens in ' + ('{0:F1}' -f $totalSeconds) + ' s')
        Write-Host 'step 3b passed.'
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
