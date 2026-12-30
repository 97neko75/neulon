param([switch]$Vulkan)
# Run from an extracted Windows x64 portable directory.
$ErrorActionPreference = "Stop"
$oldBackend = $env:NEULON_BACKEND
$oldAttention = $env:NEULON_CPU_ATTENTION
$oldMatvec = $env:NEULON_VK_MATVEC
$oldSampler = $env:NEULON_SAMPLER
$oldChunk = $env:NEULON_VK_PREFILL_CHUNK
$oldSync = $env:NEULON_VK_SYNC
$oldReuse = $env:NEULON_KV_REUSE
$oldResident = $env:NEULON_VK_RESIDENT
$env:NEULON_BACKEND = "cpu"
$root = $PSScriptRoot
$cli = Join-Path $root "neulon-cli.exe"
$train = Join-Path $root "neulon-train.exe"
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("neulon-check-" + [Guid]::NewGuid().ToString("N"))
$server = $null
$failed = $false
function Invoke-NeulonTool {
    param([string]$Exe, [string[]]$ToolArgs)
    $output = & $Exe @ToolArgs
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
    return $output
}
function Assert-FileMagic {
    param([string]$File, [string]$Magic)
    $bytes = [IO.File]::ReadAllBytes($File)
    $actual = [BitConverter]::ToString($bytes, 0, [Math]::Min(8, $bytes.Length))
    if (-not $actual.StartsWith($Magic)) { throw "Unexpected file signature: $File" }
}
try {
    foreach ($name in @("neulon.exe","neulon-cli.exe","neulon-train.exe","neulon-server.exe","neulon.dll")) {
        if (-not (Test-Path -LiteralPath (Join-Path $root $name) -PathType Leaf)) { throw "Missing $name" }
    }
    New-Item -ItemType Directory -Path $tmp | Out-Null
    Push-Location $root
    try {
        Write-Host "[1/5] Version and gradients"
        $version = Invoke-NeulonTool $cli @("--version")
        if ($version -ne "0.8.4-alpha") { throw "Unexpected version: $version" }
        $scaleText = & .\neulon-cli.exe scale-info s100m
        if ($LASTEXITCODE -ne 0) { throw "Scale query failed" }
        $scale = ($scaleText -join "`n") | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $scale.params -ne 100167175) { throw "Scale profile validation failed" }
        Invoke-NeulonTool $cli @("selftest") | Out-Host
        Invoke-NeulonTool (Join-Path $root "neulon-prefill-check.exe") @() | Out-Host
        Invoke-NeulonTool (Join-Path $root "neulon-sampler-check.exe") @() | Out-Host
        Invoke-NeulonTool (Join-Path $root "neulon-context-check.exe") @((Join-Path $root "demo50/model-example")) | Out-Host
        Invoke-NeulonTool (Join-Path $root "neulon-service-sdk-check.exe") @((Join-Path $root "demo50/model-example")) | Out-Host
        Write-Host "[2/5] Model loading and validation"
        Invoke-NeulonTool $cli @("model-info") | Out-Host
        Invoke-NeulonTool $cli @("info50","demo50/model-example") | Out-Host
        Write-Host "[3/6] PNG and WAV output"
        $image = Join-Path $tmp "image.png"
        $audio = Join-Path $tmp "audio.wav"
        Invoke-NeulonTool $cli @("render50","demo50/model-example","image","生成红色横条",$image) | Out-Host
        Invoke-NeulonTool $cli @("render50","demo50/model-example","audio","生成先低后高的声音",$audio,"--max-tokens","2") | Out-Host
        Assert-FileMagic $image "89-50-4E-47-0D-0A-1A-0A"
        Assert-FileMagic $audio "52-49-46-46"
        $wave = [IO.File]::ReadAllBytes($audio)
        if ($wave.Length -lt 12 -or [Text.Encoding]::ASCII.GetString($wave,8,4) -ne "WAVE") { throw "Invalid WAV" }
        & (Join-Path $root "verify075.ps1") -Root $root -Temp $tmp
        & (Join-Path $root "verify076.ps1") -Root $root -Temp $tmp
        & (Join-Path $root "verify080.ps1") -Root $root -Temp $tmp
        Write-Host "[4/6] Multimodal 050 training and recovery"
        $model50 = Join-Path $tmp "模型"
        $train50 = Join-Path $root "demo50/samples/train.jsonl"
        $valid50 = Join-Path $root "demo50/samples/valid.jsonl"
        Invoke-NeulonTool $train @("train50",$train50,$model50,"--epochs","2","--tiles","2","--limit-epochs","1","--validation",$valid50) | Out-Host
        Invoke-NeulonTool $train @("resume50",$train50,$model50,"--validation",$valid50) | Out-Host
        Invoke-NeulonTool $train @("eval50",$valid50,$model50) | Out-Host
        Invoke-NeulonTool $cli @("info50",$model50) | Out-Host
        Invoke-NeulonTool $cli @("predict50",$model50,"transcribe",(Join-Path $root "demo50/samples/valid-0.wav")) | Out-Host
        $messages = Join-Path $tmp "messages.json"
        [IO.File]::WriteAllText($messages, '[{"role":"user","content":"hello"}]', [Text.UTF8Encoding]::new($false))
        Invoke-NeulonTool $cli @("chat50",$model50,$messages,"--max-tokens","2") | Out-Host
        $bench = Invoke-NeulonTool $cli @("bench50",$model50,"hello","--max-tokens","2","--warmup","0","--iterations","1")
        if (($bench | ConvertFrom-Json).mean_seconds -le 0) { throw "Chat benchmark failed" }
        Write-Host "[5/6] Local HTTP API"
        $listener = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0)
        $listener.Start()
        $port = $listener.LocalEndpoint.Port
        $listener.Stop()
        $env:NEULON_KV_REUSE = "1"
        $server = Start-Process -FilePath (Join-Path $root "neulon-server.exe") -ArgumentList @("--port",$port,"--workers","1","--kv-idle-ms","100","--model50",("`"" + $model50 + "`"")) -WorkingDirectory $root -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $tmp "server.out") -RedirectStandardError (Join-Path $tmp "server.err")
        $ready = $false
        $uri = "http://127.0.0.1:$port"
        for ($i = 0; $i -lt 50; $i++) {
            if ($server.HasExited) { break }
            try {
                $model = Invoke-RestMethod -Uri "$uri/v5/model" -TimeoutSec 2
                $ready = $true
                break
            } catch { Start-Sleep -Milliseconds 200 }
        }
        if (-not $ready) { throw "Server did not start. See $tmp" }
        if ($model.format -ne "NEULM050") { throw "Unexpected server model" }
        $info50 = Invoke-RestMethod -Uri "$uri/v5/model" -TimeoutSec 10
        if ($info50.format -ne "NEULM050") { throw "Invalid v5 model" }
        $chatBody = @{messages=@(@{role="user";content="你好"});max_tokens=2} | ConvertTo-Json -Depth 5 -Compress
        $null = Invoke-RestMethod -Uri "$uri/v5/chat" -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($chatBody)) -TimeoutSec 60
        Start-Sleep -Milliseconds 500
        $idleStats = Invoke-RestMethod -Uri "$uri/stats" -TimeoutSec 10
        if ($idleStats.kv_evictions -lt 1 -or $idleStats.kv_released_bytes -lt 1) { throw "Idle KV eviction failed" }
        $env:NEULON_CPU_ATTENTION = "reference"
        $oldAttentionResult = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0) { throw "Reference attention failed" }
        $env:NEULON_CPU_ATTENTION = "auto"
        $newAttentionResult = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0 -or ($oldAttentionResult | ConvertFrom-Json).text -ne ($newAttentionResult | ConvertFrom-Json).text) { throw "Attention parity failed" }
        $env:NEULON_SAMPLER = "reference"
        $reference = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0) { throw "Reference sampler failed" }
        $env:NEULON_SAMPLER = "fast"
        $fast = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0) { throw "Fast sampler failed" }
        if (($reference | ConvertFrom-Json).text -ne ($fast | ConvertFrom-Json).text) { throw "Sampler parity failed" }
        $perfResult = Invoke-NeulonTool $cli @("perf50",$model50,"hello","--max-tokens","2","--warmup","0","--iterations","1")
        if (($perfResult | ConvertFrom-Json).profile.cpu.runs -ne 1) { throw "Performance profile failed" }
        if ($Vulkan) {
            $env:NEULON_BACKEND = "vulkan"
            Write-Host "[6/6] Vulkan parity"
            Invoke-NeulonTool $cli @("vk-info") | Out-Host
            Invoke-NeulonTool $cli @("vk-check") | Out-Host
            Invoke-NeulonTool (Join-Path $root "neulon-vulkan-resident-check.exe") @() | Out-Host
            Invoke-NeulonTool (Join-Path $root "neulon-matvec-check.exe") @() | Out-Host
            Invoke-NeulonTool $cli @("vk-bench","256","5") | Out-Host
            $env:NEULON_VK_PREFILL_CHUNK = "32"
            $env:NEULON_VK_SYNC = "range"
            $env:NEULON_KV_REUSE = "1"
            $env:NEULON_VK_RESIDENT = "1"
            $vkStats = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 2
            if ($LASTEXITCODE -ne 0) { throw "Vulkan inference failed" }
            $env:NEULON_VK_MATVEC = "legacy"
            $legacyResult = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 2
            if ($LASTEXITCODE -ne 0) { throw "Legacy matvec failed" }
            $env:NEULON_VK_MATVEC = "fused"
            $vkStats = & .\neulon-cli.exe infer-stats50 $model50 "你好" --max-tokens 2
            if ($LASTEXITCODE -ne 0 -or ($legacyResult | ConvertFrom-Json).text -ne ($vkStats | ConvertFrom-Json).text) { throw "Matvec parity failed" }
            $vkCache = ($vkStats | ConvertFrom-Json).cache
            if ($vkCache.last_backend -ne "vulkan" -or $vkCache.gpu.submissions -lt 1) { throw "Vulkan statistics missing" }
        }
        Write-Host "Automated checks passed"
        Write-Host "Open neulon.exe separately to verify the GUI and file dialogs."
    } finally { Pop-Location }
} catch {
    $failed = $true
    Write-Host ("Check failed: " + $_.Exception.Message) -ForegroundColor Red
    $err = Join-Path $tmp "server.err"
    if (Test-Path -LiteralPath $err) { Get-Content -LiteralPath $err | Out-Host }
} finally {
    if ($null -ne $server) {
        try { if (-not $server.HasExited) { $server.Kill(); $server.WaitForExit() } } catch {}
        $server.Dispose()
    }
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}
$env:NEULON_BACKEND = $oldBackend
    $env:NEULON_CPU_ATTENTION = $oldAttention
    $env:NEULON_VK_MATVEC = $oldMatvec
    $env:NEULON_SAMPLER = $oldSampler
    $env:NEULON_VK_PREFILL_CHUNK = $oldChunk
    $env:NEULON_VK_SYNC = $oldSync
    $env:NEULON_KV_REUSE = $oldReuse
    $env:NEULON_VK_RESIDENT = $oldResident
if ($failed) { exit 1 }
exit 0
