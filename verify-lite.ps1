param([switch]$Vulkan)
$ErrorActionPreference = "Stop"
$oldBackend = $env:NEULON_BACKEND
$oldAttention = $env:NEULON_CPU_ATTENTION
$oldMatvec = $env:NEULON_VK_MATVEC
$oldSampler = $env:NEULON_SAMPLER
$oldChunk = $env:NEULON_VK_PREFILL_CHUNK
$oldSync = $env:NEULON_VK_SYNC
$oldReuse = $env:NEULON_KV_REUSE
$oldResident = $env:NEULON_VK_RESIDENT
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("neulon-072-" + [Guid]::NewGuid().ToString("N"))
function Invoke-Tool {
    param([string]$Exe, [string[]]$ToolArgs)
    & $Exe @ToolArgs | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}
try {
    $env:NEULON_BACKEND = "cpu"
    Push-Location $PSScriptRoot
    try {
        foreach ($name in @("neulon.exe","neulon-cli.exe","neulon-train.exe","neulon-server.exe","neulon.dll")) {
            if (-not (Test-Path -LiteralPath $name -PathType Leaf)) { throw "Missing $name" }
        }
        $version = & .\neulon-cli.exe --version
        if ($LASTEXITCODE -ne 0 -or $version -ne "0.8.4-alpha") { throw "Unexpected version $version" }
        $scaleText = & .\neulon-cli.exe scale-info s100m
        if ($LASTEXITCODE -ne 0) { throw "Scale query failed" }
        $scale = ($scaleText -join "`n") | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $scale.params -ne 100167175) { throw "Scale profile validation failed" }
        Invoke-Tool ".\neulon-cli.exe" @("selftest")
        New-Item -ItemType Directory -Path $tmp | Out-Null
        & (Join-Path $PSScriptRoot "verify075.ps1") -Root $PSScriptRoot -Temp $tmp
        & (Join-Path $PSScriptRoot "verify076.ps1") -Root $PSScriptRoot -Temp $tmp
        & (Join-Path $PSScriptRoot "verify080.ps1") -Root $PSScriptRoot -Temp $tmp
        $model = Join-Path $tmp "模型"
        $train = Join-Path $PSScriptRoot "demo50/samples/train.jsonl"
        $valid = Join-Path $PSScriptRoot "demo50/samples/valid.jsonl"
        Invoke-Tool ".\neulon-train.exe" @("train50",$train,$model,"--epochs","2","--tiles","2","--validation",$valid,"--limit-epochs","1")
        Invoke-Tool ".\neulon-train.exe" @("resume50",$train,$model,"--validation",$valid)
        Invoke-Tool ".\neulon-train.exe" @("eval50",$valid,$model)
        Invoke-Tool ".\neulon-cli.exe" @("info50",$model)
        Invoke-Tool ".\neulon-cli.exe" @("predict50",$model,"transcribe",(Join-Path $PSScriptRoot "demo50/samples/valid-0.wav"))
        $messages = Join-Path $tmp "messages.json"
        [IO.File]::WriteAllText($messages, '[{"role":"user","content":"hello"}]', [Text.UTF8Encoding]::new($false))
        Invoke-Tool ".\neulon-cli.exe" @("chat50",$model,$messages,"--max-tokens","2")
        $bench = & .\neulon-cli.exe bench50 $model "hello" --max-tokens 2 --warmup 0 --iterations 1
        if ($LASTEXITCODE -ne 0 -or ($bench | ConvertFrom-Json).mean_seconds -le 0) { throw "Chat benchmark failed" }
        $env:NEULON_CPU_ATTENTION = "reference"
        $oldAttentionResult = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0) { throw "Reference attention failed" }
        $env:NEULON_CPU_ATTENTION = "auto"
        $newAttentionResult = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0 -or ($oldAttentionResult | ConvertFrom-Json).text -ne ($newAttentionResult | ConvertFrom-Json).text) { throw "Attention parity failed" }
        $env:NEULON_SAMPLER = "reference"
        $reference = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0) { throw "Reference sampler failed" }
        $env:NEULON_SAMPLER = "fast"
        $fast = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 4
        if ($LASTEXITCODE -ne 0) { throw "Fast sampler failed" }
        if (($reference | ConvertFrom-Json).text -ne ($fast | ConvertFrom-Json).text) { throw "Sampler parity failed" }
        $perfResult = & .\neulon-cli.exe perf50 $model "hello" --max-tokens 2 --warmup 0 --iterations 1
        if ($LASTEXITCODE -ne 0 -or ($perfResult | ConvertFrom-Json).profile.cpu.runs -ne 1) { throw "Performance profile failed" }
        if ($Vulkan) {
            $env:NEULON_BACKEND = "vulkan"
            Invoke-Tool ".\neulon-cli.exe" @("vk-info")
            Invoke-Tool ".\neulon-cli.exe" @("vk-check")
            Invoke-Tool ".\neulon-cli.exe" @("vk-bench","256","5")
            $env:NEULON_VK_PREFILL_CHUNK = "32"
            $env:NEULON_VK_SYNC = "range"
            $env:NEULON_KV_REUSE = "1"
            $env:NEULON_VK_RESIDENT = "1"
            $vkStats = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 2
            if ($LASTEXITCODE -ne 0) { throw "Vulkan inference failed" }
            $env:NEULON_VK_MATVEC = "legacy"
            $legacyResult = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 2
            if ($LASTEXITCODE -ne 0) { throw "Legacy matvec failed" }
            $env:NEULON_VK_MATVEC = "fused"
            $vkStats = & .\neulon-cli.exe infer-stats50 $model "你好" --max-tokens 2
            if ($LASTEXITCODE -ne 0 -or ($legacyResult | ConvertFrom-Json).text -ne ($vkStats | ConvertFrom-Json).text) { throw "Matvec parity failed" }
            $vkCache = ($vkStats | ConvertFrom-Json).cache
            if ($vkCache.last_backend -ne "vulkan" -or $vkCache.gpu.submissions -lt 1) { throw "Vulkan statistics missing" }
        }
        Write-Host "Checks passed. Open neulon.exe to check the GUI."
    } finally { Pop-Location }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    $env:NEULON_BACKEND = $oldBackend
    $env:NEULON_CPU_ATTENTION = $oldAttention
    $env:NEULON_VK_MATVEC = $oldMatvec
    $env:NEULON_SAMPLER = $oldSampler
    $env:NEULON_VK_PREFILL_CHUNK = $oldChunk
    $env:NEULON_VK_SYNC = $oldSync
    $env:NEULON_KV_REUSE = $oldReuse
    $env:NEULON_VK_RESIDENT = $oldResident
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}
exit 0
