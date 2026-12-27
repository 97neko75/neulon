param([string]$Root, [string]$Temp)
$ErrorActionPreference = "Stop"
$cli = Join-Path $Root "neulon-cli.exe"
$train = Join-Path $Root "neulon-train.exe"
$model = Join-Path $Root "demo075/chat"
$oldProfile = $env:NEULON_MEMORY_PROFILE
$oldKv = $env:NEULON_KV_FORMAT
$oldBackend = $env:NEULON_BACKEND
function Run-076([string]$Exe, [string[]]$ToolArgs) {
    $output = & $Exe @ToolArgs
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with $LASTEXITCODE" }
    return $output
}
try {
    $env:NEULON_BACKEND = "cpu"
    $env:NEULON_MEMORY_PROFILE = "balanced"
    $env:NEULON_KV_FORMAT = "f32"
    $packed = Join-Path $Temp "chat-q8.nlq"
    Run-076 $cli @("pack076",$model,$packed,"q8") | Out-Host
    $info = (Run-076 $cli @("info50",$packed)) | ConvertFrom-Json
    if ($info.inference_mode -ne "q8") { throw "Invalid packed mode" }
    $comparison = (Run-076 $cli @("compare076",$model,$packed,"hello","4")) | ConvertFrom-Json
    if ($comparison.mean_cosine -lt 0.99) { throw "Q8 comparison failed" }
    $env:NEULON_MEMORY_PROFILE = "low"
    $env:NEULON_KV_FORMAT = "f16"
    $comparison = (Run-076 $cli @("compare076",$model,$packed,"hello","4")) | ConvertFrom-Json
    if ($comparison.kv_format -ne "f16") { throw "FP16 KV failed" }
    $grown = Join-Path $Temp "grown"
    Run-076 $train @("grow076",$model,$grown,"--layers","3") | Out-Host
    $gi = (Run-076 $cli @("info50",$grown)) | ConvertFrom-Json
    if ($gi.layers -ne 3 -or $gi.params -le $info.params) { throw "Growth failed" }
    Run-076 $cli @("plan076","s100m","1197","512","q4","f16") | Out-Host
    Write-Host "0.7.6-0.7.12 checks passed."
} finally {
    $env:NEULON_MEMORY_PROFILE = $oldProfile
    $env:NEULON_KV_FORMAT = $oldKv
    $env:NEULON_BACKEND = $oldBackend
}
