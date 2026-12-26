param([switch]$Vulkan)
$ErrorActionPreference = "Stop"
$oldBackend = $env:NEULON_BACKEND
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("neulon-059-" + [Guid]::NewGuid().ToString("N"))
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
        if ($LASTEXITCODE -ne 0 -or $version -ne "0.6.5-alpha") { throw "Unexpected version $version" }
        $scaleText = & .\neulon-cli.exe scale-info s100m
        if ($LASTEXITCODE -ne 0) { throw "Scale query failed" }
        $scale = ($scaleText -join "`n") | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0 -or $scale.params -ne 100167175) { throw "Scale profile validation failed" }
        Invoke-Tool ".\neulon-cli.exe" @("selftest")
        New-Item -ItemType Directory -Path $tmp | Out-Null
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
        if ($Vulkan) {
            $env:NEULON_BACKEND = "vulkan"
            Invoke-Tool ".\neulon-cli.exe" @("vk-info")
            Invoke-Tool ".\neulon-cli.exe" @("vk-check")
            Invoke-Tool ".\neulon-cli.exe" @("vk-bench","256","5")
        }
        Write-Host "Checks passed. Open neulon.exe to check the GUI."
    } finally { Pop-Location }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
} finally {
    $env:NEULON_BACKEND = $oldBackend
    if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}
exit 0
