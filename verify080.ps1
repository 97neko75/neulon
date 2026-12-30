param([string]$Root, [string]$Temp)
$ErrorActionPreference = "Stop"
$train = Join-Path $Root "neulon-train.exe"
$cli = Join-Path $Root "neulon-cli.exe"
function Run-080([string]$Exe, [string[]]$ToolArgs) {
    $result = & $Exe @ToolArgs
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with $LASTEXITCODE" }
    return $result
}
$oldBackend = $env:NEULON_BACKEND
try {
    $env:NEULON_BACKEND = "cpu"
    $data = Join-Path $Temp "train080.jsonl"
    $full = Join-Path $Temp "full080"
    $split = Join-Path $Temp "split080"
    $lines = for ($i=0; $i -lt 12; $i++) {
        $row = @{source="test-$i"; license="test"; messages=@(
            @{role="user";content="Question $i"},
            @{role="assistant";content="Answer $i"})}
        $row | ConvertTo-Json -Depth 6 -Compress
    }
    [IO.File]::WriteAllText($data, (($lines -join "`n") + "`n"), [Text.UTF8Encoding]::new($false))
    $opts = @("--profile","micro","--epochs","1","--context","32","--batch","2",
              "--accum","2","--checkpoint-steps","2")
    Run-080 $train (@("sft080",$data,$full) + $opts) | Out-Host
    Run-080 $train (@("sft080",$data,$split) + $opts + @("--stop-after-steps","1")) | Out-Host
    Run-080 $train @("resume080",$data,$split) | Out-Host
    $a = [IO.File]::ReadAllText((Join-Path $full "CURRENT"))
    $b = [IO.File]::ReadAllText((Join-Path $split "CURRENT"))
    $ha = (Get-FileHash (Join-Path $full "slot$a/base/model.bin") -Algorithm SHA256).Hash
    $hb = (Get-FileHash (Join-Path $split "slot$b/base/model.bin") -Algorithm SHA256).Hash
    if ($ha -ne $hb) { throw "080 resume differs from continuous training" }
    Run-080 $cli @("info50",$split) | Out-Host
    Write-Host "0.8 training checks passed."
} finally {
    $env:NEULON_BACKEND = $oldBackend
}
