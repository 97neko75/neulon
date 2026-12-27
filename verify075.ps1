param([Parameter(Mandatory=$true)][string]$Root,
      [Parameter(Mandatory=$true)][string]$Temp)
$ErrorActionPreference = "Stop"
function Invoke-Tool075 {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "$Exe failed with exit code $LASTEXITCODE" }
}
$train = Join-Path $Root "neulon-train.exe"
$cli = Join-Path $Root "neulon-cli.exe"
$examples = Join-Path $Root "examples/language075"
$pre = Join-Path $Temp "pre075"
$chat = Join-Path $Temp "chat075"
$data = Join-Path $examples "train-sft.jsonl"
$valid = Join-Path $examples "valid-sft.jsonl"
Invoke-Tool075 $train @("pretrain075",(Join-Path $examples "pretrain.jsonl"),$pre,"--profile","micro","--epochs","1","--context","32")
Invoke-Tool075 $train @("sft075",$data,$chat,"--init",$pre,"--epochs","2","--context","32","--limit-epochs","1","--validation",$valid)
Invoke-Tool075 $train @("resume075",$data,$chat,"--validation",$valid)
Invoke-Tool075 $train @("eval-sft075",$valid,$chat,"--context","32")
Invoke-Tool075 $cli @("chat075",$chat,(Join-Path $examples "messages.json"),"--max-tokens","4","--stream","1")
