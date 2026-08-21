param(
    [Parameter(Mandatory = $true)]
    [string]$Submission,
    [Parameter(Mandatory = $true)]
    [string]$Orders,
    [string]$Output = "reports/score.json",
    [string]$StoreOutput = "reports/store_scores.csv",
    [switch]$AllowKeyMismatch
)

$ErrorActionPreference = "Stop"
$scorer = Join-Path $PSScriptRoot "..\submission_scorer.exe"

if (-not (Test-Path -LiteralPath $scorer)) {
    throw "找不到评分器: $scorer"
}
if (-not (Test-Path -LiteralPath $Submission)) {
    throw "找不到提交文件: $Submission"
}
if (-not (Test-Path -LiteralPath $Orders)) {
    throw "找不到 11-12 月订单真值: $Orders"
}

$outputParent = Split-Path -Parent $Output
$storeParent = Split-Path -Parent $StoreOutput
if ($outputParent) { New-Item -ItemType Directory -Force -Path $outputParent | Out-Null }
if ($storeParent) { New-Item -ItemType Directory -Force -Path $storeParent | Out-Null }

$args = @(
    "--submission", $Submission,
    "--orders", $Orders,
    "--output", $Output,
    "--store-output", $StoreOutput
)
if ($AllowKeyMismatch) { $args += "--allow-key-mismatch" }

& $scorer @args
if ($LASTEXITCODE -ne 0) {
    throw "评分器退出码: $LASTEXITCODE"
}
