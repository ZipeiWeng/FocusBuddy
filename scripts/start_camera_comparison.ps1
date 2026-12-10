param(
    [switch]$UseCloudAI,
    [string]$OutputDirectory = "",
    [ValidateSet("Standard", "Vision", "Strong")]
    [string]$ModelProfile = "Standard"
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $projectRoot
if (-not $UseCloudAI) {
    throw "This experiment sends complete camera frames to OpenAI and saves local test media. Re-run with -UseCloudAI to opt in."
}

# Reuse the existing credential only in this child process. Never echo it,
# interpolate it into command arguments, or write it into the experiment files.
$apiKey = [Environment]::GetEnvironmentVariable("OPENAI_API_KEY", "Process")
if ([string]::IsNullOrWhiteSpace($apiKey)) {
    $apiKey = [Environment]::GetEnvironmentVariable("OPENAI_API_KEY", "User")
}
if ([string]::IsNullOrWhiteSpace($apiKey)) {
    throw "OPENAI_API_KEY is not configured; no experiment or API request was started."
}
$env:OPENAI_API_KEY = $apiKey
$apiKey = $null
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"

if ([string]::IsNullOrWhiteSpace($OutputDirectory)) {
    $stamp = [DateTime]::UtcNow.ToString("yyyyMMddTHHmmssZ")
    $runName = "comparison_" + $stamp + "_" + [Guid]::NewGuid().ToString("N").Substring(0, 10)
    $OutputDirectory = Join-Path $projectRoot ("data\Camera\cameraActivityDataCollection\verification\comparison_runs\" + $runName)
}
if (Test-Path -LiteralPath $OutputDirectory) {
    throw "Choose a new experiment directory; existing data will not be overwritten."
}
[void][IO.Directory]::CreateDirectory($OutputDirectory)
[IO.File]::WriteAllText((Join-Path $OutputDirectory ".gitignore"), "*`n")
$runLog = Join-Path $OutputDirectory "runtime.log"
$modelName = "gpt-5.4"
$inputPrice = "2.5"
$outputPrice = "15"
$costCap = "1"
$requestCap = "0.12"
$outputTokens = "2048"
$timeoutSeconds = "20"
$reasoningEffort = ""
if ($ModelProfile -eq "Vision") {
    $modelName = "gpt-6.1-terra"
    $inputPrice = "1"
    $outputPrice = "5"
    $outputTokens = "16384"
    $timeoutSeconds = "120"
    $reasoningEffort = "max"
}
if ($ModelProfile -eq "Strong") {
    # Prices checked against the official model page, 2026-12-08.
    # Extra reasoning tokens are included in the reserved output bound.
    $modelName = "gpt-6.2-astra"
    $inputPrice = "8"
    $outputPrice = "40"
    $costCap = "5"
    $requestCap = "0.60"
    $outputTokens = "8192"
    $timeoutSeconds = "60"
    $reasoningEffort = "high"
}
Write-Host "FocusBuddy controlled Local vs AI comparison"
Write-Host "Output: $OutputDirectory"
Write-Host "Model: $modelName; four action stages; up to 8 full-frame requests; estimated cost hard cap USD $costCap."
Write-Host "Video and snapshots are local experiment data. AI is not human ground truth."

$cameraArgs = @(
    "-3.12", "-u", "-B", "-m", "data_collection.Camera.verification_trial_live",
    "--imgsz", "320", "--model", "yolo26m.pt", "--display-scale", "1",
    "--output-dir", $OutputDirectory,
    "--ai-verification", "openai", "--allow-cloud-vision", "--ai-model", $modelName,
    "--ai-input-usd-per-million", $inputPrice, "--ai-output-usd-per-million", $outputPrice,
    "--ai-max-output-tokens", $outputTokens, "--ai-timeout-seconds", $timeoutSeconds,
    "--verification-hourly-calls", "8", "--verification-daily-calls", "8",
    "--verification-hourly-usd", $costCap, "--verification-daily-usd", $costCap,
    "--verification-max-request-usd", $requestCap, "--verification-max-concurrent", "1",
    "--verification-max-pending", "2",
    "--verification-trial", "--record-test-video", "--test-snapshot-interval", "15",
    "--test-media-fps", "10", "--close-preview-on-finish"
)
if ($reasoningEffort) {
    $cameraArgs += @("--ai-reasoning-effort", $reasoningEffort)
}
try {
    # Python/MediaPipe emit normal diagnostics on stderr. PowerShell 5 must not
    # terminate the experiment merely because a native diagnostic is redirected.
    $ErrorActionPreference = "Continue"
    & py @cameraArgs 2>&1 | Tee-Object -FilePath $runLog
    $resultCode = $LASTEXITCODE
    Write-Host "Experiment finished. Output: $OutputDirectory"
    Write-Host "Human review is still required before reporting accuracy improvement."
    exit $resultCode
}
finally {
    $env:OPENAI_API_KEY = $null
}
