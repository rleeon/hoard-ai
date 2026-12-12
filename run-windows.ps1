# Build and run hoard-triage on Windows against a local Hoard detection.json
$ErrorActionPreference = "Stop"

Push-Location "$PSScriptRoot\rust"
cargo build --release
Pop-Location

$bin = "$PSScriptRoot\rust\target\release\hoard-triage.exe"
Write-Host "`n-- Benchmark (RAM and latency)" -ForegroundColor Cyan
& $bin bench

Write-Host "`n-- Live evaluation against Hoard detection.json" -ForegroundColor Cyan
& $bin from-detection

Write-Host "`nTo export redacted local disk features for retraining, run:" -ForegroundColor Yellow
Write-Host "  $bin dump-features `"$PSScriptRoot\windows_features.jsonl`" --scan-dir `"`$env:USERPROFILE\Documents\My Games`""
