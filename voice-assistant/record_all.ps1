# Re-record the whole "Hey Vision" evaluation / training set.
#
# Usage (from the voice-assistant folder):
#   .\record_all.ps1
#   .\record_all.ps1 -Positives 30 -NegativeMinutes 30
#
# Ctrl+C any time: the current chunk is kept, and the script stops.
# The recording script never overwrites existing files; delete eval/ to start clean.

param(
    [int]$Positives = 30,
    [int]$NegativeMinutes = 30,
    [int]$ChunkMinutes = 5,
    [string]$Python = ".\venv\Scripts\python.exe"
)

$ErrorActionPreference = "Stop"
$envs = @("quiet", "fan", "tv", "walking")

Write-Host "=== Hey Vision re-recording ===" -ForegroundColor Cyan
Write-Host "Positives per env : $Positives"
Write-Host "Negatives per env : $NegativeMinutes min (in $ChunkMinutes-min chunks)"
Write-Host "Environments      : $($envs -join ', ')"
Write-Host ""
Write-Host "Rules:" -ForegroundColor Yellow
Write-Host "  - Positives: say 'Hey Vision' ONCE inside the 2.5 s window."
Write-Host "    Change distance (30 cm / 1 m / 3 m) and loudness every clip."
Write-Host "  - Negatives: do NOT say 'Hey Vision' at all."
Write-Host "    Talk normally and let the real room noise happen."
Write-Host ""

Read-Host "Press Enter to start (Ctrl+C to cancel)"

foreach ($env in $envs) {
    Write-Host ""
    Write-Host "############################" -ForegroundColor Yellow
    Write-Host "# Environment: $env" -ForegroundColor Yellow
    Write-Host "############################" -ForegroundColor Yellow
    Write-Host ""
    Write-Host ">>> POSITIVES ($env)" -ForegroundColor Green
    & $Python record_eval.py --env $env --positives $Positives
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Stopped positives for $env (exit $LASTEXITCODE)." -ForegroundColor Red
        continue
    }

    Write-Host ""
    Write-Host ">>> NEGATIVES ($env)" -ForegroundColor Green
    Write-Host "Set up the real condition now (fan / TV / walking) and press Enter."
    Read-Host "Ready?"
    & $Python record_eval.py --env $env --negative-minutes $NegativeMinutes --chunk-minutes $ChunkMinutes
}

Write-Host ""
Write-Host "=== Recording finished ===" -ForegroundColor Cyan
Write-Host ""
Write-Host "Next steps:"
Write-Host "  $Python organize_for_colab.py"
Write-Host "  $Python wake_eval.py --eval-dir eval --model voice/models/wake/hey_vision.onnx"
Write-Host ""
Write-Host "Full plan: docs\restore_and_retrain_plan.md"
