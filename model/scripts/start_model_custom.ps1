#Requires -Version 5.1
# Custom scratch UNet + official Global/face weights
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$CustomScratch = Join-Path $Root "model\checkpoints\custom\global\detection\FT_Epoch_latest.pt"
if (-not (Test-Path $CustomScratch)) {
    Write-Warning "Custom scratch weights not found: $CustomScratch"
    Write-Warning "Will fall back to official scratch weights if present."
}

$env:MODEL_WEIGHT_PROFILE = "custom"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OMP_NUM_THREADS = "1"
Write-Host "MODEL_WEIGHT_PROFILE=custom"
Write-Host "Global: checkpoints/global/restoration/ (fallback official/)"
Write-Host "Face: official/ ; scratch UNet: custom/ (if present)"
Write-Host "Open http://localhost:8000/docs"
Write-Host ""

if ($env:CONDA_DEFAULT_ENV -and $env:CONDA_DEFAULT_ENV -ne "reminiscence") {
    Write-Warning "Current conda env: $($env:CONDA_DEFAULT_ENV). Recommended: conda activate reminiscence"
}

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    Write-Error "python not found. Run: conda activate reminiscence"
    exit 1
}

& python -c "import uvicorn" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Error "uvicorn not installed in this Python. Run: conda activate reminiscence; pip install -r model/requirements.txt"
    exit 1
}

& python -m uvicorn model.api.main:app --reload --host 0.0.0.0 --port 8000
