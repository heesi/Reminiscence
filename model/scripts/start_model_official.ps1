#Requires -Version 5.1
# 使用官方预训练权重启动 Model 服务（Global + 人脸 + 官方划痕 UNet）
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root

$env:MODEL_WEIGHT_PROFILE = "official"
$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$env:OMP_NUM_THREADS = "1"
Write-Host "MODEL_WEIGHT_PROFILE=official"
Write-Host "checkpoint root: model/checkpoints/official/"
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
