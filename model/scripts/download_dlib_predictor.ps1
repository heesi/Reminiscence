#Requires -Version 5.1
# 下载 dlib 68 点人脸 landmark 模型到 %USERPROFILE%\.dlib\
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
python model/scripts/download_dlib_predictor.py
