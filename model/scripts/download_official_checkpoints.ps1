#Requires -Version 5.1
<#
.SYNOPSIS
  Download Microsoft official checkpoints into model/checkpoints/official/

.USAGE
  cd reminiscence
  .\model\scripts\download_official_checkpoints.ps1
  .\model\scripts\download_official_checkpoints.ps1 -SkipDownload
#>
param(
    [switch]$SkipDownload
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new()

$GlobalUrl = "https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip"
$FaceUrl = "https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/face_checkpoints.zip"

# Release page sizes (bytes); used to detect incomplete browser/curl downloads
$ExpectedGlobalBytes = 2036631552
$ExpectedFaceBytes = 684256256

$ReminiscenceRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$DownloadDir = Join-Path $ReminiscenceRoot "model\checkpoints\_downloads"
$OfficialDest = Join-Path $ReminiscenceRoot "model\checkpoints\official"
$GlobalZip = Join-Path $DownloadDir "global_checkpoints.zip"
$FaceZip = Join-Path $DownloadDir "face_checkpoints.zip"

function Ensure-Dir($Path) {
    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
    }
}

function Get-RemoteContentLength([string]$Url) {
    $headers = curl.exe -sI -L $Url 2>$null
    foreach ($line in $headers) {
        if ($line -match '^Content-Length:\s*(\d+)\s*$') {
            return [int64]$Matches[1]
        }
    }
    return [int64]0
}

function Show-ManualDownloadHelp {
    Write-Host ""
    Write-Host "=== Download failed (GitHub connection reset is common) ===" -ForegroundColor Yellow
    Write-Host "Manual steps:"
    Write-Host "  1. Open: https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/tag/v1.0"
    Write-Host "  2. Download global_checkpoints.zip (~1.9 GB) and face_checkpoints.zip (~650 MB)"
    Write-Host "  3. Put BOTH files here: $DownloadDir"
    Write-Host "  4. Run: .\model\scripts\download_official_checkpoints.ps1 -SkipDownload"
}

function Assert-ZipLooksComplete([string]$ZipPath, [int64]$ExpectedBytes, [string]$Label) {
    if (-not (Test-Path $ZipPath)) {
        throw "Missing zip: $ZipPath"
    }
    $size = (Get-Item $ZipPath).Length
    $minOk = [int64]($ExpectedBytes * 0.95)
    Write-Host "[..] $Label size: $size bytes (expect ~$ExpectedBytes)"
    if ($size -lt $minOk) {
        throw "Zip too small / incomplete: $ZipPath ($size bytes). Re-download in browser, then -SkipDownload."
    }
}

function Download-File([string]$Url, [string]$OutFile) {
    Ensure-Dir (Split-Path $OutFile -Parent)
    $expected = Get-RemoteContentLength $Url
    if ($expected -le 0) { $expected = $(if ($OutFile -like "*global*") { $ExpectedGlobalBytes } else { $ExpectedFaceBytes }) }

    if (Test-Path $OutFile) {
        $size = (Get-Item $OutFile).Length
        if ($size -eq $expected) {
            Write-Host "[OK] Already complete: $OutFile"
            return
        }
        if ($size -gt 0) {
            Write-Host "[..] Resuming ($size / $expected bytes): $OutFile"
        }
    } else {
        Write-Host "[>>] Download: $Url -> $OutFile"
    }

    curl.exe -L -C - --fail --retry 15 --retry-all-errors --retry-delay 10 `
        --connect-timeout 60 --speed-time 120 --speed-limit 1024 -o $OutFile $Url
    if ($LASTEXITCODE -ne 0) {
        throw "curl failed (exit $LASTEXITCODE): $Url"
    }
    Assert-ZipLooksComplete $OutFile $expected (Split-Path $OutFile -Leaf)
}

function Expand-ZipTo($ZipPath, $DestDir) {
    Ensure-Dir $DestDir
    Write-Host "[..] Extract: $ZipPath -> $DestDir"
    Expand-Archive -Path $ZipPath -DestinationPath $DestDir -Force
}

function Find-ChildPath([string]$Root, [string]$LeafName, [ValidateSet("File", "Directory")][string]$Kind = "Directory") {
    if (-not (Test-Path $Root)) { return $null }
    if ($Kind -eq "Directory") {
        $hit = Get-ChildItem -Path $Root -Recurse -Directory -Filter $LeafName -ErrorAction SilentlyContinue | Select-Object -First 1
    } else {
        $hit = Get-ChildItem -Path $Root -Recurse -File -Filter $LeafName -ErrorAction SilentlyContinue | Select-Object -First 1
    }
    if ($hit) { return $hit.FullName }
    return $null
}

function Copy-Tree($From, $To) {
    if (-not (Test-Path $From)) {
        throw "Source not found: $From"
    }
    Ensure-Dir (Split-Path $To -Parent)
    if (Test-Path $To) { Remove-Item -Recurse -Force $To }
    Copy-Item -Recurse -Force $From $To
    Write-Host "[OK] $To"
}

function Install-GlobalFromExtract([string]$ExtractRoot) {
    $restoration = Find-ChildPath $ExtractRoot "restoration"
    if (-not $restoration) {
        $vae = Find-ChildPath $ExtractRoot "VAE_A_quality"
        if ($vae) { $restoration = Split-Path $vae -Parent }
    }
    if (-not $restoration) {
        throw "Cannot find restoration/ or VAE_A_quality/ inside global zip. Extract root: $ExtractRoot"
    }

    $detectionFile = Find-ChildPath $ExtractRoot "FT_Epoch_latest.pt" "File"
    if (-not $detectionFile) {
        throw "Cannot find FT_Epoch_latest.pt inside global zip"
    }

    Copy-Tree $restoration (Join-Path $OfficialDest "global\restoration")
    Copy-Tree $detectionFile (Join-Path $OfficialDest "global\detection\FT_Epoch_latest.pt")
}

function Install-FaceFromExtract([string]$ExtractRoot) {
    $s9 = Find-ChildPath $ExtractRoot "Setting_9_epoch_100"
    $sr512 = Find-ChildPath $ExtractRoot "FaceSR_512"
    if (-not $s9) { throw "Cannot find Setting_9_epoch_100/ inside face zip" }
    if (-not $sr512) { throw "Cannot find FaceSR_512/ inside face zip" }
    Copy-Tree $s9 (Join-Path $OfficialDest "face\Setting_9_epoch_100")
    Copy-Tree $sr512 (Join-Path $OfficialDest "face\FaceSR_512")
}

function Assert-Installed {
    $required = @(
        (Join-Path $OfficialDest "global\restoration\VAE_A_quality"),
        (Join-Path $OfficialDest "global\restoration\mapping_quality"),
        (Join-Path $OfficialDest "global\detection\FT_Epoch_latest.pt"),
        (Join-Path $OfficialDest "face\Setting_9_epoch_100")
    )
    $missing = @($required | Where-Object { -not (Test-Path $_) })
    if ($missing.Count -gt 0) {
        Write-Host ""
        Write-Host "INSTALL INCOMPLETE. Still missing:" -ForegroundColor Red
        $missing | ForEach-Object { Write-Host "  - $_" }
        throw "Checkpoint install verification failed."
    }
    Write-Host ""
    Write-Host "[OK] Verified: global + face checkpoints installed." -ForegroundColor Green
}

Ensure-Dir $DownloadDir
Ensure-Dir $OfficialDest

if (-not $SkipDownload) {
    $downloadFailed = $false
    foreach ($item in @(
            @{ Url = $GlobalUrl; File = $GlobalZip },
            @{ Url = $FaceUrl; File = $FaceZip }
        )) {
        try { Download-File $item.Url $item.File }
        catch { Write-Warning $_.Exception.Message; $downloadFailed = $true }
    }
    if ($downloadFailed) { Show-ManualDownloadHelp; exit 1 }
} else {
    Assert-ZipLooksComplete $GlobalZip $ExpectedGlobalBytes "global_checkpoints.zip"
    Assert-ZipLooksComplete $FaceZip $ExpectedFaceBytes "face_checkpoints.zip"
}

$TmpGlobal = Join-Path $DownloadDir "_extract_global"
$TmpFace = Join-Path $DownloadDir "_extract_face"
if (Test-Path $TmpGlobal) { Remove-Item -Recurse -Force $TmpGlobal }
if (Test-Path $TmpFace) { Remove-Item -Recurse -Force $TmpFace }
Expand-ZipTo $GlobalZip $TmpGlobal
Expand-ZipTo $FaceZip $TmpFace

Install-GlobalFromExtract $TmpGlobal
Install-FaceFromExtract $TmpFace
Assert-Installed

Write-Host "Installed to: $OfficialDest"
Write-Host "Next: python model/scripts/smoke_test.py"
Write-Host "      python model/scripts/download_dlib_predictor.py"
