<#
.SYNOPSIS
  Publica HZV Universal Codec v2.0.0 en GitHub y crea la Release v2.0.0.
.DESCRIPTION
  IMPORTANTE: No se ejecuta automaticamente por el agente. Revisar y ejecutar manualmente
  cuando el usuario autorice la publicacion publica en GitHub.
  Co-Creator & Orchestrator: Miguel Elias Flores (Apache-2.0)
#>
[CmdletBinding()]
param(
    [string]$Repo = "nutmiguelelias-blip/hzv-video-codec",
    [string]$Tag = "v2.0.0",
    [string]$Title = "HZV v2.0.0 - Universal Video & Audio Codec (HZA2 + 10-bit/odd-res/VFR + Bit-Exact CPU/CUDA + POSIX)",
    [switch]$DryRun
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git no esta instalado o no esta en PATH."
    }
    if (-not (Get-Command gh -ErrorAction SilentlyContinue)) {
        throw "GitHub CLI (gh) no esta instalado o no esta en PATH."
    }

    $trackedCount = (git ls-files | Measure-Object -Line).Lines
    if ($trackedCount -eq 0) {
        throw "No hay archivos rastreados en git. Verifica el commit local antes de publicar."
    }

    # Guardia: impedir subir binarios pesados
    $heavy = git ls-files | Where-Object { $_ -match '\.(hzv|hza|hz2|mp4|mkv|yuv|wav|flac|wv|dll|so|dylib|cubin|ptx)$' }
    if ($heavy) {
        throw "Se detectaron archivos pesados rastreados en git: $($heavy -join ', ')"
    }

    if ($DryRun) {
        Write-Host "[DRY-RUN] Archivos rastreados: $trackedCount"
        Write-Host "[DRY-RUN] Se ejecutaria:"
        Write-Host "  git push origin main --follow-tags"
        Write-Host "  gh release create $Tag --title `"$Title`" --notes-file RELEASE-NOTES-v2.0.0.md ..."
        exit 0
    }

    Write-Host "[1/2] Pushing branch 'main' and tag '$Tag' to origin..."
    git push origin main --follow-tags
    if ($LASTEXITCODE -ne 0) {
        throw "git push fallo con codigo $LASTEXITCODE"
    }

    Write-Host "[2/2] Creating GitHub Release '$Tag'..."
    $assets = @(
        "out/hzv_v20_universal_matrix.json",
        "out/hza_v20_audio_benchmark.json",
        "out/hzv_verification_regcheck_v20.json",
        "build/hzv_cuda_multiarch_compile.json",
        "docs/hzv_proof_1_tarot_edges.png",
        "docs/hzv_proof_2_lyrics_chroma.png",
        "docs/hzv_proof_3_audio_spectrogram.png",
        "docs/hzv_proof_4_sota_benchmark.png"
    ) | Where-Object { Test-Path $_ }

    gh release create $Tag --title $Title --notes-file "RELEASE-NOTES-v2.0.0.md" @assets
    if ($LASTEXITCODE -ne 0) {
        throw "gh release create fallo con codigo $LASTEXITCODE"
    }

    Write-Host "[OK] Publicacion completada: https://github.com/$Repo/releases/tag/$Tag"
}
finally {
    Pop-Location
}
