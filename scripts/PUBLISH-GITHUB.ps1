<#
.SYNOPSIS
  Publica el repositorio HZV Video Codec v1.2.0 en GitHub y crea la Release v1.2.0.
.DESCRIPTION
  IMPORTANTE: No se ejecuta automaticamente por el agente. Revisar y ejecutar manualmente
  cuando el usuario autorice la publicacion publica en GitHub.
  Co-Creator & Orchestrator: Miguel Elias Flores (Apache-2.0)
#>
[CmdletBinding()]
param(
    [string]$Repo = "nutmiguelelias-blip/hzv-video-codec",
    [string]$Tag = "v1.2.0",
    [string]$Title = "HZV v1.2.0 - Patent-free GPU Video+Audio Codec (CUDA sm_75 + C11 BinRC)",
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

    # Guardia: impedir subir binarios gigantes
    $heavy = git ls-files | Where-Object { $_ -match '\.(hzv|mp4|mkv|yuv|wav|flac)$' }
    if ($heavy) {
        throw "Se detectaron archivos pesados rastreados en git: $($heavy -join ', ')"
    }

    if ($DryRun) {
        Write-Host "[DRY-RUN] Archivos rastreados: $trackedCount"
        Write-Host "[DRY-RUN] Se ejecutaria:"
        Write-Host "  gh repo create $Repo --public --source=. --remote=origin --push"
        Write-Host "  gh release create $Tag --title `"$Title`" --notes-file RELEASE-NOTES-v1.2.0.md"
        exit 0
    }

    Write-Host "[1/2] Creando repositorio publico '$Repo' y haciendo push..."
    gh repo create $Repo --public --source=. --remote=origin --push
    if ($LASTEXITCODE -ne 0) {
        throw "gh repo create fallo con codigo $LASTEXITCODE"
    }

    Write-Host "[2/2] Creando GitHub Release '$Tag'..."
    gh release create $Tag `
        --title $Title `
        --notes-file "RELEASE-NOTES-v1.2.0.md" `
        "docs/hzv_proof_1_tarot_edges.png" `
        "docs/hzv_proof_2_lyrics_chroma.png" `
        "docs/hzv_proof_3_audio_spectrogram.png" `
        "docs/hzv_proof_4_sota_benchmark.png" `
        "out/hzv_full_benchmark_v12.json" `
        "out/hzv_sota_comparison_v12.json" `
        "out/hzv_verification_report_v12.json" `
        "build/hzv_sm75_compile.json"
    if ($LASTEXITCODE -ne 0) {
        throw "gh release create fallo con codigo $LASTEXITCODE"
    }

    Write-Host "[OK] Publicacion completada: https://github.com/$Repo/releases/tag/$Tag"
}
finally {
    Pop-Location
}
