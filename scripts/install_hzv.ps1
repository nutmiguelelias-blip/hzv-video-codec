<#
.SYNOPSIS
    Instalador local de HZV Video Codec & HZV Studio v1.1.0.
    Co-Creador y Orquestador: Miguel Elías Flores (Apache-2.0).
#>
param(
    [switch]$Headless
)

$ErrorActionPreference = "Stop"

# Aceptar tambien --headless si se pasa como argumento suelto
if ($args -contains "--headless") {
    $Headless = $true
}

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$PreferredVenvPy = "D:\antigravity-trabajo\nvidia-1650-vida-steroids-20261217\.venv\Scripts\python.exe"
$LocalVenvPy = Join-Path $RootDir ".venv\Scripts\python.exe"
$WingetFfmpeg = "C:\Users\alner\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin\ffmpeg.exe"

Write-Host "HZV v1.1.0 — Instalacion editable y verificacion" -ForegroundColor Cyan
Write-Host "Co-Creador y Orquestador: Miguel Elías Flores · Apache-2.0" -ForegroundColor Gray
Write-Host "Carpeta raiz: $RootDir"

# 1. Detectar Python / .venv
$PythonExe = $null
if (Test-Path $PreferredVenvPy) {
    $PythonExe = $PreferredVenvPy
} elseif (Test-Path $LocalVenvPy) {
    $PythonExe = $LocalVenvPy
} else {
    $cmdPy = Get-Command python -ErrorAction SilentlyContinue
    if ($cmdPy) {
        $PythonExe = $cmdPy.Source
    }
}

if (-not $PythonExe) {
    Write-Host "[ERROR] No se encontro Python en .venv ni en PATH." -ForegroundColor Red
    exit 1
}
$ScriptsDir = Split-Path -Parent $PythonExe
Write-Host "[OK] Python detectado: $PythonExe" -ForegroundColor Green

# 2. Instalacion editable (sin descargas de red)
$HasPip = $false
& $PythonExe -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('pip') else 1)"
if ($LASTEXITCODE -eq 0) { $HasPip = $true }

$UvExe = (Get-Command uv -ErrorAction SilentlyContinue).Source
if ($HasPip) {
    Write-Host "[INFO] Instalando paquete editable con pip (--no-deps --no-build-isolation)..."
    & $PythonExe -m pip install -e $RootDir --no-deps --no-build-isolation
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] pip editable install fallo (codigo $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
} elseif ($UvExe) {
    Write-Host "[INFO] .venv no incluye pip; instalando paquete editable offline con uv (--no-deps --no-build-isolation)..."
    & $UvExe pip install -e $RootDir --no-deps --no-build-isolation --offline --python $PythonExe
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] uv pip editable install fallo (codigo $LASTEXITCODE)." -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[ERROR] Ni pip ni uv estan disponibles para instalar el paquete editable." -ForegroundColor Red
    exit 1
}

$HzvExe = Join-Path $ScriptsDir "hzv.exe"
$HzvStudioExe = Join-Path $ScriptsDir "hzv-studio.exe"

# 3. Validar comandos CLI y GUI (CPU-only, sin reservar CUDA)
if (Test-Path $HzvExe) {
    Write-Host "[INFO] Validando $HzvExe --help..."
    $helpOut = & $HzvExe --help 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] hzv --help respondio correctamente." -ForegroundColor Green
    } else {
        Write-Host "[AVISO] hzv --help devolvio codigo $LASTEXITCODE" -ForegroundColor Yellow
        $helpOut | Select-Object -First 8 | ForEach-Object { Write-Host "  $_" }
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[ERROR] No se genero $HzvExe" -ForegroundColor Red
    exit 1
}

if (Test-Path $HzvStudioExe) {
    Write-Host "[INFO] Validando $HzvStudioExe --self-check..."
    $scOut = & $HzvStudioExe --self-check 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "[OK] hzv-studio --self-check: $scOut" -ForegroundColor Green
    } else {
        Write-Host "[ERROR] hzv-studio --self-check fallo (codigo $LASTEXITCODE): $scOut" -ForegroundColor Red
        exit $LASTEXITCODE
    }
} else {
    Write-Host "[ERROR] No se genero $HzvStudioExe" -ForegroundColor Red
    exit 1
}

# 4. Comprobar FFmpeg y nvidia-smi (solo consulta, sin reservar CUDA)
$FfmpegHit = (Get-Command ffmpeg -ErrorAction SilentlyContinue).Source
if (-not $FfmpegHit -and (Test-Path $WingetFfmpeg)) {
    $FfmpegHit = $WingetFfmpeg
}
if ($FfmpegHit) {
    Write-Host "[OK] FFmpeg detectado: $FfmpegHit" -ForegroundColor Green
} else {
    Write-Host "[AVISO] FFmpeg no encontrado en PATH ni en WinGet." -ForegroundColor Yellow
}

$NvSmi = (Get-Command nvidia-smi -ErrorAction SilentlyContinue).Source
if ($NvSmi) {
    try {
        $gpuInfo = & $NvSmi --query-gpu=name,memory.free --format=csv,noheader,nounits 2>$null
        if ($LASTEXITCODE -eq 0 -and $gpuInfo) {
            Write-Host "[OK] GPU detectada (consulta pasiva): $gpuInfo MiB libres" -ForegroundColor Green
        }
    } catch {
        Write-Host "[AVISO] No se pudo consultar nvidia-smi." -ForegroundColor Yellow
    }
} else {
    Write-Host "[AVISO] nvidia-smi no encontrado (modo CPU)." -ForegroundColor Yellow
}

# 5. Acceso directo en el Escritorio (solo modo interactivo)
if (-not $Headless) {
    try {
        $Desktop = [Environment]::GetFolderPath("Desktop")
        $ShortcutPath = Join-Path $Desktop "HZV Studio.lnk"
        $WshShell = New-Object -ComObject WScript.Shell
        $Shortcut = $WshShell.CreateShortcut($ShortcutPath)
        $Shortcut.TargetPath = Join-Path $RootDir "HZV-Studio.bat"
        $Shortcut.WorkingDirectory = $RootDir
        $Shortcut.Description = "HZV Studio v1.1 - Co-Creador: Miguel Elías Flores"
        $Shortcut.Save()
        Write-Host "[OK] Acceso directo creado en: $ShortcutPath" -ForegroundColor Green
    } catch {
        Write-Host "[AVISO] No se pudo crear el acceso directo: $_" -ForegroundColor Yellow
    }
} else {
    Write-Host "[INFO] Modo --headless: se omite la creacion del acceso directo de escritorio." -ForegroundColor Gray
}

Write-Host "[OK] Instalacion de HZV v1.1.0 finalizada con exito." -ForegroundColor Cyan
exit 0
