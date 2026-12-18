#!/usr/bin/env python3
"""Renderizador CPU puro de pruebas visuales y espectrograma para HZV Video Codec.

Genera tres pruebas PNG RGB24 verificables sin dependencias externas pesadas
(unicamente biblioteca estandar + NumPy + FFmpeg/FFprobe en CPU):
  1. hzv_proof_1_tarot_edges.png       (F150 y F600, bordes de tinta y pergamino, 1x + 4x NN)
  2. hzv_proof_2_lyrics_chroma.png     (F150 "afraid", F600 "undertow" y croma 4:2:0 carta)
  3. hzv_proof_3_audio_spectrogram.png (STFT log-magnitud 0..22.05 kHz + diff + metricas PCM)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import struct
import subprocess
import sys
import zlib
from typing import Any

import numpy as np

_WINGET_FFMPEG_BIN = pathlib.Path(
    r"C:\Users\alner\AppData\Local\Microsoft\WinGet\Packages"
    r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.1-full_build\bin"
)

TARGET_FRAMES = (150, 600)
ROI_F150_TAROT = (280, 540, 240, 500)
ROI_F600_TAROT = (860, 1120, 220, 480)
ROI_F150_AFRAID = (575, 705, 250, 490)
ROI_F600_UNDERTOW = (585, 715, 230, 490)
ROI_F600_CHROMA = (380, 540, 210, 470)

AUDIO_SAMPLE_RATE = 44100
AUDIO_CHANNELS = 2
STFT_N_FFT = 2048
STFT_HOP = 512
CLIP_INT16_THRESH = 32277  # ceil(0.985 * 32768)

# Paleta oscura sobria de laboratorio
BG_CANVAS = (14, 17, 23)
BG_HEADER = (22, 27, 36)
BG_PANEL = (20, 24, 32)
BG_BAR = (10, 12, 17)
BORDER_SUBTLE = (54, 63, 80)
BORDER_ACCENT = (92, 158, 255)
TEXT_PRIMARY = (238, 242, 248)
TEXT_MUTED = (165, 176, 194)
TEXT_CYAN = (108, 214, 255)
TEXT_GOLD = (255, 206, 98)
TEXT_GREEN = (102, 224, 152)
TEXT_CORAL = (255, 122, 112)

# Fuente bitmap 5x7 (7 filas, 5 bits por fila: bit 4 = izquierda, bit 0 = derecha)
_FONT_5X7: dict[str, tuple[int, int, int, int, int, int, int]] = {
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
    "!": (0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04),
    '"': (0x0A, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x00),
    "&": (0x0C, 0x12, 0x14, 0x08, 0x15, 0x12, 0x0D),
    "%": (0x18, 0x19, 0x02, 0x04, 0x08, 0x13, 0x03),
    "'": (0x04, 0x04, 0x08, 0x00, 0x00, 0x00, 0x00),
    "(": (0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02),
    ")": (0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08),
    "*": (0x00, 0x0A, 0x04, 0x1F, 0x04, 0x0A, 0x00),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    ",": (0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x08),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    ".": (0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06),
    "/": (0x01, 0x01, 0x02, 0x04, 0x08, 0x10, 0x10),
    ":": (0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00),
    ";": (0x00, 0x06, 0x06, 0x00, 0x06, 0x04, 0x08),
    "<": (0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02),
    "=": (0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00),
    ">": (0x08, 0x04, 0x02, 0x01, 0x02, 0x04, 0x08),
    "?": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04),
    "[": (0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E),
    "]": (0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E),
    "_": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F),
    "|": (0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F),
    "3": (0x1F, 0x01, 0x02, 0x06, 0x01, 0x11, 0x0E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "A": (0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "B": (0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "D": (0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E),
    "E": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F),
    "F": (0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10),
    "G": (0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F),
    "H": (0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11),
    "I": (0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "J": (0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C),
    "K": (0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11),
    "L": (0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    "N": (0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11),
    "O": (0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "P": (0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10),
    "Q": (0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D),
    "R": (0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11),
    "S": (0x0E, 0x11, 0x10, 0x0E, 0x01, 0x11, 0x0E),
    "T": (0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04),
    "U": (0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E),
    "V": (0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "W": (0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "Y": (0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04),
    "Z": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F),
    "a": (0x00, 0x00, 0x0E, 0x01, 0x0F, 0x11, 0x0F),
    "b": (0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x1E),
    "c": (0x00, 0x00, 0x0E, 0x10, 0x10, 0x11, 0x0E),
    "d": (0x01, 0x01, 0x0F, 0x11, 0x11, 0x11, 0x0F),
    "e": (0x00, 0x00, 0x0E, 0x11, 0x1F, 0x10, 0x0E),
    "f": (0x06, 0x09, 0x08, 0x1C, 0x08, 0x08, 0x08),
    "g": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "h": (0x10, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x11),
    "i": (0x04, 0x00, 0x0C, 0x04, 0x04, 0x04, 0x0E),
    "j": (0x02, 0x00, 0x06, 0x02, 0x02, 0x12, 0x0C),
    "k": (0x10, 0x10, 0x12, 0x14, 0x18, 0x14, 0x12),
    "l": (0x0C, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "m": (0x00, 0x00, 0x1A, 0x15, 0x15, 0x11, 0x11),
    "n": (0x00, 0x00, 0x1E, 0x11, 0x11, 0x11, 0x11),
    "o": (0x00, 0x00, 0x0E, 0x11, 0x11, 0x11, 0x0E),
    "p": (0x00, 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10),
    "q": (0x00, 0x0F, 0x11, 0x11, 0x0F, 0x01, 0x01),
    "r": (0x00, 0x00, 0x16, 0x19, 0x10, 0x10, 0x10),
    "s": (0x00, 0x00, 0x0F, 0x10, 0x0E, 0x01, 0x1E),
    "t": (0x08, 0x08, 0x1E, 0x08, 0x08, 0x09, 0x06),
    "u": (0x00, 0x00, 0x11, 0x11, 0x11, 0x13, 0x0D),
    "v": (0x00, 0x00, 0x11, 0x11, 0x11, 0x0A, 0x04),
    "w": (0x00, 0x00, 0x11, 0x11, 0x15, 0x15, 0x0A),
    "x": (0x00, 0x00, 0x11, 0x0A, 0x04, 0x0A, 0x11),
    "y": (0x00, 0x11, 0x11, 0x11, 0x0F, 0x01, 0x0E),
    "z": (0x00, 0x00, 0x1F, 0x02, 0x04, 0x08, 0x1F),
}


def find_ffmpeg_tools() -> tuple[str, str]:
    """Localiza ffmpeg.exe y ffprobe.exe priorizando la ruta verificada."""
    ffm = _WINGET_FFMPEG_BIN / "ffmpeg.exe"
    ffp = _WINGET_FFMPEG_BIN / "ffprobe.exe"
    if ffm.is_file() and ffp.is_file():
        return str(ffm), str(ffp)
    w_ffm = shutil.which("ffmpeg")
    w_ffp = shutil.which("ffprobe")
    if w_ffm and not w_ffp:
        sibling = pathlib.Path(w_ffm).with_name("ffprobe.exe")
        if sibling.is_file():
            w_ffp = str(sibling)
    if w_ffm and w_ffp:
        return w_ffm, w_ffp
    raise FileNotFoundError("No se encontraron ffmpeg y ffprobe en el sistema")


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def save_png_rgb24(path: pathlib.Path, rgb: np.ndarray) -> None:
    """Codifica un arreglo uint8 (H, W, 3) a PNG RGB24 puro con zlib.compress."""
    arr = np.ascontiguousarray(rgb, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Se esperaba arreglo (H, W, 3), recibido {arr.shape}")
    h, w, _ = arr.shape
    raw = np.empty((h, w * 3 + 1), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = arr.reshape(h, w * 3)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw.tobytes(), level=6)
    png_bytes = b"".join(
        (
            b"\x89PNG\r\n\x1a\n",
            _png_chunk(b"IHDR", ihdr),
            _png_chunk(b"IDAT", idat),
            _png_chunk(b"IEND", b""),
        )
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)


def fill_rect(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
) -> None:
    h, w, _ = canvas.shape
    cx0, cy0 = max(0, int(x0)), max(0, int(y0))
    cx1, cy1 = min(w, int(x1)), min(h, int(y1))
    if cx1 > cx0 and cy1 > cy0:
        canvas[cy0:cy1, cx0:cx1] = color


def draw_rect_outline(
    canvas: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    t = max(1, int(thickness))
    fill_rect(canvas, x0, y0, x1, y0 + t, color)
    fill_rect(canvas, x0, y1 - t, x1, y1, color)
    fill_rect(canvas, x0, y0, x0 + t, y1, color)
    fill_rect(canvas, x1 - t, y0, x1, y1, color)


def draw_hline(
    canvas: np.ndarray,
    x0: int,
    x1: int,
    y: int,
    color: tuple[int, int, int],
    dashed: bool = False,
) -> None:
    h, w, _ = canvas.shape
    if not (0 <= y < h):
        return
    cx0, cx1 = max(0, int(x0)), min(w, int(x1))
    if cx1 <= cx0:
        return
    if not dashed:
        canvas[y, cx0:cx1] = color
        return
    for sx in range(cx0, cx1, 10):
        canvas[y, sx : min(cx1, sx + 5)] = color


def measure_text(text: str, scale: int = 2, spacing: int = 1) -> tuple[int, int]:
    if not text:
        return 0, 7 * scale
    step = (5 + spacing) * scale
    return len(text) * step - spacing * scale, 7 * scale


def draw_text(
    canvas: np.ndarray,
    x: int,
    y: int,
    text: str,
    color: tuple[int, int, int] = TEXT_PRIMARY,
    scale: int = 2,
    bg: tuple[int, int, int] | None = None,
    pad: int = 4,
    spacing: int = 1,
) -> None:
    """Traza texto bitmap 5x7 escalado en RGB con recorte seguro a los bordes."""
    if not text:
        return
    tw, th = measure_text(text, scale=scale, spacing=spacing)
    if bg is not None:
        fill_rect(canvas, x - pad, y - pad, x + tw + pad, y + th + pad, bg)

    h, w, _ = canvas.shape
    step = (5 + spacing) * scale
    for idx, ch in enumerate(text):
        glyph = _FONT_5X7.get(ch)
        if glyph is None:
            glyph = _FONT_5X7.get(ch.upper(), _FONT_5X7["?"])
        gx = x + idx * step
        for row_i, bits in enumerate(glyph):
            py0 = y + row_i * scale
            py1 = py0 + scale
            if py1 <= 0 or py0 >= h:
                continue
            cy0, cy1 = max(0, py0), min(h, py1)
            for col_i in range(5):
                if (bits >> (4 - col_i)) & 1:
                    px0 = gx + col_i * scale
                    px1 = px0 + scale
                    if px1 <= 0 or px0 >= w:
                        continue
                    canvas[cy0:cy1, max(0, px0) : min(w, px1)] = color


def yuv420p_to_rgb_bt709(y_u8: np.ndarray, u_u8: np.ndarray, v_u8: np.ndarray) -> np.ndarray:
    """Convierte planos YUV420p a RGB uint8 usando matriz BT.709 exacta."""
    h, w = y_u8.shape
    u_up = np.repeat(np.repeat(u_u8, 2, axis=0), 2, axis=1)[:h, :w].astype(np.float32) - 128.0
    v_up = np.repeat(np.repeat(v_u8, 2, axis=0), 2, axis=1)[:h, :w].astype(np.float32) - 128.0
    y_f = y_u8.astype(np.float32)

    r = y_f + 1.5748 * v_up
    g = y_f - 0.1873 * u_up - 0.4681 * v_up
    b = y_f + 1.8556 * u_up

    rgb = np.stack((r, g, b), axis=-1)
    np.clip(rgb, 0.0, 255.0, out=rgb)
    return rgb.astype(np.uint8)


def probe_media(path: pathlib.Path, ffprobe: str) -> dict[str, Any]:
    """Inspecciona resolucion, fps y flujos de audio/video via ffprobe."""
    cmd = [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
    if v_stream is None:
        raise ValueError(f"No se encontro flujo de video en {path}")
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "nb_frames": int(v_stream["nb_frames"]) if v_stream.get("nb_frames") else 0,
        "duration_s": float(info.get("format", {}).get("duration", 0.0) or 0.0),
        "has_audio": a_stream is not None,
    }


def _read_exact(stream: Any, nbytes: int) -> bytes:
    chunks: list[bytes] = []
    rem = nbytes
    while rem > 0:
        chunk = stream.read(rem)
        if not chunk:
            break
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def extract_yuv_frames_pipe(
    path: pathlib.Path,
    ffmpeg: str,
    width: int,
    height: int,
    target_indices: tuple[int, ...],
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Extrae indices exactos de cuadro en YUV420p via lectura secuencial CPU en pipe."""
    if width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"Dimensiones YUV420p deben ser pares: {width}x{height}")
    max_idx = max(target_indices)
    target_set = set(target_indices)
    y_sz = width * height
    wc, hc = width // 2, height // 2
    c_sz = wc * hc
    frame_bytes = y_sz + 2 * c_sz

    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-an",
        "-frames:v",
        str(max_idx + 1),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=8 * 1024 * 1024)
    assert proc.stdout is not None
    extracted: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    frames_read = 0
    try:
        while frames_read <= max_idx:
            buf = _read_exact(proc.stdout, frame_bytes)
            if len(buf) == 0:
                break
            if len(buf) != frame_bytes:
                raise RuntimeError(
                    f"Lectura truncada en cuadro {frames_read} de {path}: "
                    f"{len(buf)}/{frame_bytes} bytes"
                )
            if frames_read in target_set:
                arr = np.frombuffer(buf, dtype=np.uint8)
                y_plane = arr[:y_sz].reshape(height, width).copy()
                u_plane = arr[y_sz : y_sz + c_sz].reshape(hc, wc).copy()
                v_plane = arr[y_sz + c_sz :].reshape(hc, wc).copy()
                extracted[frames_read] = (y_plane, u_plane, v_plane)
            frames_read += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(f"ffmpeg fallo decodificando {path} (rc={rc}): {stderr_txt.strip()}")
    missing = [idx for idx in target_indices if idx not in extracted]
    if missing:
        raise RuntimeError(
            f"El video {path} solo entrego {frames_read} cuadros; faltan indices requeridos: {missing}"
        )
    return extracted


def extract_pcm16_pipe(
    path: pathlib.Path,
    ffmpeg: str,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    channels: int = AUDIO_CHANNELS,
) -> np.ndarray:
    """Extrae audio completo PCM16 s16le a 44100 Hz estereo via pipe ffmpeg."""
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-",
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg audio fallo en {path} (rc={res.returncode}): {err}")
    raw = res.stdout
    step = 2 * channels
    n_samples = len(raw) // step
    if n_samples == 0:
        raise RuntimeError(f"Sin muestras PCM16 en {path}")
    return np.frombuffer(raw[: n_samples * step], dtype=np.int16).reshape(n_samples, channels).copy()


def _clamp_roi(
    roi: tuple[int, int, int, int],
    height: int,
    width: int,
) -> tuple[int, int, int, int]:
    y0, y1, x0, x1 = roi
    cy0 = max(0, (y0 // 2) * 2)
    cx0 = max(0, (x0 // 2) * 2)
    cy1 = min(height, ((y1 + 1) // 2) * 2)
    cx1 = min(width, ((x1 + 1) // 2) * 2)
    if cy1 <= cy0 or cx1 <= cx0:
        raise ValueError(f"ROI invalida {roi} para frame {width}x{height}")
    return cy0, cy1, cx0, cx1


def _zoom_nearest(rgb: np.ndarray, factor: int) -> np.ndarray:
    return np.repeat(np.repeat(rgb, factor, axis=0), factor, axis=1)


def _abs_diff_x8(before_rgb: np.ndarray, after_rgb: np.ndarray) -> np.ndarray:
    diff = np.abs(after_rgb.astype(np.int16) - before_rgb.astype(np.int16)) * 8
    return np.clip(diff, 0, 255).astype(np.uint8)


def _compute_roi_metrics(
    b_yuv: tuple[np.ndarray, np.ndarray, np.ndarray],
    a_yuv: tuple[np.ndarray, np.ndarray, np.ndarray],
    b_rgb: np.ndarray,
    a_rgb: np.ndarray,
    roi: tuple[int, int, int, int],
) -> dict[str, float]:
    y0, y1, x0, x1 = roi
    by, bu, bv = b_yuv
    ay, au, av = a_yuv
    cy0, cy1, cx0, cx1 = y0 // 2, y1 // 2, x0 // 2, x1 // 2

    dy = np.abs(ay[y0:y1, x0:x1].astype(np.float32) - by[y0:y1, x0:x1].astype(np.float32))
    du = np.abs(au[cy0:cy1, cx0:cx1].astype(np.float32) - bu[cy0:cy1, cx0:cx1].astype(np.float32))
    dv = np.abs(av[cy0:cy1, cx0:cx1].astype(np.float32) - bv[cy0:cy1, cx0:cx1].astype(np.float32))
    drgb = np.abs(a_rgb.astype(np.float32) - b_rgb.astype(np.float32))
    return {
        "mae_rgb": float(np.mean(drgb)),
        "max_rgb": float(np.max(drgb)),
        "mae_y": float(np.mean(dy)),
        "mae_cb": float(np.mean(du)),
        "mae_cr": float(np.mean(dv)),
    }


def _place_rgb(canvas: np.ndarray, x: int, y: int, img: np.ndarray) -> None:
    ih, iw, _ = img.shape
    canvas[y : y + ih, x : x + iw] = img


def _render_triple_band(
    canvas: np.ndarray,
    top_y: int,
    margin_x: int,
    col_w: int,
    gap_x: int,
    banner_title: str,
    stats_line: str,
    before_crop: np.ndarray,
    after_crop: np.ndarray,
    diff_crop: np.ndarray,
    zoom_factor: int = 4,
) -> int:
    """Dibuja una fila completa: banner + vistas 1x + zoom 4x nearest-neighbor."""
    total_w = 3 * col_w + 2 * gap_x
    fill_rect(canvas, margin_x, top_y, margin_x + total_w, top_y + 52, BG_PANEL)
    draw_rect_outline(canvas, margin_x, top_y, margin_x + total_w, top_y + 52, BORDER_SUBTLE, 1)
    draw_text(canvas, margin_x + 12, top_y + 8, banner_title, color=TEXT_GOLD, scale=2)
    draw_text(canvas, margin_x + 12, top_y + 30, stats_line, color=TEXT_CYAN, scale=2)

    y_cur = top_y + 62
    crop_h, crop_w, _ = before_crop.shape
    titles = (
        ("BEFORE INSTAGRAM (1X)", TEXT_CORAL),
        ("AFTER HZV SM75 (1X)", TEXT_GREEN),
        ("ABS DIFF X8 (1X)", TEXT_CYAN),
    )
    crops_1x = (before_crop, after_crop, diff_crop)

    for col_i, ((label, col_color), img_1x) in enumerate(zip(titles, crops_1x)):
        cx = margin_x + col_i * (col_w + gap_x)
        draw_text(canvas, cx, y_cur, label, color=col_color, scale=2, bg=BG_BAR, pad=4)
        px = cx + (col_w - crop_w) // 2
        py = y_cur + 28
        draw_rect_outline(canvas, px - 2, py - 2, px + crop_w + 2, py + crop_h + 2, BORDER_SUBTLE, 2)
        _place_rgb(canvas, px, py, img_1x)

    y_zoom_lbl = y_cur + 28 + crop_h + 18
    zoom_titles = (
        (f"BEFORE INSTAGRAM ({zoom_factor}X NEAREST-NEIGHBOR)", TEXT_CORAL),
        (f"AFTER HZV SM75 ({zoom_factor}X NEAREST-NEIGHBOR)", TEXT_GREEN),
        (f"ABS DIFF X8 ({zoom_factor}X NEAREST-NEIGHBOR)", TEXT_CYAN),
    )
    zoom_h = crop_h * zoom_factor
    zoom_w = crop_w * zoom_factor
    for col_i, ((label, col_color), img_1x) in enumerate(zip(zoom_titles, crops_1x)):
        cx = margin_x + col_i * (col_w + gap_x)
        draw_text(canvas, cx, y_zoom_lbl, label, color=col_color, scale=2, bg=BG_BAR, pad=4)
        px = cx + (col_w - zoom_w) // 2
        py = y_zoom_lbl + 28
        img_z = _zoom_nearest(img_1x, zoom_factor)
        draw_rect_outline(canvas, px - 2, py - 2, px + zoom_w + 2, py + zoom_h + 2, BORDER_ACCENT, 2)
        _place_rgb(canvas, px, py, img_z)

    return y_zoom_lbl + 28 + zoom_h + 28


def render_proof_1_tarot_edges(
    out_path: pathlib.Path,
    orig_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    recon_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    orig_name: str,
    recon_name: str,
) -> dict[str, Any]:
    """Genera hzv_proof_1_tarot_edges.png comparando F150 y F600 a 1x y 4x NN."""
    h, w = orig_frames[150][0].shape
    roi_150 = _clamp_roi(ROI_F150_TAROT, h, w)
    roi_600 = _clamp_roi(ROI_F600_TAROT, h, w)

    sections: list[tuple[str, tuple[int, int, int, int], int]] = [
        ("FRAME 150 | PENTACLE / CROWN INK & PARCHMENT", roi_150, 150),
        ("FRAME 600 | SOLAR HALO / ROBE LINEWORK", roi_600, 600),
    ]

    prepared = []
    max_crop_w = 0
    for title, roi, fidx in sections:
        y0, y1, x0, x1 = roi
        b_yuv = orig_frames[fidx]
        a_yuv = recon_frames[fidx]
        b_rgb = yuv420p_to_rgb_bt709(*b_yuv)[y0:y1, x0:x1]
        a_rgb = yuv420p_to_rgb_bt709(*a_yuv)[y0:y1, x0:x1]
        d_rgb = _abs_diff_x8(b_rgb, a_rgb)
        stats = _compute_roi_metrics(b_yuv, a_yuv, b_rgb, a_rgb, roi)
        max_crop_w = max(max_crop_w, b_rgb.shape[1])
        prepared.append((title, roi, fidx, b_rgb, a_rgb, d_rgb, stats))

    col_w = max_crop_w * 4
    margin_x = 28
    gap_x = 24
    canvas_w = 2 * margin_x + 3 * col_w + 2 * gap_x
    header_h = 92
    footer_h = 44
    body_h = sum(52 + 10 + 28 + p[3].shape[0] + 18 + 28 + p[3].shape[0] * 4 + 28 for p in prepared)
    canvas_h = header_h + body_h + footer_h

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = BG_CANVAS

    fill_rect(canvas, 0, 0, canvas_w, header_h, BG_HEADER)
    draw_hline(canvas, 0, canvas_w, header_h - 1, BORDER_ACCENT)
    draw_text(
        canvas,
        margin_x,
        14,
        "HZV PROOF 1: TAROT INK EDGES & PARCHMENT TEXTURE (BT.709 | 1X + 4X NN)",
        color=TEXT_PRIMARY,
        scale=3,
    )
    draw_text(
        canvas,
        margin_x,
        54,
        f"ORIG: {orig_name}   |   RECON: {recon_name}   |   FRAMES: 150 & 600   |   DIFF GAIN: X8",
        color=TEXT_MUTED,
        scale=2,
    )

    y_cur = header_h + 18
    summary_stats: dict[str, Any] = {}
    for title, roi, fidx, b_rgb, a_rgb, d_rgb, stats in prepared:
        y0, y1, x0, x1 = roi
        full_title = f"{title}   [y:{y0}..{y1}, x:{x0}..{x1}] ({x1 - x0}x{y1 - y0}px)"
        stats_line = (
            f"MAE RGB: {stats['mae_rgb']:.2f}   MAX |dRGB|: {stats['max_rgb']:.0f}   "
            f"MAE Y: {stats['mae_y']:.2f}   MAE Cb/Cr: {stats['mae_cb']:.2f}/{stats['mae_cr']:.2f}"
        )
        y_cur = _render_triple_band(
            canvas,
            y_cur,
            margin_x,
            col_w,
            gap_x,
            full_title,
            stats_line,
            b_rgb,
            a_rgb,
            d_rgb,
            zoom_factor=4,
        )
        summary_stats[f"f{fidx}"] = stats

    draw_text(
        canvas,
        margin_x,
        canvas_h - 30,
        "PURE CPU BT.709 + NEAREST-NEIGHBOR 4X ZOOM (NO BLUR INTERPOLATION) | HZV VIDEO CODEC",
        color=TEXT_MUTED,
        scale=2,
    )
    save_png_rgb24(out_path, canvas)
    return {"path": str(out_path), "width": canvas_w, "height": canvas_h, "stats": summary_stats}


def render_proof_2_lyrics_chroma(
    out_path: pathlib.Path,
    orig_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    recon_frames: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    orig_name: str,
    recon_name: str,
) -> dict[str, Any]:
    """Genera hzv_proof_2_lyrics_chroma.png enfocada en letras y bordes croma 4:2:0."""
    h, w = orig_frames[150][0].shape
    sections: list[tuple[str, tuple[int, int, int, int], int]] = [
        ('ROW 1 (F150) | LYRIC PILL "afraid" (WHITE/INK CLEANUP)', _clamp_roi(ROI_F150_AFRAID, h, w), 150),
        ('ROW 2A (F600) | LYRIC PILL "undertow" (EDGES & ANTI-HALO)', _clamp_roi(ROI_F600_UNDERTOW, h, w), 600),
        ("ROW 2B (F600) | CARD RED/CYAN/YELLOW BORDERS (4:2:0 CHROMA CLEANUP)", _clamp_roi(ROI_F600_CHROMA, h, w), 600),
    ]

    prepared = []
    max_crop_w = 0
    for title, roi, fidx in sections:
        y0, y1, x0, x1 = roi
        b_yuv = orig_frames[fidx]
        a_yuv = recon_frames[fidx]
        b_rgb = yuv420p_to_rgb_bt709(*b_yuv)[y0:y1, x0:x1]
        a_rgb = yuv420p_to_rgb_bt709(*a_yuv)[y0:y1, x0:x1]
        d_rgb = _abs_diff_x8(b_rgb, a_rgb)
        stats = _compute_roi_metrics(b_yuv, a_yuv, b_rgb, a_rgb, roi)
        max_crop_w = max(max_crop_w, b_rgb.shape[1])
        prepared.append((title, roi, fidx, b_rgb, a_rgb, d_rgb, stats))

    col_w = max_crop_w * 4
    margin_x = 28
    gap_x = 24
    canvas_w = 2 * margin_x + 3 * col_w + 2 * gap_x
    header_h = 92
    footer_h = 44
    body_h = sum(52 + 10 + 28 + p[3].shape[0] + 18 + 28 + p[3].shape[0] * 4 + 28 for p in prepared)
    canvas_h = header_h + body_h + footer_h

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = BG_CANVAS

    fill_rect(canvas, 0, 0, canvas_w, header_h, BG_HEADER)
    draw_hline(canvas, 0, canvas_w, header_h - 1, BORDER_ACCENT)
    draw_text(
        canvas,
        margin_x,
        14,
        "HZV PROOF 2: LYRICS PILLS & 4:2:0 CHROMA EDGE CLEANUP (BT.709 | 1X + 4X NN)",
        color=TEXT_PRIMARY,
        scale=3,
    )
    draw_text(
        canvas,
        margin_x,
        54,
        f"ORIG: {orig_name}   |   RECON: {recon_name}   |   FRAMES: 150 & 600   |   DIFF GAIN: X8",
        color=TEXT_MUTED,
        scale=2,
    )

    y_cur = header_h + 18
    summary_stats: dict[str, Any] = {}
    for idx_s, (title, roi, fidx, b_rgb, a_rgb, d_rgb, stats) in enumerate(prepared):
        y0, y1, x0, x1 = roi
        full_title = f"{title}   [y:{y0}..{y1}, x:{x0}..{x1}] ({x1 - x0}x{y1 - y0}px)"
        stats_line = (
            f"MAE Y: {stats['mae_y']:.2f}   MAE Cb: {stats['mae_cb']:.2f}   "
            f"MAE Cr: {stats['mae_cr']:.2f}   MAE RGB: {stats['mae_rgb']:.2f}   MAX |dRGB|: {stats['max_rgb']:.0f}"
        )
        y_cur = _render_triple_band(
            canvas,
            y_cur,
            margin_x,
            col_w,
            gap_x,
            full_title,
            stats_line,
            b_rgb,
            a_rgb,
            d_rgb,
            zoom_factor=4,
        )
        summary_stats[f"roi_{idx_s}_{fidx}"] = stats

    draw_text(
        canvas,
        margin_x,
        canvas_h - 30,
        "4:2:0 CHROMA GUIDED BY LUMA + FIBER DEBLOCKING | PURE CPU PNG PROOF",
        color=TEXT_MUTED,
        scale=2,
    )
    save_png_rgb24(out_path, canvas)
    return {"path": str(out_path), "width": canvas_w, "height": canvas_h, "stats": summary_stats}


def _build_inferno_lut() -> np.ndarray:
    """Construye tabla LUT RGB (256, 3) estilo inferno en NumPy puro."""
    stops = np.array(
        [
            [0.00, 0, 0, 4],
            [0.14, 31, 12, 72],
            [0.29, 85, 15, 109],
            [0.43, 136, 34, 106],
            [0.57, 186, 54, 85],
            [0.71, 227, 89, 51],
            [0.86, 249, 140, 10],
            [1.00, 252, 255, 164],
        ],
        dtype=np.float32,
    )
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    r = np.interp(t, stops[:, 0], stops[:, 1])
    g = np.interp(t, stops[:, 0], stops[:, 2])
    b = np.interp(t, stops[:, 0], stops[:, 3])
    return np.clip(np.rint(np.stack((r, g, b), axis=-1)), 0, 255).astype(np.uint8)


def _build_diff_lut() -> np.ndarray:
    """LUT para mapa de ganancia/diferencia positiva (negro -> azul -> cian -> oro -> blanco)."""
    stops = np.array(
        [
            [0.00, 10, 12, 20],
            [0.22, 22, 58, 122],
            [0.48, 34, 168, 202],
            [0.75, 248, 198, 62],
            [1.00, 255, 252, 225],
        ],
        dtype=np.float32,
    )
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    r = np.interp(t, stops[:, 0], stops[:, 1])
    g = np.interp(t, stops[:, 0], stops[:, 2])
    b = np.interp(t, stops[:, 0], stops[:, 3])
    return np.clip(np.rint(np.stack((r, g, b), axis=-1)), 0, 255).astype(np.uint8)


def _compute_stft_mag_db(
    mono: np.ndarray,
    n_fft: int = STFT_N_FFT,
    hop: int = STFT_HOP,
) -> np.ndarray:
    """Calcula espectrograma STFT log-magnitud (dB) de forma [freq_bins, time_frames]."""
    if mono.size < n_fft:
        mono = np.pad(mono, (0, n_fft - mono.size), mode="constant")
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)))
    win_norm = 0.5 * float(np.sum(win))
    frames = np.lib.stride_tricks.sliding_window_view(mono, n_fft)[::hop]
    spec = np.fft.rfft(frames * win[None, :], axis=1)
    mag = np.abs(spec) / max(win_norm, 1e-12)
    db = 20.0 * np.log10(np.maximum(mag, 1e-7))
    return db.T.astype(np.float32)  # [freq_bins, time_frames]


def _resample_2d(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Reescala matriz 2D [H, W] -> [out_h, out_w] preservando energia en compresion temporal."""
    in_h, in_w = arr.shape
    if in_w > out_w:
        # Promedio por cubetas de tiempo antes de interpolar en frecuencia
        edges = np.linspace(0, in_w, out_w + 1, dtype=np.int64)
        pooled = np.empty((in_h, out_w), dtype=np.float32)
        for j in range(out_w):
            s0, s1 = int(edges[j]), max(int(edges[j]) + 1, int(edges[j + 1]))
            pooled[:, j] = np.mean(arr[:, s0:s1], axis=1)
        work = pooled
    else:
        xs = np.linspace(0.0, float(max(in_w - 1, 0)), out_w, dtype=np.float32)
        x0 = np.floor(xs).astype(np.int64)
        x1 = np.minimum(x0 + 1, in_w - 1)
        wx = (xs - x0)[None, :]
        work = arr[:, x0] * (1.0 - wx) + arr[:, x1] * wx

    ys = np.linspace(0.0, float(max(in_h - 1, 0)), out_h, dtype=np.float32)
    y0 = np.floor(ys).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_h - 1)
    wy = (ys - y0)[:, None]
    return work[y0, :] * (1.0 - wy) + work[y1, :] * wy


def _box_smooth_3x3(arr: np.ndarray) -> np.ndarray:
    p = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
    acc = (
        p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:]
        + p[1:-1, :-2] + p[1:-1, 1:-1] + p[1:-1, 2:]
        + p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:]
    )
    return (acc / 9.0).astype(np.float32)


def _compute_real_audio_metrics(
    orig_i16: np.ndarray,
    recon_i16: np.ndarray,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> dict[str, float | int]:
    """Calcula metricas reales sobre los flujos PCM16 completos (longitud comun)."""
    n_common = min(int(orig_i16.shape[0]), int(recon_i16.shape[0]))
    o_i16 = orig_i16[:n_common]
    r_i16 = recon_i16[:n_common]

    o_f = o_i16.astype(np.float64) / 32768.0
    r_f = r_i16.astype(np.float64) / 32768.0

    peak_before = float(max(abs(int(o_i16.min())), abs(int(o_i16.max())))) / 32768.0
    peak_after = float(max(abs(int(r_i16.min())), abs(int(r_i16.max())))) / 32768.0
    peak_dbfs_before = float(20.0 * np.log10(max(peak_before, 1e-12)))
    peak_dbfs_after = float(20.0 * np.log10(max(peak_after, 1e-12)))

    clipped_before = int(np.count_nonzero((o_i16 >= CLIP_INT16_THRESH) | (o_i16 <= -CLIP_INT16_THRESH)))
    clipped_after = int(np.count_nonzero((r_i16 >= CLIP_INT16_THRESH) | (r_i16 <= -CLIP_INT16_THRESH)))

    rms_before = float(np.sqrt(np.mean(o_f * o_f)))
    rms_after = float(np.sqrt(np.mean(r_f * r_f)))
    rms_delta_db = float(20.0 * np.log10((rms_after + 1e-12) / (rms_before + 1e-12)))

    # Energia HF 9.0 - 15.5 kHz sobre promedio estereo
    o_mono = np.mean(o_f, axis=1)
    r_mono = np.mean(r_f, axis=1)
    if o_mono.size < STFT_N_FFT:
        pad = STFT_N_FFT - o_mono.size
        o_mono = np.pad(o_mono, (0, pad))
        r_mono = np.pad(r_mono, (0, pad))
    win = 0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(STFT_N_FFT, dtype=np.float64) / float(STFT_N_FFT)))
    win_norm = 0.5 * float(np.sum(win))
    freqs = np.fft.rfftfreq(STFT_N_FFT, d=1.0 / float(sample_rate))
    hf_mask = (freqs >= 9000.0) & (freqs <= 15500.0)

    o_frames = np.lib.stride_tricks.sliding_window_view(o_mono, STFT_N_FFT)[::STFT_HOP]
    r_frames = np.lib.stride_tricks.sliding_window_view(r_mono, STFT_N_FFT)[::STFT_HOP]
    o_pow = (np.abs(np.fft.rfft(o_frames * win[None, :], axis=1)) / max(win_norm, 1e-12)) ** 2
    r_pow = (np.abs(np.fft.rfft(r_frames * win[None, :], axis=1)) / max(win_norm, 1e-12)) ** 2

    hf_e_before = float(np.mean(o_pow[:, hf_mask]))
    hf_e_after = float(np.mean(r_pow[:, hf_mask]))
    hf_db_before = float(10.0 * np.log10(max(hf_e_before, 1e-16)))
    hf_db_after = float(10.0 * np.log10(max(hf_e_after, 1e-16)))
    hf_delta_db = hf_db_after - hf_db_before

    return {
        "n_samples_common": n_common,
        "duration_s": float(n_common / float(sample_rate)),
        "peak_dbfs_before": peak_dbfs_before,
        "peak_dbfs_after": peak_dbfs_after,
        "clipped_samples_before": clipped_before,
        "clipped_samples_after": clipped_after,
        "rms_delta_db": rms_delta_db,
        "hf_9_155_db_before": hf_db_before,
        "hf_9_155_db_after": hf_db_after,
        "hf_9_155_delta_db": hf_delta_db,
    }


def _apply_lut(norm_0_1: np.ndarray, lut: np.ndarray) -> np.ndarray:
    idx = np.clip(np.rint(norm_0_1 * 255.0), 0, 255).astype(np.int32)
    return lut[idx]


def _draw_freq_grid_and_labels(
    canvas: np.ndarray,
    plot_x: int,
    plot_y: int,
    plot_w: int,
    plot_h: int,
    sr: int,
) -> None:
    nyquist = 0.5 * float(sr)
    marks = (
        (22000.0, "22 KHZ", TEXT_MUTED),
        (15500.0, "15.5 KHZ", TEXT_GOLD),
        (8500.0, "8.5 KHZ", TEXT_CYAN),
        (5000.0, "5 KHZ", TEXT_MUTED),
        (0.0, "0 KHZ", TEXT_MUTED),
    )
    for freq_hz, label, col in marks:
        frac = min(1.0, max(0.0, freq_hz / nyquist))
        yy = int(round(plot_y + (1.0 - frac) * float(plot_h - 1)))
        if 0.0 < freq_hz < nyquist:
            draw_hline(canvas, plot_x, plot_x + plot_w, yy, (195, 210, 230), dashed=True)
        tw, th = measure_text(label, scale=2)
        ly = max(plot_y, min(plot_y + plot_h - th - 2, yy - th // 2))
        draw_text(canvas, plot_x - tw - 14, ly, label, color=col, scale=2, bg=BG_BAR, pad=3)


def _draw_colorbar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    lut: np.ndarray,
    top_label: str,
    bot_label: str,
) -> None:
    grad = np.linspace(1.0, 0.0, h, dtype=np.float32)[:, None]
    bar = _apply_lut(np.repeat(grad, w, axis=1), lut)
    draw_rect_outline(canvas, x - 1, y - 1, x + w + 1, y + h + 1, BORDER_SUBTLE, 1)
    canvas[y : y + h, x : x + w] = bar
    draw_text(canvas, x + w + 10, y, top_label, color=TEXT_PRIMARY, scale=2, bg=BG_BAR, pad=2)
    draw_text(canvas, x + w + 10, y + h - 14, bot_label, color=TEXT_MUTED, scale=2, bg=BG_BAR, pad=2)


def render_proof_3_audio_spectrogram(
    out_path: pathlib.Path,
    orig_pcm: np.ndarray,
    recon_pcm: np.ndarray,
    orig_name: str,
    recon_name: str,
    sample_rate: int = AUDIO_SAMPLE_RATE,
) -> dict[str, Any]:
    """Genera hzv_proof_3_audio_spectrogram.png con STFT apilado, mapa diff y panel PCM."""
    metrics = _compute_real_audio_metrics(orig_pcm, recon_pcm, sample_rate=sample_rate)
    n_common = int(metrics["n_samples_common"])
    total_dur_s = float(metrics["duration_s"])

    # Ventana t=10s..45s si el clip alcanza 45s; si es mas corto, adapta limpiamente
    if total_dur_s >= 45.0:
        win_t0, win_t1 = 10.0, 45.0
    elif total_dur_s > 15.0:
        win_t0, win_t1 = min(10.0, total_dur_s * 0.2), total_dur_s
    else:
        win_t0, win_t1 = 0.0, total_dur_s

    s0 = max(0, min(n_common - 1, int(round(win_t0 * sample_rate))))
    s1 = max(s0 + 1, min(n_common, int(round(win_t1 * sample_rate))))
    o_mono = np.mean(orig_pcm[s0:s1].astype(np.float64) / 32768.0, axis=1)
    r_mono = np.mean(recon_pcm[s0:s1].astype(np.float64) / 32768.0, axis=1)

    spec_before_db = _compute_stft_mag_db(o_mono, n_fft=STFT_N_FFT, hop=STFT_HOP)
    spec_after_db = _compute_stft_mag_db(r_mono, n_fft=STFT_N_FFT, hop=STFT_HOP)

    plot_x = 152
    plot_w = 1480
    spec_h = 340
    diff_h = 240
    cb_w = 24
    margin_r = 150
    canvas_w = plot_x + plot_w + 24 + cb_w + margin_r
    header_h = 92
    gap_panel = 52
    metrics_h = 250
    footer_h = 40

    y_top_spec = header_h + 44
    y_mid_spec = y_top_spec + spec_h + gap_panel
    y_diff_spec = y_mid_spec + spec_h + gap_panel
    y_metrics = y_diff_spec + diff_h + 56
    canvas_h = y_metrics + metrics_h + footer_h

    canvas = np.empty((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:, :] = BG_CANVAS

    fill_rect(canvas, 0, 0, canvas_w, header_h, BG_HEADER)
    draw_hline(canvas, 0, canvas_w, header_h - 1, BORDER_ACCENT)
    draw_text(
        canvas,
        24,
        14,
        "HZV PROOF 3: AUDIO STFT SPECTROGRAM & RESTORATION METRICS (44.1 KHZ STEREO)",
        color=TEXT_PRIMARY,
        scale=3,
    )
    draw_text(
        canvas,
        24,
        54,
        (
            f"ORIG: {orig_name}   |   RECON: {recon_name}   |   "
            f"WINDOW: t={win_t0:.1f}s..{win_t1:.1f}s (TOTAL {total_dur_s:.1f}s)   |   N_FFT=2048 HOP=512"
        ),
        color=TEXT_MUTED,
        scale=2,
    )

    inferno = _build_inferno_lut()
    diff_lut = _build_diff_lut()

    # Rango comun en dB para comparar lealmente BEFORE vs AFTER
    db_max = max(-5.0, float(np.percentile(np.maximum(spec_before_db, spec_after_db), 99.7)))
    db_min = max(-105.0, db_max - 92.0)

    rs_before = _resample_2d(spec_before_db, spec_h, plot_w)[::-1, :]
    rs_after = _resample_2d(spec_after_db, spec_h, plot_w)[::-1, :]
    norm_before = np.clip((rs_before - db_min) / max(db_max - db_min, 1e-6), 0.0, 1.0)
    norm_after = np.clip((rs_after - db_min) / max(db_max - db_min, 1e-6), 0.0, 1.0)

    # Diferencia positiva suavizada (resalta restauracion armonica 9-15.5 kHz)
    pos_diff_raw = np.maximum(0.0, spec_after_db - spec_before_db)
    pos_diff = _resample_2d(pos_diff_raw, diff_h, plot_w)[::-1, :]
    pos_diff_sm = _box_smooth_3x3(pos_diff)
    diff_cap_db = max(12.0, min(30.0, float(np.percentile(pos_diff_sm, 99.5))))
    norm_diff = np.clip(pos_diff_sm / diff_cap_db, 0.0, 1.0)

    panels = (
        (y_top_spec, spec_h, norm_before, inferno, "BEFORE HE-AAC 57.5 KBPS (LOG-MAGNITUDE STFT 0..22.05 KHZ)", TEXT_CORAL, f"{db_max:+.0f}dB", f"{db_min:+.0f}dB"),
        (y_mid_spec, spec_h, norm_after, inferno, "AFTER HZV AUDIO RESTORED (DE-CLIP + SBR SMOOTH + 9-15.5 KHZ EXCITER)", TEXT_GREEN, f"{db_max:+.0f}dB", f"{db_min:+.0f}dB"),
        (y_diff_spec, diff_h, norm_diff, diff_lut, "POSITIVE GAIN / SMOOTHED DIFF MAP (MAX(0, AFTER - BEFORE) 3X3 SMOOTHED)", TEXT_CYAN, f"+{diff_cap_db:.0f}dB", "0 dB"),
    )

    for py, ph, norm_img, lut, title, tcolor, top_lbl, bot_lbl in panels:
        draw_text(canvas, plot_x, py - 28, title, color=tcolor, scale=2, bg=BG_BAR, pad=4)
        rgb_plot = _apply_lut(norm_img, lut)
        draw_rect_outline(canvas, plot_x - 2, py - 2, plot_x + plot_w + 2, py + ph + 2, BORDER_SUBTLE, 2)
        canvas[py : py + ph, plot_x : plot_x + plot_w] = rgb_plot
        _draw_freq_grid_and_labels(canvas, plot_x, py, plot_w, ph, sample_rate)
        _draw_colorbar(canvas, plot_x + plot_w + 20, py, cb_w, ph, lut, top_lbl, bot_lbl)

    # Marcas de tiempo en eje X bajo el tercer panel
    axis_y = y_diff_spec + diff_h + 10
    n_ticks = 8
    for ti in range(n_ticks):
        frac = float(ti) / float(n_ticks - 1)
        tx = int(round(plot_x + frac * float(plot_w - 1)))
        t_val = win_t0 + frac * (win_t1 - win_t0)
        lbl = f"{t_val:.1f}s"
        tw, _ = measure_text(lbl, scale=2)
        lx = max(plot_x, min(plot_x + plot_w - tw, tx - tw // 2))
        fill_rect(canvas, tx, y_diff_spec + diff_h, tx + 2, y_diff_spec + diff_h + 6, TEXT_MUTED)
        draw_text(canvas, lx, axis_y, lbl, color=TEXT_MUTED, scale=2)

    # Panel compacto de metricas calculadas desde los PCM reales
    panel_x0 = 24
    panel_x1 = canvas_w - 24
    fill_rect(canvas, panel_x0, y_metrics, panel_x1, y_metrics + metrics_h, BG_PANEL)
    draw_rect_outline(canvas, panel_x0, y_metrics, panel_x1, y_metrics + metrics_h, BORDER_ACCENT, 2)
    draw_text(
        canvas,
        panel_x0 + 16,
        y_metrics + 12,
        "OBJECTIVE PCM16 METRICS (COMPUTED DIRECTLY FROM FULL-TRACK 44.1 KHZ STEREO SAMPLES)",
        color=TEXT_GOLD,
        scale=2,
    )
    draw_hline(canvas, panel_x0 + 12, panel_x1 - 12, y_metrics + 36, BORDER_SUBTLE)

    # Dos columnas: izquierda = texto metrico exacto; derecha = barras visuales
    col_l_x = panel_x0 + 20
    col_r_x = panel_x0 + 830
    bx = col_r_x + 195
    bar_w = max(120, (panel_x1 - 195) - bx)

    rows = [
        (
            f"PEAK DBFS BEFORE / AFTER : {metrics['peak_dbfs_before']:+.2f} dBFS  ->  {metrics['peak_dbfs_after']:+.2f} dBFS",
            TEXT_PRIMARY,
            "PEAK HEADROOM",
            max(0.0, min(1.0, (float(metrics["peak_dbfs_after"]) + 12.0) / 12.0)),
            TEXT_GREEN if float(metrics["peak_dbfs_after"]) <= -0.49 else TEXT_GOLD,
            f"{metrics['peak_dbfs_after']:+.2f} dBFS",
        ),
        (
            f"CLIPPED SAMPLES (|X|>=0.985): {metrics['clipped_samples_before']}  ->  {metrics['clipped_samples_after']}",
            TEXT_PRIMARY,
            "CLIP REDUCTION",
            1.0 if int(metrics["clipped_samples_after"]) == 0 else max(
                0.05,
                1.0 - float(metrics["clipped_samples_after"]) / max(1.0, float(metrics["clipped_samples_before"])),
            ),
            TEXT_GREEN if int(metrics["clipped_samples_after"]) == 0 else TEXT_CORAL,
            f"{metrics['clipped_samples_after']} LEFT",
        ),
        (
            f"RMS DELTA DB             : {metrics['rms_delta_db']:+.3f} dB (LOUDNESS PRESERVATION)",
            TEXT_PRIMARY,
            "RMS DRIFT |DB|",
            max(0.0, min(1.0, abs(float(metrics["rms_delta_db"])) / 1.0)),
            TEXT_CYAN if abs(float(metrics["rms_delta_db"])) <= 0.5 else TEXT_CORAL,
            f"{metrics['rms_delta_db']:+.3f} dB",
        ),
        (
            f"HF 9-15.5 KHZ ENERGY     : {metrics['hf_9_155_db_before']:+.2f} dB  ->  "
            f"{metrics['hf_9_155_db_after']:+.2f} dB  ({metrics['hf_9_155_delta_db']:+.2f} dB)",
            TEXT_GOLD,
            "HF EXCITER GAIN",
            max(0.0, min(1.0, max(0.0, float(metrics["hf_9_155_delta_db"])) / 12.0)),
            TEXT_GOLD,
            f"{metrics['hf_9_155_delta_db']:+.2f} dB",
        ),
    ]

    for idx_r, (txt, tcol, b_lbl, b_frac, b_col, b_val) in enumerate(rows):
        ry = y_metrics + 54 + idx_r * 46
        draw_text(canvas, col_l_x, ry + 4, txt, color=tcol, scale=2)
        draw_text(canvas, col_r_x, ry + 4, b_lbl, color=TEXT_MUTED, scale=2)
        fill_rect(canvas, bx, ry + 2, bx + bar_w, ry + 22, BG_BAR)
        draw_rect_outline(canvas, bx, ry + 2, bx + bar_w, ry + 22, BORDER_SUBTLE, 1)
        fill_w = int(round(b_frac * float(bar_w - 4)))
        if fill_w > 0:
            fill_rect(canvas, bx + 2, ry + 4, bx + 2 + fill_w, ry + 20, b_col)
        draw_text(canvas, bx + bar_w + 14, ry + 4, b_val, color=b_col, scale=2)

    draw_text(
        canvas,
        24,
        canvas_h - 28,
        "PURE NUMPY STFT + INFERNO/MAGMA LUT | ZERO PIL / MATPLOTLIB / SCIPY | HZV VIDEO CODEC",
        color=TEXT_MUTED,
        scale=2,
    )
    save_png_rgb24(out_path, canvas)
    return {"path": str(out_path), "width": canvas_w, "height": canvas_h, "metrics": metrics}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Genera 3 PNGs de prueba visual/espectral (CPU puro) comparando MP4 original vs HZV reconstruido."
    )
    parser.add_argument("--orig", required=True, type=pathlib.Path, help="Ruta al MP4 original (p. ej. Instagram).")
    parser.add_argument("--recon", required=True, type=pathlib.Path, help="Ruta al MP4 reconstruido por HZV.")
    parser.add_argument("--out-dir", required=True, type=pathlib.Path, help="Directorio de salida para los 3 PNGs.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    orig_path = args.orig.resolve()
    recon_path = args.recon.resolve()
    out_dir = args.out_dir.resolve()

    if not orig_path.is_file():
        raise FileNotFoundError(f"No existe --orig: {orig_path}")
    if not recon_path.is_file():
        raise FileNotFoundError(f"No existe --recon: {recon_path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg, ffprobe = find_ffmpeg_tools()
    info_orig = probe_media(orig_path, ffprobe)
    info_recon = probe_media(recon_path, ffprobe)

    if (info_orig["width"], info_orig["height"]) != (info_recon["width"], info_recon["height"]):
        raise ValueError(
            f"Resolucion incompatible: orig={info_orig['width']}x{info_orig['height']} "
            f"vs recon={info_recon['width']}x{info_recon['height']}"
        )

    w, h = info_orig["width"], info_orig["height"]
    orig_frames = extract_yuv_frames_pipe(orig_path, ffmpeg, w, h, TARGET_FRAMES)
    recon_frames = extract_yuv_frames_pipe(recon_path, ffmpeg, w, h, TARGET_FRAMES)

    p1 = render_proof_1_tarot_edges(
        out_dir / "hzv_proof_1_tarot_edges.png",
        orig_frames,
        recon_frames,
        orig_path.name,
        recon_path.name,
    )
    p2 = render_proof_2_lyrics_chroma(
        out_dir / "hzv_proof_2_lyrics_chroma.png",
        orig_frames,
        recon_frames,
        orig_path.name,
        recon_path.name,
    )

    if not info_orig["has_audio"] or not info_recon["has_audio"]:
        raise RuntimeError("Se requieren flujos de audio en ambos MP4s para generar hzv_proof_3_audio_spectrogram.png")

    orig_pcm = extract_pcm16_pipe(orig_path, ffmpeg, sample_rate=AUDIO_SAMPLE_RATE, channels=AUDIO_CHANNELS)
    recon_pcm = extract_pcm16_pipe(recon_path, ffmpeg, sample_rate=AUDIO_SAMPLE_RATE, channels=AUDIO_CHANNELS)
    p3 = render_proof_3_audio_spectrogram(
        out_dir / "hzv_proof_3_audio_spectrogram.png",
        orig_pcm,
        recon_pcm,
        orig_path.name,
        recon_path.name,
        sample_rate=AUDIO_SAMPLE_RATE,
    )

    print(json.dumps({"proof_1": p1, "proof_2": p2, "proof_3": p3}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
