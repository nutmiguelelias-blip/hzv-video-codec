#!/usr/bin/env python3
"""HZV v2.0.0 — Universal Video + Audio Codec Engine (CUDA Multi-Arch + Bit-Exact C11 CPU + POSIX).

Co-Creator & Orchestrator: Miguel Elías Flores.
License: Apache-2.0.

Capacidades HZV v2.0.0:
  1. Retrocompatibilidad 100%: decodifica `.hzv` v1.1 (`mode=1 HZLG`, `mode=2 HZVG`),
     v1.2 (`mode=3 HZV2`, `HZAU`/`HZ2`) y v2.0 (`mode=4 HZV3`, `mode=5 HZL2`,
     `HZVM`, `HZAT`/`HZA2`, `HZVS`, `HZVI`/`HZVF`).
  2. Resoluciones universales (pares, no-multiplos 1920x1080/854x480/320x180 e IMPARES 321x181)
     y formatos de color `yuv420p`, `yuv422p`, `yuv444p`, `yuv420p10le` (10-bit HDR).
  3. Portabilidad total de hardware (`--device auto|cuda|cpu`):
     - CUDA Multi-Arquitectura: `cubin` sm_75 nativo + PTX JIT para RTX 30/40/50 (sm_80+).
     - Fallback CPU C11/AVX2 bit-exacto (`max_abs_pixel_diff == 0` vs CUDA) para Modo V
       8-bit/10-bit y FiberReconstructor.
  4. Portabilidad SO: Windows (`.dll`), Linux (`libhzv_native.so`), macOS (`libhzv_native.dylib`),
     autodeteccion dinamica de `ffmpeg`/`ffprobe` sin rutas fijas.
  5. Metadatos color/HDR (`HZVM`), VFR real (`pts_us`), multi-pista audio (`HZAT`/`HZA2`),
     subtitulos (`HZVS`), seeking instantaneo por keyframes (`HZVI` + `--ss`/`--duration`),
     modo pipe (`-`) y subcomando `hzv audio ...`.

Subcomandos CLI:
  encode | decode | reconstruct | audio | verify | bench
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import hashlib
import io
import json
import math
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Iterator

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import hzv_audio_restore as _audio_restore_mod  # noqa: E402
from hzv_audio_restore import compute_audio_metrics, restore_heaac_stereo  # noqa: E402

CUBIN_PATH = ROOT / "build" / "hzv_sm75.cubin"
PTX_PATH = ROOT / "build" / "hzv_sm75.ptx"


def find_native_lib_path() -> pathlib.Path:
    """Devuelve la ruta de la biblioteca nativa compartida segun el sistema operativo."""
    bdir = ROOT / "build"
    if sys.platform == "win32":
        return bdir / "hzv_native.dll"
    if sys.platform == "darwin":
        return bdir / "libhzv_native.dylib"
    return bdir / "libhzv_native.so"


NATIVE_DLL_PATH = find_native_lib_path()

HZV_VERSION = "2.0.0"
HZV_MAGIC = b"HZV1"
HZV_HDR_FMT = "<4sBBBBIIIIIIHHIQ"  # 4+1+1+1+1 + 6*4 + 2*2 + 4 + 8 = 48 bytes (+4B CRC = 52B)
HZV_HDR_BYTES = 52
HZV_MODE_L = 1
HZV_MODE_V = 2
HZV_MODE_V12 = 3
HZV_MODE_V20 = 4
HZV_MODE_L20 = 5

PIX_FMT_INFO: dict[str, dict[str, int]] = {
    "yuv420p":     {"id": 0, "bit_depth": 8,  "bps": 1, "sub_x": 2, "sub_y": 2},
    "yuv422p":     {"id": 1, "bit_depth": 8,  "bps": 1, "sub_x": 2, "sub_y": 1},
    "yuv444p":     {"id": 2, "bit_depth": 8,  "bps": 1, "sub_x": 1, "sub_y": 1},
    "yuv420p10le": {"id": 3, "bit_depth": 10, "bps": 2, "sub_x": 2, "sub_y": 2},
}
PIX_FMT_BY_ID: dict[int, str] = {v["id"]: k for k, v in PIX_FMT_INFO.items()}

QUALITY_PROFILES: dict[str, int] = {
    "master": 10,
    "balanced": 14,
    "compact": 18,
}


def _resolve_qp(qp: int | None, profile: str | None) -> int:
    """Resuelve QP efectivo: --qp explicito tiene precedencia sobre --profile (default balanced=14)."""
    if qp is not None:
        return int(qp)
    if profile is not None:
        return QUALITY_PROFILES[profile]
    return QUALITY_PROFILES["balanced"]


RECON_PRESETS: dict[str, dict[str, float | int]] = {
    "instagram": {
        "deblock_strength": 4,
        "sigma_noise": 0.5,
        "detail_boost": 0.0,
        "radius_max": 4.0,
        "motion_thresh": 7.0,
        "max_neighbor_w": 0.35,
        "chroma_sigma_y": 8.0,
        "chroma_sigma_c": 14.0,
        "chroma_radius": 4.0,
    },
    "suave": {
        "deblock_strength": 0,
        "sigma_noise": 0.4,
        "detail_boost": 0.0,
        "radius_max": 3.5,
        "motion_thresh": 6.0,
        "max_neighbor_w": 0.28,
        "chroma_sigma_y": 9.0,
        "chroma_sigma_c": 12.0,
        "chroma_radius": 3.0,
    },
}


def normalize_pix_fmt(raw_pix_fmt: str | None, requested: str = "auto") -> str:
    """Mapea un pix_fmt de ffprobe o usuario a uno de los 4 formatos universales HZV v2.0."""
    if requested and requested != "auto":
        if requested not in PIX_FMT_INFO:
            raise ValueError(f"pix_fmt no soportado: {requested}. Soportados: {sorted(PIX_FMT_INFO)}")
        return requested
    pf = (raw_pix_fmt or "yuv420p").lower().strip()
    if pf in PIX_FMT_INFO:
        return pf
    if "10" in pf or "p010" in pf or "12" in pf:
        return "yuv420p10le"
    if "444" in pf or pf.startswith(("rgb", "bgr", "gbr", "rgba", "bgra")):
        return "yuv444p"
    if "422" in pf:
        return "yuv422p"
    return "yuv420p"


def plane_geometry(width: int, height: int, pix_fmt: str) -> dict[str, int]:
    """Calcula dimensiones exactas por plano y tamanos en bytes (soporta impares y 8/10-bit)."""
    info = PIX_FMT_INFO[pix_fmt]
    cw = (width + info["sub_x"] - 1) // info["sub_x"]
    ch = (height + info["sub_y"] - 1) // info["sub_y"]
    bps = info["bps"]
    bd = info["bit_depth"]
    y_elems = width * height
    c_elems = cw * ch
    y_bytes = y_elems * bps
    c_bytes = c_elems * bps
    return {
        "w": width,
        "h": height,
        "cw": cw,
        "ch": ch,
        "bps": bps,
        "bit_depth": bd,
        "y_elems": y_elems,
        "c_elems": c_elems,
        "y_bytes": y_bytes,
        "c_bytes": c_bytes,
        "frame_bytes": y_bytes + 2 * c_bytes,
        "pad_wy": (width + 15) & ~15,
        "pad_hy": (height + 15) & ~15,
        "pad_wc": (cw + 15) & ~15,
        "pad_hc": (ch + 15) & ~15,
    }


def find_ffmpeg_tools() -> tuple[str, str]:
    """Localiza ffmpeg y ffprobe de forma portable en Windows, Linux y macOS."""
    exe_ffm = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
    exe_ffp = "ffprobe.exe" if sys.platform == "win32" else "ffprobe"

    # 1. Variable de entorno explicita HZV_FFMPEG_DIR
    env_dir = os.environ.get("HZV_FFMPEG_DIR")
    if env_dir:
        d = pathlib.Path(env_dir)
        f1, f2 = d / exe_ffm, d / exe_ffp
        if f1.is_file() and f2.is_file():
            return str(f1), str(f2)

    # 2. PATH del sistema
    w_ffm = shutil.which("ffmpeg")
    w_ffp = shutil.which("ffprobe")
    if w_ffm and w_ffp:
        return w_ffm, w_ffp

    # 3. Autodeteccion dinamica multiplataforma (sin rutas de usuario fijas)
    cand_dirs: list[pathlib.Path] = []
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            pattern = os.path.join(local_app, "Microsoft", "WinGet", "Packages", "Gyan.FFmpeg*", "*", "bin")
            for m in sorted(glob.glob(pattern), reverse=True):
                cand_dirs.append(pathlib.Path(m))
            pattern2 = os.path.join(local_app, "Microsoft", "WinGet", "Links")
            cand_dirs.append(pathlib.Path(pattern2))
        prog_files = os.environ.get("ProgramFiles", r"C:\Program Files")
        cand_dirs.extend([
            pathlib.Path(prog_files) / "ffmpeg" / "bin",
            pathlib.Path(os.environ.get("USERPROFILE", "")) / "scoop" / "shims",
            pathlib.Path(r"C:\ffmpeg\bin"),
        ])
    else:
        cand_dirs.extend([
            pathlib.Path("/opt/homebrew/bin"),
            pathlib.Path("/usr/local/bin"),
            pathlib.Path("/usr/bin"),
        ])

    for d in cand_dirs:
        f1, f2 = d / exe_ffm, d / exe_ffp
        if f1.is_file() and f2.is_file():
            return str(f1), str(f2)

    raise FileNotFoundError(
        "No se encontraron ffmpeg/ffprobe en HZV_FFMPEG_DIR, PATH ni ubicaciones estandar."
    )


def check_nvidia_gpu_guard() -> dict[str, Any]:
    """Inspecciona nvidia-smi antes de reservar CUDA y calcula el presupuesto seguro de VRAM."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.free,memory.total,power.limit,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
    except (FileNotFoundError, OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"nvidia-smi no disponible: {exc}") from exc
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"nvidia-smi fallo (rc={res.returncode}): {res.stderr.strip()}")
    line = res.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    free_mib = int(float(parts[1]))
    total_mib = int(float(parts[2]))

    apps_res = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    apps = [a.strip() for a in apps_res.stdout.splitlines() if a.strip()]
    restricted = free_mib < 2800
    vram_budget_mib = min(700, int(total_mib * 0.18)) if restricted else min(1536, int(free_mib * 0.65))

    def _safe_float(s: str, default: float | None = None) -> float | None:
        try:
            return float(s)
        except (ValueError, TypeError):
            return default

    return {
        "name": parts[0],
        "free_mib": free_mib,
        "total_mib": total_mib,
        "power_limit_w": _safe_float(parts[3], None),
        "temp_c": int(float(parts[4])) if _safe_float(parts[4], None) is not None else -1,
        "active_compute_apps": apps,
        "restricted_mode": restricted,
        "vram_budget_mib": vram_budget_mib,
    }


def _parse_ratio_str(s: str | None, default: tuple[int, int] = (30, 1)) -> tuple[int, int]:
    if not s:
        return default
    if "/" in s:
        a, b = s.split("/", 1)
        try:
            na, nb = int(a), int(b)
            if na > 0 and nb > 0:
                return na, nb
        except ValueError:
            pass
        return default
    try:
        v = float(s)
        if v > 0:
            return int(round(v * 1000)), 1000
    except ValueError:
        pass
    return default


def ffprobe_media(path: pathlib.Path) -> dict[str, Any]:
    """Obtiene metadatos completos de video, color/HDR, VFR, multi-audio y subtitulos via ffprobe."""
    _, ffprobe = find_ffmpeg_tools()
    cmd = [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    s_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    if v_stream is None:
        raise ValueError(f"Sin flujo de video en {path}")

    r_num, r_den = _parse_ratio_str(v_stream.get("r_frame_rate"), (30, 1))
    avg_num, avg_den = _parse_ratio_str(v_stream.get("avg_frame_rate"), (r_num, r_den))
    fps_num, fps_den = (avg_num, avg_den) if avg_num > 0 and avg_den > 0 else (r_num, r_den)
    r_fps = r_num / max(1, r_den)
    avg_fps = avg_num / max(1, avg_den)
    is_vfr_hint = abs(r_fps - avg_fps) > 0.05

    tb_num, tb_den = _parse_ratio_str(v_stream.get("time_base"), (1, 1000000))
    nb_frames = int(v_stream["nb_frames"]) if v_stream.get("nb_frames") and str(v_stream["nb_frames"]).isdigit() else 0

    rotation = 0
    v_tags = v_stream.get("tags") or {}
    if "rotate" in v_tags:
        try:
            rotation = int(float(v_tags["rotate"])) % 360
        except ValueError:
            rotation = 0
    for sd in v_stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = int(round(float(sd["rotation"]))) % 360
            except (ValueError, TypeError):
                pass

    audio_tracks: list[dict[str, Any]] = []
    for a_pos, s in enumerate(a_streams):
        tags = s.get("tags") or {}
        audio_tracks.append({
            "track_id": a_pos,
            "stream_index": int(s.get("index", a_pos)),
            "codec": s.get("codec_name", ""),
            "sample_rate": int(s.get("sample_rate") or 48000),
            "channels": int(s.get("channels") or 2),
            "channel_layout": s.get("channel_layout", ""),
            "sample_fmt": s.get("sample_fmt", "s16"),
            "bits_per_raw_sample": int(s.get("bits_per_raw_sample") or 0),
            "lang": tags.get("language", "und"),
            "title": tags.get("title", ""),
        })

    subtitle_tracks: list[dict[str, Any]] = []
    text_sub_codecs = {"subrip", "srt", "ass", "ssa", "webvtt", "mov_text", "text"}
    for s_pos, s in enumerate(s_streams):
        sc = (s.get("codec_name") or "").lower()
        if sc in text_sub_codecs:
            tags = s.get("tags") or {}
            subtitle_tracks.append({
                "track_id": len(subtitle_tracks),
                "sub_pos": s_pos,
                "stream_index": int(s.get("index", s_pos)),
                "codec": sc,
                "lang": tags.get("language", "und"),
                "title": tags.get("title", ""),
            })

    a0 = audio_tracks[0] if audio_tracks else None
    return {
        "width": int(v_stream["width"]),
        "height": int(v_stream["height"]),
        "pix_fmt": v_stream.get("pix_fmt", "yuv420p"),
        "v_codec": v_stream.get("codec_name", ""),
        "fps_num": fps_num,
        "fps_den": fps_den,
        "fps": fps_num / fps_den,
        "r_fps": r_fps,
        "avg_fps": avg_fps,
        "is_vfr": is_vfr_hint,
        "time_base_num": tb_num,
        "time_base_den": tb_den,
        "color_primaries": v_stream.get("color_primaries", "unknown"),
        "color_trc": v_stream.get("color_transfer", "unknown"),
        "colorspace": v_stream.get("color_space", "unknown"),
        "color_range": v_stream.get("color_range", "unknown"),
        "sar": v_stream.get("sample_aspect_ratio", "1:1"),
        "rotation": rotation,
        "nb_frames": nb_frames,
        "duration_s": float(info.get("format", {}).get("duration", 0.0) or 0.0),
        "size_bytes": int(path.stat().st_size),
        "has_audio": len(audio_tracks) > 0,
        "a_codec": a0["codec"] if a0 else "",
        "sample_rate": a0["sample_rate"] if a0 else 0,
        "channels": a0["channels"] if a0 else 0,
        "audio_tracks": audio_tracks,
        "subtitle_tracks": subtitle_tracks,
    }


def extract_video_pts_us(path: pathlib.Path, fps: float, max_frames: int = 0) -> tuple[list[int], bool]:
    """Extrae timestamps reales de presentacion (`pts_us`) y detecta VFR real via ffprobe."""
    _, ffprobe = find_ffmpeg_tools()
    cmd = [
        ffprobe, "-v", "error", "-select_streams", "v:0",
        "-show_entries", "packet=pts_time,dts_time",
        "-of", "csv=p=0", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    pts_list: list[int] = []
    if res.returncode == 0 and res.stdout.strip():
        for line in res.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            val_s = ""
            for p in parts:
                if p and p != "N/A":
                    val_s = p
                    break
            if val_s:
                try:
                    pts_list.append(int(round(float(val_s) * 1_000_000.0)))
                except ValueError:
                    pass
    if pts_list:
        pts_list.sort()
        if max_frames > 0:
            pts_list = pts_list[:max_frames]
        is_vfr = False
        if len(pts_list) >= 3:
            deltas = [pts_list[i + 1] - pts_list[i] for i in range(len(pts_list) - 1) if pts_list[i + 1] > pts_list[i]]
            if deltas and (max(deltas) - min(deltas)) > 2500:
                is_vfr = True
        return pts_list, is_vfr
    return [], False


def read_exact(stream: Any, nbytes: int) -> bytes:
    """Lee exactamente nbytes de un pipe binario salvo EOF limpio."""
    chunks: list[bytes] = []
    rem = nbytes
    while rem > 0:
        chunk = stream.read(rem)
        if not chunk:
            break
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def _pick_tile_shape(w: int, h: int) -> tuple[int, int]:
    """Elige geometria de tile de exactamente 256 pixeles que divide limpiamente W x H."""
    for tw, th in ((16, 16), (8, 32), (32, 8)):
        if w % tw == 0 and h % th == 0:
            return tw, th
    raise ValueError(f"Dimensiones de plano {w}x{h} no divisibles por tiles 256px (16x16, 8x32 o 32x8)")


def _modev_padded_dims(w: int, h: int) -> tuple[int, int]:
    """Calcula dimensiones pares alineadas para Modo V v1.1 (0 overhead en 720x1280; 1920x1080 -> 1920x1088)."""
    if w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"Modo V v1.1 requiere dimensiones YUV420p pares, recibido {w}x{h}")
    pad_w = (w + 15) & ~15
    if (pad_w // 2) % 16 == 0:
        pad_h = (h + 31) & ~31
    else:
        pad_h = (h + 63) & ~63
    return pad_w, pad_h


def _modev12_padded_dims(w: int, h: int) -> tuple[int, int]:
    """Alinea dimensiones pares a multiplos de 32 para Modo V v1.2.0 (16x16 exacto en Y, U y V)."""
    if w % 2 != 0 or h % 2 != 0:
        raise ValueError(f"Modo V v1.2 requiere dimensiones YUV420p pares, recibido {w}x{h}")
    pad_w = (w + 31) & ~31
    pad_h = (h + 31) & ~31
    return pad_w, pad_h


def _vida_q_to_lambda(quality: int) -> float:
    """Mapeo exponencial suave de --vida-q (10..100) a multiplicador Lagrangiano lambda_P_Y."""
    q = max(10, min(100, int(quality)))
    return float(80.0 * math.exp(-0.042 * (q - 80)))


class HzvV12SubSizes(ctypes.Structure):
    _fields_ = [
        ("header_crc_bytes", ctypes.c_uint32),
        ("tiers_bytes", ctypes.c_uint32),
        ("mv_bytes", ctypes.c_uint32),
        ("dc_bytes", ctypes.c_uint32),
        ("sb_scales_bytes", ctypes.c_uint32),
        ("ac_bytes", ctypes.c_uint32),
        ("total_bytes", ctypes.c_uint32),
    ]


def _pad_plane_edge(plane: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Rellena un plano 2D (uint8 o uint16) por replicacion de borde (edge) hasta (target_h, target_w)."""
    ph, pw = plane.shape
    if ph == target_h and pw == target_w:
        return np.ascontiguousarray(plane)
    return np.ascontiguousarray(np.pad(plane, ((0, target_h - ph), (0, target_w - pw)), mode="edge"))


class HzvNativeBridge:
    """Enlace ctypes portable a hzv_native (.dll / .so / .dylib): C11 + AVX2 + CPU v2.0 + HZ2/HZA2."""

    def __init__(self, dll_path: pathlib.Path | None = None):
        if dll_path is None:
            dll_path = find_native_lib_path()
        if not dll_path.is_file():
            raise FileNotFoundError(f"Falta biblioteca nativa: {dll_path}")
        self.lib_path = dll_path
        lib_dir = str(dll_path.parent)
        try:
            os.add_dll_directory(lib_dir)
        except (OSError, AttributeError):
            pass
        self.lib = ctypes.CDLL(str(dll_path))
        self._bind()
        rc = self.lib.hzv_native_init()
        if rc != 0:
            raise RuntimeError(f"hzv_native_init fallo rc={rc}")

    def _bind(self) -> None:
        l = self.lib
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_f32_p = ctypes.POINTER(ctypes.c_float)
        c_sub_p = ctypes.POINTER(HzvV12SubSizes)

        l.hzv_native_init.argtypes = []
        l.hzv_native_init.restype = ctypes.c_int
        l.hzv_crc32_mem.argtypes = [c_u8_p, ctypes.c_size_t]
        l.hzv_crc32_mem.restype = ctypes.c_uint32
        l.hzv_native_free.argtypes = [ctypes.c_void_p]
        l.hzv_native_free.restype = None

        l.hz2_free.argtypes = [ctypes.c_void_p]
        l.hz2_free.restype = None
        l.hz2_encode_pcm16_mem.argtypes = [
            c_i16_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hz2_encode_pcm16_mem.restype = ctypes.c_int
        l.hz2_decode_pcm16_mem.argtypes = [
            c_u8_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32),
        ]
        l.hz2_decode_pcm16_mem.restype = ctypes.c_int

        # Modo L v1.1 legacy
        l.hzv_encode_lossless_batch_mt.argtypes = [
            c_u8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hzv_encode_lossless_batch_mt.restype = ctypes.c_int
        l.hzv_decode_lossless_batch_mt.argtypes = [
            c_u8_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u8_p, ctypes.POINTER(ctypes.c_int),
        ]
        l.hzv_decode_lossless_batch_mt.restype = ctypes.c_int

        # Modo L v2.0 universal (HZL2: par/impar, 4:2:0/4:2:2/4:4:4, 8-bit y 10-bit)
        l.hzv_encode_lossless_v2_batch_mt.argtypes = [
            c_u8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hzv_encode_lossless_v2_batch_mt.restype = ctypes.c_int
        l.hzv_decode_lossless_v2_batch_mt.argtypes = [
            c_u8_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, c_u8_p, ctypes.POINTER(ctypes.c_int),
        ]
        l.hzv_decode_lossless_v2_batch_mt.restype = ctypes.c_int

        # Modo V v1.1
        l.hzv_modev_asklargest_assign.argtypes = [
            c_f32_p, c_i16_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, c_u8_p,
        ]
        l.hzv_modev_asklargest_assign.restype = ctypes.c_int
        l.hzv_modev_pack_plane.argtypes = [
            c_u8_p, c_i16_p, c_u16_p, c_u16_p, c_u32_p, c_u32_p, c_u32_p,
            ctypes.c_int, c_u8_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t),
        ]
        l.hzv_modev_pack_plane.restype = ctypes.c_int
        l.hzv_modev_unpack_plane.argtypes = [
            c_u8_p, ctypes.c_size_t, ctypes.c_int,
            c_u8_p, c_i16_p, c_u16_p, c_u16_p, c_u32_p, c_u32_p, c_u32_p,
        ]
        l.hzv_modev_unpack_plane.restype = ctypes.c_int

        # Entropia v1.2 / v2.0 Range Coder + CRC-32
        l.hzv_v12_hist64_l1.argtypes = [c_u8_p, c_u8_p, ctypes.c_size_t]
        l.hzv_v12_hist64_l1.restype = ctypes.c_float
        l.hzv_v12_compact_frame.argtypes = [
            ctypes.c_uint32, c_u8_p, c_u16_p, c_u8_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_u32_p,
        ]
        l.hzv_v12_compact_frame.restype = ctypes.c_int32
        l.hzv_v12_expand_frame.argtypes = [
            ctypes.c_uint32, c_u8_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_u32_p, c_u16_p, c_u8_p,
        ]
        l.hzv_v12_expand_frame.restype = ctypes.c_int32
        l.hzv_v12_encode_plane_gop.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u32_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_u8_p, ctypes.c_uint32, c_sub_p,
        ]
        l.hzv_v12_encode_plane_gop.restype = ctypes.c_int32
        l.hzv_v12_peek_plane_gop.argtypes = [
            c_u8_p, ctypes.c_uint32, c_u32_p, c_u32_p, c_u32_p, c_u32_p,
        ]
        l.hzv_v12_peek_plane_gop.restype = ctypes.c_int32
        l.hzv_v12_decode_plane_gop.argtypes = [
            c_u8_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u32_p,
            c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u8_p,
            c_sub_p,
        ]
        l.hzv_v12_decode_plane_gop.restype = ctypes.c_int32

        # Motor CPU v2.0 C11 bit-exacto (8-bit, 10-bit, v1.1 legacy decode, FiberReconstructor)
        l.hzv_cpu_count.argtypes = []
        l.hzv_cpu_count.restype = ctypes.c_int
        l.hzv_cpu_hist64_l1_u16.argtypes = [c_u16_p, c_u16_p, ctypes.c_size_t, ctypes.c_int]
        l.hzv_cpu_hist64_l1_u16.restype = ctypes.c_float

        l.hzv_cpu_modev12_me_plane_u8.argtypes = [
            c_u8_p, c_u8_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p, c_u32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev12_me_plane_u8.restype = ctypes.c_int
        l.hzv_cpu_modev12_encode_plane_u8.argtypes = [
            c_u8_p, c_u8_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p,
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev12_encode_plane_u8.restype = ctypes.c_int
        l.hzv_cpu_modev12_decode_plane_u8.argtypes = [
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u16_p, c_u8_p, c_u8_p, c_u8_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev12_decode_plane_u8.restype = ctypes.c_int

        l.hzv_cpu_modev20_me_plane_u16.argtypes = [
            c_u16_p, c_u16_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p, c_u32_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev20_me_plane_u16.restype = ctypes.c_int
        l.hzv_cpu_modev20_encode_plane_u16.argtypes = [
            c_u16_p, c_u16_p, c_i8_p, c_i8_p, c_i8_p, c_i8_p,
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev20_encode_plane_u16.restype = ctypes.c_int
        l.hzv_cpu_modev20_decode_plane_u16.argtypes = [
            c_u8_p, c_i8_p, c_i8_p, c_i16_p, c_u8_p, c_u16_p, c_u8_p, c_u16_p, c_u16_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev20_decode_plane_u16.restype = ctypes.c_int

        l.hzv_cpu_modev11_decode_plane_u8.argtypes = [
            c_u8_p, c_u8_p, c_i16_p, c_u16_p, c_u16_p, c_u32_p, c_u32_p, c_u32_p, c_u8_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        l.hzv_cpu_modev11_decode_plane_u8.restype = ctypes.c_int

        l.hzv_cpu_reconstruct_batch.argtypes = [
            c_u8_p, c_u8_p, c_u8_p, c_u8_p, c_u8_p, c_u8_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_int,
        ]
        l.hzv_cpu_reconstruct_batch.restype = ctypes.c_int

    def cpu_count(self) -> int:
        return max(1, int(self.lib.hzv_cpu_count()))

    def hist64_l1(self, y_cur: np.ndarray, y_prev: np.ndarray) -> float:
        ac = np.ascontiguousarray(y_cur, dtype=np.uint8)
        ap = np.ascontiguousarray(y_prev, dtype=np.uint8)
        return float(
            self.lib.hzv_v12_hist64_l1(
                ac.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ac.size,
            )
        )

    def hist64_l1_u16(self, y_cur: np.ndarray, y_prev: np.ndarray, bit_depth: int = 10) -> float:
        ac = np.ascontiguousarray(y_cur, dtype=np.uint16)
        ap = np.ascontiguousarray(y_prev, dtype=np.uint16)
        return float(
            self.lib.hzv_cpu_hist64_l1_u16(
                ac.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ap.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ac.size,
                int(bit_depth),
            )
        )

    def crc32(self, data: bytes | bytearray | memoryview | np.ndarray) -> int:
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size == 0:
            return 0
        return int(self.lib.hzv_crc32_mem(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size))

    def hz2_encode(self, pcm_i16: np.ndarray, sample_rate: int) -> bytes:
        pcm = np.ascontiguousarray(pcm_i16, dtype=np.int16)
        channels = 1 if pcm.ndim == 1 else int(pcm.shape[1])
        frames = int(pcm.shape[0])
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self.lib.hz2_encode_pcm16_mem(
            pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            frames, channels, sample_rate,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"hz2_encode_pcm16_mem fallo rc={rc}")
        try:
            return ctypes.string_at(out_ptr.value, out_len.value)
        finally:
            self.lib.hz2_free(out_ptr)

    def hz2_decode(self, blob: bytes) -> tuple[np.ndarray, int]:
        arr = np.frombuffer(blob, dtype=np.uint8)
        out_ptr = ctypes.c_void_p()
        out_frames = ctypes.c_size_t()
        out_ch = ctypes.c_int()
        out_sr = ctypes.c_uint32()
        rc = self.lib.hz2_decode_pcm16_mem(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size,
            ctypes.byref(out_ptr), ctypes.byref(out_frames),
            ctypes.byref(out_ch), ctypes.byref(out_sr),
        )
        if rc != 0:
            raise RuntimeError(f"hz2_decode_pcm16_mem fallo rc={rc} (corrupcion/CRC si rc<0)")
        try:
            n_samp = int(out_frames.value) * int(out_ch.value)
            raw = ctypes.string_at(out_ptr.value, n_samp * 2)
            pcm = np.frombuffer(raw, dtype=np.int16).reshape(int(out_frames.value), int(out_ch.value)).copy()
            return pcm, int(out_sr.value)
        finally:
            self.lib.hz2_free(out_ptr)

    def encode_lossless_batch(
        self, yuv_batch: np.ndarray, width: int, height: int, gop_size: int = 16, n_threads: int = 0
    ) -> bytes:
        arr = np.ascontiguousarray(yuv_batch, dtype=np.uint8)
        n_frames = int(arr.shape[0])
        if n_threads <= 0:
            n_threads = min(12, max(1, os.cpu_count() or 4))
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self.lib.hzv_encode_lossless_batch_mt(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_frames, width, height, gop_size, n_threads,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"hzv_encode_lossless_batch_mt fallo rc={rc}")
        try:
            return ctypes.string_at(out_ptr.value, out_len.value)
        finally:
            self.lib.hzv_native_free(out_ptr)

    def decode_lossless_batch(
        self, blob: bytes, n_frames_expected: int, width: int, height: int, n_threads: int = 0
    ) -> np.ndarray:
        arr = np.frombuffer(blob, dtype=np.uint8)
        if n_threads <= 0:
            n_threads = min(12, max(1, os.cpu_count() or 4))
        frame_bytes = (width * height * 3) // 2
        out = np.empty((n_frames_expected, frame_bytes), dtype=np.uint8)
        out_n = ctypes.c_int()
        rc = self.lib.hzv_decode_lossless_batch_mt(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size,
            width, height, n_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(out_n),
        )
        if rc == -2:
            raise ValueError("CRC-32 invalido en bloque lossless Modo L (HZLB)")
        if rc != 0 or out_n.value != n_frames_expected:
            raise RuntimeError(f"hzv_decode_lossless_batch_mt fallo rc={rc}, out={out_n.value}")
        return out

    def encode_lossless_v2_batch(
        self,
        raw_frames: np.ndarray,
        width: int,
        height: int,
        chroma_w: int,
        chroma_h: int,
        bit_depth: int = 8,
        gop_size: int = 16,
        n_threads: int = 0,
    ) -> bytes:
        arr = np.ascontiguousarray(raw_frames, dtype=np.uint8)
        n_frames = int(arr.shape[0])
        if n_threads <= 0:
            n_threads = min(12, max(1, os.cpu_count() or 4))
        out_ptr = ctypes.c_void_p()
        out_len = ctypes.c_size_t()
        rc = self.lib.hzv_encode_lossless_v2_batch_mt(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_frames, width, height, chroma_w, chroma_h, bit_depth, gop_size, n_threads,
            ctypes.byref(out_ptr), ctypes.byref(out_len),
        )
        if rc != 0:
            raise RuntimeError(f"hzv_encode_lossless_v2_batch_mt fallo rc={rc}")
        try:
            return ctypes.string_at(out_ptr.value, out_len.value)
        finally:
            self.lib.hzv_native_free(out_ptr)

    def decode_lossless_v2_batch(
        self,
        blob: bytes,
        n_frames_expected: int,
        width: int,
        height: int,
        chroma_w: int,
        chroma_h: int,
        bit_depth: int = 8,
        n_threads: int = 0,
    ) -> np.ndarray:
        arr = np.frombuffer(blob, dtype=np.uint8)
        if n_threads <= 0:
            n_threads = min(12, max(1, os.cpu_count() or 4))
        bps = 2 if bit_depth > 8 else 1
        frame_bytes = (width * height + 2 * chroma_w * chroma_h) * bps
        out = np.empty((n_frames_expected, frame_bytes), dtype=np.uint8)
        out_n = ctypes.c_int()
        rc = self.lib.hzv_decode_lossless_v2_batch_mt(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.size,
            width, height, chroma_w, chroma_h, bit_depth, n_threads,
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), ctypes.byref(out_n),
        )
        if rc == -2:
            raise ValueError("CRC-32 invalido en bloque lossless Modo L v2.0 (HZL2)")
        if rc != 0 or out_n.value != n_frames_expected:
            raise RuntimeError(f"hzv_decode_lossless_v2_batch_mt fallo rc={rc}, out={out_n.value}")
        return out


class CudaSm75Runtime:
    """Driver API directo sobre nvcuda.dll / libcuda.so.1 con soporte sm_75 cubin + PTX JIT sm_80+."""

    _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
    _CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76

    def __init__(self, cubin_path: pathlib.Path = CUBIN_PATH, ptx_path: pathlib.Path = PTX_PATH):
        self.guard = check_nvidia_gpu_guard()
        if sys.platform == "win32":
            self.cu = ctypes.WinDLL("nvcuda.dll")
        elif sys.platform.startswith("linux"):
            self.cu = ctypes.CDLL("libcuda.so.1")
        else:
            raise RuntimeError(f"CUDA no soportado en plataforma {sys.platform}")
        self._bind()
        self._check(self.cu.cuInit(0), "cuInit")
        dev = ctypes.c_int()
        self._check(self.cu.cuDeviceGet(ctypes.byref(dev), 0), "cuDeviceGet")
        self.dev = dev

        major = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        self._check(
            self.cu.cuDeviceGetAttribute(
                ctypes.byref(major), self._CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, self.dev
            ),
            "cuDeviceGetAttribute(MAJOR)",
        )
        self._check(
            self.cu.cuDeviceGetAttribute(
                ctypes.byref(minor), self._CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, self.dev
            ),
            "cuDeviceGetAttribute(MINOR)",
        )
        self.compute_capability = (int(major.value), int(minor.value))

        self.ctx = ctypes.c_void_p()
        self._check(self.cu.cuCtxCreate_v2(ctypes.byref(self.ctx), 0, self.dev), "cuCtxCreate_v2")
        self.mod = ctypes.c_void_p()

        if self.compute_capability == (7, 5) and cubin_path.is_file():
            self._check(self.cu.cuModuleLoad(ctypes.byref(self.mod), str(cubin_path).encode("utf-8")), "cuModuleLoad")
            self.load_mode = "cubin_sm75"
        elif self.compute_capability >= (7, 5) and ptx_path.is_file():
            ptx_bytes = ptx_path.read_bytes() + b"\x00"
            self._check(self.cu.cuModuleLoadData(ctypes.byref(self.mod), ptx_bytes), "cuModuleLoadData(PTX_JIT)")
            self.load_mode = f"ptx_jit_sm_{self.compute_capability[0]}{self.compute_capability[1]}"
        elif cubin_path.is_file():
            self._check(self.cu.cuModuleLoad(ctypes.byref(self.mod), str(cubin_path).encode("utf-8")), "cuModuleLoad")
            self.load_mode = "cubin_fallback"
        else:
            self.cu.cuCtxDestroy_v2(self.ctx)
            self.ctx = None
            raise FileNotFoundError(f"Faltan cubin ({cubin_path}) y ptx ({ptx_path})")

        self.funcs: dict[str, ctypes.c_void_p] = {}
        self.allocated_bytes = 0
        self.budget_bytes = int(self.guard["vram_budget_mib"]) * 1024 * 1024
        self._allocs: list[int] = []

    def _bind(self) -> None:
        c = self.cu
        c.cuInit.argtypes = [ctypes.c_uint]
        c.cuInit.restype = ctypes.c_int
        c.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        c.cuDeviceGet.restype = ctypes.c_int
        c.cuDeviceGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        c.cuDeviceGetAttribute.restype = ctypes.c_int
        c.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
        c.cuCtxCreate_v2.restype = ctypes.c_int
        c.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
        c.cuCtxSetCurrent.restype = ctypes.c_int
        c.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuCtxDestroy_v2.restype = ctypes.c_int
        c.cuCtxSynchronize.argtypes = []
        c.cuCtxSynchronize.restype = ctypes.c_int
        c.cuModuleLoad.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        c.cuModuleLoad.restype = ctypes.c_int
        c.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        c.cuModuleLoadData.restype = ctypes.c_int
        c.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        c.cuModuleGetFunction.restype = ctypes.c_int
        c.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
        c.cuMemAlloc_v2.restype = ctypes.c_int
        c.cuMemFree_v2.argtypes = [ctypes.c_uint64]
        c.cuMemFree_v2.restype = ctypes.c_int
        c.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
        c.cuMemcpyHtoD_v2.restype = ctypes.c_int
        c.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
        c.cuMemcpyDtoH_v2.restype = ctypes.c_int
        c.cuMemcpyDtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_uint64, ctypes.c_size_t]
        c.cuMemcpyDtoD_v2.restype = ctypes.c_int
        c.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p),
        ]
        c.cuLaunchKernel.restype = ctypes.c_int
        c.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
        c.cuEventCreate.restype = ctypes.c_int
        c.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]
        c.cuEventDestroy_v2.restype = ctypes.c_int
        c.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        c.cuEventRecord.restype = ctypes.c_int
        c.cuEventSynchronize.argtypes = [ctypes.c_void_p]
        c.cuEventSynchronize.restype = ctypes.c_int
        c.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
        c.cuEventElapsedTime.restype = ctypes.c_int

    @staticmethod
    def _check(rc: int, name: str) -> None:
        if rc != 0:
            raise RuntimeError(f"CUDA error {name}: code={rc}")

    def ensure_current(self) -> None:
        if getattr(self, "ctx", None):
            self._check(self.cu.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def get_func(self, name: str) -> ctypes.c_void_p:
        self.ensure_current()
        if name not in self.funcs:
            fn = ctypes.c_void_p()
            self._check(self.cu.cuModuleGetFunction(ctypes.byref(fn), self.mod, name.encode("utf-8")), f"GetFunc({name})")
            self.funcs[name] = fn
        return self.funcs[name]

    def alloc(self, nbytes: int) -> ctypes.c_uint64:
        self.ensure_current()
        size = max(256, int(nbytes))
        if self.allocated_bytes + size > self.budget_bytes:
            raise MemoryError(
                f"Presupuesto seguro VRAM excedido ({(self.allocated_bytes + size) / 1048576:.1f} MiB > "
                f"{self.budget_bytes / 1048576:.1f} MiB)"
            )
        ptr = ctypes.c_uint64()
        self._check(self.cu.cuMemAlloc_v2(ctypes.byref(ptr), size), "cuMemAlloc_v2")
        self.allocated_bytes += size
        self._allocs.append(ptr.value)
        return ptr

    def htod(self, dst_dev: ctypes.c_uint64, arr: np.ndarray) -> None:
        self.ensure_current()
        c_arr = np.ascontiguousarray(arr)
        self._check(self.cu.cuMemcpyHtoD_v2(dst_dev, c_arr.ctypes.data, c_arr.nbytes), "cuMemcpyHtoD_v2")

    def dtoh(self, dst_host: np.ndarray, src_dev: ctypes.c_uint64, nbytes: int | None = None) -> np.ndarray:
        self.ensure_current()
        nb = dst_host.nbytes if nbytes is None else nbytes
        self._check(self.cu.cuMemcpyDtoH_v2(dst_host.ctypes.data, src_dev, nb), "cuMemcpyDtoH_v2")
        return dst_host

    def dtod(self, dst_dev: ctypes.c_uint64, src_dev: ctypes.c_uint64, nbytes: int) -> None:
        self.ensure_current()
        self._check(self.cu.cuMemcpyDtoD_v2(dst_dev, src_dev, nbytes), "cuMemcpyDtoD_v2")

    def launch(self, name: str, grid: tuple[int, int, int], block: tuple[int, int, int], args: list[Any]) -> None:
        fn = self.get_func(name)
        c_arr = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        self._check(
            self.cu.cuLaunchKernel(
                fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, c_arr, None
            ),
            f"Launch({name})",
        )

    def sync(self) -> None:
        self.ensure_current()
        self._check(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def create_event(self) -> ctypes.c_void_p:
        self.ensure_current()
        ev = ctypes.c_void_p()
        self._check(self.cu.cuEventCreate(ctypes.byref(ev), 0), "cuEventCreate")
        return ev

    def record_event(self, ev: ctypes.c_void_p) -> None:
        self.ensure_current()
        self._check(self.cu.cuEventRecord(ev, None), "cuEventRecord")

    def elapsed_ms(self, ev_start: ctypes.c_void_p, ev_end: ctypes.c_void_p) -> float:
        self.ensure_current()
        self._check(self.cu.cuEventSynchronize(ev_end), "cuEventSynchronize")
        ms = ctypes.c_float()
        self._check(self.cu.cuEventElapsedTime(ctypes.byref(ms), ev_start, ev_end), "cuEventElapsedTime")
        return float(ms.value)

    def destroy_event(self, ev: ctypes.c_void_p) -> None:
        self.cu.cuEventDestroy_v2(ev)

    def close(self) -> None:
        if getattr(self, "ctx", None):
            try:
                self.cu.cuCtxSetCurrent(self.ctx)
            except Exception:
                pass
        for ptr in self._allocs:
            try:
                self.cu.cuMemFree_v2(ctypes.c_uint64(ptr))
            except Exception:
                pass
        self._allocs.clear()
        if getattr(self, "ctx", None):
            try:
                self.cu.cuCtxDestroy_v2(self.ctx)
            except Exception:
                pass
            self.ctx = None

    def __enter__(self) -> "CudaSm75Runtime":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def open_compute_backend(device: str = "auto") -> tuple[str, CudaSm75Runtime | None]:
    """Resuelve `--device auto|cuda|cpu` abriendo CUDA si corresponde o cayendo a CPU C11."""
    dev = (device or "auto").lower().strip()
    if dev == "cpu":
        return "cpu", None
    if dev == "cuda":
        return "cuda", CudaSm75Runtime()
    if dev == "auto":
        try:
            return "cuda", CudaSm75Runtime()
        except Exception:
            return "cpu", None
    raise ValueError(f"Dispositivo desconocido: {device} (use auto|cuda|cpu)")


class FiberReconstructorGpu:
    """Ejecuta deblocking 8x8 + doble FWHT_256 + fusion temporal + croma guiado en GPU."""

    def __init__(self, cuda: CudaSm75Runtime, width: int, height: int, max_batch: int = 34, preset: str = "instagram"):
        if width % 2 != 0 or height % 2 != 0:
            raise ValueError(f"Se requiere YUV420p par en GPU FiberReconstructor, recibido {width}x{height}")
        self.cuda = cuda
        self.w = width
        self.h = height
        self.wc = width // 2
        self.hc = height // 2
        self.max_batch = max_batch
        self.params = dict(RECON_PRESETS[preset])

        y_elems = max_batch * height * width
        c_elems = max_batch * self.hc * self.wc

        self.d_y_raw = cuda.alloc(y_elems)
        self.d_y_deb = cuda.alloc(y_elems)
        self.d_y_acc = cuda.alloc(y_elems * 4)
        self.d_y_out = cuda.alloc(y_elems)
        self.d_c_in = cuda.alloc(c_elems)
        self.d_c_out = cuda.alloc(c_elems)
        self.ev0 = cuda.create_event()
        self.ev1 = cuda.create_event()
        self.gpu_kernel_ms = 0.0
        self.gpu_frames = 0

    def process_batch(
        self, y_batch: np.ndarray, u_out_in: np.ndarray, v_out_in: np.ndarray, t_offset: int, b_out: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        b_tot = int(y_batch.shape[0])
        if b_tot > self.max_batch:
            raise ValueError(f"Lote B_total={b_tot} excede max_batch={self.max_batch}")
        p = self.params
        w, h, wc, hc = self.w, self.h, self.wc, self.hc
        cuda = self.cuda

        y_bytes = b_tot * h * w
        c_bytes = b_out * hc * wc
        cuda.htod(self.d_y_raw, y_batch)

        cuda.record_event(self.ev0)
        cuda.dtod(self.d_y_deb, self.d_y_raw, y_bytes)

        c_B = ctypes.c_int(b_tot)
        c_H = ctypes.c_int(h)
        c_W = ctypes.c_int(w)
        deb_val = int(p["deblock_strength"])
        c_deb = ctypes.c_int(deb_val)

        if deb_val > 0:
            gx_v = ((w // 8) + 15) // 16
            gy_v = (h + 15) // 16
            if gx_v > 0:
                cuda.launch(
                    "hzv_deblock8x8_vert_sm75", (gx_v, gy_v, b_tot), (16, 16, 1),
                    [self.d_y_raw, self.d_y_deb, c_B, c_H, c_W, c_deb],
                )
            gx_h = (w + 31) // 32
            gy_h = ((h // 8) + 7) // 8
            if gy_h > 0:
                cuda.launch(
                    "hzv_deblock8x8_horiz_sm75", (gx_h, gy_h, b_tot), (32, 8, 1),
                    [self.d_y_deb, c_B, c_H, c_W, c_deb],
                )

        c_sig = ctypes.c_float(float(p["sigma_noise"]))
        c_bst = ctypes.c_float(float(p["detail_boost"]))
        c_rad = ctypes.c_float(float(p["radius_max"]))

        for shift_px, acc_half in ((0, 0), (8, 1)):
            nx = (w + shift_px + 15) >> 4
            ny = (h + shift_px + 15) >> 4
            grid_x = (nx * ny + 3) // 4
            cuda.launch(
                "hzv_fwht256_restore_luma_pass_sm75", (grid_x, b_tot, 1), (128, 1, 1),
                [self.d_y_deb, self.d_y_acc, c_B, c_H, c_W, ctypes.c_int(shift_px), c_sig, c_bst, c_rad, ctypes.c_int(acc_half)],
            )

        cuda.launch(
            "hzv_temporal_blend_luma_sm75", ((w + 31) // 32, (h + 7) // 8, b_out), (32, 8, 1),
            [
                self.d_y_acc, self.d_y_out, c_B, ctypes.c_int(t_offset), ctypes.c_int(b_out),
                c_H, c_W, ctypes.c_float(float(p["motion_thresh"])), ctypes.c_float(float(p["max_neighbor_w"])),
            ],
        )

        y_out_host = np.empty((b_out, h, w), dtype=np.uint8)
        u_out_host = np.empty((b_out, hc, wc), dtype=np.uint8)
        v_out_host = np.empty((b_out, hc, wc), dtype=np.uint8)

        c_bout = ctypes.c_int(b_out)
        c_Hc = ctypes.c_int(hc)
        c_Wc = ctypes.c_int(wc)
        c_sy = ctypes.c_float(float(p["chroma_sigma_y"]))
        c_sc = ctypes.c_float(float(p["chroma_sigma_c"]))
        c_crad = ctypes.c_float(float(p["chroma_radius"]))
        c_grid = ((wc + 31) // 32, (hc + 7) // 8, b_out)

        cuda.htod(self.d_c_in, u_out_in)
        cuda.launch(
            "hzv_chroma_guided_420_sm75", c_grid, (32, 8, 1),
            [self.d_c_in, self.d_y_out, self.d_c_out, c_bout, c_Hc, c_Wc, c_sy, c_sc, c_crad],
        )
        cuda.record_event(self.ev1)
        cuda.dtoh(u_out_host, self.d_c_out, c_bytes)
        kernel_ms = cuda.elapsed_ms(self.ev0, self.ev1)

        cuda.htod(self.d_c_in, v_out_in)
        cuda.record_event(self.ev0)
        cuda.launch(
            "hzv_chroma_guided_420_sm75", c_grid, (32, 8, 1),
            [self.d_c_in, self.d_y_out, self.d_c_out, c_bout, c_Hc, c_Wc, c_sy, c_sc, c_crad],
        )
        cuda.record_event(self.ev1)
        cuda.dtoh(v_out_host, self.d_c_out, c_bytes)
        kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
        cuda.dtoh(y_out_host, self.d_y_out, b_out * h * w)

        self.gpu_kernel_ms += kernel_ms
        self.gpu_frames += b_out
        return y_out_host, u_out_host, v_out_host


class FiberReconstructorCpu:
    """Fallback CPU C11 multihilo de FiberReconstructor (soporta cualquier resolucion/subsampling)."""

    def __init__(
        self,
        bridge: HzvNativeBridge,
        width: int,
        height: int,
        wc: int | None = None,
        hc: int | None = None,
        preset: str = "instagram",
        n_threads: int = 0,
    ):
        self.bridge = bridge
        self.w = width
        self.h = height
        self.wc = (width + 1) // 2 if wc is None else wc
        self.hc = (height + 1) // 2 if hc is None else hc
        self.params = dict(RECON_PRESETS[preset])
        self.n_threads = n_threads
        self.gpu_kernel_ms = 0.0
        self.cpu_kernel_ms = 0.0
        self.gpu_frames = 0

    def process_batch(
        self, y_batch: np.ndarray, u_out_in: np.ndarray, v_out_in: np.ndarray, t_offset: int, b_out: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        yb = np.ascontiguousarray(y_batch, dtype=np.uint8)
        uc = np.ascontiguousarray(u_out_in, dtype=np.uint8)
        vc = np.ascontiguousarray(v_out_in, dtype=np.uint8)
        y_out = np.empty((b_out, self.h, self.w), dtype=np.uint8)
        u_out = np.empty((b_out, self.hc, self.wc), dtype=np.uint8)
        v_out = np.empty((b_out, self.hc, self.wc), dtype=np.uint8)
        p = self.params
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        rc = self.bridge.lib.hzv_cpu_reconstruct_batch(
            yb.ctypes.data_as(c_u8_p), uc.ctypes.data_as(c_u8_p), vc.ctypes.data_as(c_u8_p),
            y_out.ctypes.data_as(c_u8_p), u_out.ctypes.data_as(c_u8_p), v_out.ctypes.data_as(c_u8_p),
            int(yb.shape[0]), int(t_offset), int(b_out),
            self.h, self.w, self.hc, self.wc,
            int(p["deblock_strength"]),
            ctypes.c_float(float(p["sigma_noise"])),
            ctypes.c_float(float(p["detail_boost"])),
            ctypes.c_float(float(p["radius_max"])),
            ctypes.c_float(float(p["motion_thresh"])),
            ctypes.c_float(float(p["max_neighbor_w"])),
            ctypes.c_float(float(p["chroma_sigma_y"])),
            ctypes.c_float(float(p["chroma_sigma_c"])),
            ctypes.c_float(float(p["chroma_radius"])),
            int(self.n_threads),
        )
        if rc != 0:
            raise RuntimeError(f"hzv_cpu_reconstruct_batch fallo rc={rc}")
        self.cpu_kernel_ms += (time.perf_counter() - t0) * 1000.0
        self.gpu_frames += b_out
        return y_out, u_out, v_out


class ModeVGpuSession:
    """Codificador/decodificador v1.1 (HZVG: VIDA E2b + AskLargest). Soporta CUDA y CPU decode."""

    def __init__(self, cuda: CudaSm75Runtime | None, bridge: HzvNativeBridge, width: int, height: int):
        self.cuda = cuda
        self.bridge = bridge
        self.w = width
        self.h = height
        self.wc = width // 2
        self.hc = height // 2
        self.tw_y, self.th_y = _pick_tile_shape(self.w, self.h)
        self.tw_c, self.th_c = _pick_tile_shape(self.wc, self.hc)
        self.nt_y = (self.w // self.tw_y) * (self.h // self.th_y)
        self.nt_c = (self.wc // self.tw_c) * (self.hc // self.th_c)

        max_nt = max(self.nt_y, self.nt_c)
        y_bytes = self.w * self.h
        c_bytes = self.wc * self.hc

        if cuda is not None:
            self.d_prev = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
            self.d_curr = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
            self.d_in_p = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
            self.d_wht = cuda.alloc(max_nt * 256 * 4)
            self.d_dc_q = cuda.alloc(max_nt * 2)
            self.d_ac_e = cuda.alloc(max_nt * 4)
            self.d_tiers = cuda.alloc(max_nt)
            self.d_low_sc = cuda.alloc(max_nt * 2)
            self.d_low_q12 = cuda.alloc(max_nt * 16 * 2)
            self.d_e2b_sel = cuda.alloc(max_nt * 4)
            self.d_e2b_meta = cuda.alloc(max_nt * 4)
            self.d_e2b_q24 = cuda.alloc(max_nt * 32 * 4)
            self.ev0 = cuda.create_event()
            self.ev1 = cuda.create_event()
        else:
            self.cpu_prev = [
                np.full((self.h, self.w), 128, dtype=np.uint8),
                np.full((self.hc, self.wc), 128, dtype=np.uint8),
                np.full((self.hc, self.wc), 128, dtype=np.uint8),
            ]

        self.h_dc_q = np.empty(max_nt, dtype=np.int16)
        self.h_ac_e = np.empty(max_nt, dtype=np.float32)
        self.h_tiers = np.empty(max_nt, dtype=np.uint8)
        self.h_low_sc = np.empty(max_nt, dtype=np.uint16)
        self.h_low_q12 = np.empty(max_nt * 16, dtype=np.uint16)
        self.h_e2b_sel = np.empty(max_nt, dtype=np.uint32)
        self.h_e2b_meta = np.empty(max_nt, dtype=np.uint32)
        self.h_e2b_q24 = np.empty(max_nt * 32, dtype=np.uint32)
        self.h_pack = np.empty(128 + max_nt * 116, dtype=np.uint8)

        self.gpu_kernel_ms = 0.0
        self.c_pack_ms = 0.0
        self.tier_counts = [0, 0, 0, 0]

    @staticmethod
    def _budgets_for_plane(n_tiles: int, is_pframe: int, is_chroma: bool, quality: int) -> tuple[int, int, float, int]:
        q = max(10, min(100, int(quality))) / 100.0
        if not is_pframe:
            e2b_frac = 0.72 * q if not is_chroma else 0.30 * q
            low_frac = 0.25 if not is_chroma else 0.45
        else:
            e2b_frac = 0.14 * q if not is_chroma else 0.04 * q
            low_frac = 0.24 * q if not is_chroma else 0.18 * q
        k_e2b = min(n_tiles, max(0, int(round(n_tiles * e2b_frac))))
        k_low64 = min(max(0, n_tiles - k_e2b), int(round(n_tiles * low_frac)))
        skip_ac = 48.0 if not is_chroma else 24.0
        skip_dc = 3 if not is_chroma else 2
        return k_e2b, k_low64, skip_ac, skip_dc

    def _plane_meta(self, p_idx: int) -> tuple[int, int, int, int, int]:
        if p_idx == 0:
            return self.w, self.h, self.tw_y, self.th_y, self.nt_y
        return self.wc, self.hc, self.tw_c, self.th_c, self.nt_c

    def encode_frame(self, y_u8: np.ndarray, u_u8: np.ndarray, v_u8: np.ndarray, is_pframe: int, quality: int) -> bytes:
        if self.cuda is None:
            raise RuntimeError("Codificacion legacy vida-v11 requiere CUDA; use --mode vida para CPU/GPU universal.")
        planes = (y_u8, u_u8, v_u8)
        out_chunks: list[bytes] = []
        lib = self.bridge.lib
        cuda = self.cuda

        for p_idx, arr in enumerate(planes):
            pw, ph, tw, th, nt = self._plane_meta(p_idx)
            grid = ((nt + 3) // 4, 1, 1)
            cuda.htod(self.d_in_p[p_idx], arr)

            c_pw = ctypes.c_int(pw)
            c_ph = ctypes.c_int(ph)
            c_tw = ctypes.c_int(tw)
            c_th = ctypes.c_int(th)
            c_pf = ctypes.c_int(is_pframe)

            cuda.record_event(self.ev0)
            cuda.launch(
                "hzv_modev_analyze_plane_sm75", grid, (128, 1, 1),
                [
                    self.d_in_p[p_idx], self.d_prev[p_idx], self.d_wht,
                    self.d_dc_q, self.d_ac_e, c_pw, c_ph, c_tw, c_th, c_pf,
                ],
            )
            cuda.record_event(self.ev1)
            cuda.dtoh(self.h_dc_q, self.d_dc_q, nt * 2)
            cuda.dtoh(self.h_ac_e, self.d_ac_e, nt * 4)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

            t_c0 = time.perf_counter()
            k_e2b, k_low64, skip_ac, skip_dc = self._budgets_for_plane(nt, is_pframe, p_idx > 0, quality)
            if is_pframe == 1 and float(np.mean(self.h_ac_e[:nt])) > 750.0:
                q = max(10, min(100, int(quality))) / 100.0
                k_e2b = min(nt, max(k_e2b, int(round(nt * 0.34 * q))))
                k_low64 = min(nt - k_e2b, max(k_low64, int(round(nt * 0.36 * q))))
            rc = lib.hzv_modev_asklargest_assign(
                self.h_ac_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.h_dc_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                nt, is_pframe, ctypes.c_float(skip_ac), skip_dc, k_e2b, k_low64,
                self.h_tiers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            )
            if rc != 0:
                raise RuntimeError(f"hzv_modev_asklargest_assign rc={rc}")
            self.c_pack_ms += (time.perf_counter() - t_c0) * 1000.0

            cuda.htod(self.d_tiers, self.h_tiers[:nt])
            cuda.record_event(self.ev0)
            cuda.launch(
                "hzv_modev_quant_recon_plane_sm75", grid, (128, 1, 1),
                [
                    self.d_wht, self.d_tiers, self.d_prev[p_idx], self.d_dc_q,
                    self.d_low_sc, self.d_low_q12,
                    self.d_e2b_sel, self.d_e2b_meta, self.d_e2b_q24,
                    self.d_curr[p_idx], c_pw, c_ph, c_tw, c_th, c_pf,
                ],
            )
            cuda.record_event(self.ev1)

            counts = np.bincount(self.h_tiers[:nt], minlength=4)
            for ti in range(4):
                self.tier_counts[ti] += int(counts[ti])
            if counts[2] > 0:
                cuda.dtoh(self.h_low_sc, self.d_low_sc, nt * 2)
                cuda.dtoh(self.h_low_q12, self.d_low_q12, nt * 16 * 2)
            if counts[3] > 0:
                cuda.dtoh(self.h_e2b_sel, self.d_e2b_sel, nt * 4)
                cuda.dtoh(self.h_e2b_meta, self.d_e2b_meta, nt * 4)
                cuda.dtoh(self.h_e2b_q24, self.d_e2b_q24, nt * 32 * 4)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

            t_c1 = time.perf_counter()
            out_len = ctypes.c_size_t()
            rc = lib.hzv_modev_pack_plane(
                self.h_tiers.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.h_dc_q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                self.h_low_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.h_low_q12.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                self.h_e2b_sel.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.h_e2b_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.h_e2b_q24.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                nt,
                self.h_pack.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                self.h_pack.nbytes,
                ctypes.byref(out_len),
            )
            self.c_pack_ms += (time.perf_counter() - t_c1) * 1000.0
            if rc != 0:
                raise RuntimeError(f"hzv_modev_pack_plane rc={rc}")
            p_bytes = self.h_pack[: out_len.value].tobytes()
            out_chunks.append(struct.pack("<I", len(p_bytes)))
            out_chunks.append(p_bytes)
            self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]

        return b"".join(out_chunks)

    def read_recon_from_gpu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y = np.empty((self.h, self.w), dtype=np.uint8)
        u = np.empty((self.hc, self.wc), dtype=np.uint8)
        v = np.empty((self.hc, self.wc), dtype=np.uint8)
        assert self.cuda is not None
        self.cuda.dtoh(y, self.d_prev[0], y.nbytes)
        self.cuda.dtoh(u, self.d_prev[1], u.nbytes)
        self.cuda.dtoh(v, self.d_prev[2], v.nbytes)
        return y, u, v

    def decode_frame(self, frame_blob: bytes, is_pframe: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lib = self.bridge.lib
        cuda = self.cuda
        pos = 0
        out_planes: list[np.ndarray] = []
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        for p_idx in range(3):
            pw, ph, tw, th, nt = self._plane_meta(p_idx)
            if pos + 4 > len(frame_blob):
                raise ValueError("Frame Modo V truncado en cabecera de plano")
            plen = struct.unpack_from("<I", frame_blob, pos)[0]
            pos += 4
            if pos + plen > len(frame_blob):
                raise ValueError("Frame Modo V truncado en payload de plano")
            p_arr = np.frombuffer(frame_blob, dtype=np.uint8, count=plen, offset=pos)
            pos += plen

            t_c0 = time.perf_counter()
            rc = lib.hzv_modev_unpack_plane(
                p_arr.ctypes.data_as(c_u8_p), plen, nt,
                self.h_tiers.ctypes.data_as(c_u8_p),
                self.h_dc_q.ctypes.data_as(c_i16_p),
                self.h_low_sc.ctypes.data_as(c_u16_p),
                self.h_low_q12.ctypes.data_as(c_u16_p),
                self.h_e2b_sel.ctypes.data_as(c_u32_p),
                self.h_e2b_meta.ctypes.data_as(c_u32_p),
                self.h_e2b_q24.ctypes.data_as(c_u32_p),
            )
            self.c_pack_ms += (time.perf_counter() - t_c0) * 1000.0
            if rc == -2:
                raise ValueError("CRC-32 invalido en plano Modo V")
            if rc != 0:
                raise RuntimeError(f"hzv_modev_unpack_plane rc={rc}")

            host_plane = np.empty((ph, pw), dtype=np.uint8)
            if cuda is not None:
                cuda.htod(self.d_tiers, self.h_tiers[:nt])
                cuda.htod(self.d_dc_q, self.h_dc_q[:nt])
                if int(np.count_nonzero(self.h_tiers[:nt] == 2)) > 0:
                    cuda.htod(self.d_low_sc, self.h_low_sc[:nt])
                    cuda.htod(self.d_low_q12, self.h_low_q12[: nt * 16])
                if int(np.count_nonzero(self.h_tiers[:nt] == 3)) > 0:
                    cuda.htod(self.d_e2b_sel, self.h_e2b_sel[:nt])
                    cuda.htod(self.d_e2b_meta, self.h_e2b_meta[:nt])
                    cuda.htod(self.d_e2b_q24, self.h_e2b_q24[: nt * 32])

                grid = ((nt + 3) // 4, 1, 1)
                cuda.record_event(self.ev0)
                cuda.launch(
                    "hzv_modev_decode_plane_sm75", grid, (128, 1, 1),
                    [
                        self.d_tiers, self.d_prev[p_idx], self.d_dc_q,
                        self.d_low_sc, self.d_low_q12,
                        self.d_e2b_sel, self.d_e2b_meta, self.d_e2b_q24,
                        self.d_curr[p_idx],
                        ctypes.c_int(pw), ctypes.c_int(ph),
                        ctypes.c_int(tw), ctypes.c_int(th),
                        ctypes.c_int(is_pframe),
                    ],
                )
                cuda.record_event(self.ev1)
                cuda.dtoh(host_plane, self.d_curr[p_idx], pw * ph)
                self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
                self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]
            else:
                t_c1 = time.perf_counter()
                rc = lib.hzv_cpu_modev11_decode_plane_u8(
                    self.h_tiers.ctypes.data_as(c_u8_p),
                    self.cpu_prev[p_idx].ctypes.data_as(c_u8_p),
                    self.h_dc_q.ctypes.data_as(c_i16_p),
                    self.h_low_sc.ctypes.data_as(c_u16_p),
                    self.h_low_q12.ctypes.data_as(c_u16_p),
                    self.h_e2b_sel.ctypes.data_as(c_u32_p),
                    self.h_e2b_meta.ctypes.data_as(c_u32_p),
                    self.h_e2b_q24.ctypes.data_as(c_u32_p),
                    host_plane.ctypes.data_as(c_u8_p),
                    pw, ph, tw, th, is_pframe, 0,
                )
                self.c_pack_ms += (time.perf_counter() - t_c1) * 1000.0
                if rc != 0:
                    raise RuntimeError(f"hzv_cpu_modev11_decode_plane_u8 rc={rc}")
                self.cpu_prev[p_idx] = host_plane

            out_planes.append(host_plane)

        if pos != len(frame_blob):
            raise ValueError("Sobran bytes en frame Modo V")
        return out_planes[0], out_planes[1], out_planes[2]


class ModeV20Session:
    """Sesion universal HZV v2.0 (CUDA GPU o CPU C11 bit-exacto, 8-bit/10-bit, 4:2:0/4:2:2/4:4:4)."""

    _SB_SZ = (3, 12, 48, 192)

    def __init__(
        self,
        cuda: CudaSm75Runtime | None,
        bridge: HzvNativeBridge,
        pad_wy: int,
        pad_hy: int,
        pad_wc: int,
        pad_hc: int,
        bit_depth: int = 8,
        n_threads: int = 0,
    ):
        if (pad_wy & 15) or (pad_hy & 15) or (pad_wc & 15) or (pad_hc & 15):
            raise ValueError(f"ModeV20Session requiere planos multiplos de 16: Y={pad_wy}x{pad_hy}, C={pad_wc}x{pad_hc}")
        if bit_depth not in (8, 10):
            raise ValueError(f"bit_depth no soportado: {bit_depth}")

        self.cuda = cuda
        self.backend = "cuda" if cuda is not None else "cpu"
        self.bridge = bridge
        self.bit_depth = bit_depth
        self.bps = 2 if bit_depth > 8 else 1
        self.dtype = np.uint16 if bit_depth > 8 else np.uint8
        self.n_threads = n_threads

        self.w = pad_wy
        self.h = pad_hy
        self.wc = pad_wc
        self.hc = pad_hc
        self.nx_y = self.w // 16
        self.ny_y = self.h // 16
        self.nt_y = self.nx_y * self.ny_y
        self.nx_c = self.wc // 16
        self.ny_c = self.hc // 16
        self.nt_c = self.nx_c * self.ny_c
        max_nt = max(self.nt_y, self.nt_c)

        y_bytes = self.w * self.h * self.bps
        c_bytes = self.wc * self.hc * self.bps

        if cuda is not None:
            self.d_prev = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
            self.d_curr = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
            self.d_in_p = [cuda.alloc(y_bytes), cuda.alloc(c_bytes), cuda.alloc(c_bytes)]
            self.d_prev_mvx = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
            self.d_prev_mvy = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
            self.d_me_mvx = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
            self.d_me_mvy = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
            self.d_out_mvx = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
            self.d_out_mvy = [cuda.alloc(self.nt_y), cuda.alloc(self.nt_c), cuda.alloc(self.nt_c)]
            self.d_mc_sad = cuda.alloc(max_nt * 4)
            self.d_tiers = cuda.alloc(max_nt)
            self.d_dc_q = cuda.alloc(max_nt * 2)
            self.d_sb_mask = cuda.alloc(max_nt)
            self.d_scales = cuda.alloc(max_nt * 4 * 2)
            self.d_ac_sym = cuda.alloc(max_nt * 256)
            self.ev0 = cuda.create_event()
            self.ev1 = cuda.create_event()
        else:
            mid = 1 << (bit_depth - 1)
            self.cpu_prev = [
                np.full((self.h, self.w), mid, dtype=self.dtype),
                np.full((self.hc, self.wc), mid, dtype=self.dtype),
                np.full((self.hc, self.wc), mid, dtype=self.dtype),
            ]
            self.cpu_curr = [
                np.empty((self.h, self.w), dtype=self.dtype),
                np.empty((self.hc, self.wc), dtype=self.dtype),
                np.empty((self.hc, self.wc), dtype=self.dtype),
            ]
            self.cpu_prev_mvx = [np.zeros(self.nt_y, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8)]
            self.cpu_prev_mvy = [np.zeros(self.nt_y, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8)]
            self.cpu_me_mvx = [np.zeros(self.nt_y, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8)]
            self.cpu_me_mvy = [np.zeros(self.nt_y, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8), np.zeros(self.nt_c, dtype=np.int8)]

        self.h_mc_sad = np.empty(max_nt, dtype=np.uint32)
        self.h_tiers = np.empty(max_nt, dtype=np.uint8)
        self.h_mv_dx = np.empty(max_nt, dtype=np.int8)
        self.h_mv_dy = np.empty(max_nt, dtype=np.int8)
        self.h_dc_q = np.empty(max_nt, dtype=np.int16)
        self.h_sb_mask = np.empty(max_nt, dtype=np.uint8)
        self.h_scales = np.empty(max_nt * 4, dtype=np.uint16)
        self.h_ac_sym = np.empty(max_nt * 256, dtype=np.uint8)
        self.h_b_sc = [np.empty(max_nt, dtype=np.uint16) for _ in range(4)]
        self.h_b_sy = [np.empty(max_nt * sz, dtype=np.uint8) for sz in self._SB_SZ]

        self.gpu_kernel_ms = 0.0
        self.c_cpu_ms = 0.0
        self.tier_counts = [0, 0, 0, 0, 0, 0]
        self.substream_bytes = {
            "header_crc_bytes": 0,
            "tiers_bytes": 0,
            "mv_bytes": 0,
            "dc_bytes": 0,
            "sb_scales_bytes": 0,
            "ac_bytes": 0,
        }
        self._has_prev_mv = [0, 0, 0]
        self._reset_gop_buffers()

    def _reset_gop_buffers(self) -> None:
        self._gop_n_frames = 0
        self._gop_pts_us: list[int] = []
        self._gop_planes: list[dict[str, Any]] = [
            {
                "tiers": [],
                "mv_dx": [],
                "mv_dy": [],
                "dc_q": [],
                "sb_mask": [],
                "b_sc": [[], [], [], []],
                "b_sy": [[], [], [], []],
                "n_b": [0, 0, 0, 0],
            }
            for _ in range(3)
        ]

    def _plane_meta(self, p_idx: int) -> tuple[int, int, int, int, int]:
        if p_idx == 0:
            return self.w, self.h, self.nx_y, self.ny_y, self.nt_y
        return self.wc, self.hc, self.nx_c, self.ny_c, self.nt_c

    def _lam_scale(self) -> float:
        return 16.0 if self.bit_depth == 10 else 1.0

    def check_scene_cut_and_me_y(
        self, y_pad: np.ndarray, y_orig: np.ndarray, prev_y_orig: np.ndarray, quality: int
    ) -> tuple[bool, float, float]:
        t_c0 = time.perf_counter()
        if self.bit_depth == 8:
            hist_l1 = self.bridge.hist64_l1(y_orig, prev_y_orig)
        else:
            hist_l1 = self.bridge.hist64_l1_u16(y_orig, prev_y_orig, self.bit_depth)
        self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0

        lam_y = _vida_q_to_lambda(quality) * self._lam_scale()
        pw, ph, _, _, nt = self._plane_meta(0)

        if self.cuda is not None:
            cuda = self.cuda
            grid = ((nt + 3) // 4, 1, 1)
            cuda.htod(self.d_in_p[0], y_pad)
            kname = "hzv_modev12_me_plane_sm75" if self.bit_depth == 8 else "hzv_modev20_me_plane_u16_sm75"
            cuda.record_event(self.ev0)
            cuda.launch(
                kname, grid, (128, 1, 1),
                [
                    self.d_in_p[0], self.d_prev[0],
                    self.d_prev_mvx[0], self.d_prev_mvy[0],
                    self.d_me_mvx[0], self.d_me_mvy[0], self.d_mc_sad,
                    ctypes.c_int(pw), ctypes.c_int(ph),
                    ctypes.c_float(float(lam_y * 1.15)),
                    ctypes.c_int(self._has_prev_mv[0]),
                ],
            )
            cuda.record_event(self.ev1)
            cuda.dtoh(self.h_mc_sad, self.d_mc_sad, nt * 4)
            self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
        else:
            t_m0 = time.perf_counter()
            c_i8_p = ctypes.POINTER(ctypes.c_int8)
            c_u32_p = ctypes.POINTER(ctypes.c_uint32)
            yp = np.ascontiguousarray(y_pad, dtype=self.dtype)
            if self.bit_depth == 8:
                c_u8_p = ctypes.POINTER(ctypes.c_uint8)
                rc = self.bridge.lib.hzv_cpu_modev12_me_plane_u8(
                    yp.ctypes.data_as(c_u8_p), self.cpu_prev[0].ctypes.data_as(c_u8_p),
                    self.cpu_prev_mvx[0].ctypes.data_as(c_i8_p), self.cpu_prev_mvy[0].ctypes.data_as(c_i8_p),
                    self.cpu_me_mvx[0].ctypes.data_as(c_i8_p), self.cpu_me_mvy[0].ctypes.data_as(c_i8_p),
                    self.h_mc_sad.ctypes.data_as(c_u32_p),
                    pw, ph, ctypes.c_float(float(lam_y * 1.15)), self._has_prev_mv[0], self.n_threads,
                )
            else:
                c_u16_p = ctypes.POINTER(ctypes.c_uint16)
                rc = self.bridge.lib.hzv_cpu_modev20_me_plane_u16(
                    yp.ctypes.data_as(c_u16_p), self.cpu_prev[0].ctypes.data_as(c_u16_p),
                    self.cpu_prev_mvx[0].ctypes.data_as(c_i8_p), self.cpu_prev_mvy[0].ctypes.data_as(c_i8_p),
                    self.cpu_me_mvx[0].ctypes.data_as(c_i8_p), self.cpu_me_mvy[0].ctypes.data_as(c_i8_p),
                    self.h_mc_sad.ctypes.data_as(c_u32_p),
                    pw, ph, ctypes.c_float(float(lam_y * 1.15)), self._has_prev_mv[0], self.n_threads,
                )
            self.c_cpu_ms += (time.perf_counter() - t_m0) * 1000.0
            if rc != 0:
                raise RuntimeError(f"CPU ME fallo rc={rc}")

        amp_div = 4.0 if self.bit_depth == 10 else 1.0
        mc_mad = float(np.sum(self.h_mc_sad[:nt], dtype=np.uint64)) / float(pw * ph) / amp_div
        is_cut = (
            (mc_mad > 15.0 and hist_l1 > 0.25)
            or (mc_mad > 26.0)
            or (hist_l1 > 0.50 and mc_mad > 10.0)
        )
        return is_cut, mc_mad, hist_l1

    def encode_frame_to_gop(
        self,
        y_pad: np.ndarray,
        u_pad: np.ndarray,
        v_pad: np.ndarray,
        is_pframe: int,
        quality: int,
        y_me_ready: bool = False,
        pts_us: int | None = None,
    ) -> None:
        planes = (y_pad, u_pad, v_pad)
        lam_base = _vida_q_to_lambda(quality) * self._lam_scale()
        cuda = self.cuda
        lib = self.bridge.lib

        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        for p_idx, arr in enumerate(planes):
            pw, ph, _, _, nt = self._plane_meta(p_idx)
            if p_idx == 0:
                eff_lam = lam_base if is_pframe else lam_base * 0.45
            else:
                eff_lam = lam_base * 1.45 if is_pframe else lam_base * 0.70

            if cuda is not None:
                grid = ((nt + 3) // 4, 1, 1)
                me_k = "hzv_modev12_me_plane_sm75" if self.bit_depth == 8 else "hzv_modev20_me_plane_u16_sm75"
                enc_k = "hzv_modev12_encode_plane_sm75" if self.bit_depth == 8 else "hzv_modev20_encode_plane_u16_sm75"
                if is_pframe:
                    if not (p_idx == 0 and y_me_ready):
                        cuda.htod(self.d_in_p[p_idx], arr)
                        cuda.record_event(self.ev0)
                        cuda.launch(
                            me_k, grid, (128, 1, 1),
                            [
                                self.d_in_p[p_idx], self.d_prev[p_idx],
                                self.d_prev_mvx[p_idx], self.d_prev_mvy[p_idx],
                                self.d_me_mvx[p_idx], self.d_me_mvy[p_idx], self.d_mc_sad,
                                ctypes.c_int(pw), ctypes.c_int(ph),
                                ctypes.c_float(float(eff_lam * 1.15)),
                                ctypes.c_int(self._has_prev_mv[p_idx]),
                            ],
                        )
                        cuda.record_event(self.ev1)
                        self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
                else:
                    cuda.htod(self.d_in_p[p_idx], arr)
                    self._has_prev_mv[p_idx] = 0

                enc_args: list[Any] = [
                    self.d_in_p[p_idx], self.d_prev[p_idx],
                    self.d_me_mvx[p_idx], self.d_me_mvy[p_idx],
                    self.d_prev_mvx[p_idx], self.d_prev_mvy[p_idx],
                    self.d_tiers, self.d_out_mvx[p_idx], self.d_out_mvy[p_idx],
                    self.d_dc_q, self.d_sb_mask, self.d_scales, self.d_ac_sym,
                    self.d_curr[p_idx],
                    ctypes.c_int(pw), ctypes.c_int(ph),
                    ctypes.c_float(float(eff_lam)),
                    ctypes.c_int(is_pframe),
                    ctypes.c_int(self._has_prev_mv[p_idx]),
                ]
                if self.bit_depth > 8:
                    enc_args.append(ctypes.c_int(self.bit_depth))

                cuda.record_event(self.ev0)
                cuda.launch(enc_k, grid, (128, 1, 1), enc_args)
                cuda.record_event(self.ev1)

                cuda.dtoh(self.h_tiers, self.d_tiers, nt)
                cuda.dtoh(self.h_mv_dx, self.d_out_mvx[p_idx], nt)
                cuda.dtoh(self.h_mv_dy, self.d_out_mvy[p_idx], nt)
                cuda.dtoh(self.h_dc_q, self.d_dc_q, nt * 2)
                cuda.dtoh(self.h_sb_mask, self.d_sb_mask, nt)
                self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)

                tiers_f = self.h_tiers[:nt].copy()
                mvx_f = self.h_mv_dx[:nt].copy()
                mvy_f = self.h_mv_dy[:nt].copy()
                dc_f = self.h_dc_q[:nt].copy()
                sbm_f = self.h_sb_mask[:nt].copy()

                if np.any(sbm_f):
                    cuda.dtoh(self.h_scales, self.d_scales, nt * 4 * 2)
                    cuda.dtoh(self.h_ac_sym, self.d_ac_sym, nt * 256)

                self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]
                self.d_prev_mvx[p_idx], self.d_out_mvx[p_idx] = self.d_out_mvx[p_idx], self.d_prev_mvx[p_idx]
                self.d_prev_mvy[p_idx], self.d_out_mvy[p_idx] = self.d_out_mvy[p_idx], self.d_prev_mvy[p_idx]
            else:
                t_c0 = time.perf_counter()
                ap = np.ascontiguousarray(arr, dtype=self.dtype)
                if is_pframe:
                    if not (p_idx == 0 and y_me_ready):
                        if self.bit_depth == 8:
                            rc = lib.hzv_cpu_modev12_me_plane_u8(
                                ap.ctypes.data_as(c_u8_p), self.cpu_prev[p_idx].ctypes.data_as(c_u8_p),
                                self.cpu_prev_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_prev_mvy[p_idx].ctypes.data_as(c_i8_p),
                                self.cpu_me_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_me_mvy[p_idx].ctypes.data_as(c_i8_p),
                                self.h_mc_sad.ctypes.data_as(c_u32_p),
                                pw, ph, ctypes.c_float(float(eff_lam * 1.15)), self._has_prev_mv[p_idx], self.n_threads,
                            )
                        else:
                            rc = lib.hzv_cpu_modev20_me_plane_u16(
                                ap.ctypes.data_as(c_u16_p), self.cpu_prev[p_idx].ctypes.data_as(c_u16_p),
                                self.cpu_prev_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_prev_mvy[p_idx].ctypes.data_as(c_i8_p),
                                self.cpu_me_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_me_mvy[p_idx].ctypes.data_as(c_i8_p),
                                self.h_mc_sad.ctypes.data_as(c_u32_p),
                                pw, ph, ctypes.c_float(float(eff_lam * 1.15)), self._has_prev_mv[p_idx], self.n_threads,
                            )
                        if rc != 0:
                            raise RuntimeError(f"CPU ME fallo rc={rc}")
                else:
                    self._has_prev_mv[p_idx] = 0

                if self.bit_depth == 8:
                    rc = lib.hzv_cpu_modev12_encode_plane_u8(
                        ap.ctypes.data_as(c_u8_p), self.cpu_prev[p_idx].ctypes.data_as(c_u8_p),
                        self.cpu_me_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_me_mvy[p_idx].ctypes.data_as(c_i8_p),
                        self.cpu_prev_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_prev_mvy[p_idx].ctypes.data_as(c_i8_p),
                        self.h_tiers.ctypes.data_as(c_u8_p),
                        self.h_mv_dx.ctypes.data_as(c_i8_p), self.h_mv_dy.ctypes.data_as(c_i8_p),
                        self.h_dc_q.ctypes.data_as(c_i16_p), self.h_sb_mask.ctypes.data_as(c_u8_p),
                        self.h_scales.ctypes.data_as(c_u16_p), self.h_ac_sym.ctypes.data_as(c_u8_p),
                        self.cpu_curr[p_idx].ctypes.data_as(c_u8_p),
                        pw, ph, ctypes.c_float(float(eff_lam)), is_pframe, self._has_prev_mv[p_idx], self.n_threads,
                    )
                else:
                    rc = lib.hzv_cpu_modev20_encode_plane_u16(
                        ap.ctypes.data_as(c_u16_p), self.cpu_prev[p_idx].ctypes.data_as(c_u16_p),
                        self.cpu_me_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_me_mvy[p_idx].ctypes.data_as(c_i8_p),
                        self.cpu_prev_mvx[p_idx].ctypes.data_as(c_i8_p), self.cpu_prev_mvy[p_idx].ctypes.data_as(c_i8_p),
                        self.h_tiers.ctypes.data_as(c_u8_p),
                        self.h_mv_dx.ctypes.data_as(c_i8_p), self.h_mv_dy.ctypes.data_as(c_i8_p),
                        self.h_dc_q.ctypes.data_as(c_i16_p), self.h_sb_mask.ctypes.data_as(c_u8_p),
                        self.h_scales.ctypes.data_as(c_u16_p), self.h_ac_sym.ctypes.data_as(c_u8_p),
                        self.cpu_curr[p_idx].ctypes.data_as(c_u16_p),
                        pw, ph, ctypes.c_float(float(eff_lam)), is_pframe, self._has_prev_mv[p_idx],
                        self.bit_depth, self.n_threads,
                    )
                self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                if rc != 0:
                    raise RuntimeError(f"CPU encode fallo rc={rc}")

                tiers_f = self.h_tiers[:nt].copy()
                mvx_f = self.h_mv_dx[:nt].copy()
                mvy_f = self.h_mv_dy[:nt].copy()
                dc_f = self.h_dc_q[:nt].copy()
                sbm_f = self.h_sb_mask[:nt].copy()

                self.cpu_prev[p_idx], self.cpu_curr[p_idx] = self.cpu_curr[p_idx], self.cpu_prev[p_idx]
                self.cpu_prev_mvx[p_idx][:nt] = mvx_f
                self.cpu_prev_mvy[p_idx][:nt] = mvy_f

            counts = np.bincount(tiers_f, minlength=6)
            for ti in range(6):
                self.tier_counts[ti] += int(counts[ti])

            gp = self._gop_planes[p_idx]
            gp["tiers"].append(tiers_f)
            gp["mv_dx"].append(mvx_f)
            gp["mv_dy"].append(mvy_f)
            gp["dc_q"].append(dc_f)
            gp["sb_mask"].append(sbm_f)

            if np.any(sbm_f):
                t_c1 = time.perf_counter()
                out_cnt = (ctypes.c_uint32 * 4)()
                rc = lib.hzv_v12_compact_frame(
                    nt,
                    sbm_f.ctypes.data_as(c_u8_p),
                    self.h_scales.ctypes.data_as(c_u16_p),
                    self.h_ac_sym.ctypes.data_as(c_u8_p),
                    self.h_b_sc[0].ctypes.data_as(c_u16_p), self.h_b_sy[0].ctypes.data_as(c_u8_p),
                    self.h_b_sc[1].ctypes.data_as(c_u16_p), self.h_b_sy[1].ctypes.data_as(c_u8_p),
                    self.h_b_sc[2].ctypes.data_as(c_u16_p), self.h_b_sy[2].ctypes.data_as(c_u8_p),
                    self.h_b_sc[3].ctypes.data_as(c_u16_p), self.h_b_sy[3].ctypes.data_as(c_u8_p),
                    ctypes.cast(out_cnt, c_u32_p),
                )
                self.c_cpu_ms += (time.perf_counter() - t_c1) * 1000.0
                if rc != 0:
                    raise RuntimeError(f"hzv_v12_compact_frame rc={rc}")
                for b in range(4):
                    nb = int(out_cnt[b])
                    if nb > 0:
                        gp["b_sc"][b].append(self.h_b_sc[b][:nb].copy())
                        gp["b_sy"][b].append(self.h_b_sy[b][: nb * self._SB_SZ[b]].copy())
                        gp["n_b"][b] += nb

            self._has_prev_mv[p_idx] = 1 if is_pframe else 0

        if pts_us is not None:
            self._gop_pts_us.append(int(pts_us))
        self._gop_n_frames += 1

    def read_recon(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Devuelve la reconstruccion actual (GPU o CPU)."""
        if self.cuda is not None:
            y = np.empty((self.h, self.w), dtype=self.dtype)
            u = np.empty((self.hc, self.wc), dtype=self.dtype)
            v = np.empty((self.hc, self.wc), dtype=self.dtype)
            self.cuda.dtoh(y, self.d_prev[0], y.nbytes)
            self.cuda.dtoh(u, self.d_prev[1], u.nbytes)
            self.cuda.dtoh(v, self.d_prev[2], v.nbytes)
            return y, u, v
        return self.cpu_prev[0].copy(), self.cpu_prev[1].copy(), self.cpu_prev[2].copy()

    def read_recon_from_gpu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.read_recon()

    def _compress_gop_planes(self) -> tuple[int, list[bytes], list[int]]:
        nf = self._gop_n_frames
        if nf <= 0:
            return 0, [], []
        lib = self.bridge.lib
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        blobs: list[bytes] = []
        for p_idx in range(3):
            _, _, nx, ny, nt = self._plane_meta(p_idx)
            gp = self._gop_planes[p_idx]
            t_c0 = time.perf_counter()

            tiers_all = np.ascontiguousarray(np.concatenate(gp["tiers"]), dtype=np.uint8)
            mvx_all = np.ascontiguousarray(np.concatenate(gp["mv_dx"]), dtype=np.int8)
            mvy_all = np.ascontiguousarray(np.concatenate(gp["mv_dy"]), dtype=np.int8)
            dc_all = np.ascontiguousarray(np.concatenate(gp["dc_q"]), dtype=np.int16)
            sbm_all = np.ascontiguousarray(np.concatenate(gp["sb_mask"]), dtype=np.uint8)

            n_b = gp["n_b"]
            b_sc_arrs = [
                np.ascontiguousarray(np.concatenate(gp["b_sc"][b]), dtype=np.uint16) if n_b[b] > 0 else None
                for b in range(4)
            ]
            b_sy_arrs = [
                np.ascontiguousarray(np.concatenate(gp["b_sy"][b]), dtype=np.uint8) if n_b[b] > 0 else None
                for b in range(4)
            ]
            n_b_c = (ctypes.c_uint32 * 4)(*n_b)

            raw_est = nf * nt * 8 + sum(n_b[b] * (4 + self._SB_SZ[b]) for b in range(4))
            out_cap = max(4096, int(raw_est * 1.6) + 8192)
            out_buf = np.empty(out_cap, dtype=np.uint8)
            sub_sz = HzvV12SubSizes()

            rc = lib.hzv_v12_encode_plane_gop(
                nf, ny, nx,
                tiers_all.ctypes.data_as(c_u8_p),
                mvx_all.ctypes.data_as(c_i8_p),
                mvy_all.ctypes.data_as(c_i8_p),
                dc_all.ctypes.data_as(c_i16_p),
                sbm_all.ctypes.data_as(c_u8_p),
                ctypes.cast(n_b_c, c_u32_p),
                b_sc_arrs[0].ctypes.data_as(c_u16_p) if b_sc_arrs[0] is not None else None,
                b_sy_arrs[0].ctypes.data_as(c_u8_p) if b_sy_arrs[0] is not None else None,
                b_sc_arrs[1].ctypes.data_as(c_u16_p) if b_sc_arrs[1] is not None else None,
                b_sy_arrs[1].ctypes.data_as(c_u8_p) if b_sy_arrs[1] is not None else None,
                b_sc_arrs[2].ctypes.data_as(c_u16_p) if b_sc_arrs[2] is not None else None,
                b_sy_arrs[2].ctypes.data_as(c_u8_p) if b_sy_arrs[2] is not None else None,
                b_sc_arrs[3].ctypes.data_as(c_u16_p) if b_sc_arrs[3] is not None else None,
                b_sy_arrs[3].ctypes.data_as(c_u8_p) if b_sy_arrs[3] is not None else None,
                out_buf.ctypes.data_as(c_u8_p),
                out_cap,
                ctypes.byref(sub_sz),
            )
            self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
            if rc < 0:
                raise RuntimeError(f"hzv_v12_encode_plane_gop fallo rc={rc} (plane={p_idx})")
            self.substream_bytes["header_crc_bytes"] += int(sub_sz.header_crc_bytes)
            self.substream_bytes["tiers_bytes"] += int(sub_sz.tiers_bytes)
            self.substream_bytes["mv_bytes"] += int(sub_sz.mv_bytes)
            self.substream_bytes["dc_bytes"] += int(sub_sz.dc_bytes)
            self.substream_bytes["sb_scales_bytes"] += int(sub_sz.sb_scales_bytes)
            self.substream_bytes["ac_bytes"] += int(sub_sz.ac_bytes)
            blobs.append(out_buf[:rc].tobytes())

        pts_copy = list(self._gop_pts_us)
        self._reset_gop_buffers()
        return nf, blobs, pts_copy

    def flush_gop(self) -> bytes:
        """Payload HZV2 legacy (v1.2): <IIII nf, ly, lu, lv + blobs."""
        nf, blobs, _ = self._compress_gop_planes()
        if nf <= 0:
            return b""
        return struct.pack("<IIII", nf, len(blobs[0]), len(blobs[1]), len(blobs[2])) + blobs[0] + blobs[1] + blobs[2]

    def flush_gop_v3(self) -> tuple[bytes, int, list[int]]:
        """Payload HZV3 universal (v2.0): <IIIII nf, ly, lu, lv, flags + [pts_us*nf] + blobs."""
        nf, blobs, pts_list = self._compress_gop_planes()
        if nf <= 0:
            return b"", 0, []
        has_pts = len(pts_list) == nf
        flags = 1 if has_pts else 0
        hdr = struct.pack("<IIIII", nf, len(blobs[0]), len(blobs[1]), len(blobs[2]), flags)
        pts_blob = struct.pack(f"<{nf}q", *pts_list) if has_pts else b""
        return hdr + pts_blob + blobs[0] + blobs[1] + blobs[2], nf, pts_list

    def _decode_plane_blobs(
        self, nf: int, gop_payload: bytes, offs: tuple[int, int, int], lens: tuple[int, int, int]
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        lib = self.bridge.lib
        cuda = self.cuda
        c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_i8_p = ctypes.POINTER(ctypes.c_int8)
        c_i16_p = ctypes.POINTER(ctypes.c_int16)
        c_u16_p = ctypes.POINTER(ctypes.c_uint16)
        c_u32_p = ctypes.POINTER(ctypes.c_uint32)

        dec_planes: list[dict[str, Any]] = []
        for p_idx in range(3):
            _, _, nx, ny, nt = self._plane_meta(p_idx)
            p_arr = np.frombuffer(gop_payload, dtype=np.uint8, count=lens[p_idx], offset=offs[p_idx])

            t_c0 = time.perf_counter()
            p_nf = ctypes.c_uint32()
            p_ny = ctypes.c_uint32()
            p_nx = ctypes.c_uint32()
            p_nb = (ctypes.c_uint32 * 4)()
            rc = lib.hzv_v12_peek_plane_gop(
                p_arr.ctypes.data_as(c_u8_p), lens[p_idx],
                ctypes.byref(p_nf), ctypes.byref(p_ny), ctypes.byref(p_nx),
                ctypes.cast(p_nb, c_u32_p),
            )
            if rc == -2:
                raise ValueError(f"CRC-32 invalido en plano HZV (plane={p_idx})")
            if rc != 0:
                raise RuntimeError(f"hzv_v12_peek_plane_gop rc={rc}")
            if p_nf.value != nf or p_ny.value != ny or p_nx.value != nx:
                raise ValueError(f"Dimensiones HZV discrepantes en cabecera de plano ({p_nx.value}x{p_ny.value} != {nx}x{ny})")

            n_b = [int(p_nb[b]) for b in range(4)]
            tot_tiles = nf * nt
            tiers_all = np.empty(tot_tiles, dtype=np.uint8)
            mvx_all = np.empty(tot_tiles, dtype=np.int8)
            mvy_all = np.empty(tot_tiles, dtype=np.int8)
            dc_all = np.empty(tot_tiles, dtype=np.int16)
            sbm_all = np.empty(tot_tiles, dtype=np.uint8)
            b_sc = [np.empty(n_b[b], dtype=np.uint16) if n_b[b] > 0 else None for b in range(4)]
            b_sy = [np.empty(n_b[b] * self._SB_SZ[b], dtype=np.uint8) if n_b[b] > 0 else None for b in range(4)]
            sub_sz = HzvV12SubSizes()

            rc = lib.hzv_v12_decode_plane_gop(
                p_arr.ctypes.data_as(c_u8_p), lens[p_idx],
                nf, ny, nx,
                tiers_all.ctypes.data_as(c_u8_p),
                mvx_all.ctypes.data_as(c_i8_p),
                mvy_all.ctypes.data_as(c_i8_p),
                dc_all.ctypes.data_as(c_i16_p),
                sbm_all.ctypes.data_as(c_u8_p),
                ctypes.cast(p_nb, c_u32_p),
                b_sc[0].ctypes.data_as(c_u16_p) if b_sc[0] is not None else None,
                b_sy[0].ctypes.data_as(c_u8_p) if b_sy[0] is not None else None,
                b_sc[1].ctypes.data_as(c_u16_p) if b_sc[1] is not None else None,
                b_sy[1].ctypes.data_as(c_u8_p) if b_sy[1] is not None else None,
                b_sc[2].ctypes.data_as(c_u16_p) if b_sc[2] is not None else None,
                b_sy[2].ctypes.data_as(c_u8_p) if b_sy[2] is not None else None,
                b_sc[3].ctypes.data_as(c_u16_p) if b_sc[3] is not None else None,
                b_sy[3].ctypes.data_as(c_u8_p) if b_sy[3] is not None else None,
                ctypes.byref(sub_sz),
            )
            self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
            if rc == -2:
                raise ValueError(f"CRC-32 invalido en plano HZV (plane={p_idx})")
            if rc != 0:
                raise RuntimeError(f"hzv_v12_decode_plane_gop rc={rc}")

            dec_planes.append({
                "tiers": tiers_all,
                "mv_dx": mvx_all,
                "mv_dy": mvy_all,
                "dc_q": dc_all,
                "sb_mask": sbm_all,
                "b_sc": b_sc,
                "b_sy": b_sy,
                "offs": (ctypes.c_uint32 * 4)(0, 0, 0, 0),
            })

        dec_k = "hzv_modev12_decode_plane_sm75" if self.bit_depth == 8 else "hzv_modev20_decode_plane_u16_sm75"

        for fi in range(nf):
            is_pf = 0 if fi == 0 else 1
            out_p: list[np.ndarray] = []
            for p_idx in range(3):
                pw, ph, _, _, nt = self._plane_meta(p_idx)
                dp = dec_planes[p_idx]
                s0 = fi * nt
                s1 = s0 + nt

                tiers_f = np.ascontiguousarray(dp["tiers"][s0:s1])
                mvx_f = np.ascontiguousarray(dp["mv_dx"][s0:s1])
                mvy_f = np.ascontiguousarray(dp["mv_dy"][s0:s1])
                dc_f = np.ascontiguousarray(dp["dc_q"][s0:s1])
                sbm_f = np.ascontiguousarray(dp["sb_mask"][s0:s1])

                has_sb = bool(np.any(sbm_f))
                if has_sb:
                    t_c0 = time.perf_counter()
                    b_sc = dp["b_sc"]
                    b_sy = dp["b_sy"]
                    rc = lib.hzv_v12_expand_frame(
                        nt,
                        sbm_f.ctypes.data_as(c_u8_p),
                        b_sc[0].ctypes.data_as(c_u16_p) if b_sc[0] is not None else None,
                        b_sy[0].ctypes.data_as(c_u8_p) if b_sy[0] is not None else None,
                        b_sc[1].ctypes.data_as(c_u16_p) if b_sc[1] is not None else None,
                        b_sy[1].ctypes.data_as(c_u8_p) if b_sy[1] is not None else None,
                        b_sc[2].ctypes.data_as(c_u16_p) if b_sc[2] is not None else None,
                        b_sy[2].ctypes.data_as(c_u8_p) if b_sy[2] is not None else None,
                        b_sc[3].ctypes.data_as(c_u16_p) if b_sc[3] is not None else None,
                        b_sy[3].ctypes.data_as(c_u8_p) if b_sy[3] is not None else None,
                        ctypes.cast(dp["offs"], c_u32_p),
                        self.h_scales.ctypes.data_as(c_u16_p),
                        self.h_ac_sym.ctypes.data_as(c_u8_p),
                    )
                    self.c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                    if rc != 0:
                        raise RuntimeError(f"hzv_v12_expand_frame rc={rc}")

                host_plane = np.empty((ph, pw), dtype=self.dtype)
                if cuda is not None:
                    cuda.htod(self.d_tiers, tiers_f)
                    cuda.htod(self.d_me_mvx[p_idx], mvx_f)
                    cuda.htod(self.d_me_mvy[p_idx], mvy_f)
                    cuda.htod(self.d_dc_q, dc_f)
                    cuda.htod(self.d_sb_mask, sbm_f)
                    if has_sb:
                        cuda.htod(self.d_scales, self.h_scales[: nt * 4])
                        cuda.htod(self.d_ac_sym, self.h_ac_sym[: nt * 256])

                    grid = ((nt + 3) // 4, 1, 1)
                    dec_args: list[Any] = [
                        self.d_tiers,
                        self.d_me_mvx[p_idx], self.d_me_mvy[p_idx],
                        self.d_dc_q, self.d_sb_mask, self.d_scales, self.d_ac_sym,
                        self.d_prev[p_idx], self.d_curr[p_idx],
                        ctypes.c_int(pw), ctypes.c_int(ph), ctypes.c_int(is_pf),
                    ]
                    if self.bit_depth > 8:
                        dec_args.append(ctypes.c_int(self.bit_depth))
                    cuda.record_event(self.ev0)
                    cuda.launch(dec_k, grid, (128, 1, 1), dec_args)
                    cuda.record_event(self.ev1)
                    cuda.dtoh(host_plane, self.d_curr[p_idx], host_plane.nbytes)
                    self.gpu_kernel_ms += cuda.elapsed_ms(self.ev0, self.ev1)
                    self.d_prev[p_idx], self.d_curr[p_idx] = self.d_curr[p_idx], self.d_prev[p_idx]
                else:
                    t_c1 = time.perf_counter()
                    if self.bit_depth == 8:
                        rc = lib.hzv_cpu_modev12_decode_plane_u8(
                            tiers_f.ctypes.data_as(c_u8_p),
                            mvx_f.ctypes.data_as(c_i8_p), mvy_f.ctypes.data_as(c_i8_p),
                            dc_f.ctypes.data_as(c_i16_p), sbm_f.ctypes.data_as(c_u8_p),
                            self.h_scales.ctypes.data_as(c_u16_p), self.h_ac_sym.ctypes.data_as(c_u8_p),
                            self.cpu_prev[p_idx].ctypes.data_as(c_u8_p),
                            host_plane.ctypes.data_as(c_u8_p),
                            pw, ph, is_pf, self.n_threads,
                        )
                    else:
                        rc = lib.hzv_cpu_modev20_decode_plane_u16(
                            tiers_f.ctypes.data_as(c_u8_p),
                            mvx_f.ctypes.data_as(c_i8_p), mvy_f.ctypes.data_as(c_i8_p),
                            dc_f.ctypes.data_as(c_i16_p), sbm_f.ctypes.data_as(c_u8_p),
                            self.h_scales.ctypes.data_as(c_u16_p), self.h_ac_sym.ctypes.data_as(c_u8_p),
                            self.cpu_prev[p_idx].ctypes.data_as(c_u16_p),
                            host_plane.ctypes.data_as(c_u16_p),
                            pw, ph, is_pf, self.bit_depth, self.n_threads,
                        )
                    self.c_cpu_ms += (time.perf_counter() - t_c1) * 1000.0
                    if rc != 0:
                        raise RuntimeError(f"CPU decode fallo rc={rc}")
                    self.cpu_prev[p_idx] = host_plane

                out_p.append(host_plane)
            yield out_p[0], out_p[1], out_p[2]

    def decode_gop(self, gop_payload: bytes) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Decodifica un chunk HZV2 legacy (v1.2)."""
        if len(gop_payload) < 16:
            raise ValueError("Payload HZV2 truncado en cabecera de GOP")
        nf, ly, lu, lv = struct.unpack_from("<IIII", gop_payload, 0)
        if 16 + ly + lu + lv != len(gop_payload) or nf == 0:
            raise ValueError("Longitudes inconsistentes en chunk HZV2")
        yield from self._decode_plane_blobs(nf, gop_payload, (16, 16 + ly, 16 + ly + lu), (ly, lu, lv))

    def decode_gop_v3(self, gop_payload: bytes) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray, int | None]]:
        """Decodifica un chunk HZV3 universal (v2.0) emitiendo (y_pad, u_pad, v_pad, pts_us)."""
        if len(gop_payload) < 20:
            raise ValueError("Payload HZV3 truncado en cabecera de GOP")
        nf, ly, lu, lv, flags = struct.unpack_from("<IIIII", gop_payload, 0)
        has_pts = bool(flags & 1)
        pts_bytes = nf * 8 if has_pts else 0
        base_off = 20 + pts_bytes
        if base_off + ly + lu + lv != len(gop_payload) or nf == 0:
            raise ValueError("Longitudes inconsistentes en chunk HZV3")
        pts_list: list[int | None] = (
            list(struct.unpack_from(f"<{nf}q", gop_payload, 20)) if has_pts else [None] * nf
        )
        for idx, (yp, up, vp) in enumerate(
            self._decode_plane_blobs(nf, gop_payload, (base_off, base_off + ly, base_off + ly + lu), (ly, lu, lv))
        ):
            yield yp, up, vp, pts_list[idx]


class ModeV12GpuSession(ModeV20Session):
    """Alias retrocompatible v1.2 (HZV2, multiplos de 32 en 8-bit 4:2:0)."""

    def __init__(self, cuda: CudaSm75Runtime | None, bridge: HzvNativeBridge, pad_w: int, pad_h: int):
        if pad_w % 32 != 0 or pad_h % 32 != 0:
            raise ValueError(f"ModeV12GpuSession requiere multiplos de 32, recibido {pad_w}x{pad_h}")
        super().__init__(cuda, bridge, pad_w, pad_h, pad_w // 2, pad_h // 2, bit_depth=8)


def extract_pcm16_pipe(path: pathlib.Path) -> tuple[np.ndarray, int, int, float]:
    """Decodifica el flujo de audio principal a PCM16 intercalado en memoria via pipe ffmpeg."""
    t0 = time.perf_counter()
    info = ffprobe_media(path)
    if not info["has_audio"]:
        return np.zeros((0, 2), dtype=np.int16), 44100, 2, 0.0
    ffmpeg, _ = find_ffmpeg_tools()
    sr = info["sample_rate"] or 44100
    ch = info["channels"] or 2
    cmd = [ffmpeg, "-v", "error", "-i", str(path), "-vn", "-ac", str(ch), "-ar", str(sr), "-f", "s16le", "-"]
    res = subprocess.run(cmd, capture_output=True, check=True)
    raw = res.stdout
    n_samples = len(raw) // (2 * ch)
    pcm = np.frombuffer(raw[: n_samples * 2 * ch], dtype=np.int16).reshape(n_samples, ch).copy()
    return pcm, sr, ch, (time.perf_counter() - t0) * 1000.0


def _try_import_audio_cli() -> Any | None:
    try:
        import hzv_audio_cli  # noqa: PLC0415
        return hzv_audio_cli
    except ImportError:
        return None


def _select_audio_track_ids(tracks: list[dict[str, Any]], selector: str) -> list[int]:
    sel = (selector or "all").strip().lower()
    if sel in ("none", "off", "no"):
        return []
    if sel == "all":
        return [t["track_id"] for t in tracks]
    wanted: list[int] = []
    valid = {t["track_id"] for t in tracks}
    for tok in sel.split(","):
        tok = tok.strip()
        if not tok:
            continue
        idx = int(tok)
        if idx in valid and idx not in wanted:
            wanted.append(idx)
    return wanted


def _extract_subtitle_tracks(path: pathlib.Path, sub_tracks: list[dict[str, Any]]) -> list[tuple[dict[str, Any], bytes]]:
    if not sub_tracks:
        return []
    ffmpeg, _ = find_ffmpeg_tools()
    out: list[tuple[dict[str, Any], bytes]] = []
    for st in sub_tracks:
        sc = st["codec"]
        if sc in ("ass", "ssa"):
            out_fmt, out_codec = "ass", "ass"
        elif sc == "webvtt":
            out_fmt, out_codec = "webvtt", "webvtt"
        else:
            out_fmt, out_codec = "srt", "srt"
        cmd = [
            ffmpeg, "-v", "error", "-i", str(path),
            "-map", f"0:s:{st['sub_pos']}", "-c:s", out_codec, "-f", out_fmt, "-",
        ]
        res = subprocess.run(cmd, capture_output=True, check=False)
        if res.returncode == 0 and res.stdout:
            meta = dict(st)
            meta["stored_fmt"] = out_fmt
            out.append((meta, res.stdout))
    return out


def open_rawvideo_reader(
    path: pathlib.Path,
    info: dict[str, Any],
    pix_fmt: str = "yuv420p",
    prefer_cuvid: bool = True,
) -> subprocess.Popen[bytes]:
    """Abre un pipe rawvideo en cualquier pix_fmt soportado (`yuv420p/422p/444p/420p10le`)."""
    ffmpeg, _ = find_ffmpeg_tools()
    cmd = [ffmpeg, "-v", "error"]
    if prefer_cuvid and pix_fmt == "yuv420p" and info.get("v_codec") == "h264" and info.get("pix_fmt") == "yuv420p":
        cmd += ["-c:v", "h264_cuvid"]
    cmd += ["-i", str(path), "-an", "-sn", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=16 * 1024 * 1024)


def open_yuv420p_reader(path: pathlib.Path, info: dict[str, Any], prefer_cuvid: bool = True) -> subprocess.Popen[bytes]:
    """Alias retrocompatible para lectores rawvideo YUV420p."""
    return open_rawvideo_reader(path, info, pix_fmt="yuv420p", prefer_cuvid=prefer_cuvid)


def _color_ffmpeg_args(meta: dict[str, Any] | None) -> list[str]:
    if not meta:
        return []
    args: list[str] = []
    valid_skip = {"", "unknown", "reserved", "unspecified", None}
    for key, flag in (
        ("color_primaries", "-color_primaries"),
        ("color_trc", "-color_trc"),
        ("colorspace", "-colorspace"),
        ("color_range", "-color_range"),
    ):
        v = meta.get(key)
        if v not in valid_skip:
            args += [flag, str(v)]
    return args


def _mux_video_and_audio_mp4(
    yuv_gen_fn: Any,
    width: int,
    height: int,
    fps_num: int,
    fps_den: int,
    out_mp4: pathlib.Path,
    pcm_i16: np.ndarray | None,
    sample_rate: int,
    video_encoder: str = "auto",
    qp: int = 14,
    pix_fmt: str = "yuv420p",
    color_meta: dict[str, Any] | None = None,
    extra_audio_wavs: list[tuple[pathlib.Path, dict[str, Any]]] | None = None,
    subtitle_files: list[tuple[pathlib.Path, dict[str, Any]]] | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    """Codifica rawvideo (8/10-bit, 4:2:0/4:2:2/4:4:4) + audio multi-pista + subtitulos a MP4/MKV."""
    ffmpeg, _ = find_ffmpeg_tools()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    is_mkv = out_mp4.suffix.lower() == ".mkv"

    tmp_wavs: list[tuple[pathlib.Path, dict[str, Any]]] = []
    created_tmp: list[pathlib.Path] = []
    if extra_audio_wavs:
        tmp_wavs = list(extra_audio_wavs)
    elif pcm_i16 is not None and pcm_i16.shape[0] > 0:
        import wave

        tw = out_mp4.with_suffix(".tmp_audio.wav")
        with wave.open(str(tw), "wb") as wf:
            wf.setnchannels(int(pcm_i16.shape[1]) if pcm_i16.ndim == 2 else 1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(np.ascontiguousarray(pcm_i16, dtype=np.int16).tobytes())
        tmp_wavs.append((tw, {"lang": "und", "title": ""}))
        created_tmp.append(tw)

    is_odd = (width & 1) != 0 or (height & 1) != 0
    # Seleccion inteligente de encoder segun pix_fmt, resolucion impar y dispositivo
    can_nvenc = (
        video_encoder in ("auto", "nvenc")
        and device != "cpu"
        and pix_fmt == "yuv420p"
        and not is_odd
        and sys.platform in ("win32", "linux")
    )
    if can_nvenc and video_encoder == "auto":
        # Verificar rapido si existe GPU NVIDIA disponible
        try:
            check_nvidia_gpu_guard()
        except Exception:
            can_nvenc = False

    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", pix_fmt,
        "-s:v", f"{width}x{height}",
        "-r", f"{fps_num}/{fps_den}",
        "-i", "-",
    ]
    for wp, _ in tmp_wavs:
        cmd += ["-i", str(wp)]
    sub_list = subtitle_files or []
    for sp, _ in sub_list:
        cmd += ["-i", str(sp)]

    cmd += ["-map", "0:v:0"]
    for idx in range(len(tmp_wavs)):
        cmd += ["-map", f"{idx + 1}:a:0"]
    for idx in range(len(sub_list)):
        cmd += ["-map", f"{idx + 1 + len(tmp_wavs)}:s:0"]

    out_pix_fmt = pix_fmt
    if is_odd and pix_fmt == "yuv420p":
        # H.264/HEVC 4:2:0 requiere dimensiones pares; usar yuv444p lossless/near-lossless en libx264 o ffv1
        enc_name = "libx264"
        out_pix_fmt = "yuv444p"
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(qp), "-pix_fmt", out_pix_fmt]
    elif pix_fmt == "yuv420p10le":
        enc_name = "libx265"
        cmd += ["-c:v", "libx265", "-preset", "medium", "-crf", str(qp), "-pix_fmt", "yuv420p10le"]
    elif can_nvenc:
        enc_name = "h264_nvenc"
        cmd += ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-qp", str(qp), "-pix_fmt", "yuv420p"]
    else:
        enc_name = "libx264"
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(qp), "-pix_fmt", out_pix_fmt]

    sar = (color_meta or {}).get("sar", "")
    if sar and sar not in ("0:1", "N/A", "unknown"):
        cmd += ["-vf", f"setsar={sar.replace(':', '/')}"]
    cmd += _color_ffmpeg_args(color_meta)

    if tmp_wavs:
        cmd += ["-c:a", "aac", "-b:a", "320k"]
        for idx, (_, am) in enumerate(tmp_wavs):
            lang = am.get("lang")
            if lang and lang != "und":
                cmd += [f"-metadata:s:a:{idx}", f"language={lang}"]
            title = am.get("title")
            if title:
                cmd += [f"-metadata:s:a:{idx}", f"title={title}"]

    if sub_list:
        sub_c = "srt" if is_mkv else "mov_text"
        cmd += ["-c:s", sub_c]
        for idx, (_, sm) in enumerate(sub_list):
            lang = sm.get("lang")
            if lang and lang != "und":
                cmd += [f"-metadata:s:s:{idx}", f"language={lang}"]
            title = sm.get("title")
            if title:
                cmd += [f"-metadata:s:s:{idx}", f"title={title}"]

    if not is_mkv:
        cmd += ["-movflags", "+faststart"]
    cmd += [str(out_mp4)]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    t_pipe = time.perf_counter()
    n_written = 0
    try:
        n_written = int(yuv_gen_fn(proc.stdin))
    finally:
        proc.stdin.close()
    stderr_txt = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    rc = proc.wait()
    for tw in created_tmp:
        if tw.exists():
            tw.unlink()
    if rc != 0:
        raise RuntimeError(f"ffmpeg mux fallo (rc={rc}): {stderr_txt}")
    return {
        "frames_written": n_written,
        "mux_wall_ms": (time.perf_counter() - t_pipe) * 1000.0,
        "encoder": enc_name,
        "pix_fmt": out_pix_fmt,
        "qp": qp,
        "output_bytes": int(out_mp4.stat().st_size),
    }


def _split_yuv_batch(raw_frames: list[bytes], w: int, h: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convierte lista de buffers YUV420p 8-bit planos a 3 arreglos [B, H, W], [B, Hc, Wc], [B, Hc, Wc]."""
    b = len(raw_frames)
    wc, hc = (w + 1) // 2, (h + 1) // 2
    y_sz = w * h
    c_sz = wc * hc
    flat = np.frombuffer(b"".join(raw_frames), dtype=np.uint8).reshape(b, y_sz + 2 * c_sz)
    y = np.ascontiguousarray(flat[:, :y_sz].reshape(b, h, w))
    u = np.ascontiguousarray(flat[:, y_sz : y_sz + c_sz].reshape(b, hc, wc))
    v = np.ascontiguousarray(flat[:, y_sz + c_sz :].reshape(b, hc, wc))
    return y, u, v


def _unpack_raw_frame(fb: bytes, geom: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dt = np.uint16 if geom["bit_depth"] > 8 else np.uint8
    flat = np.frombuffer(fb, dtype=dt)
    ye = geom["y_elems"]
    ce = geom["c_elems"]
    y = np.ascontiguousarray(flat[:ye].reshape(geom["h"], geom["w"]))
    u = np.ascontiguousarray(flat[ye : ye + ce].reshape(geom["ch"], geom["cw"]))
    v = np.ascontiguousarray(flat[ye + ce :].reshape(geom["ch"], geom["cw"]))
    return y, u, v


def _pack_yuv_interleaved(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    b = y.shape[0]
    yf = y.reshape(b, -1)
    uf = u.reshape(b, -1)
    vf = v.reshape(b, -1)
    return np.concatenate([yf, uf, vf], axis=1).tobytes()


def run_reconstruct(
    in_path: pathlib.Path,
    out_mp4: pathlib.Path,
    preset: str = "instagram",
    batch_size: int = 32,
    video_encoder: str = "auto",
    prefer_cuvid: bool = True,
    qp: int = 14,
    device: str = "auto",
    audio_profile: str = "instagram",
) -> dict[str, Any]:
    """Reconstruye video y audio comprimidos estilo Instagram mediante GPU CUDA o fallback CPU C11."""
    t_wall0 = time.perf_counter()
    info = ffprobe_media(in_path)
    w, h = info["width"], info["height"]
    wc, hc = (w + 1) // 2, (h + 1) // 2
    frame_bytes = w * h + 2 * wc * hc

    pcm_restored = None
    audio_stats: dict[str, Any] = {}
    t_aud0 = time.perf_counter()
    if info["has_audio"]:
        pcm_in, sr, ch, dec_ms = extract_pcm16_pipe(in_path)
        if hasattr(_audio_restore_mod, "restore_universal_audio"):
            pcm_restored, a_stats = _audio_restore_mod.restore_universal_audio(
                pcm_in, sample_rate=sr, profile=audio_profile
            )
        else:
            pcm_restored, a_stats = restore_heaac_stereo(pcm_in, sample_rate=sr)
        audio_stats = {"decode_ms": dec_ms, "sample_rate": sr, "channels": ch, "samples": int(pcm_in.shape[0]), **a_stats}
    audio_wall_ms = (time.perf_counter() - t_aud0) * 1000.0

    bridge = HzvNativeBridge()
    use_dev, cuda = open_compute_backend(device)
    if use_dev == "cuda" and ((w & 1) != 0 or (h & 1) != 0):
        if cuda is not None:
            cuda.close()
        cuda = None
        use_dev = "cpu"

    stats_compute: dict[str, Any] = {}
    try:
        if use_dev == "cuda" and cuda is not None:
            recon_runner: Any = FiberReconstructorGpu(cuda, w, h, max_batch=batch_size + 2, preset=preset)
        else:
            recon_runner = FiberReconstructorCpu(bridge, w, h, wc=wc, hc=hc, preset=preset)

        def stream_reconstructed(out_pipe: Any) -> int:
            proc_in = open_yuv420p_reader(in_path, info, prefer_cuvid=(prefer_cuvid and use_dev == "cuda"))
            assert proc_in.stdout is not None
            written = 0
            prev_raw: bytes | None = None
            buf: list[bytes] = []

            for _ in range(batch_size + 1):
                f = read_exact(proc_in.stdout, frame_bytes)
                if len(f) < frame_bytes:
                    break
                buf.append(f)

            while buf:
                take = min(batch_size, len(buf))
                has_next = len(buf) > take
                win_list: list[bytes] = []
                t_off = 0
                if prev_raw is not None:
                    win_list.append(prev_raw)
                    t_off = 1
                win_list.extend(buf[:take])
                if has_next:
                    win_list.append(buf[take])

                y_win, u_win, v_win = _split_yuv_batch(win_list, w, h)
                u_core = np.ascontiguousarray(u_win[t_off : t_off + take])
                v_core = np.ascontiguousarray(v_win[t_off : t_off + take])
                y_rec, u_rec, v_rec = recon_runner.process_batch(y_win, u_core, v_core, t_off, take)
                out_pipe.write(_pack_yuv_interleaved(y_rec, u_rec, v_rec))
                written += take

                prev_raw = buf[take - 1]
                buf = buf[take:]
                while len(buf) < batch_size + 1:
                    f = read_exact(proc_in.stdout, frame_bytes)
                    if len(f) < frame_bytes:
                        break
                    buf.append(f)

            proc_in.stdout.close()
            rc_in = proc_in.wait()
            if rc_in != 0:
                err_in = proc_in.stderr.read().decode("utf-8", errors="replace") if proc_in.stderr else ""
                raise RuntimeError(f"ffmpeg lector fallo rc={rc_in}: {err_in}")
            return written

        mux_info = _mux_video_and_audio_mp4(
            stream_reconstructed, w, h, info["fps_num"], info["fps_den"], out_mp4,
            pcm_restored, info["sample_rate"] or 44100, video_encoder=video_encoder, qp=qp,
            color_meta=info, device=use_dev,
        )
        k_ms = recon_runner.gpu_kernel_ms if use_dev == "cuda" else recon_runner.cpu_kernel_ms
        stats_compute = {
            "device": use_dev,
            "gpu_guard": cuda.guard if cuda is not None else {},
            "gpu_kernel_ms": recon_runner.gpu_kernel_ms,
            "cpu_kernel_ms": getattr(recon_runner, "cpu_kernel_ms", 0.0),
            "gpu_frames": recon_runner.gpu_frames,
            "gpu_kernel_fps": (recon_runner.gpu_frames * 1000.0 / k_ms) if k_ms > 0 else 0.0,
            "preset": preset,
        }
    finally:
        if cuda is not None:
            cuda.close()

    total_wall_ms = (time.perf_counter() - t_wall0) * 1000.0
    n_frames = mux_info["frames_written"]
    return {
        "version": HZV_VERSION,
        "device": use_dev,
        "input": str(in_path),
        "output": str(out_mp4),
        "width": w,
        "height": h,
        "fps": info["fps"],
        "frames": n_frames,
        "audio": audio_stats,
        "audio_wall_ms": audio_wall_ms,
        "video_gpu": stats_compute,
        "mux": mux_info,
        "total_wall_ms": total_wall_ms,
        "end_to_end_fps": (n_frames * 1000.0 / total_wall_ms) if total_wall_ms > 0 else 0.0,
    }


def _pack_hzv_header(
    mode: int, has_audio: bool, width: int, height: int, fps_num: int, fps_den: int,
    total_frames: int, gop_size: int, sample_rate: int, channels: int, vida_q: int,
    audio_offset: int, bridge: HzvNativeBridge,
    pix_fmt_id: int = 0, flags: int | None = None,
) -> bytes:
    eff_flags = (1 if has_audio else 0) if flags is None else int(flags)
    raw48 = struct.pack(
        HZV_HDR_FMT,
        HZV_MAGIC, 1, mode, pix_fmt_id, eff_flags,
        width, height, fps_num, fps_den, total_frames, gop_size,
        min(65535, int(sample_rate)), min(65535, int(channels)), vida_q, audio_offset,
    )
    crc = bridge.crc32(raw48)
    return raw48 + struct.pack("<I", crc)


def _unpack_hzv_header(data: bytes, bridge: HzvNativeBridge) -> dict[str, Any]:
    if len(data) < HZV_HDR_BYTES:
        raise ValueError("Cabecera HZV1 incompleta")
    raw48 = data[:48]
    stored_crc = struct.unpack_from("<I", data, 48)[0]
    if bridge.crc32(raw48) != stored_crc:
        raise ValueError("CRC-32 invalido en cabecera global HZV1")
    fields = struct.unpack(HZV_HDR_FMT, raw48)
    if fields[0] != HZV_MAGIC or fields[1] != 1:
        raise ValueError(f"Firma/version HZV1 invalida: {fields[:2]}")
    pf_id = int(fields[3])
    return {
        "mode": fields[2],
        "pix_fmt_id": pf_id,
        "pix_fmt": PIX_FMT_BY_ID.get(pf_id, "yuv420p"),
        "flags": int(fields[4]),
        "has_audio": bool(fields[4] & 1),
        "has_meta": bool(fields[4] & 2),
        "has_index": bool(fields[4] & 4),
        "has_subtitles": bool(fields[4] & 8),
        "width": fields[5],
        "height": fields[6],
        "fps_num": fields[7],
        "fps_den": fields[8],
        "total_frames": fields[9],
        "gop_size": fields[10],
        "sample_rate": fields[11],
        "channels": fields[12],
        "vida_quality": fields[13],
        "audio_offset": fields[14],
    }


def _write_crc_chunk(f_out: Any, magic: bytes, payload: bytes, bridge: HzvNativeBridge) -> int:
    hdr = magic + struct.pack("<I", len(payload))
    crc = bridge.crc32(hdr + payload)
    f_out.write(hdr)
    f_out.write(payload)
    f_out.write(struct.pack("<I", crc))
    return 8 + len(payload) + 4


def _read_crc_chunk(f_in: Any, bridge: HzvNativeBridge) -> tuple[bytes, bytes] | None:
    hdr = read_exact(f_in, 8)
    if not hdr:
        return None
    if len(hdr) < 8:
        raise ValueError("Chunk HZV truncado en cabecera")
    magic = hdr[:4]
    plen = struct.unpack_from("<I", hdr, 4)[0]
    payload = read_exact(f_in, plen)
    crc_raw = read_exact(f_in, 4)
    if len(payload) != plen or len(crc_raw) != 4:
        raise ValueError("Chunk HZV truncado en datos/CRC")
    stored_crc = struct.unpack("<I", crc_raw)[0]
    if bridge.crc32(hdr + payload) != stored_crc:
        raise ValueError(f"CRC-32 invalido en chunk {magic!r}")
    return magic, payload


def _pack_hzvi_index(gop_entries: list[tuple[int, int, int, int, int]], aux_entries: list[tuple[int, int, int]]) -> bytes:
    """Empaqueta indice de keyframes HZVI: [u32 n_gops][u32 n_aux] + gops(<QQQII) + aux(<IIQ)."""
    parts = [struct.pack("<II", len(gop_entries), len(aux_entries))]
    for off, pts0, dur, f0, nf in gop_entries:
        parts.append(struct.pack("<QQQII", off, max(0, pts0), max(0, dur), f0, nf))
    for kind, tid, off in aux_entries:
        parts.append(struct.pack("<IIQ", kind, tid, off))
    return b"".join(parts)


def _unpack_hzvi_index(payload: bytes) -> tuple[list[dict[str, int]], list[dict[str, int]]]:
    if len(payload) < 8:
        raise ValueError("Chunk HZVI truncado")
    n_gops, n_aux = struct.unpack_from("<II", payload, 0)
    need = 8 + n_gops * 32 + n_aux * 16
    if len(payload) != need:
        raise ValueError(f"Tamano HZVI inconsistente ({len(payload)} != {need})")
    pos = 8
    gops: list[dict[str, int]] = []
    for _ in range(n_gops):
        off, pts0, dur, f0, nf = struct.unpack_from("<QQQII", payload, pos)
        pos += 32
        gops.append({"offset": off, "first_pts_us": pts0, "duration_us": dur, "first_frame": f0, "n_frames": nf})
    aux: list[dict[str, int]] = []
    for _ in range(n_aux):
        kind, tid, off = struct.unpack_from("<IIQ", payload, pos)
        pos += 16
        aux.append({"kind": kind, "track_id": tid, "offset": off})
    return gops, aux


def _pack_track_chunk(track_id: int, meta: dict[str, Any], payload_bytes: bytes) -> bytes:
    meta_b = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    return struct.pack("<II", int(track_id), len(meta_b)) + meta_b + payload_bytes


def _unpack_track_chunk(payload: bytes) -> tuple[int, dict[str, Any], bytes]:
    if len(payload) < 8:
        raise ValueError("Chunk de pista truncado")
    tid, mlen = struct.unpack_from("<II", payload, 0)
    if 8 + mlen > len(payload):
        raise ValueError("Metadatos de pista truncados")
    meta = json.loads(payload[8 : 8 + mlen].decode("utf-8"))
    return int(tid), meta, payload[8 + mlen :]


def run_encode_hzv(
    in_path: pathlib.Path | str,
    out_hzv: pathlib.Path | str,
    mode: str = "vida",
    vida_quality: int = 80,
    gop_size: int | None = None,
    sub_gop: int = 15,
    max_frames: int = 0,
    prefer_cuvid: bool = True,
    track_inloop_sha256: bool = False,
    device: str = "auto",
    pix_fmt: str = "auto",
    audio_tracks: str = "all",
    raw_width: int = 0,
    raw_height: int = 0,
    raw_fps: str = "30/1",
) -> dict[str, Any]:
    """Codifica video+audio+subtitulos al contenedor `.hzv` v2.0 (o legacy `vida-v11`/`vida-v12`/`lossless-v11`)."""
    t0 = time.perf_counter()
    in_is_stdin = str(in_path) == "-"
    out_is_stdout = str(out_hzv) == "-"
    bridge = HzvNativeBridge()

    if in_is_stdin:
        if raw_width <= 0 or raw_height <= 0:
            raise ValueError("Modo pipe stdin (`-`) requiere --width y --height")
        eff_pix_fmt = normalize_pix_fmt(None, pix_fmt if pix_fmt != "auto" else "yuv420p")
        fps_num, fps_den = _parse_ratio_str(raw_fps, (30, 1))
        info: dict[str, Any] = {
            "width": raw_width,
            "height": raw_height,
            "pix_fmt": eff_pix_fmt,
            "v_codec": "rawvideo",
            "fps_num": fps_num,
            "fps_den": fps_den,
            "fps": fps_num / fps_den,
            "is_vfr": False,
            "time_base_num": 1,
            "time_base_den": 1_000_000,
            "color_primaries": "unknown",
            "color_trc": "unknown",
            "colorspace": "unknown",
            "color_range": "unknown",
            "sar": "1:1",
            "rotation": 0,
            "has_audio": False,
            "sample_rate": 0,
            "channels": 0,
            "audio_tracks": [],
            "subtitle_tracks": [],
        }
        pts_all_us: list[int] = []
    else:
        in_p = pathlib.Path(in_path)
        info = ffprobe_media(in_p)
        eff_pix_fmt = normalize_pix_fmt(info["pix_fmt"], pix_fmt)
        pts_all_us, vfr_detected = extract_video_pts_us(in_p, info["fps"], max_frames=max_frames)
        if vfr_detected:
            info["is_vfr"] = True

    w, h = info["width"], info["height"]
    geom = plane_geometry(w, h, eff_pix_fmt)
    cw, ch = geom["cw"], geom["ch"]
    bd = geom["bit_depth"]
    frame_bytes = geom["frame_bytes"]

    if mode == "lossless":
        mode_id = HZV_MODE_L20
    elif mode == "lossless-v11":
        mode_id = HZV_MODE_L
    elif mode == "vida-v11":
        mode_id = HZV_MODE_V
    elif mode == "vida-v12":
        mode_id = HZV_MODE_V12
    elif mode == "vida":
        mode_id = HZV_MODE_V20
    else:
        raise ValueError(f"Modo HZV desconocido: {mode}")

    if gop_size is None:
        gop_size = 150 if mode_id in (HZV_MODE_V12, HZV_MODE_V20) else 30

    is_v20_mode = mode_id in (HZV_MODE_V20, HZV_MODE_L20)

    # Audio & subtitulos
    audio_chunks_v20: list[tuple[int, dict[str, Any], bytes]] = []
    sub_chunks_v20: list[tuple[int, dict[str, Any], bytes]] = []
    pcm_bytes_hz2 = b""
    pcm_raw_bytes = 0
    hz2_ms = 0.0
    sr, ch_cnt = 0, 0

    if not in_is_stdin and info["has_audio"]:
        in_p = pathlib.Path(in_path)
        sel_ids = _select_audio_track_ids(info.get("audio_tracks", []), audio_tracks)
        audio_cli = _try_import_audio_cli() if is_v20_mode else None
        if is_v20_mode and sel_ids and audio_cli is not None and hasattr(audio_cli, "extract_all_audio_tracks_hza2"):
            t_a0 = time.perf_counter()
            extracted = audio_cli.extract_all_audio_tracks_hza2(in_p, track_selection=audio_tracks)
            hz2_ms = (time.perf_counter() - t_a0) * 1000.0
            bps_map = {1: 2, 2: 3, 3: 4, 4: 4}
            for item in extracted:
                tid = int(item["track_id"])
                hza_bytes = item["hza2_bytes"]
                ameta = {k: v for k, v in item.items() if k != "hza2_bytes"}
                ameta["lang"] = ameta.get("language", ameta.get("lang", "und"))
                sfmt_id = int(ameta.get("sample_fmt", 1))
                rb = int(ameta.get("total_frames", 0)) * int(ameta.get("channels", 2)) * bps_map.get(sfmt_id, 2)
                ameta["raw_bytes"] = rb
                pcm_raw_bytes += rb
                audio_chunks_v20.append((tid, ameta, hza_bytes))
            if audio_chunks_v20:
                sr = int(audio_chunks_v20[0][1].get("sample_rate", info["sample_rate"] or 48000))
                ch_cnt = int(audio_chunks_v20[0][1].get("channels", info["channels"] or 2))
        elif sel_ids:
            pcm_in, sr, ch_cnt, _ = extract_pcm16_pipe(in_p)
            if max_frames > 0 and info["fps"] > 0:
                lim_samp = min(pcm_in.shape[0], int(round(max_frames / info["fps"] * sr)))
                pcm_in = np.ascontiguousarray(pcm_in[:lim_samp])
            pcm_raw_bytes = pcm_in.nbytes
            t_h0 = time.perf_counter()
            pcm_bytes_hz2 = bridge.hz2_encode(pcm_in, sr)
            hz2_ms = (time.perf_counter() - t_h0) * 1000.0

    if not in_is_stdin and is_v20_mode and info.get("subtitle_tracks"):
        sub_extracted = _extract_subtitle_tracks(pathlib.Path(in_path), info["subtitle_tracks"])
        for smeta, sbytes in sub_extracted:
            sub_chunks_v20.append((int(smeta["track_id"]), smeta, sbytes))

    # Preparar stream de entrada de frames
    proc_in: subprocess.Popen[bytes] | None = None
    if in_is_stdin:
        frame_stream: Any = sys.stdin.buffer
    else:
        proc_in = open_rawvideo_reader(
            pathlib.Path(in_path), info, pix_fmt=eff_pix_fmt, prefer_cuvid=(prefer_cuvid and device != "cpu")
        )
        assert proc_in.stdout is not None
        frame_stream = proc_in.stdout

    total_frames = 0
    video_payload_bytes = 0
    video_chunk_bytes = 0
    cuda_guard: dict[str, Any] = {}
    used_device = "cpu"
    gpu_kernel_ms = 0.0
    c_cpu_ms = 0.0
    tier_counts: list[int] = [0, 0, 0, 0, 0, 0] if mode_id in (HZV_MODE_V12, HZV_MODE_V20) else [0, 0, 0, 0]
    scene_cuts_detected = 0
    hzvg_chunks = 0
    hzv2_chunks = 0
    hzv3_chunks = 0
    hzl2_chunks = 0
    substream_bytes: dict[str, int] = {}
    inloop_hasher = hashlib.sha256() if track_inloop_sha256 else None
    gop_index_entries: list[tuple[int, int, int, int, int]] = []
    aux_index_entries: list[tuple[int, int, int]] = []

    if mode_id == HZV_MODE_V20:
        pad_wy, pad_hy, pad_wc, pad_hc = geom["pad_wy"], geom["pad_hy"], geom["pad_wc"], geom["pad_hc"]
    elif mode_id == HZV_MODE_V12:
        pad_wy, pad_hy = _modev12_padded_dims(w, h)
        pad_wc, pad_hc = pad_wy // 2, pad_hy // 2
    elif mode_id == HZV_MODE_V:
        pad_wy, pad_hy = _modev_padded_dims(w, h)
        pad_wc, pad_hc = pad_wy // 2, pad_hy // 2
    else:
        pad_wy, pad_hy, pad_wc, pad_hc = geom["pad_wy"], geom["pad_hy"], geom["pad_wc"], geom["pad_hc"]

    def _frame_pts_us(fidx: int) -> int:
        if fidx < len(pts_all_us):
            return int(pts_all_us[fidx])
        fps = info["fps"] if info["fps"] > 0 else 30.0
        return int(round(fidx * 1_000_000.0 / fps))

    has_any_audio = bool(audio_chunks_v20) or bool(pcm_bytes_hz2)
    hdr_flags = (
        (1 if has_any_audio else 0)
        | (2 if is_v20_mode else 0)
        | (4 if (is_v20_mode and not out_is_stdout) else 0)
        | (8 if bool(sub_chunks_v20) else 0)
    )

    hzvm_meta: dict[str, Any] = {
        "hzv_version": HZV_VERSION,
        "pix_fmt": eff_pix_fmt,
        "bit_depth": bd,
        "width": w,
        "height": h,
        "chroma_w": cw,
        "chroma_h": ch,
        "pad_w_y": pad_wy,
        "pad_h_y": pad_hy,
        "pad_w_c": pad_wc,
        "pad_h_c": pad_hc,
        "color_primaries": info.get("color_primaries", "unknown"),
        "color_trc": info.get("color_trc", "unknown"),
        "colorspace": info.get("colorspace", "unknown"),
        "color_range": info.get("color_range", "unknown"),
        "sar": info.get("sar", "1:1"),
        "rotation": info.get("rotation", 0),
        "is_vfr": bool(info.get("is_vfr", False)),
        "time_base_num": info.get("time_base_num", 1),
        "time_base_den": info.get("time_base_den", 1_000_000),
        "fps_num": info["fps_num"],
        "fps_den": info["fps_den"],
        "audio_tracks": [m for _, m, _ in audio_chunks_v20],
        "subtitle_tracks": [m for _, m, _ in sub_chunks_v20],
    }

    if not out_is_stdout:
        out_p = pathlib.Path(out_hzv)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        f_ctx: Any = open(out_p, "w+b")
    else:
        f_ctx = None

    f_out: Any = sys.stdout.buffer if out_is_stdout else f_ctx
    bytes_written_total = 0

    def _cur_offset() -> int:
        return bytes_written_total if out_is_stdout else int(f_out.tell())

    def _emit_chunk(magic: bytes, payload: bytes) -> int:
        nonlocal bytes_written_total
        nb = _write_crc_chunk(f_out, magic, payload, bridge)
        bytes_written_total += nb
        return nb

    try:
        init_hdr = _pack_hzv_header(
            mode_id, has_any_audio, w, h, info["fps_num"], info["fps_den"],
            0, gop_size, sr, ch_cnt,
            vida_quality if mode_id in (HZV_MODE_V, HZV_MODE_V12, HZV_MODE_V20) else 0,
            0, bridge, pix_fmt_id=PIX_FMT_INFO[eff_pix_fmt]["id"], flags=hdr_flags,
        )
        f_out.write(init_hdr)
        bytes_written_total += len(init_hdr)

        if is_v20_mode:
            _emit_chunk(b"HZVM", json.dumps(hzvm_meta, ensure_ascii=False).encode("utf-8"))

        if mode_id == HZV_MODE_L:
            batch_limit = max(gop_size, 32)
            while True:
                frames_buf: list[bytes] = []
                for _ in range(batch_limit):
                    if max_frames > 0 and total_frames + len(frames_buf) >= max_frames:
                        break
                    fb = read_exact(frame_stream, frame_bytes)
                    if len(fb) < frame_bytes:
                        break
                    frames_buf.append(fb)
                if not frames_buf:
                    break
                arr = np.frombuffer(b"".join(frames_buf), dtype=np.uint8).reshape(len(frames_buf), frame_bytes)
                t_c0 = time.perf_counter()
                blob = bridge.encode_lossless_batch(arr, w, h, gop_size=sub_gop)
                c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                video_payload_bytes += len(blob)
                video_chunk_bytes += _emit_chunk(b"HZLG", blob)
                total_frames += len(frames_buf)

        elif mode_id == HZV_MODE_L20:
            batch_limit = max(gop_size, 1)
            while True:
                frames_buf = []
                batch_pts: list[int] = []
                f_start = total_frames
                for _ in range(batch_limit):
                    if max_frames > 0 and total_frames + len(frames_buf) >= max_frames:
                        break
                    fb = read_exact(frame_stream, frame_bytes)
                    if len(fb) < frame_bytes:
                        break
                    batch_pts.append(_frame_pts_us(total_frames + len(frames_buf)))
                    frames_buf.append(fb)
                if not frames_buf:
                    break
                nf_b = len(frames_buf)
                arr = np.frombuffer(b"".join(frames_buf), dtype=np.uint8).reshape(nf_b, frame_bytes)
                t_c0 = time.perf_counter()
                hzl2_blob = bridge.encode_lossless_v2_batch(arr, w, h, cw, ch, bit_depth=bd, gop_size=min(sub_gop, nf_b))
                c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                chunk_off = _cur_offset()
                payload_l2 = struct.pack("<III", nf_b, len(hzl2_blob), 1) + struct.pack(f"<{nf_b}q", *batch_pts) + hzl2_blob
                video_payload_bytes += len(payload_l2)
                video_chunk_bytes += _emit_chunk(b"HZL2", payload_l2)
                hzl2_chunks += 1
                dur_us = (batch_pts[-1] - batch_pts[0]) if nf_b > 1 else int(round(1_000_000.0 / max(1.0, info["fps"])))
                gop_index_entries.append((chunk_off, batch_pts[0], dur_us, f_start, nf_b))
                total_frames += nf_b

        elif mode_id == HZV_MODE_V:
            used_device, cuda = open_compute_backend("cuda")
            assert cuda is not None
            try:
                cuda_guard = cuda.guard
                sess = ModeVGpuSession(cuda, bridge, pad_wy, pad_hy)
                while True:
                    gop_frames: list[bytes] = []
                    for _ in range(gop_size):
                        if max_frames > 0 and total_frames + len(gop_frames) >= max_frames:
                            break
                        fb = read_exact(frame_stream, frame_bytes)
                        if len(fb) < frame_bytes:
                            break
                        gop_frames.append(fb)
                    if not gop_frames:
                        break
                    y_arr, u_arr, v_arr = _split_yuv_batch(gop_frames, w, h)
                    cur_chunks: list[bytes] = []
                    cur_count = 0
                    for i in range(len(gop_frames)):
                        if i > 0 and cur_count > 0:
                            diff_y = np.abs(y_arr[i].astype(np.int16) - y_arr[i - 1].astype(np.int16))
                            if float(np.mean(diff_y)) > 14.0 or float(np.percentile(diff_y, 90)) > 38.0:
                                gop_blob = struct.pack("<I", cur_count) + b"".join(cur_chunks)
                                video_payload_bytes += len(gop_blob)
                                video_chunk_bytes += _emit_chunk(b"HZVG", gop_blob)
                                hzvg_chunks += 1
                                scene_cuts_detected += 1
                                cur_chunks = []
                                cur_count = 0
                        is_pf = 0 if cur_count == 0 else 1
                        yi = _pad_plane_edge(y_arr[i], pad_hy, pad_wy)
                        ui = _pad_plane_edge(u_arr[i], pad_hc, pad_wc)
                        vi = _pad_plane_edge(v_arr[i], pad_hc, pad_wc)
                        f_blob = sess.encode_frame(yi, ui, vi, is_pf, vida_quality)
                        cur_chunks.append(struct.pack("<I", len(f_blob)))
                        cur_chunks.append(f_blob)
                        cur_count += 1
                    if cur_count > 0:
                        gop_blob = struct.pack("<I", cur_count) + b"".join(cur_chunks)
                        video_payload_bytes += len(gop_blob)
                        video_chunk_bytes += _emit_chunk(b"HZVG", gop_blob)
                        hzvg_chunks += 1
                    total_frames += len(gop_frames)
                gpu_kernel_ms = sess.gpu_kernel_ms
                c_cpu_ms = sess.c_pack_ms
                tier_counts = list(sess.tier_counts)
            finally:
                cuda.close()

        else:
            # HZV v1.2 (HZV2) o HZV v2.0 (HZV3) — ambos soportan CUDA GPU o CPU C11 bit-exacto!
            used_device, cuda = open_compute_backend(device)
            need_crop = (pad_wy != w) or (pad_hy != h) or (pad_wc != cw) or (pad_hc != ch)
            try:
                cuda_guard = cuda.guard if cuda is not None else {}
                sess20 = ModeV20Session(cuda, bridge, pad_wy, pad_hy, pad_wc, pad_hc, bit_depth=bd)
                prev_y_orig: np.ndarray | None = None
                cur_gop_count = 0
                gop_first_frame = 0

                def _flush_current_gop() -> None:
                    nonlocal video_payload_bytes, video_chunk_bytes, hzv2_chunks, hzv3_chunks, cur_gop_count
                    chunk_off = _cur_offset()
                    if mode_id == HZV_MODE_V12:
                        gop_blob = sess20.flush_gop()
                        video_payload_bytes += len(gop_blob)
                        video_chunk_bytes += _emit_chunk(b"HZV2", gop_blob)
                        hzv2_chunks += 1
                    else:
                        gop_blob, nf_g, g_pts = sess20.flush_gop_v3()
                        video_payload_bytes += len(gop_blob)
                        video_chunk_bytes += _emit_chunk(b"HZV3", gop_blob)
                        hzv3_chunks += 1
                        pts0 = g_pts[0] if g_pts else 0
                        dur_us = (g_pts[-1] - g_pts[0]) if len(g_pts) > 1 else int(round(1_000_000.0 / max(1.0, info["fps"])))
                        gop_index_entries.append((chunk_off, pts0, dur_us, gop_first_frame, nf_g))
                    cur_gop_count = 0

                while True:
                    if max_frames > 0 and total_frames >= max_frames:
                        break
                    fb = read_exact(frame_stream, frame_bytes)
                    if len(fb) < frame_bytes:
                        break
                    y_orig, u_orig, v_orig = _unpack_raw_frame(fb, geom)
                    y_pad = _pad_plane_edge(y_orig, pad_hy, pad_wy)
                    u_pad = _pad_plane_edge(u_orig, pad_hc, pad_wc)
                    v_pad = _pad_plane_edge(v_orig, pad_hc, pad_wc)

                    y_me_ready = False
                    if cur_gop_count >= gop_size:
                        _flush_current_gop()
                    elif cur_gop_count > 0 and prev_y_orig is not None:
                        is_cut, _, _ = sess20.check_scene_cut_and_me_y(y_pad, y_orig, prev_y_orig, vida_quality)
                        if is_cut:
                            _flush_current_gop()
                            scene_cuts_detected += 1
                        else:
                            y_me_ready = True

                    if cur_gop_count == 0:
                        gop_first_frame = total_frames
                    is_pf = 0 if cur_gop_count == 0 else 1
                    f_pts = _frame_pts_us(total_frames)
                    sess20.encode_frame_to_gop(y_pad, u_pad, v_pad, is_pf, vida_quality, y_me_ready=y_me_ready, pts_us=f_pts)

                    if inloop_hasher is not None:
                        ry, ru, rv = sess20.read_recon()
                        if need_crop:
                            ry = np.ascontiguousarray(ry[:h, :w])
                            ru = np.ascontiguousarray(ru[:ch, :cw])
                            rv = np.ascontiguousarray(rv[:ch, :cw])
                        inloop_hasher.update(ry.tobytes() + ru.tobytes() + rv.tobytes())

                    prev_y_orig = y_orig
                    cur_gop_count += 1
                    total_frames += 1

                if cur_gop_count > 0:
                    _flush_current_gop()

                gpu_kernel_ms = sess20.gpu_kernel_ms
                c_cpu_ms = sess20.c_cpu_ms
                tier_counts = list(sess20.tier_counts)
                substream_bytes = dict(sess20.substream_bytes)
            finally:
                if cuda is not None:
                    cuda.close()

        if proc_in is not None:
            assert proc_in.stdout is not None
            proc_in.stdout.close()
            if max_frames > 0 and proc_in.poll() is None:
                proc_in.terminate()
            rc_in = proc_in.wait()
            if rc_in != 0 and max_frames == 0:
                err_in = proc_in.stderr.read().decode("utf-8", errors="replace") if proc_in.stderr else ""
                raise RuntimeError(f"ffmpeg lector fallo rc={rc_in}: {err_in}")

        audio_offset = 0
        audio_chunk_bytes = 0
        sub_chunk_bytes = 0

        if audio_chunks_v20:
            audio_offset = _cur_offset()
            for tid, ameta, hza_b in audio_chunks_v20:
                off = _cur_offset()
                aux_index_entries.append((1, tid, off))
                audio_chunk_bytes += _emit_chunk(b"HZAT", _pack_track_chunk(tid, ameta, hza_b))
        elif pcm_bytes_hz2:
            audio_offset = _cur_offset()
            aux_index_entries.append((2, 0, audio_offset))
            audio_chunk_bytes = _emit_chunk(b"HZAU", pcm_bytes_hz2)

        for tid, smeta, sbytes in sub_chunks_v20:
            off = _cur_offset()
            aux_index_entries.append((3, tid, off))
            sub_chunk_bytes += _emit_chunk(b"HZVS", _pack_track_chunk(tid, smeta, sbytes))

        if is_v20_mode and not out_is_stdout:
            idx_off = _cur_offset()
            _emit_chunk(b"HZVI", _pack_hzvi_index(gop_index_entries, aux_index_entries))
            _emit_chunk(b"HZVF", struct.pack("<Q", idx_off))

        if not out_is_stdout:
            f_out.seek(0)
            hdr = _pack_hzv_header(
                mode_id, has_any_audio, w, h, info["fps_num"], info["fps_den"],
                total_frames, gop_size, sr, ch_cnt,
                vida_quality if mode_id in (HZV_MODE_V, HZV_MODE_V12, HZV_MODE_V20) else 0,
                audio_offset, bridge, pix_fmt_id=PIX_FMT_INFO[eff_pix_fmt]["id"], flags=hdr_flags,
            )
            f_out.write(hdr)
        else:
            f_out.flush()
    finally:
        if f_ctx is not None:
            f_ctx.close()

    total_ms = (time.perf_counter() - t0) * 1000.0
    file_bytes = bytes_written_total if out_is_stdout else int(pathlib.Path(out_hzv).stat().st_size)
    raw_yuv_bytes = total_frames * frame_bytes
    dur_s = total_frames / info["fps"] if info["fps"] > 0 else 1.0
    res: dict[str, Any] = {
        "input": str(in_path),
        "output": str(out_hzv),
        "version": HZV_VERSION,
        "device": used_device,
        "mode": mode,
        "mode_id": mode_id,
        "pix_fmt": eff_pix_fmt,
        "bit_depth": bd,
        "width": w,
        "height": h,
        "chroma_width": cw,
        "chroma_height": ch,
        "padded_width": pad_wy,
        "padded_height": pad_hy,
        "padded_chroma_width": pad_wc,
        "padded_chroma_height": pad_hc,
        "is_vfr": bool(info.get("is_vfr", False)),
        "frames": total_frames,
        "fps": info["fps"],
        "gop_size": gop_size,
        "scene_cuts_detected": scene_cuts_detected,
        "hzvg_chunks": hzvg_chunks,
        "hzv2_chunks": hzv2_chunks,
        "hzv3_chunks": hzv3_chunks,
        "hzl2_chunks": hzl2_chunks,
        "index_entries": len(gop_index_entries),
        "audio_tracks_count": len(audio_chunks_v20) if audio_chunks_v20 else (1 if pcm_bytes_hz2 else 0),
        "subtitle_tracks_count": len(sub_chunks_v20),
        "vida_quality": vida_quality if mode_id in (HZV_MODE_V, HZV_MODE_V12, HZV_MODE_V20) else 0,
        "file_bytes": file_bytes,
        "header_bytes": HZV_HDR_BYTES,
        "video_bytes": video_chunk_bytes,
        "audio_hz2_bytes": audio_chunk_bytes,
        "subtitle_bytes": sub_chunk_bytes,
        "raw_yuv_bytes": raw_yuv_bytes,
        "raw_pcm_bytes": pcm_raw_bytes,
        "video_ratio": (raw_yuv_bytes / max(1, video_chunk_bytes)),
        "audio_ratio": (pcm_raw_bytes / max(1, audio_chunk_bytes)) if audio_chunk_bytes else 0.0,
        "video_mbps": (video_chunk_bytes * 8.0) / (dur_s * 1e6),
        "video_bpp": (video_chunk_bytes * 8.0) / max(1, total_frames * w * h),
        "tier_counts": tier_counts,
        "substream_bytes": substream_bytes,
        "gpu_kernel_ms": gpu_kernel_ms,
        "gpu_kernel_fps": (total_frames * 1000.0 / gpu_kernel_ms) if gpu_kernel_ms > 0 else 0.0,
        "c_cpu_ms": c_cpu_ms,
        "hz2_audio_ms": hz2_ms,
        "total_wall_ms": total_ms,
        "end_to_end_fps": (total_frames * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "realtime_x": ((total_frames / info["fps"]) * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "gpu_guard": cuda_guard,
    }
    if inloop_hasher is not None:
        res["inloop_yuv_sha256"] = inloop_hasher.hexdigest()
    return res


def _try_read_hzvi_footer(f_in: Any, file_size: int, bridge: HzvNativeBridge) -> tuple[list[dict[str, int]], list[dict[str, int]]] | None:
    if file_size < HZV_HDR_BYTES + 20:
        return None
    saved = f_in.tell()
    try:
        f_in.seek(file_size - 20)
        chunk = _read_crc_chunk(f_in, bridge)
        if chunk is None or chunk[0] != b"HZVF" or len(chunk[1]) != 8:
            return None
        idx_off = struct.unpack("<Q", chunk[1])[0]
        if idx_off < HZV_HDR_BYTES or idx_off >= file_size - 20:
            return None
        f_in.seek(idx_off)
        idx_chunk = _read_crc_chunk(f_in, bridge)
        if idx_chunk is None or idx_chunk[0] != b"HZVI":
            return None
        return _unpack_hzvi_index(idx_chunk[1])
    except Exception:
        return None
    finally:
        f_in.seek(saved)


def run_decode_hzv(
    in_hzv: pathlib.Path | str,
    out_mp4: pathlib.Path | None = None,
    out_raw_yuv: pathlib.Path | str | None = None,
    out_wav: pathlib.Path | None = None,
    out_sub: pathlib.Path | None = None,
    video_encoder: str = "auto",
    qp: int = 14,
    device: str = "auto",
    ss: float | None = None,
    duration: float | None = None,
) -> dict[str, Any]:
    """Decodifica `.hzv` v1.1/v1.2/v2.0 verificando CRC-32, soportando CUDA/CPU, seeking (`--ss`), VFR y pipes (`-`)."""
    t0 = time.perf_counter()
    in_is_stdin = str(in_hzv) == "-"
    out_yuv_is_stdout = str(out_raw_yuv) == "-" if out_raw_yuv is not None else False
    bridge = HzvNativeBridge()

    f_ctx = None if in_is_stdin else open(pathlib.Path(in_hzv), "rb")
    f_in: Any = sys.stdin.buffer if in_is_stdin else f_ctx
    file_size = 0 if in_is_stdin else int(pathlib.Path(in_hzv).stat().st_size)

    tmp_files_to_clean: list[pathlib.Path] = []
    try:
        hdr = _unpack_hzv_header(read_exact(f_in, HZV_HDR_BYTES), bridge)
        w, h = hdr["width"], hdr["height"]
        mode_id = hdr["mode"]
        is_v20_mode = mode_id in (HZV_MODE_V20, HZV_MODE_L20)
        eff_pix_fmt = hdr["pix_fmt"]

        hzvm_meta: dict[str, Any] = {}
        # En v2.0, el primer chunk tras cabecera es HZVM (metadatos)
        first_chunk_peek: tuple[bytes, bytes] | None = None
        if is_v20_mode:
            first_chunk_peek = _read_crc_chunk(f_in, bridge)
            if first_chunk_peek is not None and first_chunk_peek[0] == b"HZVM":
                hzvm_meta = json.loads(first_chunk_peek[1].decode("utf-8"))
                eff_pix_fmt = hzvm_meta.get("pix_fmt", eff_pix_fmt)
                first_chunk_peek = None

        geom = plane_geometry(w, h, eff_pix_fmt)
        cw, ch, bd = geom["cw"], geom["ch"], geom["bit_depth"]

        # Leer indice HZVI si es seekable y v2.0
        hzvi_gops: list[dict[str, int]] = []
        hzvi_aux: list[dict[str, int]] = []
        if not in_is_stdin and is_v20_mode:
            idx_res = _try_read_hzvi_footer(f_in, file_size, bridge)
            if idx_res is not None:
                hzvi_gops, hzvi_aux = idx_res

        # Audio / subtitulos en archivos seekables
        pcm_decoded: np.ndarray | None = None
        hz2_dec_ms = 0.0
        audio_tracks_decoded: list[dict[str, Any]] = []
        sub_tracks_decoded: list[tuple[dict[str, Any], bytes]] = []
        audio_cli = _try_import_audio_cli()

        if not in_is_stdin:
            cur_pos = f_in.tell()
            if hzvi_aux:
                for entry in hzvi_aux:
                    f_in.seek(entry["offset"])
                    ck = _read_crc_chunk(f_in, bridge)
                    if ck is None:
                        continue
                    mk, pl = ck
                    if mk == b"HZAT":
                        tid, ameta, hza_b = _unpack_track_chunk(pl)
                        if audio_cli is not None and hasattr(audio_cli, "decode_hza2_bytes_to_raw"):
                            t_a0 = time.perf_counter()
                            raw_b, ainfo = audio_cli.decode_hza2_bytes_to_raw(hza_b, ss=ss or 0.0, duration=duration)
                            hz2_dec_ms += (time.perf_counter() - t_a0) * 1000.0
                            audio_tracks_decoded.append({"track_id": tid, "meta": {**ameta, **ainfo}, "raw_bytes": raw_b})
                    elif mk == b"HZAU":
                        t_a0 = time.perf_counter()
                        pcm_decoded, sr_dec = bridge.hz2_decode(pl)
                        hz2_dec_ms += (time.perf_counter() - t_a0) * 1000.0
                    elif mk == b"HZVS":
                        tid, smeta, sbytes = _unpack_track_chunk(pl)
                        sub_tracks_decoded.append((smeta, sbytes))
                f_in.seek(cur_pos)
            elif hdr["has_audio"] and hdr["audio_offset"] > 0:
                f_in.seek(hdr["audio_offset"])
                achunk = _read_crc_chunk(f_in, bridge)
                if achunk is None or achunk[0] not in (b"HZAU", b"HZAT"):
                    raise ValueError("Chunk de audio HZAU/HZAT faltante o invalido")
                if achunk[0] == b"HZAU":
                    t_a0 = time.perf_counter()
                    pcm_decoded, sr_dec = bridge.hz2_decode(achunk[1])
                    hz2_dec_ms = (time.perf_counter() - t_a0) * 1000.0
                    if sr_dec != hdr["sample_rate"]:
                        raise ValueError(f"Sample rate audio discrepante: {sr_dec} != {hdr['sample_rate']}")
                elif achunk[0] == b"HZAT" and audio_cli is not None and hasattr(audio_cli, "decode_hza2_bytes_to_raw"):
                    tid, ameta, hza_b = _unpack_track_chunk(achunk[1])
                    t_a0 = time.perf_counter()
                    raw_b, ainfo = audio_cli.decode_hza2_bytes_to_raw(hza_b, ss=ss or 0.0, duration=duration)
                    hz2_dec_ms = (time.perf_counter() - t_a0) * 1000.0
                    audio_tracks_decoded.append({"track_id": tid, "meta": {**ameta, **ainfo}, "raw_bytes": raw_b})
                f_in.seek(cur_pos)

        # Exportar WAV / subtitulos si se pidio
        extra_wavs_for_mux: list[tuple[pathlib.Path, dict[str, Any]]] = []
        sub_files_for_mux: list[tuple[pathlib.Path, dict[str, Any]]] = []

        if audio_tracks_decoded and (out_wav is not None or out_mp4 is not None):
            ffmpeg, _ = find_ffmpeg_tools()
            fmt_id_to_ff = {1: "s16le", 2: "s24le", 3: "s32le", 4: "f32le"}
            for idx, at in enumerate(audio_tracks_decoded):
                am = at["meta"]
                raw_b = at["raw_bytes"]
                sfmt = am.get("ffmpeg_fmt") or fmt_id_to_ff.get(int(am.get("sample_fmt", 1)), "s16le")
                sr_t = int(am.get("sample_rate", 48000))
                ch_t = int(am.get("channels", 2))
                if out_wav is not None and idx == 0:
                    target_w = pathlib.Path(out_wav)
                    target_w.parent.mkdir(parents=True, exist_ok=True)
                else:
                    tf = pathlib.Path(tempfile.gettempdir()) / f"hzv_dec_a{os.getpid()}_{idx}.wav"
                    tmp_files_to_clean.append(tf)
                    target_w = tf
                cmd_w = [
                    ffmpeg, "-y", "-v", "error",
                    "-f", sfmt, "-ar", str(sr_t), "-ac", str(ch_t), "-i", "-",
                    "-c:a", "pcm_s16le" if sfmt == "s16le" else ("pcm_s24le" if sfmt == "s24le" else ("pcm_f32le" if sfmt == "f32le" else "pcm_s32le")),
                    str(target_w),
                ]
                subprocess.run(cmd_w, input=raw_b, check=True, capture_output=True)
                extra_wavs_for_mux.append((target_w, am))
        elif out_wav is not None and pcm_decoded is not None:
            import wave

            out_wav.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(out_wav), "wb") as wf:
                wf.setnchannels(hdr["channels"])
                wf.setsampwidth(2)
                wf.setframerate(hdr["sample_rate"])
                wf.writeframes(pcm_decoded.tobytes())

        if sub_tracks_decoded and (out_sub is not None or out_mp4 is not None):
            for idx, (sm, sb) in enumerate(sub_tracks_decoded):
                ext = "." + sm.get("stored_fmt", "srt")
                if out_sub is not None:
                    sp = pathlib.Path(out_sub) if idx == 0 else pathlib.Path(out_sub).with_name(f"{pathlib.Path(out_sub).stem}.t{idx}{ext}")
                    sp.parent.mkdir(parents=True, exist_ok=True)
                    sp.write_bytes(sb)
                else:
                    sp = pathlib.Path(tempfile.gettempdir()) / f"hzv_dec_s{os.getpid()}_{idx}{ext}"
                    sp.write_bytes(sb)
                    tmp_files_to_clean.append(sp)
                sub_files_for_mux.append((sp, sm))

        # Seeking instantaneo usando HZVI si --ss fue pedido
        start_us = int(round(ss * 1_000_000.0)) if ss is not None else None
        end_us = (
            int(round(((ss or 0.0) + duration) * 1_000_000.0))
            if duration is not None
            else None
        )
        seek_used_index = False
        seek_gops_skipped = 0
        if start_us is not None and hzvi_gops and not in_is_stdin:
            chosen_idx = 0
            for gi, ge in enumerate(hzvi_gops):
                if ge["first_pts_us"] <= start_us:
                    chosen_idx = gi
                else:
                    break
            f_in.seek(hzvi_gops[chosen_idx]["offset"])
            first_chunk_peek = None
            seek_used_index = True
            seek_gops_skipped = chosen_idx

        decoded_frames = 0
        decoded_pts_us: list[int] = []
        gpu_kernel_ms = 0.0
        c_cpu_ms = 0.0
        used_device = "cpu"
        hasher = hashlib.sha256()
        fps_hdr = hdr["fps_num"] / max(1, hdr["fps_den"])

        def _next_chunk() -> tuple[bytes, bytes] | None:
            nonlocal first_chunk_peek
            if first_chunk_peek is not None:
                c = first_chunk_peek
                first_chunk_peek = None
                return c
            if not in_is_stdin and not is_v20_mode and hdr["has_audio"] and hdr["audio_offset"] > 0:
                if f_in.tell() >= hdr["audio_offset"]:
                    return None
            return _read_crc_chunk(f_in, bridge)

        def emit_decoded_frames(out_stream: Any | None) -> int:
            nonlocal decoded_frames, gpu_kernel_ms, c_cpu_ms, used_device
            frame_counter = hzvi_gops[seek_gops_skipped]["first_frame"] if seek_used_index else 0
            stop_now = False

            def _emit_if_in_window(raw_f: bytes, f_pts: int) -> bool:
                nonlocal decoded_frames
                if start_us is not None and f_pts < start_us:
                    return True
                if end_us is not None and f_pts >= end_us:
                    return False
                hasher.update(raw_f)
                if out_stream is not None:
                    out_stream.write(raw_f)
                decoded_pts_us.append(f_pts)
                decoded_frames += 1
                return True

            if mode_id == HZV_MODE_L:
                while True:
                    chunk = _next_chunk()
                    if chunk is None:
                        break
                    magic, payload = chunk
                    if magic in (b"HZAU", b"HZAT", b"HZVS", b"HZVI", b"HZVF", b"HZVM"):
                        continue
                    if magic != b"HZLG":
                        raise ValueError(f"Chunk inesperado en Modo L: {magic!r}")
                    n_gframes = struct.unpack_from("<I", payload, 4)[0]
                    t_c0 = time.perf_counter()
                    arr = bridge.decode_lossless_batch(payload, n_gframes, w, h)
                    c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                    for i in range(n_gframes):
                        f_pts = int(round(frame_counter * 1_000_000.0 / fps_hdr))
                        frame_counter += 1
                        if not _emit_if_in_window(arr[i].tobytes(), f_pts):
                            return decoded_frames

            elif mode_id == HZV_MODE_L20:
                while not stop_now:
                    chunk = _next_chunk()
                    if chunk is None:
                        break
                    magic, payload = chunk
                    if magic in (b"HZAU", b"HZAT", b"HZVS", b"HZVI", b"HZVF", b"HZVM"):
                        continue
                    if magic != b"HZL2":
                        raise ValueError(f"Chunk inesperado en Modo L v2.0: {magic!r}")
                    nf_b, blen, flags = struct.unpack_from("<III", payload, 0)
                    has_pts = bool(flags & 1)
                    pts_off = 12
                    blob_off = 12 + (nf_b * 8 if has_pts else 0)
                    if blob_off + blen != len(payload):
                        raise ValueError("Payload HZL2 truncado o inconsistente")
                    pts_b = list(struct.unpack_from(f"<{nf_b}q", payload, pts_off)) if has_pts else []
                    t_c0 = time.perf_counter()
                    arr = bridge.decode_lossless_v2_batch(payload[blob_off:], nf_b, w, h, cw, ch, bit_depth=bd)
                    c_cpu_ms += (time.perf_counter() - t_c0) * 1000.0
                    for i in range(nf_b):
                        f_pts = pts_b[i] if i < len(pts_b) else int(round(frame_counter * 1_000_000.0 / fps_hdr))
                        frame_counter += 1
                        if not _emit_if_in_window(arr[i].tobytes(), f_pts):
                            stop_now = True
                            break

            elif mode_id == HZV_MODE_V:
                pad_w, pad_h = _modev_padded_dims(w, h)
                hc0, wc0 = h // 2, w // 2
                need_crop = (pad_w != w) or (pad_h != h)
                used_device, cuda = open_compute_backend(device)
                try:
                    sess = ModeVGpuSession(cuda, bridge, pad_w, pad_h)
                    while not stop_now:
                        chunk = _next_chunk()
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic in (b"HZAU", b"HZAT", b"HZVS", b"HZVI", b"HZVF", b"HZVM"):
                            continue
                        if magic != b"HZVG":
                            raise ValueError(f"Chunk inesperado en Modo V v1.1: {magic!r}")
                        n_gframes = struct.unpack_from("<I", payload, 0)[0]
                        pos = 4
                        for i in range(n_gframes):
                            fl = struct.unpack_from("<I", payload, pos)[0]
                            pos += 4
                            y, u, v = sess.decode_frame(payload[pos : pos + fl], 0 if i == 0 else 1)
                            pos += fl
                            if need_crop:
                                y = np.ascontiguousarray(y[:h, :w])
                                u = np.ascontiguousarray(u[:hc0, :wc0])
                                v = np.ascontiguousarray(v[:hc0, :wc0])
                            f_pts = int(round(frame_counter * 1_000_000.0 / fps_hdr))
                            frame_counter += 1
                            if not _emit_if_in_window(y.tobytes() + u.tobytes() + v.tobytes(), f_pts):
                                stop_now = True
                                break
                    gpu_kernel_ms = sess.gpu_kernel_ms
                    c_cpu_ms = sess.c_pack_ms
                finally:
                    if cuda is not None:
                        cuda.close()

            elif mode_id in (HZV_MODE_V12, HZV_MODE_V20):
                if mode_id == HZV_MODE_V12:
                    pad_wy, pad_hy = _modev12_padded_dims(w, h)
                    pad_wc, pad_hc = pad_wy // 2, pad_hy // 2
                else:
                    pad_wy, pad_hy, pad_wc, pad_hc = geom["pad_wy"], geom["pad_hy"], geom["pad_wc"], geom["pad_hc"]
                need_crop = (pad_wy != w) or (pad_hy != h) or (pad_wc != cw) or (pad_hc != ch)
                used_device, cuda = open_compute_backend(device)
                try:
                    sess20 = ModeV20Session(cuda, bridge, pad_wy, pad_hy, pad_wc, pad_hc, bit_depth=bd)
                    while not stop_now:
                        chunk = _next_chunk()
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic in (b"HZAU", b"HZAT", b"HZVS", b"HZVI", b"HZVF", b"HZVM"):
                            continue
                        if mode_id == HZV_MODE_V12:
                            if magic != b"HZV2":
                                raise ValueError(f"Chunk inesperado en Modo V v1.2: {magic!r}")
                            for y, u, v in sess20.decode_gop(payload):
                                if need_crop:
                                    y = np.ascontiguousarray(y[:h, :w])
                                    u = np.ascontiguousarray(u[:ch, :cw])
                                    v = np.ascontiguousarray(v[:ch, :cw])
                                f_pts = int(round(frame_counter * 1_000_000.0 / fps_hdr))
                                frame_counter += 1
                                if not _emit_if_in_window(y.tobytes() + u.tobytes() + v.tobytes(), f_pts):
                                    stop_now = True
                                    break
                        else:
                            if magic != b"HZV3":
                                raise ValueError(f"Chunk inesperado en Modo V v2.0: {magic!r}")
                            for y, u, v, pts_val in sess20.decode_gop_v3(payload):
                                if need_crop:
                                    y = np.ascontiguousarray(y[:h, :w])
                                    u = np.ascontiguousarray(u[:ch, :cw])
                                    v = np.ascontiguousarray(v[:ch, :cw])
                                f_pts = pts_val if pts_val is not None else int(round(frame_counter * 1_000_000.0 / fps_hdr))
                                frame_counter += 1
                                if not _emit_if_in_window(y.tobytes() + u.tobytes() + v.tobytes(), f_pts):
                                    stop_now = True
                                    break
                    gpu_kernel_ms = sess20.gpu_kernel_ms
                    c_cpu_ms = sess20.c_cpu_ms
                finally:
                    if cuda is not None:
                        cuda.close()
            else:
                raise ValueError(f"Modo HZV no soportado en cabecera: {mode_id}")
            return decoded_frames

        mux_info: dict[str, Any] = {}
        if out_mp4 is not None:
            mux_info = _mux_video_and_audio_mp4(
                emit_decoded_frames, w, h, hdr["fps_num"], hdr["fps_den"],
                out_mp4, pcm_decoded, hdr["sample_rate"] or 44100,
                video_encoder=video_encoder, qp=qp,
                pix_fmt=eff_pix_fmt, color_meta=hzvm_meta,
                extra_audio_wavs=extra_wavs_for_mux if extra_wavs_for_mux else None,
                subtitle_files=sub_files_for_mux if sub_files_for_mux else None,
                device=device,
            )
        elif out_yuv_is_stdout:
            emit_decoded_frames(sys.stdout.buffer)
            sys.stdout.buffer.flush()
        elif out_raw_yuv is not None:
            p_raw = pathlib.Path(out_raw_yuv)
            p_raw.parent.mkdir(parents=True, exist_ok=True)
            with open(p_raw, "wb") as f_raw:
                emit_decoded_frames(f_raw)
        else:
            emit_decoded_frames(None)

        if ss is None and duration is None and hdr["total_frames"] > 0 and decoded_frames != hdr["total_frames"]:
            raise ValueError(f"Conteo de cuadros decodificados ({decoded_frames}) != cabecera ({hdr['total_frames']})")

    finally:
        if f_ctx is not None:
            f_ctx.close()
        for tf in tmp_files_to_clean:
            if tf.exists():
                try:
                    tf.unlink()
                except OSError:
                    pass

    total_ms = (time.perf_counter() - t0) * 1000.0
    fps = hdr["fps_num"] / max(1, hdr["fps_den"])
    mode_names = {
        HZV_MODE_L: "lossless-v11",
        HZV_MODE_V: "vida-v11",
        HZV_MODE_V12: "vida-v12",
        HZV_MODE_V20: "vida",
        HZV_MODE_L20: "lossless",
    }
    pcm_sha = ""
    if audio_tracks_decoded:
        pcm_sha = hashlib.sha256(audio_tracks_decoded[0]["raw_bytes"]).hexdigest()
    elif pcm_decoded is not None:
        pcm_sha = hashlib.sha256(pcm_decoded.tobytes()).hexdigest()

    return {
        "input": str(in_hzv),
        "version": HZV_VERSION,
        "device": used_device,
        "mode": mode_names.get(mode_id, str(mode_id)),
        "mode_id": mode_id,
        "pix_fmt": eff_pix_fmt,
        "bit_depth": bd,
        "width": w,
        "height": h,
        "frames": decoded_frames,
        "is_vfr": bool(hzvm_meta.get("is_vfr", False)),
        "first_pts_us": decoded_pts_us[0] if decoded_pts_us else 0,
        "last_pts_us": decoded_pts_us[-1] if decoded_pts_us else 0,
        "seek_used_index": seek_used_index,
        "seek_gops_skipped": seek_gops_skipped,
        "audio_tracks_decoded": len(audio_tracks_decoded) if audio_tracks_decoded else (1 if pcm_decoded is not None else 0),
        "subtitle_tracks_decoded": len(sub_tracks_decoded),
        "yuv_sha256": hasher.hexdigest(),
        "pcm_sha256": pcm_sha,
        "crc_all_passed": True,
        "gpu_kernel_ms": gpu_kernel_ms,
        "gpu_kernel_fps": (decoded_frames * 1000.0 / gpu_kernel_ms) if gpu_kernel_ms > 0 else 0.0,
        "c_cpu_ms": c_cpu_ms,
        "hz2_decode_ms": hz2_dec_ms,
        "total_wall_ms": total_ms,
        "end_to_end_fps": (decoded_frames * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "realtime_x": ((decoded_frames / fps) * 1000.0 / total_ms) if total_ms > 0 else 0.0,
        "metadata": hzvm_meta,
        "mux": mux_info,
    }


def measure_hzv_quality_streaming(
    ref_mp4: pathlib.Path,
    hzv_path: pathlib.Path,
    prefer_cuvid: bool = True,
    device: str = "auto",
) -> dict[str, Any]:
    """Mide PSNR_Y (pooled/mean/min), PSNR_U, PSNR_V y SHA-256 en streaming RAM (0 archivos .yuv en disco)."""
    info = ffprobe_media(ref_mp4)
    bridge = HzvNativeBridge()
    with open(hzv_path, "rb") as f_in:
        hdr = _unpack_hzv_header(f_in.read(HZV_HDR_BYTES), bridge)
        w, h = hdr["width"], hdr["height"]
        mode_id = hdr["mode"]
        is_v20 = mode_id in (HZV_MODE_V20, HZV_MODE_L20)
        eff_pix_fmt = hdr["pix_fmt"]
        first_chunk_peek: tuple[bytes, bytes] | None = None
        if is_v20:
            first_chunk_peek = _read_crc_chunk(f_in, bridge)
            if first_chunk_peek is not None and first_chunk_peek[0] == b"HZVM":
                hm = json.loads(first_chunk_peek[1].decode("utf-8"))
                eff_pix_fmt = hm.get("pix_fmt", eff_pix_fmt)
                first_chunk_peek = None

        geom = plane_geometry(w, h, eff_pix_fmt)
        cw, ch, bd = geom["cw"], geom["ch"], geom["bit_depth"]
        peak = float((1 << bd) - 1)
        frame_bytes = geom["frame_bytes"]
        end_pos = hdr["audio_offset"] if (not is_v20 and hdr["has_audio"] and hdr["audio_offset"] > 0) else os.path.getsize(hzv_path)

        proc_ref = open_rawvideo_reader(ref_mp4, info, pix_fmt=eff_pix_fmt, prefer_cuvid=(prefer_cuvid and device != "cpu"))
        assert proc_ref.stdout is not None

        sum_se_y = 0.0
        sum_se_u = 0.0
        sum_se_v = 0.0
        psnr_y_frames: list[float] = []
        hasher = hashlib.sha256()
        n_frames = 0

        def _accum_frame(dy: np.ndarray, du: np.ndarray, dv: np.ndarray) -> None:
            nonlocal sum_se_y, sum_se_u, sum_se_v, n_frames
            fb = read_exact(proc_ref.stdout, frame_bytes)
            if len(fb) < frame_bytes:
                raise RuntimeError(f"Referencia truncada en cuadro {n_frames}")
            ry, ru, rv = _unpack_raw_frame(fb, geom)
            diff_y = ry.astype(np.int32) - dy.astype(np.int32)
            diff_u = ru.astype(np.int32) - du.astype(np.int32)
            diff_v = rv.astype(np.int32) - dv.astype(np.int32)
            se_y = float(np.sum(diff_y * diff_y, dtype=np.int64))
            se_u = float(np.sum(diff_u * diff_u, dtype=np.int64))
            se_v = float(np.sum(diff_v * diff_v, dtype=np.int64))
            sum_se_y += se_y
            sum_se_u += se_u
            sum_se_v += se_v
            mse_f = se_y / float(geom["y_elems"])
            psnr_y_frames.append(99.0 if mse_f <= 1e-12 else float(10.0 * math.log10((peak ** 2) / mse_f)))
            hasher.update(dy.tobytes() + du.tobytes() + dv.tobytes())
            n_frames += 1

        def _next_c() -> tuple[bytes, bytes] | None:
            nonlocal first_chunk_peek
            if first_chunk_peek is not None:
                c = first_chunk_peek
                first_chunk_peek = None
                return c
            if f_in.tell() >= end_pos:
                return None
            return _read_crc_chunk(f_in, bridge)

        try:
            _, cuda = open_compute_backend(device)
            try:
                if mode_id in (HZV_MODE_V12, HZV_MODE_V20):
                    if mode_id == HZV_MODE_V12:
                        pad_wy, pad_hy = _modev12_padded_dims(w, h)
                        pad_wc, pad_hc = pad_wy // 2, pad_hy // 2
                    else:
                        pad_wy, pad_hy, pad_wc, pad_hc = geom["pad_wy"], geom["pad_hy"], geom["pad_wc"], geom["pad_hc"]
                    need_crop = (pad_wy != w) or (pad_hy != h) or (pad_wc != cw) or (pad_hc != ch)
                    sess20 = ModeV20Session(cuda, bridge, pad_wy, pad_hy, pad_wc, pad_hc, bit_depth=bd)
                    while True:
                        chunk = _next_c()
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic in (b"HZAU", b"HZAT", b"HZVS", b"HZVI", b"HZVF", b"HZVM"):
                            continue
                        if mode_id == HZV_MODE_V12:
                            if magic != b"HZV2":
                                raise ValueError(f"Chunk inesperado en Modo V v1.2: {magic!r}")
                            for y, u, v in sess20.decode_gop(payload):
                                if need_crop:
                                    y = np.ascontiguousarray(y[:h, :w])
                                    u = np.ascontiguousarray(u[:ch, :cw])
                                    v = np.ascontiguousarray(v[:ch, :cw])
                                _accum_frame(y, u, v)
                        else:
                            if magic != b"HZV3":
                                raise ValueError(f"Chunk inesperado en Modo V v2.0: {magic!r}")
                            for y, u, v, _ in sess20.decode_gop_v3(payload):
                                if need_crop:
                                    y = np.ascontiguousarray(y[:h, :w])
                                    u = np.ascontiguousarray(u[:ch, :cw])
                                    v = np.ascontiguousarray(v[:ch, :cw])
                                _accum_frame(y, u, v)
                elif mode_id == HZV_MODE_V:
                    pad_w, pad_h = _modev_padded_dims(w, h)
                    need_crop = (pad_w != w) or (pad_h != h)
                    sess = ModeVGpuSession(cuda, bridge, pad_w, pad_h)
                    while True:
                        chunk = _next_c()
                        if chunk is None:
                            break
                        magic, payload = chunk
                        if magic != b"HZVG":
                            continue
                        n_gf = struct.unpack_from("<I", payload, 0)[0]
                        pos = 4
                        for i in range(n_gf):
                            fl = struct.unpack_from("<I", payload, pos)[0]
                            pos += 4
                            y, u, v = sess.decode_frame(payload[pos : pos + fl], 0 if i == 0 else 1)
                            pos += fl
                            if need_crop:
                                y = np.ascontiguousarray(y[:h, :w])
                                u = np.ascontiguousarray(u[:ch, :cw])
                                v = np.ascontiguousarray(v[:ch, :cw])
                            _accum_frame(y, u, v)
                else:
                    raise ValueError("measure_hzv_quality_streaming soporta Modo V v1.1, v1.2 y v2.0")
            finally:
                if cuda is not None:
                    cuda.close()
        finally:
            proc_ref.stdout.close()
            if proc_ref.poll() is None:
                proc_ref.terminate()
            proc_ref.wait()

    mse_y_pool = sum_se_y / max(1.0, float(n_frames * geom["y_elems"]))
    mse_u_pool = sum_se_u / max(1.0, float(n_frames * geom["c_elems"]))
    mse_v_pool = sum_se_v / max(1.0, float(n_frames * geom["c_elems"]))
    psnr_y_pool = 99.0 if mse_y_pool <= 1e-12 else float(10.0 * math.log10((peak ** 2) / mse_y_pool))
    psnr_u_pool = 99.0 if mse_u_pool <= 1e-12 else float(10.0 * math.log10((peak ** 2) / mse_u_pool))
    psnr_v_pool = 99.0 if mse_v_pool <= 1e-12 else float(10.0 * math.log10((peak ** 2) / mse_v_pool))
    return {
        "frames": n_frames,
        "pix_fmt": eff_pix_fmt,
        "bit_depth": bd,
        "psnr_y_pooled_db": psnr_y_pool,
        "psnr_y_mean_frame_db": float(np.mean(psnr_y_frames)) if psnr_y_frames else 0.0,
        "psnr_y_min_frame_db": float(np.min(psnr_y_frames)) if psnr_y_frames else 0.0,
        "psnr_u_db": psnr_u_pool,
        "psnr_v_db": psnr_v_pool,
        "yuv_sha256": hasher.hexdigest(),
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="hzv",
        description=f"Codec Universal de Video y Audio HZV v{HZV_VERSION} (CUDA Multi-Arch + CPU C11 Bit-Exacto + HZA2)",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s_rec = sub.add_parser("reconstruct", help="Reconstruye video y audio comprimidos (GPU CUDA o CPU C11)")
    s_rec.add_argument("input", type=pathlib.Path)
    s_rec.add_argument("output", type=pathlib.Path)
    s_rec.add_argument("--preset", choices=sorted(RECON_PRESETS), default="instagram")
    s_rec.add_argument("--audio-profile", default="instagram", help="Perfil de restauracion de audio (instagram/voz-podcast/musica-baja-tasa/suave)")
    s_rec.add_argument("--batch-size", type=int, default=32)
    s_rec.add_argument("--encoder", choices=["auto", "nvenc", "x264"], default="auto")
    s_rec.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    s_rec.add_argument("--profile", choices=["master", "balanced", "compact"], default=None)
    s_rec.add_argument("--qp", type=int, default=None, help="QP explicito (default balanced=14; sobreescribe --profile)")

    s_enc = sub.add_parser("encode", help="Codifica video+audio+subtitulos al formato nativo .hzv v2.0 (soporta pipe '-')")
    s_enc.add_argument("input", type=str, help="Archivo de entrada o '-' para rawvideo por stdin")
    s_enc.add_argument("output", type=str, help="Archivo .hzv de salida o '-' para stdout")
    s_enc.add_argument("--mode", choices=["vida", "lossless", "vida-v12", "vida-v11", "lossless-v11"], default="vida")
    s_enc.add_argument("--vida-q", type=int, default=80)
    s_enc.add_argument("--gop", type=int, default=None, help="GOP (default 150 en vida, 30 en lossless/vida-v11)")
    s_enc.add_argument("--max-frames", type=int, default=0)
    s_enc.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    s_enc.add_argument("--pix-fmt", choices=["auto", "yuv420p", "yuv422p", "yuv444p", "yuv420p10le"], default="auto")
    s_enc.add_argument("--audio-tracks", type=str, default="all", help="Pistas de audio: all | 0,1 | none")
    s_enc.add_argument("--width", type=int, default=0, help="Ancho en modo pipe stdin '-'")
    s_enc.add_argument("--height", type=int, default=0, help="Alto en modo pipe stdin '-'")
    s_enc.add_argument("--fps", type=str, default="30/1", help="FPS en modo pipe stdin '-'")

    s_dec = sub.add_parser("decode", help="Decodifica y verifica .hzv hacia MP4/MKV/YUV/WAV/SUB o solo verificacion")
    s_dec.add_argument("input", type=str, help="Archivo .hzv de entrada o '-' para stdin")
    s_dec.add_argument("--out-mp4", type=pathlib.Path, default=None, help="Salida .mp4 o .mkv")
    s_dec.add_argument("--out-yuv", type=str, default=None, help="Salida rawvideo YUV o '-' para stdout")
    s_dec.add_argument("--out-wav", type=pathlib.Path, default=None)
    s_dec.add_argument("--out-sub", type=pathlib.Path, default=None, help="Extrae pistas de subtitulos (.srt/.ass/.vtt)")
    s_dec.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    s_dec.add_argument("--ss", type=float, default=None, help="Salto instantaneo por keyframe HZVI (segundos)")
    s_dec.add_argument("--duration", type=float, default=None, help="Duracion maxima a decodificar (segundos)")
    s_dec.add_argument("--profile", choices=["master", "balanced", "compact"], default=None)
    s_dec.add_argument("--qp", type=int, default=None, help="QP explicito (default balanced=14; sobreescribe --profile)")

    s_aud = sub.add_parser("audio", help="Subcomandos de audio universal HZA2 (encode|decode|restore|verify)")
    s_aud.add_argument("audio_args", nargs=argparse.REMAINDER)

    s_ver = sub.add_parser("verify", help="Ejecuta la suite de verificacion")
    s_ver.add_argument("--v2", action="store_true", help="Ejecuta la suite universal v2.0 (tests/verify_hzv_v20.py)")
    s_ver.add_argument("--json-out", type=pathlib.Path, default=None)

    s_ben = sub.add_parser("bench", help="Corre el benchmark v2.0 sobre un video de referencia")
    s_ben.add_argument("input", type=pathlib.Path)
    s_ben.add_argument("--out-dir", type=pathlib.Path, default=ROOT / "out")
    s_ben.add_argument("--vida-q", type=int, default=80)
    s_ben.add_argument("--gop", type=int, default=150)
    s_ben.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    if raw_argv and raw_argv[0] == "audio":
        audio_cli = _try_import_audio_cli()
        if audio_cli is None or not hasattr(audio_cli, "run_audio_cli"):
            print("[ERROR] Modulo src/hzv_audio_cli.py no disponible.", file=sys.stderr)
            return 1
        return int(audio_cli.run_audio_cli(raw_argv[1:]))

    args = _parse_args(raw_argv)
    if args.cmd == "reconstruct":
        eff_qp = _resolve_qp(args.qp, args.profile)
        res = run_reconstruct(
            args.input, args.output, preset=args.preset, batch_size=args.batch_size,
            video_encoder=args.encoder, qp=eff_qp, device=args.device, audio_profile=args.audio_profile,
        )
        print(json.dumps(res, indent=2))
        return 0
    if args.cmd == "encode":
        res = run_encode_hzv(
            args.input, args.output, mode=args.mode, vida_quality=args.vida_q,
            gop_size=args.gop, max_frames=args.max_frames, device=args.device,
            pix_fmt=args.pix_fmt, audio_tracks=args.audio_tracks,
            raw_width=args.width, raw_height=args.height, raw_fps=args.fps,
        )
        out_stream = sys.stderr if str(args.output) == "-" else sys.stdout
        print(json.dumps(res, indent=2), file=out_stream)
        return 0
    if args.cmd == "decode":
        eff_qp = _resolve_qp(args.qp, args.profile)
        res = run_decode_hzv(
            args.input, out_mp4=args.out_mp4, out_raw_yuv=args.out_yuv,
            out_wav=args.out_wav, out_sub=args.out_sub, qp=eff_qp,
            device=args.device, ss=args.ss, duration=args.duration,
        )
        out_stream = sys.stderr if (args.out_yuv is not None and str(args.out_yuv) == "-") else sys.stdout
        print(json.dumps(res, indent=2), file=out_stream)
        return 0
    if args.cmd == "verify":
        if args.v2:
            import tests.verify_hzv_v20 as vh2  # noqa: PLC0415

            out_j = args.json_out or (ROOT / "out" / "hzv_v20_universal_matrix.json")
            return vh2.run_all_and_exit(out_j)
        import tests.verify_hzv as vh  # noqa: PLC0415

        out_j = args.json_out or (ROOT / "out" / "hzv_verification_regcheck_v20.json")
        return vh.run_all_and_exit(out_j)
    if args.cmd == "bench":
        args.out_dir.mkdir(parents=True, exist_ok=True)
        vida_hzv = args.out_dir / "numb_tarot_vida_v20.hzv"
        r_enc = run_encode_hzv(
            args.input, vida_hzv, mode="vida", vida_quality=args.vida_q,
            gop_size=args.gop, track_inloop_sha256=True, device=args.device,
        )
        r_dec = run_decode_hzv(vida_hzv, device=args.device)
        r_qual = measure_hzv_quality_streaming(args.input, vida_hzv, device=args.device)
        zero_drift = (r_enc.get("inloop_yuv_sha256") == r_dec.get("yuv_sha256")) and (
            r_dec.get("yuv_sha256") == r_qual.get("yuv_sha256")
        )
        report = {
            "version": HZV_VERSION,
            "device": args.device,
            "encode_vida_v20": r_enc,
            "decode_vida_v20": r_dec,
            "modo_v20_quality_vs_input": {
                **r_qual,
                "max_abs_pixel_diff": 0 if zero_drift else -1,
                "closed_loop_sha256_exact": zero_drift,
            },
        }
        (args.out_dir / "hzv_full_benchmark_v20.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
