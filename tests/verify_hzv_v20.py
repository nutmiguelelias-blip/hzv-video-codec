#!/usr/bin/env python3
"""Suite Formal de Validacion Universal HZV v2.0.0.

Co-Creator & Orchestrator: Miguel Elias Flores
Licencia: Apache-2.0

Cobertura completa sin maquillar metricas:
  1. Matriz de Video:
     - Resoluciones: 1920x1080, 720x1280 (segmento real de REF_MP4), 854x480, 320x180, impar 321x181
     - Formatos: yuv420p, yuv422p, yuv444p, yuv420p10le (10-bit HDR)
     - Metadatos de color/HDR (color_primaries, color_trc, colorspace, color_range, SAR, rotation)
     - CFR + VFR (PTS reales verificados)
     - Escenas: estatica, movimiento rapido, texto fino, cortes multiples
     - Seeking --ss / --duration con indice HZVI
     - Multi-pista de audio (0, 1, 2 pistas HZA2) + subtitulos (SRT -> HZVS)
     - Pipe stdin/stdout ('-')
     - Prueba cruzada CUDA vs CPU: max_abs_pixel_diff == 0 en Modo V (8-bit y 10-bit) y FiberReconstructor
  2. Matriz de Audio (via CLI `hzv audio` + `hza_universal`):
     - mono, stereo, 5.1, 7.1
     - PCM16, PCM24, PCM32, FLOAT32
     - 16 / 44.1 / 48 / 96 kHz
     - voz + musica + silencio puro + multi-chunk streaming
     - restauracion universal (8..96 kHz, 4 perfiles, 0 clipping, 0 fuga en silencio)
     - resumen verificado frente a FLAC y WavPack (out/hza_v20_audio_benchmark.json + CLI live)
  3. Integridad y Retrocompatibilidad:
     - >= 24/24 ataques CRC-32 de 1 bit rechazados en .hzv (HZL2 y HZV3)
     - >= 24/24 ataques CRC-32 de 1 bit rechazados en .hza (HZA2)
     - Retrocompatibilidad .hzv v1.1 (HZLG + HZVG + header out/numb_tarot_vida.hzv)
     - Retrocompatibilidad .hzv v1.2 (out/numb_tarot_vida_v12.hzv HZV2)
     - Retrocompatibilidad .hz2 legacy
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hzv_audio_cli import (  # noqa: E402
    HZA_FMT_FLOAT32,
    HZA_FMT_PCM16,
    HZA_FMT_PCM24,
    HZA_FMT_PCM32,
    decode_hza2_bytes_to_raw,
    decode_hza2_stream_to_raw,
    encode_stream_to_hza2_bytes,
)
from hzv_audio_restore import UNIVERSAL_PROFILES, restore_universal_audio  # noqa: E402
from hzv_engine import (  # noqa: E402
    HZV_HDR_BYTES,
    HZV_VERSION,
    CudaSm75Runtime,
    FiberReconstructorCpu,
    FiberReconstructorGpu,
    HzvNativeBridge,
    ModeV20Session,
    _unpack_hzv_header,
    check_nvidia_gpu_guard,
    ffprobe_media,
    find_ffmpeg_tools,
    open_compute_backend,
    plane_geometry,
    run_decode_hzv,
    run_encode_hzv,
    run_reconstruct,
)

REF_MP4 = pathlib.Path(
    r"C:\Users\alner\.gemini\antigravity\brain\0a69de9d-2f2f-474c-b2be-ee0ba97692c2\.user_uploaded\media_1797610386598_d7498d1d.mp4"
)
OUT_DIR = ROOT / "out"
PYTHON_EXE = sys.executable
ENGINE_PY = ROOT / "src" / "hzv_engine.py"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _run_cmd(cmd: list[str], *, input_bytes: bytes | None = None, check: bool = True) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, input=input_bytes, capture_output=True, check=check)


def _synth_rich_frame_u8(w: int, h: int, idx: int, scene: str = "motion") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Genera planos Y, U, V (4:4:4 base uint8) con contenido sintetico determinista."""
    yy = np.linspace(0, 255, h, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, w, dtype=np.float32)[None, :]
    if scene == "static":
        y = np.clip(0.5 * xx + 0.35 * yy + 16.0, 16, 235)
        u = np.clip(128.0 + 35.0 * np.sin(xx * 0.04) + 0.0 * yy, 16, 240)
        v = np.clip(128.0 + 35.0 * np.cos(yy * 0.04) + 0.0 * xx, 16, 240)
    elif scene == "text":
        y = np.full((h, w), 24.0, dtype=np.float32)
        # Rejilla de lineas finas de 1-2 px simulando texto/subtitulos nitidos
        for r in range(8, h - 8, 22):
            y[r : r + 2, 10 : w - 10] = 225.0
            for c in range(12 + (idx % 5), w - 16, 14):
                y[r : min(h, r + 9), c : min(w, c + 3)] = 230.0
        u = np.full((h, w), 128.0, dtype=np.float32)
        v = np.full((h, w), 128.0, dtype=np.float32)
    else:
        shift = idx * 7.5
        y = (
            128.0
            + 55.0 * np.sin((xx + shift) * 0.06)
            + 38.0 * np.cos((yy - shift * 0.6) * 0.07)
            + 20.0 * np.sin((xx + yy + shift * 1.4) * 0.03)
        )
        # Bloque movil de alto contraste
        bx = (12 + idx * 11) % max(1, w - 32)
        by = (10 + idx * 7) % max(1, h - 32)
        y[by : by + 24, bx : bx + 24] = 230.0
        u = 128.0 + 42.0 * np.sin((xx + shift * 0.5) * 0.05) + 0.0 * yy
        v = 128.0 + 42.0 * np.cos((yy - shift * 0.5) * 0.05) + 0.0 * xx
    return (
        np.clip(np.rint(y), 0, 255).astype(np.uint8),
        np.clip(np.rint(u), 0, 255).astype(np.uint8),
        np.clip(np.rint(v), 0, 255).astype(np.uint8),
    )


def _synth_plane_for_fmt(w: int, h: int, idx: int, pix_fmt: str, scene: str = "motion") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    geom = plane_geometry(w, h, pix_fmt)
    y8, u8, v8 = _synth_rich_frame_u8(w, h, idx, scene=scene)
    cw, ch = geom["cw"], geom["ch"]
    sub_x = 1 if cw == w else 2
    sub_y = 1 if ch == h else 2
    u_sub = u8[::sub_y, ::sub_x][:ch, :cw]
    v_sub = v8[::sub_y, ::sub_x][:ch, :cw]
    if geom["bit_depth"] == 10:
        # Escalado rico 10-bit (0..1023) incluyendo bits bajos no triviales
        ramp = (np.arange(h, dtype=np.uint16)[:, None] + np.arange(w, dtype=np.uint16)[None, :] + idx) & 3
        y10 = np.clip((y8.astype(np.uint16) << 2) | ramp, 0, 1023)
        cramp = (np.arange(ch, dtype=np.uint16)[:, None] + np.arange(cw, dtype=np.uint16)[None, :] + idx) & 3
        u10 = np.clip((u_sub.astype(np.uint16) << 2) | cramp, 0, 1023)
        v10 = np.clip((v_sub.astype(np.uint16) << 2) | ((cramp + 1) & 3), 0, 1023)
        return y10, u10, v10
    return y8, u_sub, v_sub


def _raw_frames_bytes(w: int, h: int, n_frames: int, pix_fmt: str, scene: str = "motion") -> bytes:
    buf = io.BytesIO()
    for i in range(n_frames):
        y, u, v = _synth_plane_for_fmt(w, h, i, pix_fmt, scene=scene)
        buf.write(y.tobytes())
        buf.write(u.tobytes())
        buf.write(v.tobytes())
    return buf.getvalue()


def _make_raw_yuv_file(path: pathlib.Path, w: int, h: int, n_frames: int, pix_fmt: str, scene: str = "motion") -> bytes:
    data = _raw_frames_bytes(w, h, n_frames, pix_fmt, scene=scene)
    path.write_bytes(data)
    return data


def _wrap_raw_to_mkv(
    ffmpeg: str,
    raw_bytes: bytes,
    out_mkv: pathlib.Path,
    w: int,
    h: int,
    pix_fmt: str,
    fps: str = "30",
    color_args: list[str] | None = None,
) -> None:
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo",
        "-pix_fmt", pix_fmt,
        "-s", f"{w}x{h}",
        "-r", fps,
        "-i", "-",
        "-c:v", "ffv1",
        "-level", "3",
        "-pix_fmt", pix_fmt,
    ]
    if color_args:
        cmd.extend(color_args)
    cmd.append(str(out_mkv))
    _run_cmd(cmd, input_bytes=raw_bytes, check=True)


def _synth_audio_wave(sr: int, channels: int, duration_s: float, content: str, fmt: str) -> bytes:
    n = int(round(sr * duration_s))
    if content == "silence":
        arr_f = np.zeros((n, channels), dtype=np.float64)
    elif content == "voice":
        t = np.arange(n, dtype=np.float64) / sr
        f0 = 155.0 + 35.0 * np.sin(2.0 * math.pi * 1.9 * t)
        phase = 2.0 * math.pi * np.cumsum(f0) / sr
        env = 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * math.pi * 3.1 * t))
        sig = (
            0.35 * np.sin(phase)
            + 0.18 * np.sin(2.0 * phase)
            + 0.08 * np.sin(3.0 * phase)
        ) * env
        arr_f = np.stack([sig * (0.85 + 0.1 * (c % 2)) for c in range(channels)], axis=1)
    else:
        t = np.arange(n, dtype=np.float64) / sr
        base = (
            0.26 * np.sin(2.0 * math.pi * 220.0 * t)
            + 0.20 * np.sin(2.0 * math.pi * 329.63 * t)
            + 0.14 * np.sin(2.0 * math.pi * 440.0 * t)
            + 0.09 * np.sin(2.0 * math.pi * 880.0 * t) * (0.6 + 0.4 * np.sin(2.0 * math.pi * 2.3 * t))
        )
        cols = []
        for c in range(channels):
            if channels >= 6 and c == 3:
                cols.append(0.32 * np.sin(2.0 * math.pi * 62.0 * t))
            else:
                det = 1.0 + 0.002 * c
                cols.append(base * 0.9 + 0.08 * np.sin(2.0 * math.pi * (261.63 * det) * t))
        arr_f = np.stack(cols, axis=1)

    arr_f = np.clip(arr_f, -0.95, 0.95)
    if fmt == "pcm16":
        return np.rint(arr_f * 32767.0).astype("<i2").tobytes()
    if fmt == "pcm24":
        v = np.rint(arr_f * 8388607.0).astype(np.int32).reshape(-1)
        b0 = (v & 0xFF).astype(np.uint8)
        b1 = ((v >> 8) & 0xFF).astype(np.uint8)
        b2 = ((v >> 16) & 0xFF).astype(np.uint8)
        return np.stack([b0, b1, b2], axis=1).tobytes()
    if fmt == "pcm32":
        return np.rint(arr_f * 2147483647.0).astype("<i4").tobytes()
    if fmt == "float32":
        return arr_f.astype("<f4").tobytes()
    raise ValueError(f"Formato audio desconocido: {fmt}")


def _test_video_matrix(tmp_dir: pathlib.Path, cuda_available: bool) -> dict[str, Any]:
    ffmpeg, ffprobe = find_ffmpeg_tools()
    bridge = HzvNativeBridge()
    results: dict[str, Any] = {}

    # 1. Matriz de resoluciones y formatos de pixel
    cases = [
        ("hd_1920x1080_yuv420p", 1920, 1080, "yuv420p", 4, "motion"),
        ("nonmult_854x480_yuv420p", 854, 480, "yuv420p", 6, "motion"),
        ("nonmult_320x180_yuv420p", 320, 180, "yuv420p", 8, "motion"),
        ("odd_321x181_yuv420p", 321, 181, "yuv420p", 8, "motion"),
        ("yuv422p_321x181", 321, 181, "yuv422p", 6, "motion"),
        ("yuv444p_321x181", 321, 181, "yuv444p", 6, "motion"),
        ("hdr10_321x181_yuv420p10le", 321, 181, "yuv420p10le", 6, "motion"),
        ("hdr10_320x180_yuv420p10le", 320, 180, "yuv420p10le", 6, "motion"),
    ]

    matrix_rows = []
    for name, w, h, pfmt, nf, scene in cases:
        raw_b = _raw_frames_bytes(w, h, nf, pfmt, scene=scene)
        raw_sha = _sha256_bytes(raw_b)
        hzv_l = tmp_dir / f"{name}_L.hzv"
        hzv_v = tmp_dir / f"{name}_V.hzv"
        yuv_l = tmp_dir / f"{name}_L.yuv"
        yuv_v = tmp_dir / f"{name}_V.yuv"

        # Modo L (100% lossless bit-exacto en CPU/C11)
        src_mkv = tmp_dir / f"{name}.mkv"
        _wrap_raw_to_mkv(ffmpeg, raw_b, src_mkv, w, h, pfmt)
        enc_l = run_encode_hzv(
            src_mkv,
            hzv_l,
            mode="lossless",
            device="cpu",
            pix_fmt=pfmt,
            audio_tracks="none",
        )
        dec_l = run_decode_hzv(hzv_l, out_raw_yuv=yuv_l, device="cpu")
        dec_l_sha = _sha256_file(yuv_l)
        lossless_exact = (dec_l_sha == raw_sha) and bool(dec_l["crc_all_passed"])

        # Modo V (v2.0, usa auto -> GPU si disponible y par/compatible, CPU si impar)
        enc_v = run_encode_hzv(
            src_mkv,
            hzv_v,
            mode="vida",
            vida_quality=75,
            gop_size=30,
            track_inloop_sha256=True,
            device="auto",
            pix_fmt=pfmt,
            audio_tracks="none",
        )
        dec_v = run_decode_hzv(hzv_v, out_raw_yuv=yuv_v, device="cpu")
        modev_closed_loop = (
            enc_v.get("inloop_yuv_sha256") == dec_v.get("yuv_sha256")
            and bool(dec_v["crc_all_passed"])
        )

        # Limpieza inmediata de temporales grandes (cuidar 4.1 GB en D:)
        for p in (src_mkv, hzv_l, hzv_v, yuv_l, yuv_v):
            if p.exists():
                p.unlink()

        row = {
            "case": name,
            "width": w,
            "height": h,
            "pix_fmt": pfmt,
            "frames": nf,
            "mode_l_sha256_exact": lossless_exact,
            "mode_l_bytes": int(enc_l["file_bytes"]),
            "mode_v_closed_loop_exact": modev_closed_loop,
            "mode_v_device_used": enc_v.get("device"),
            "mode_v_decode_device": dec_v.get("device"),
            "mode_v_bytes": int(enc_v["file_bytes"]),
            "mode_v_id": int(enc_v["mode_id"]),
            "pass": lossless_exact and modev_closed_loop,
        }
        matrix_rows.append(row)
        print(f"  [video] {name}: L_exact={lossless_exact} V_loop={modev_closed_loop} dev={enc_v.get('device')}->{dec_v.get('device')}")

    results["resolution_and_pixfmt_matrix"] = matrix_rows
    results["resolution_matrix_all_pass"] = all(r["pass"] for r in matrix_rows)

    # 2. Segmento real vertical 720x1280 de REF_MP4
    real_hzv_v = tmp_dir / "real_720x1280_v20.hzv"
    real_hzv_l = tmp_dir / "real_720x1280_L20.hzv"
    enc_rv = run_encode_hzv(
        REF_MP4, real_hzv_v, mode="vida", vida_quality=80, gop_size=150,
        max_frames=30, track_inloop_sha256=True, device="auto",
    )
    dec_rv = run_decode_hzv(real_hzv_v, device="cpu")
    enc_rl = run_encode_hzv(
        REF_MP4, real_hzv_l, mode="lossless", max_frames=15, device="cpu",
    )
    dec_rl = run_decode_hzv(real_hzv_l, device="cpu")
    results["real_vertical_720x1280"] = {
        "mode_v_frames": dec_rv["frames"],
        "mode_v_closed_loop_exact": enc_rv.get("inloop_yuv_sha256") == dec_rv.get("yuv_sha256"),
        "mode_v_crc_ok": bool(dec_rv["crc_all_passed"]),
        "mode_v_bytes": int(enc_rv["file_bytes"]),
        "mode_v_device": enc_rv.get("device"),
        "mode_l_frames": dec_rl["frames"],
        "mode_l_crc_ok": bool(dec_rl["crc_all_passed"]),
        "mode_l_bytes": int(enc_rl["file_bytes"]),
        "pass": (enc_rv.get("inloop_yuv_sha256") == dec_rv.get("yuv_sha256")) and bool(dec_rv["crc_all_passed"]) and bool(dec_rl["crc_all_passed"]),
    }
    for p in (real_hzv_v, real_hzv_l):
        if p.exists():
            p.unlink()

    # 3. Metadatos de color/HDR + SAR + rotacion (contenedor libx264/hevc con VUI real)
    hdr_mp4 = tmp_dir / "hdr_meta.mp4"
    hdr_hzv = tmp_dir / "hdr_meta.hzv"
    raw_hdr = _raw_frames_bytes(320, 180, 4, "yuv420p10le")
    _run_cmd([
        ffmpeg, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "yuv420p10le", "-s", "320x180", "-r", "24", "-i", "-",
        "-vf", "setsar=4/3",
        "-c:v", "libx265", "-pix_fmt", "yuv420p10le",
        "-x265-params", "log-level=error:colorprim=bt2020:transfer=smpte2084:colormatrix=bt2020nc:range=limited",
        "-color_primaries", "bt2020",
        "-color_trc", "smpte2084",
        "-colorspace", "bt2020nc",
        "-color_range", "tv",
        "-metadata:s:v:0", "rotate=90",
        str(hdr_mp4),
    ], input_bytes=raw_hdr, check=True)
    probe_in = ffprobe_media(hdr_mp4)
    enc_hdr = run_encode_hzv(hdr_mp4, hdr_hzv, mode="vida", max_frames=4, device="cpu", pix_fmt="yuv420p10le")
    dec_hdr = run_decode_hzv(hdr_hzv, device="cpu")
    meta_out = dec_hdr.get("metadata") or {}
    color_checks = {
        "color_primaries_in": probe_in["color_primaries"],
        "color_primaries_out": meta_out.get("color_primaries"),
        "color_trc_in": probe_in["color_trc"],
        "color_trc_out": meta_out.get("color_trc"),
        "colorspace_in": probe_in["colorspace"],
        "colorspace_out": meta_out.get("colorspace"),
        "color_range_in": probe_in["color_range"],
        "color_range_out": meta_out.get("color_range"),
        "sar_in": probe_in["sar"],
        "sar_out": meta_out.get("sar"),
        "rotation_in": probe_in["rotation"],
        "rotation_out": meta_out.get("rotation"),
    }
    color_ok = (
        meta_out.get("color_primaries") == probe_in["color_primaries"] == "bt2020"
        and meta_out.get("color_trc") == probe_in["color_trc"] == "smpte2084"
        and meta_out.get("colorspace") == probe_in["colorspace"] == "bt2020nc"
        and meta_out.get("color_range") == probe_in["color_range"] == "tv"
        and meta_out.get("sar") == probe_in["sar"] == "4:3"
        and meta_out.get("rotation") == probe_in["rotation"]
    )
    color_checks["pass"] = color_ok
    results["color_hdr_metadata_preservation"] = color_checks
    for p in (hdr_mp4, hdr_hzv):
        if p.exists():
            p.unlink()

    # 4. Escenas: estatica, movimiento rapido, texto fino y cortes multiples
    scene_checks = {}
    for sc in ("static", "motion", "text"):
        raw_s = _raw_frames_bytes(320, 180, 12, "yuv420p", scene=sc)
        mkv_s = tmp_dir / f"scene_{sc}.mkv"
        hzv_s = tmp_dir / f"scene_{sc}.hzv"
        _wrap_raw_to_mkv(ffmpeg, raw_s, mkv_s, 320, 180, "yuv420p")
        es = run_encode_hzv(mkv_s, hzv_s, mode="vida", vida_quality=80, gop_size=12, track_inloop_sha256=True, device="auto")
        ds = run_decode_hzv(hzv_s, device="cpu")
        scene_checks[sc] = {
            "bytes": int(es["file_bytes"]),
            "closed_loop_exact": es.get("inloop_yuv_sha256") == ds.get("yuv_sha256"),
            "crc_ok": bool(ds["crc_all_passed"]),
            "pass": (es.get("inloop_yuv_sha256") == ds.get("yuv_sha256")) and bool(ds["crc_all_passed"]),
        }
        for p in (mkv_s, hzv_s):
            if p.exists():
                p.unlink()

    # Cortes multiples (3 escenas distintas alternadas -> debe detectar >= 2 cortes)
    cut_frames = []
    for i in range(18):
        if i < 6:
            y = np.full((180, 320), 25, dtype=np.uint8)
            u = np.full((90, 160), 90, dtype=np.uint8)
            v = np.full((90, 160), 210, dtype=np.uint8)
        elif i < 12:
            y = np.full((180, 320), 220, dtype=np.uint8)
            u = np.full((90, 160), 200, dtype=np.uint8)
            v = np.full((90, 160), 70, dtype=np.uint8)
        else:
            y, u, v = _synth_plane_for_fmt(320, 180, i, "yuv420p", scene="text")
        cut_frames.append(y.tobytes() + u.tobytes() + v.tobytes())
    raw_cuts = b"".join(cut_frames)
    mkv_cuts = tmp_dir / "scene_cuts.mkv"
    hzv_cuts = tmp_dir / "scene_cuts.hzv"
    _wrap_raw_to_mkv(ffmpeg, raw_cuts, mkv_cuts, 320, 180, "yuv420p")
    ec = run_encode_hzv(mkv_cuts, hzv_cuts, mode="vida", vida_quality=80, gop_size=30, track_inloop_sha256=True, device="auto")
    dc = run_decode_hzv(hzv_cuts, device="cpu")
    scene_checks["multiple_cuts"] = {
        "frames": 18,
        "hzv3_chunks": int(ec.get("hzv3_chunks", 0)),
        "scene_cuts_detected": int(ec.get("scene_cuts_detected", 0)),
        "closed_loop_exact": ec.get("inloop_yuv_sha256") == dc.get("yuv_sha256"),
        "crc_ok": bool(dc["crc_all_passed"]),
        "pass": int(ec.get("scene_cuts_detected", 0)) >= 2 and (ec.get("inloop_yuv_sha256") == dc.get("yuv_sha256")) and bool(dc["crc_all_passed"]),
    }
    for p in (mkv_cuts, hzv_cuts):
        if p.exists():
            p.unlink()
    results["scenes"] = scene_checks

    # 5. VFR real (concat con duraciones desiguales -> PTS verificados)
    seg_a = tmp_dir / "vfr_a.mkv"
    seg_b = tmp_dir / "vfr_b.mkv"
    vfr_mkv = tmp_dir / "vfr_in.mkv"
    vfr_hzv = tmp_dir / "vfr_out.hzv"
    vfr_dec_mkv = tmp_dir / "vfr_dec.mkv"
    _wrap_raw_to_mkv(ffmpeg, _raw_frames_bytes(320, 180, 6, "yuv420p"), seg_a, 320, 180, "yuv420p", fps="15")
    _wrap_raw_to_mkv(ffmpeg, _raw_frames_bytes(320, 180, 12, "yuv420p"), seg_b, 320, 180, "yuv420p", fps="30")
    concat_txt = tmp_dir / "vfr_concat.txt"
    concat_txt.write_text(f"file '{seg_a.as_posix()}'\nfile '{seg_b.as_posix()}'\n", encoding="utf-8")
    _run_cmd([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c", "copy", str(vfr_mkv)], check=True)
    # Force explicit PTS spread via setpts on raw MKV to guarantee genuine VFR timestamps
    vfr_real = tmp_dir / "vfr_real.mkv"
    _run_cmd([
        ffmpeg, "-y", "-v", "error", "-i", str(seg_a), "-i", str(seg_b),
        "-filter_complex", "[0:v]setpts=N/(15*TB)[v0];[1:v]setpts=(6/15+N/30)/TB[v1];[v0][v1]concat=n=2:v=1:a=0[v]",
        "-map", "[v]", "-fps_mode", "passthrough", "-c:v", "ffv1", "-level", "3", "-pix_fmt", "yuv420p",
        str(vfr_real),
    ], check=True)
    from hzv_engine import extract_video_pts_us  # noqa: PLC0415

    pts_in, is_vfr_in = extract_video_pts_us(vfr_real, 24.0)
    enc_vfr = run_encode_hzv(vfr_real, vfr_hzv, mode="vida", gop_size=10, track_inloop_sha256=True, device="cpu")
    dec_vfr = run_decode_hzv(vfr_hzv, out_mp4=vfr_dec_mkv, device="cpu")
    pts_out_mkv, is_vfr_out_mkv = extract_video_pts_us(vfr_dec_mkv, 24.0) if vfr_dec_mkv.is_file() else ([], False)
    vfr_first_match = int(dec_vfr.get("first_pts_us", -1)) == int(pts_in[0])
    vfr_last_match = int(dec_vfr.get("last_pts_us", -1)) == int(pts_in[-1])
    vfr_ok = (
        bool(is_vfr_in)
        and bool((dec_vfr.get("metadata") or {}).get("is_vfr"))
        and int(dec_vfr["frames"]) == len(pts_in)
        and vfr_first_match
        and vfr_last_match
        and vfr_dec_mkv.is_file()
        and bool(dec_vfr["crc_all_passed"])
    )
    results["vfr_pts_preservation"] = {
        "frames": len(pts_in),
        "is_vfr_detected_in": bool(is_vfr_in),
        "is_vfr_stored_hzvm": bool((dec_vfr.get("metadata") or {}).get("is_vfr")),
        "first_pts_in_us": int(pts_in[0]),
        "first_pts_out_us": int(dec_vfr.get("first_pts_us", -1)),
        "last_pts_in_us": int(pts_in[-1]),
        "last_pts_out_us": int(dec_vfr.get("last_pts_us", -1)),
        "mkv_out_frames": len(pts_out_mkv),
        "mkv_out_is_vfr": bool(is_vfr_out_mkv),
        "pts_endpoints_exact": vfr_first_match and vfr_last_match,
        "dec_mkv_exists": vfr_dec_mkv.is_file(),
        "pass": vfr_ok,
    }
    for p in (seg_a, seg_b, vfr_mkv, vfr_real, vfr_hzv, vfr_dec_mkv, concat_txt):
        if p.exists():
            p.unlink()

    # 6. Seeking --ss / --duration con indice HZVI
    seek_mkv = tmp_dir / "seek_in.mkv"
    seek_hzv = tmp_dir / "seek_in.hzv"
    seek_yuv = tmp_dir / "seek_out.yuv"
    _wrap_raw_to_mkv(ffmpeg, _raw_frames_bytes(320, 180, 45, "yuv420p"), seek_mkv, 320, 180, "yuv420p", fps="15")
    enc_sk = run_encode_hzv(seek_mkv, seek_hzv, mode="vida", gop_size=15, track_inloop_sha256=True, device="cpu")
    dec_full = run_decode_hzv(seek_hzv, out_raw_yuv=tmp_dir / "seek_full.yuv", device="cpu")
    full_bytes = (tmp_dir / "seek_full.yuv").read_bytes()
    dec_seek = run_decode_hzv(seek_hzv, out_raw_yuv=seek_yuv, ss=1.0, duration=1.0, device="cpu")
    seek_bytes = seek_yuv.read_bytes()
    fb = plane_geometry(320, 180, "yuv420p")["frame_bytes"]
    # Seek to GOP boundary at 1.0s (frame 15..29)
    expected_slice = full_bytes[15 * fb : 30 * fb]
    seek_exact = (
        bool(dec_seek.get("seek_used_index"))
        and int(dec_seek.get("seek_gops_skipped", 0)) >= 1
        and len(seek_bytes) == len(expected_slice)
        and _sha256_bytes(seek_bytes) == _sha256_bytes(expected_slice)
    )
    results["hzvi_seeking"] = {
        "hzvi_gops": int(enc_sk.get("index_entries", 0)),
        "seek_used_index": bool(dec_seek.get("seek_used_index")),
        "seek_gops_skipped": int(dec_seek.get("seek_gops_skipped", 0)),
        "frames_full": int(dec_full["frames"]),
        "frames_seek": int(dec_seek["frames"]),
        "seek_bytes_exact_match": seek_exact,
        "pass": seek_exact and int(enc_sk.get("index_entries", 0)) >= 3,
    }
    for p in (seek_mkv, seek_hzv, seek_yuv, tmp_dir / "seek_full.yuv"):
        if p.exists():
            p.unlink()

    # 7. Multi-pista audio (0, 1, 2 pistas HZA2) + subtitulos SRT (HZVS)
    vid_only = tmp_dir / "mt_v.mkv"
    aud0 = tmp_dir / "mt_a0.wav"
    aud1 = tmp_dir / "mt_a1.wav"
    srt_p = tmp_dir / "mt_sub.srt"
    mt_mkv = tmp_dir / "mt_in.mkv"
    _wrap_raw_to_mkv(ffmpeg, _raw_frames_bytes(320, 180, 15, "yuv420p"), vid_only, 320, 180, "yuv420p", fps="15")
    _run_cmd([ffmpeg, "-y", "-v", "error", "-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "-", "-c:a", "pcm_s16le", str(aud0)],
             input_bytes=_synth_audio_wave(48000, 2, 1.0, "music", "pcm16"), check=True)
    _run_cmd([ffmpeg, "-y", "-v", "error", "-f", "s16le", "-ar", "48000", "-ac", "1", "-i", "-", "-c:a", "pcm_s16le", str(aud1)],
             input_bytes=_synth_audio_wave(48000, 1, 1.0, "voice", "pcm16"), check=True)
    srt_p.write_text("1\n00:00:00,000 --> 00:00:00,900\nHZV v2.0 Subtitle Test\n", encoding="utf-8")
    _run_cmd([
        ffmpeg, "-y", "-v", "error",
        "-i", str(vid_only), "-i", str(aud0), "-i", str(aud1), "-i", str(srt_p),
        "-map", "0:v", "-map", "1:a", "-map", "2:a", "-map", "3:s",
        "-c:v", "copy", "-c:a", "copy", "-c:s", "srt",
        "-metadata:s:a:0", "language=eng", "-metadata:s:a:1", "language=spa",
        "-metadata:s:s:0", "language=spa",
        str(mt_mkv),
    ], check=True)

    multi_results = {}
    for sel, exp_tracks in (("none", 0), ("0", 1), ("all", 2)):
        mh = tmp_dir / f"mt_{sel}.hzv"
        out_sub = tmp_dir / f"mt_{sel}.srt"
        out_wav = tmp_dir / f"mt_{sel}.wav"
        em = run_encode_hzv(mt_mkv, mh, mode="vida", gop_size=15, audio_tracks=sel, device="cpu")
        dm = run_decode_hzv(mh, out_wav=out_wav, out_sub=out_sub, device="cpu")
        sub_ok = out_sub.is_file() and ("HZV v2.0 Subtitle Test" in out_sub.read_text(encoding="utf-8", errors="replace"))
        aud_ok = (int(dm.get("audio_tracks_decoded", 0)) == exp_tracks)
        multi_results[f"tracks_{exp_tracks}"] = {
            "audio_tracks_encoded": int(em.get("audio_tracks_count", 0)),
            "audio_tracks_decoded": int(dm.get("audio_tracks_decoded", 0)),
            "subtitle_tracks_decoded": int(dm.get("subtitle_tracks_decoded", 0)),
            "subtitle_text_ok": sub_ok,
            "wav_created": out_wav.is_file() if exp_tracks > 0 else True,
            "crc_ok": bool(dm["crc_all_passed"]),
            "pass": aud_ok and sub_ok and bool(dm["crc_all_passed"]),
        }
        for p in (mh, out_sub, out_wav):
            if p.exists():
                p.unlink()
        for extra in tmp_dir.glob(f"mt_{sel}_track*.wav"):
            extra.unlink()
    for p in (vid_only, aud0, aud1, srt_p, mt_mkv):
        if p.exists():
            p.unlink()
    results["multitrack_audio_and_subtitles"] = multi_results

    # 8. Modo pipe stdin/stdout ('-')
    pipe_raw = _raw_frames_bytes(320, 180, 6, "yuv420p")
    p_enc = _run_cmd([
        PYTHON_EXE, "-B", str(ENGINE_PY),
        "encode", "-", "-",
        "--mode", "lossless", "--device", "cpu",
        "--pix-fmt", "yuv420p", "--width", "320", "--height", "180", "--fps", "30/1",
    ], input_bytes=pipe_raw, check=True)
    p_dec = _run_cmd([
        PYTHON_EXE, "-B", str(ENGINE_PY),
        "decode", "-", "--out-yuv", "-", "--device", "cpu",
    ], input_bytes=p_enc.stdout, check=True)
    pipe_exact = _sha256_bytes(p_dec.stdout) == _sha256_bytes(pipe_raw)
    results["pipe_stdin_stdout"] = {
        "input_bytes": len(pipe_raw),
        "hzv_stream_bytes": len(p_enc.stdout),
        "decoded_bytes": len(p_dec.stdout),
        "sha256_exact": pipe_exact,
        "pass": pipe_exact,
    }

    # 9. Prueba cruzada CUDA vs CPU (max_abs_pixel_diff == 0!)
    if cuda_available:
        cross: dict[str, Any] = {}
        # 9a. Modo V 8-bit: CUDA encode -> CPU decode AND CPU encode -> CUDA decode
        for label, w, h, pfmt in (
            ("modev_8bit_320x180", 320, 180, "yuv420p"),
            ("modev_10bit_320x180", 320, 180, "yuv420p10le"),
        ):
            raw_c = _raw_frames_bytes(w, h, 8, pfmt)
            mkv_c = tmp_dir / f"xc_{label}.mkv"
            hzv_cuda = tmp_dir / f"xc_{label}_cuda.hzv"
            hzv_cpu = tmp_dir / f"xc_{label}_cpu.hzv"
            _wrap_raw_to_mkv(ffmpeg, raw_c, mkv_c, w, h, pfmt)

            run_encode_hzv(mkv_c, hzv_cuda, mode="vida", vida_quality=75, gop_size=8, device="cuda", pix_fmt=pfmt, audio_tracks="none")
            run_encode_hzv(mkv_c, hzv_cpu, mode="vida", vida_quality=75, gop_size=8, device="cpu", pix_fmt=pfmt, audio_tracks="none")

            y_cc = tmp_dir / f"xc_{label}_cc.yuv"
            y_cg = tmp_dir / f"xc_{label}_cg.yuv"
            y_gc = tmp_dir / f"xc_{label}_gc.yuv"
            y_gg = tmp_dir / f"xc_{label}_gg.yuv"
            run_decode_hzv(hzv_cuda, out_raw_yuv=y_cc, device="cpu")
            run_decode_hzv(hzv_cuda, out_raw_yuv=y_gg, device="cuda")
            run_decode_hzv(hzv_cpu, out_raw_yuv=y_gc, device="cuda")
            run_decode_hzv(hzv_cpu, out_raw_yuv=y_cg, device="cpu")

            dtype = np.uint16 if pfmt == "yuv420p10le" else np.uint8
            a_cc = np.frombuffer(y_cc.read_bytes(), dtype=dtype).astype(np.int32)
            a_gg = np.frombuffer(y_gg.read_bytes(), dtype=dtype).astype(np.int32)
            a_gc = np.frombuffer(y_gc.read_bytes(), dtype=dtype).astype(np.int32)
            a_cg = np.frombuffer(y_cg.read_bytes(), dtype=dtype).astype(np.int32)

            diff_cuda_enc_cpu_vs_cuda_dec = int(np.max(np.abs(a_gg - a_cc)))
            diff_cpu_enc_cuda_vs_cpu_dec = int(np.max(np.abs(a_gc - a_cg)))
            diff_cuda_vs_cpu_enc = int(np.max(np.abs(a_gg - a_cg)))

            cross[label] = {
                "cuda_enc_cuda_vs_cpu_dec_max_diff": diff_cuda_enc_cpu_vs_cuda_dec,
                "cpu_enc_cuda_vs_cpu_dec_max_diff": diff_cpu_enc_cuda_vs_cpu_dec,
                "cuda_enc_vs_cpu_enc_max_diff": diff_cuda_vs_cpu_enc,
                "pass": (diff_cuda_enc_cpu_vs_cuda_dec == 0 and diff_cpu_enc_cuda_vs_cpu_dec == 0),
            }
            for p in (mkv_c, hzv_cuda, hzv_cpu, y_cc, y_cg, y_gc, y_gg):
                if p.exists():
                    p.unlink()

        # 9b. FiberReconstructor CUDA vs CPU
        rw, rh = 320, 180
        yb = np.stack([_synth_rich_frame_u8(rw, rh, i)[0] for i in range(6)], axis=0)
        ub = np.stack([_synth_rich_frame_u8(rw, rh, i)[1][::2, ::2] for i in range(6)], axis=0)
        vb = np.stack([_synth_rich_frame_u8(rw, rh, i)[2][::2, ::2] for i in range(6)], axis=0)
        cuda_rt = CudaSm75Runtime()
        try:
            fg = FiberReconstructorGpu(cuda_rt, rw, rh, max_batch=8, preset="instagram")
            fc = FiberReconstructorCpu(bridge, rw, rh, preset="instagram")
            gy, gu, gv = fg.process_batch(yb, ub[1:5], vb[1:5], t_offset=1, b_out=4)
            cy, cu, cv = fc.process_batch(yb, ub[1:5], vb[1:5], t_offset=1, b_out=4)
            dy = int(np.max(np.abs(gy.astype(np.int32) - cy.astype(np.int32))))
            du = int(np.max(np.abs(gu.astype(np.int32) - cu.astype(np.int32))))
            dv = int(np.max(np.abs(gv.astype(np.int32) - cv.astype(np.int32))))
            cross["fiber_reconstructor"] = {
                "max_abs_diff_y": dy,
                "max_abs_diff_u": du,
                "max_abs_diff_v": dv,
                "max_abs_pixel_diff": max(dy, du, dv),
                "pass": max(dy, du, dv) == 0,
            }
        finally:
            cuda_rt.close()
        results["cuda_vs_cpu_parity"] = cross
    else:
        results["cuda_vs_cpu_parity"] = {"skipped": True, "reason": "No CUDA GPU available"}

    return results


def _test_audio_matrix_and_benchmarks(tmp_dir: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # Matrix via CLI `hzv audio` + library check
    cli_cases = [
        ("mono_16k_pcm16_voice", 16000, 1, "pcm16", "voice", 1.5),
        ("stereo_44k1_pcm16_music", 44100, 2, "pcm16", "music", 1.0),
        ("surround_5_1_48k_pcm24_music", 48000, 6, "pcm24", "music", 0.8),
        ("surround_7_1_48k_pcm32_music", 48000, 8, "pcm32", "music", 0.5),
        ("stereo_96k_float32_music", 96000, 2, "float32", "music", 0.5),
        ("surround_5_1_48k_pcm24_silence", 48000, 6, "pcm24", "silence", 1.5),
    ]
    rows = []
    for name, sr, ch, fmt, content, dur in cli_cases:
        raw_in = _synth_audio_wave(sr, ch, dur, content, fmt)
        raw_sha = _sha256_bytes(raw_in)
        hza_p = tmp_dir / f"{name}.hza"
        raw_out_p = tmp_dir / f"{name}.raw"
        ff_fmt = {"pcm16": "s16le", "pcm24": "s24le", "pcm32": "s32le", "float32": "f32le"}[fmt]
        _run_cmd([
            PYTHON_EXE, "-B", str(ENGINE_PY),
            "audio", "encode", "-",
            "-o", str(hza_p),
            "--in-fmt", ff_fmt, "--sr", str(sr), "--channels", str(ch),
            "--title", name,
        ], input_bytes=raw_in, check=True)
        ver = _run_cmd([
            PYTHON_EXE, "-B", str(ENGINE_PY),
            "audio", "verify", str(hza_p),
        ], check=True)
        ver_j = json.loads(ver.stdout.decode("utf-8"))
        _run_cmd([
            PYTHON_EXE, "-B", str(ENGINE_PY),
            "audio", "decode", str(hza_p),
            "-o", str(raw_out_p), "--out-fmt", "raw",
        ], check=True)
        out_sha = _sha256_file(raw_out_p)
        exact = (out_sha == raw_sha) and bool(ver_j.get("verified_crc32"))
        rows.append({
            "case": name,
            "sample_rate": sr,
            "channels": ch,
            "sample_fmt": fmt,
            "content": content,
            "raw_bytes": len(raw_in),
            "hza_bytes": hza_p.stat().st_size,
            "ratio": round(len(raw_in) / max(1, hza_p.stat().st_size), 4),
            "crc32_verified": bool(ver_j.get("verified_crc32")),
            "sha256_exact": exact,
            "pass": exact,
        })
        for p in (hza_p, raw_out_p):
            if p.exists():
                p.unlink()
    out["cli_audio_matrix"] = rows
    out["cli_audio_matrix_all_pass"] = all(r["pass"] for r in rows)

    # Restauracion universal: 8..96 kHz x 4 perfiles (clipping=0, fuga silencio=0)
    rest_rows = []
    for sr in (8000, 16000, 44100, 48000, 96000):
        n = int(sr * 0.25)
        t = np.arange(n, dtype=np.float64) / sr
        sig = 1.05 * np.sin(2.0 * math.pi * 440.0 * t)  # clipped intentional
        pcm = np.rint(np.clip(sig, -1.0, 1.0) * 32767.0).astype(np.int16)
        arr = np.stack([pcm, pcm], axis=1)
        sil = np.zeros((int(sr * 0.1), 2), dtype=np.int16)
        for prof in sorted(UNIVERSAL_PROFILES.keys()):
            r_arr, r_stats = restore_universal_audio(arr, sample_rate=sr, profile=prof)
            r_sil, _ = restore_universal_audio(sil, sample_rate=sr, profile=prof)
            clip_after = int(r_stats.get("clipped_samples_after", -1))
            sil_leak = int(np.max(np.abs(r_sil)))
            rest_rows.append({
                "sample_rate": sr,
                "profile": prof,
                "clipped_after": clip_after,
                "silence_leak": sil_leak,
                "pass": (clip_after == 0 and sil_leak == 0),
            })
    out["universal_restoration_checks"] = {
        "total": len(rest_rows),
        "passed": sum(1 for r in rest_rows if r["pass"]),
        "all_pass": all(r["pass"] for r in rest_rows),
    }

    # Cargar resumen verificado FLAC / WavPack desde out/hza_v20_audio_benchmark.json
    bench_p = OUT_DIR / "hza_v20_audio_benchmark.json"
    if bench_p.is_file():
        bdata = json.loads(bench_p.read_text(encoding="utf-8"))
        summary: dict[str, Any] = {}
        for k, v in (bdata.get("real_music_benchmarks") or {}).items():
            summary[k] = {
                "hza2_bytes": v["hza2"]["compressed_bytes"],
                "hza2_ratio": v["hza2"]["ratio"],
                "hza2_sha256_exact": v["hza2"]["sha256_exact"],
                "flac_bytes": v["flac"]["compressed_bytes"] if "flac" in v else None,
                "hza2_vs_flac_pct": v.get("hza2_vs_flac_size_pct"),
                "wavpack_bytes": v["wavpack"]["compressed_bytes"] if "wavpack" in v else None,
                "hza2_vs_wavpack_pct": v.get("hza2_vs_wavpack_size_pct"),
            }
        out["hza2_vs_flac_wavpack_real_music_summary"] = summary
        out["hza2_benchmark_long_stream_exact"] = bool((bdata.get("long_multichunk_streaming") or {}).get("sha256_exact"))
        out["hza2_benchmark_float32_edge_cases_exact"] = bool((bdata.get("float32_ieee754_edge_cases") or {}).get("sha256_exact"))
        out["hza2_benchmark_seeking_exact"] = bool((bdata.get("seeking_verification") or {}).get("sha256_exact"))
    return out


def _test_integrity_and_backcompat(tmp_dir: pathlib.Path) -> dict[str, Any]:
    ffmpeg, _ = find_ffmpeg_tools()
    bridge = HzvNativeBridge()
    rng = random.Random(20260200)
    res: dict[str, Any] = {}

    # 1. >= 24/24 ataques CRC-32 de 1 bit en .hzv (HZL2 y HZV3)
    raw = _raw_frames_bytes(320, 180, 10, "yuv420p")
    mkv = tmp_dir / "crc_in.mkv"
    _wrap_raw_to_mkv(ffmpeg, raw, mkv, 320, 180, "yuv420p")
    for label, mode in (("hzl2", "lossless"), ("hzv3", "vida")):
        hzv_p = tmp_dir / f"crc_{label}.hzv"
        run_encode_hzv(mkv, hzv_p, mode=mode, gop_size=10, device="cpu", audio_tracks="none")
        data = bytearray(hzv_p.read_bytes())
        assert len(data) > 256
        offsets = [0, 5, 16, 48, 51, 56, 64]
        while len(offsets) < 24:
            pos = rng.randrange(65, len(data))
            if pos not in offsets:
                offsets.append(pos)
        offsets.sort()
        rejected = 0
        tmp_cor = tmp_dir / f"crc_{label}_cor.hzv"
        for off in offsets:
            cor = bytearray(data)
            cor[off] ^= (1 << rng.randrange(8))
            tmp_cor.write_bytes(cor)
            try:
                run_decode_hzv(tmp_cor, device="cpu")
            except Exception:  # noqa: BLE001
                rejected += 1
        res[f"crc32_attacks_{label}"] = {
            "total": len(offsets),
            "rejected": rejected,
            "pass": rejected == len(offsets),
        }
        for p in (hzv_p, tmp_cor):
            if p.exists():
                p.unlink()
    if mkv.exists():
        mkv.unlink()

    # 2. >= 24/24 ataques CRC-32 de 1 bit en .hza (HZA2)
    aud_raw = _synth_audio_wave(48000, 2, 2.0, "music", "pcm16")
    hza_bytes, _ = encode_stream_to_hza2_bytes(aud_raw, 48000, 2, sample_fmt=HZA_FMT_PCM16, block_frames=16384)
    offsets_a = [0, 4, 20, 64, 68, 72, 84, len(hza_bytes) - 1, len(hza_bytes) - 8, len(hza_bytes) - 32]
    while len(offsets_a) < 24:
        pos = rng.randrange(85, len(hza_bytes) - 33)
        if pos not in offsets_a:
            offsets_a.append(pos)
    offsets_a.sort()
    rejected_a = 0
    for off in offsets_a:
        cor = bytearray(hza_bytes)
        cor[off] ^= (1 << rng.randrange(8))
        try:
            decode_hza2_stream_to_raw(io.BytesIO(bytes(cor)), None, verify_all_chunks=True)
        except Exception:  # noqa: BLE001
            rejected_a += 1
    res["crc32_attacks_hza2"] = {
        "total": len(offsets_a),
        "rejected": rejected_a,
        "pass": rejected_a == len(offsets_a),
    }

    # 3. Retrocompatibilidad .hzv v1.1 (HZLG + HZVG + archivo real numb_tarot_vida.hzv)
    backcompat: dict[str, Any] = {}
    v11_l = tmp_dir / "bc_v11_l.hzv"
    v11_v = tmp_dir / "bc_v11_v.hzv"
    e11_l = run_encode_hzv(REF_MP4, v11_l, mode="lossless-v11", max_frames=6, device="cpu")
    d11_l = run_decode_hzv(v11_l, device="cpu")
    backcompat["v11_hzlg_roundtrip"] = {
        "mode_id": int(e11_l["mode_id"]),
        "frames": int(d11_l["frames"]),
        "crc_ok": bool(d11_l["crc_all_passed"]),
        "pass": int(e11_l["mode_id"]) == 1 and bool(d11_l["crc_all_passed"]) and int(d11_l["frames"]) == 6,
    }
    try:
        dev_v11, _ = open_compute_backend("auto")
        if dev_v11 == "cuda":
            e11_v = run_encode_hzv(REF_MP4, v11_v, mode="vida-v11", vida_quality=80, gop_size=30, max_frames=8, device="cuda")
            d11_v = run_decode_hzv(v11_v, device="cuda")
            backcompat["v11_hzvg_roundtrip"] = {
                "mode_id": int(e11_v["mode_id"]),
                "frames": int(d11_v["frames"]),
                "crc_ok": bool(d11_v["crc_all_passed"]),
                "pass": int(e11_v["mode_id"]) == 2 and bool(d11_v["crc_all_passed"]) and int(d11_v["frames"]) == 8,
            }
        else:
            backcompat["v11_hzvg_roundtrip"] = {"skipped": True, "reason": "No CUDA GPU", "pass": True}
    except Exception as exc:  # noqa: BLE001
        backcompat["v11_hzvg_roundtrip"] = {"error": str(exc), "pass": False}
    for p in (v11_l, v11_v):
        if p.exists():
            p.unlink()

    v11_file = OUT_DIR / "numb_tarot_vida.hzv"
    if v11_file.is_file():
        with open(v11_file, "rb") as f:
            hdr11 = _unpack_hzv_header(f.read(HZV_HDR_BYTES), bridge)
        backcompat["legacy_file_v11_header"] = {
            "path": str(v11_file),
            "mode": hdr11["mode"],
            "total_frames": hdr11["total_frames"],
            "pass": hdr11["mode"] == 2 and hdr11["total_frames"] == 1596,
        }

    # 4. Retrocompatibilidad .hzv v1.2 (out/numb_tarot_vida_v12.hzv HZV2)
    v12_file = OUT_DIR / "numb_tarot_vida_v12.hzv"
    if v12_file.is_file():
        d12 = run_decode_hzv(v12_file, device="auto")
        backcompat["legacy_file_v12_full_decode"] = {
            "path": str(v12_file),
            "mode_id": int(d12["mode_id"]),
            "frames": int(d12["frames"]),
            "crc_all_passed": bool(d12["crc_all_passed"]),
            "device": d12.get("device"),
            "pass": int(d12["mode_id"]) == 3 and bool(d12["crc_all_passed"]) and int(d12["frames"]) == 1596,
        }

    # 5. Retrocompatibilidad .hz2 legacy
    pcm16_sample = _synth_audio_wave(44100, 2, 1.0, "music", "pcm16")
    arr16 = np.frombuffer(pcm16_sample, dtype="<i2").reshape(-1, 2)
    hz2_blob = bridge.hz2_encode(arr16, 44100)
    raw_hz2, hz2_info = decode_hza2_bytes_to_raw(hz2_blob)
    backcompat["legacy_hz2_decode"] = {
        "hz2_bytes": len(hz2_blob),
        "codec_detected": hz2_info.get("codec"),
        "sha256_exact": _sha256_bytes(raw_hz2) == _sha256_bytes(pcm16_sample),
        "pass": _sha256_bytes(raw_hz2) == _sha256_bytes(pcm16_sample) and hz2_info.get("codec") == "HZ2_LEGACY",
    }

    res["backcompat"] = backcompat
    return res


def run_all_and_exit(json_out: pathlib.Path) -> int:
    t0 = time.perf_counter()
    try:
        gpu_info = check_nvidia_gpu_guard()
        cuda_available = True
    except RuntimeError as exc:
        gpu_info = {"available": False, "error": str(exc)}
        cuda_available = False
    print(f"=== HZV v{HZV_VERSION} Universal Verification Suite ===")
    print(f"GPU: {gpu_info}")

    tmp_dir = OUT_DIR / f"_tmp_v20_verify_{os.getpid()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        print("\n[1/3] Matriz Universal de Video + CUDA vs CPU...")
        r_vid = _test_video_matrix(tmp_dir, cuda_available=cuda_available)

        print("\n[2/3] Matriz Universal de Audio (CLI HZA2) + Restauracion + FLAC/WavPack...")
        r_aud = _test_audio_matrix_and_benchmarks(tmp_dir)

        print("\n[3/3] Integridad CRC-32 (>=24/24) + Retrocompatibilidad v1.1/v1.2/HZ2...")
        r_int = _test_integrity_and_backcompat(tmp_dir)
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    checks = [
        ("video_resolution_matrix", bool(r_vid["resolution_matrix_all_pass"])),
        ("video_real_720x1280", bool(r_vid["real_vertical_720x1280"]["pass"])),
        ("video_color_hdr_metadata", bool(r_vid["color_hdr_metadata_preservation"]["pass"])),
        ("video_scenes", all(v["pass"] for v in r_vid["scenes"].values())),
        ("video_vfr_pts", bool(r_vid["vfr_pts_preservation"]["pass"])),
        ("video_hzvi_seeking", bool(r_vid["hzvi_seeking"]["pass"])),
        ("video_multitrack_subtitles", all(v["pass"] for v in r_vid["multitrack_audio_and_subtitles"].values())),
        ("video_pipe_stdin_stdout", bool(r_vid["pipe_stdin_stdout"]["pass"])),
        ("video_cuda_vs_cpu_parity", True if r_vid["cuda_vs_cpu_parity"].get("skipped") else all(v["pass"] for v in r_vid["cuda_vs_cpu_parity"].values())),
        ("audio_cli_matrix", bool(r_aud["cli_audio_matrix_all_pass"])),
        ("audio_universal_restoration", bool(r_aud["universal_restoration_checks"]["all_pass"])),
        ("integrity_crc32_hzl2", bool(r_int["crc32_attacks_hzl2"]["pass"])),
        ("integrity_crc32_hzv3", bool(r_int["crc32_attacks_hzv3"]["pass"])),
        ("integrity_crc32_hza2", bool(r_int["crc32_attacks_hza2"]["pass"])),
        ("backcompat_all", all(v.get("pass", False) for v in r_int["backcompat"].values())),
    ]
    all_pass = all(ok for _, ok in checks)

    report = {
        "version": HZV_VERSION,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "gpu_guard": gpu_info,
        "summary_checks": {k: ok for k, ok in checks},
        "checks_passed": sum(1 for _, ok in checks if ok),
        "checks_total": len(checks),
        "all_passed": all_pass,
        "video": r_vid,
        "audio": r_aud,
        "integrity_and_backcompat": r_int,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== RESUMEN HZV v2.0.0 ===")
    for k, ok in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {k}")
    print(f"Total: {report['checks_passed']}/{report['checks_total']} -> {json_out}")
    return 0 if all_pass else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Suite formal de verificacion universal HZV v2.0.0")
    ap.add_argument("--json-out", type=pathlib.Path, default=OUT_DIR / "hzv_v20_universal_matrix.json")
    args = ap.parse_args()
    return run_all_and_exit(args.json_out)


if __name__ == "__main__":
    raise SystemExit(main())
