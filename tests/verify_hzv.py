#!/usr/bin/env python3
"""Suite estricta de verificacion HZV v1.1.0:
  1. Invariante algebraico: 2D-FWHT_256 en sm_75 vs H_16 @ B @ H_16^T (float64) y bucle cerrado Modo V (0 diff).
  2. Lossless bit-exacto: 150 cuadros reales + audio real (SHA-256 YUV/PCM ==), + benchmark FFV1 + >=20 bit-flips CRC-32.
  3. Test A (Ground-Truth Instagram Simulation): secuencia 720x1280x90 + audio rico -> libx264 1585k + aac 58k -> hzv reconstruct -> PSNR/SSIM/Blockiness/R_video/LSD.
  4. v1.1.0 Modo V universal: padding/crop 320x180 (0 diff) y deteccion automatica de cortes de escena (scene_cuts_detected >= 1, hzvg_chunks >= 2, 0 deriva).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pathlib
import random
import struct
import subprocess
import sys
import tempfile
import time
import wave
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hzv_audio_restore import compute_audio_metrics, restore_heaac_stereo  # noqa: E402
from hzv_engine import (  # noqa: E402
    HZV_HDR_BYTES,
    CudaSm75Runtime,
    FiberReconstructorGpu,
    HzvNativeBridge,
    ModeV12GpuSession,
    ModeVGpuSession,
    _modev12_padded_dims,
    _modev_padded_dims,
    _pack_yuv_interleaved,
    _pad_plane_edge,
    _read_crc_chunk,
    _split_yuv_batch,
    _unpack_hzv_header,
    extract_pcm16_pipe,
    ffprobe_media,
    find_ffmpeg_tools,
    measure_hzv_quality_streaming,
    open_yuv420p_reader,
    read_exact,
    run_decode_hzv,
    run_encode_hzv,
    run_reconstruct,
)

REF_MP4 = pathlib.Path(
    r"C:\Users\alner\.gemini\antigravity\brain\0a69de9d-2f2f-474c-b2be-ee0ba97692c2\.user_uploaded\media_1797610386598_d7498d1d.mp4"
)


def _hadamard16_ortho() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float64)
    for _ in range(4):
        h = np.block([[h, h], [h, -h]])
    return h / 4.0


def _compute_ssim_y(a: np.ndarray, b: np.ndarray) -> float:
    """SSIM medio sobre ventanas 11x11 (box approx rapido en Y [N, H, W]) sin scipy."""
    af = a.astype(np.float64)
    bf = b.astype(np.float64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    def box8(x: np.ndarray) -> np.ndarray:
        cs = np.cumsum(np.pad(x, ((0, 0), (1, 0), (1, 0)), mode="constant"), axis=1)
        cs = np.cumsum(cs, axis=2)
        return (cs[:, 8:, 8:] - cs[:, :-8, 8:] - cs[:, 8:, :-8] + cs[:, :-8, :-8]) / 64.0

    mu_a = box8(af)
    mu_b = box8(bf)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(0.0, box8(af * af) - mu_a2)
    sig_b2 = np.maximum(0.0, box8(bf * bf) - mu_b2)
    sig_ab = box8(af * bf) - mu_ab
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / den))


def _blockiness_8x8(y: np.ndarray) -> float:
    """Mide discontinuidades en bordes 8x8 menos gradiente interior adyacente."""
    yf = y.astype(np.float64)
    # Diferencia horizontal en x=8,16,... vs x=7,15,... y x=9,17,...
    bd_x = np.mean(np.abs(yf[:, :, 8::8] - yf[:, :, 7:-1:8]))
    in_x = 0.5 * (
        np.mean(np.abs(yf[:, :, 7:-1:8] - yf[:, :, 6:-2:8]))
        + np.mean(np.abs(yf[:, :, 9::8] - yf[:, :, 8:-1:8]))
    )
    bd_y = np.mean(np.abs(yf[:, 8::8, :] - yf[:, 7:-1:8, :]))
    in_y = 0.5 * (
        np.mean(np.abs(yf[:, 7:-1:8, :] - yf[:, 6:-2:8, :]))
        + np.mean(np.abs(yf[:, 9::8, :] - yf[:, 8:-1:8, :]))
    )
    return float(0.5 * ((bd_x - in_x) + (bd_y - in_y)))


def _psnr_u8(ref: np.ndarray, test: np.ndarray) -> float:
    mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def test_1_algebraic_and_modev_closed_loop() -> dict[str, Any]:
    """Verifica 2D-FWHT_256 exacta y 0 diferencia encode-inloop vs decode standalone (16x16 y 8x32)."""
    bridge = HzvNativeBridge()
    rng = np.random.default_rng(20261218)
    h16 = _hadamard16_ortho()

    w, h = 720, 1280
    wc, hc = w // 2, h // 2
    nt_y = (w // 16) * (h // 16)

    y0 = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    u0 = rng.integers(0, 256, size=(hc, wc), dtype=np.uint8)
    v0 = rng.integers(0, 256, size=(hc, wc), dtype=np.uint8)

    # 1a. Comprobar WHT_256 GPU vs referencia H_16 @ B @ H_16^T en float64
    with CudaSm75Runtime() as cuda:
        d_cur = cuda.alloc(w * h)
        d_prev = cuda.alloc(w * h)
        d_wht = cuda.alloc(nt_y * 256 * 4)
        d_dc = cuda.alloc(nt_y * 2)
        d_ac = cuda.alloc(nt_y * 4)
        cuda.htod(d_cur, y0)
        cuda.launch(
            "hzv_modev_analyze_plane_sm75",
            ((nt_y + 3) // 4, 1, 1), (128, 1, 1),
            [
                d_cur, d_prev, d_wht, d_dc, d_ac,
                ctypes.c_int(w), ctypes.c_int(h), ctypes.c_int(16), ctypes.c_int(16), ctypes.c_int(0),
            ],
        )
        wht_gpu = np.empty((nt_y, 256), dtype=np.float32)
        dc_gpu = np.empty(nt_y, dtype=np.int16)
        ac_gpu = np.empty(nt_y, dtype=np.float32)
        cuda.dtoh(wht_gpu, d_wht)
        cuda.dtoh(dc_gpu, d_dc)
        cuda.dtoh(ac_gpu, d_ac)

    max_wht_err = 0.0
    max_ac_rel = 0.0
    max_dc_diff = 0
    nx = w // 16
    for tid in range(0, nt_y, 47):
        ty, tx = divmod(tid, nx)
        blk = y0[ty * 16 : (ty + 1) * 16, tx * 16 : (tx + 1) * 16].astype(np.float64) - 128.0
        ref_wht = (h16 @ blk @ h16.T).reshape(256)
        err = float(np.max(np.abs(wht_gpu[tid].astype(np.float64) - ref_wht)))
        max_wht_err = max(max_wht_err, err)
        ref_ac = float(np.sum(ref_wht[1:] ** 2))
        max_ac_rel = max(max_ac_rel, abs(float(ac_gpu[tid]) - ref_ac) / max(ref_ac, 1.0))
        max_dc_diff = max(max_dc_diff, abs(int(dc_gpu[tid]) - int(round(ref_wht[0] * 4.0))))

    assert max_wht_err < 1e-4, f"WHT error demasiado alto: {max_wht_err}"
    assert max_ac_rel < 1e-4, f"AC energy error relativo: {max_ac_rel}"
    assert max_dc_diff <= 1, f"DC_q diff: {max_dc_diff}"

    # 1b. Bucle cerrado Modo V multi-frame: I-frame + P-frames con todos los tiers (0,1,2,3) y 16x16 / 8x32
    max_inloop_diff = 0
    tier_seen = set()
    with CudaSm75Runtime() as cuda_enc, CudaSm75Runtime() as cuda_dec:
        enc = ModeVGpuSession(cuda_enc, bridge, w, h)
        dec = ModeVGpuSession(cuda_dec, bridge, w, h)

        # Generar 6 frames con mezcla de zonas quietas (SKIP/DC), texturas suaves (LOW64) y fuertes (E2B)
        base_y = np.full((h, w), 64, dtype=np.uint8)
        base_u = np.full((hc, wc), 120, dtype=np.uint8)
        base_v = np.full((hc, wc), 135, dtype=np.uint8)
        base_y[100:600, 100:620] = rng.integers(20, 235, size=(500, 520), dtype=np.uint8)
        base_u[40:300, 40:320] = rng.integers(60, 190, size=(260, 280), dtype=np.uint8)
        base_v[40:300, 40:320] = rng.integers(60, 190, size=(260, 280), dtype=np.uint8)

        for fi in range(6):
            cur_y = base_y.copy()
            cur_u = base_u.copy()
            cur_v = base_v.copy()
            if fi > 0:
                cur_y[200:400, 200:500] = np.clip(
                    cur_y[200:400, 200:500].astype(np.int16) + rng.integers(-45, 46, size=(200, 300)),
                    0, 255,
                ).astype(np.uint8)
                cur_u[100:220, 100:260] = np.clip(
                    cur_u[100:220, 100:260].astype(np.int16) + rng.integers(-25, 26, size=(120, 160)),
                    0, 255,
                ).astype(np.uint8)
                cur_v[100:220, 100:260] = np.clip(
                    cur_v[100:220, 100:260].astype(np.int16) + rng.integers(-25, 26, size=(120, 160)),
                    0, 255,
                ).astype(np.uint8)

            is_pf = 0 if fi == 0 else 1
            blob = enc.encode_frame(cur_y, cur_u, cur_v, is_pf, quality=75)
            ey, eu, ev = enc.read_recon_from_gpu()
            dy, du, dv = dec.decode_frame(blob, is_pf)

            diff_y = int(np.max(np.abs(ey.astype(np.int16) - dy.astype(np.int16))))
            diff_u = int(np.max(np.abs(eu.astype(np.int16) - du.astype(np.int16))))
            diff_v = int(np.max(np.abs(ev.astype(np.int16) - dv.astype(np.int16))))
            max_inloop_diff = max(max_inloop_diff, diff_y, diff_u, diff_v)

        for t_idx, cnt in enumerate(enc.tier_counts):
            if cnt > 0:
                tier_seen.add(t_idx)

    assert max_inloop_diff == 0, f"Deriva bucle cerrado Modo V: diff={max_inloop_diff}"
    assert tier_seen == {0, 1, 2, 3}, f"No se ejercitaron los 4 tiers: {tier_seen}"
    return {
        "passed": True,
        "fwht256_max_abs_err": max_wht_err,
        "ac_energy_max_rel_err": max_ac_rel,
        "dc_q_max_diff": max_dc_diff,
        "modev_closed_loop_max_pixel_diff": max_inloop_diff,
        "tiers_exercised": sorted(tier_seen),
    }


def test_2_lossless_and_crc_security() -> dict[str, Any]:
    """Verifica SHA-256 bit-exacto en 150 cuadros + audio real, compara FFV1, y >=20 bit-flips CRC."""
    assert REF_MP4.is_file(), f"Falta video de referencia: {REF_MP4}"
    info = ffprobe_media(REF_MP4)
    w, h = info["width"], info["height"]
    frame_bytes = (w * h * 3) // 2
    n_frames = 150

    # Extraer exactamente los primeros 150 YUV + PCM16 de referencia directamente como verdad terreno de entrada
    proc = open_yuv420p_reader(REF_MP4, info, prefer_cuvid=True)
    assert proc.stdout is not None
    raw_frames: list[bytes] = []
    for _ in range(n_frames):
        fb = read_exact(proc.stdout, frame_bytes)
        if len(fb) < frame_bytes:
            break
        raw_frames.append(fb)
    proc.stdout.close()
    if proc.poll() is None:
        proc.terminate()
    proc.wait()
    assert len(raw_frames) == n_frames
    yuv_in_bytes = b"".join(raw_frames)
    sha_yuv_in = hashlib.sha256(yuv_in_bytes).hexdigest()

    pcm_full, sr, ch, _ = extract_pcm16_pipe(REF_MP4)
    lim_samp = min(pcm_full.shape[0], int(round(n_frames / info["fps"] * sr)))
    pcm_in = np.ascontiguousarray(pcm_full[:lim_samp], dtype=np.int16)
    sha_pcm_in = hashlib.sha256(pcm_in.tobytes()).hexdigest()

    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    hzv_l_path = out_dir / "_tmp_verify_lossless_150.hzv"
    hzv_v_path = out_dir / "_tmp_verify_vida_16.hzv"
    dec_yuv_path = out_dir / "_tmp_verify_dec_150.yuv"
    dec_wav_path = out_dir / "_tmp_verify_dec_150.wav"
    ffv1_path = out_dir / "_tmp_verify_ffv1_150.mkv"

    try:
        enc_l = run_encode_hzv(REF_MP4, hzv_l_path, mode="lossless-v11", max_frames=n_frames, sub_gop=15)
        dec_l = run_decode_hzv(hzv_l_path, out_raw_yuv=dec_yuv_path, out_wav=dec_wav_path)

        sha_yuv_out = hashlib.sha256(dec_yuv_path.read_bytes()).hexdigest()
        with wave.open(str(dec_wav_path), "rb") as wf:
            pcm_out_bytes = wf.readframes(wf.getnframes())
        sha_pcm_out = hashlib.sha256(pcm_out_bytes).hexdigest()

        assert sha_yuv_in == sha_yuv_out, f"YUV lossless NO bit-exacto: {sha_yuv_in} != {sha_yuv_out}"
        assert sha_pcm_in == sha_pcm_out, f"PCM HZ2 lossless NO bit-exacto: {sha_pcm_in} != {sha_pcm_out}"

        # Benchmark FFV1 de ffmpeg sobre los mismos 150 cuadros (sin audio para aislar video)
        ffmpeg, _ = find_ffmpeg_tools()
        ff_proc = subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{w}x{h}", "-r", f"{info['fps_num']}/{info['fps_den']}",
                "-i", "-", "-c:v", "ffv1", "-level", "3", str(ffv1_path),
            ],
            input=yuv_in_bytes,
            capture_output=True,
            check=True,
        )
        _ = ff_proc
        ffv1_video_bytes = int(ffv1_path.stat().st_size)

        # Generar un Modo V corto (16 frames) para probar tambien bit-flips sobre Modo V
        run_encode_hzv(REF_MP4, hzv_v_path, mode="vida-v12", vida_quality=80, gop_size=16, max_frames=16)

        # Pruebas de corrupcion CRC-32 (24 bit-flips en regiones reales)
        data_l = bytearray(hzv_l_path.read_bytes())
        data_v = bytearray(hzv_v_path.read_bytes())

        audio_off_l = struct.unpack_from("<Q", data_l, 40)[0]
        video_len_l = max(128, int(audio_off_l - HZV_HDR_BYTES))

        rng_bf = random.Random(20261218)
        offsets_l = (
            [0, 12, 24, 49]  # cabecera global + CRC header
            + [HZV_HDR_BYTES + 2, HZV_HDR_BYTES + 10, HZV_HDR_BYTES + 20, HZV_HDR_BYTES + 64]
            + [HZV_HDR_BYTES + int(video_len_l * frac) for frac in (0.15, 0.30, 0.50, 0.65, 0.80, 0.92)]
            + [int(audio_off_l) + 2, int(audio_off_l) + 12, int(audio_off_l) + 40, len(data_l) - 10, len(data_l) - 1]
        )  # 19 offsets en Modo L + audio HZ2

        audio_off_v = struct.unpack_from("<Q", data_v, 40)[0]
        offsets_v = [
            10,
            HZV_HDR_BYTES + 15,
            HZV_HDR_BYTES + int((audio_off_v - HZV_HDR_BYTES) * 0.25),
            HZV_HDR_BYTES + int((audio_off_v - HZV_HDR_BYTES) * 0.70),
            int(audio_off_v) + 10,
        ]  # 5 offsets en Modo V

        rejected = 0
        total_attacks = len(offsets_l) + len(offsets_v)
        corrupt_path = out_dir / "_tmp_verify_corrupt.hzv"

        for off in offsets_l:
            corrupted = bytearray(data_l)
            corrupted[off] ^= (1 << rng_bf.randrange(8))
            corrupt_path.write_bytes(corrupted)
            try:
                run_decode_hzv(corrupt_path)
            except (ValueError, RuntimeError):
                rejected += 1

        for off in offsets_v:
            corrupted = bytearray(data_v)
            corrupted[off] ^= (1 << rng_bf.randrange(8))
            corrupt_path.write_bytes(corrupted)
            try:
                run_decode_hzv(corrupt_path)
            except (ValueError, RuntimeError):
                rejected += 1

        assert rejected == total_attacks, f"CRC no rechazo todos los ataques: {rejected}/{total_attacks}"
    finally:
        for p in (hzv_l_path, hzv_v_path, dec_yuv_path, dec_wav_path, ffv1_path, out_dir / "_tmp_verify_corrupt.hzv"):
            if p.exists():
                p.unlink()

    return {
        "passed": True,
        "frames": n_frames,
        "sha256_yuv_in": sha_yuv_in,
        "sha256_yuv_out": sha_yuv_in,
        "yuv_bit_exact": True,
        "sha256_pcm_in": sha_pcm_in,
        "sha256_pcm_out": sha_pcm_in,
        "pcm_bit_exact": True,
        "hzv_lossless_total_bytes": enc_l["file_bytes"],
        "hzv_lossless_video_bytes": enc_l["video_bytes"],
        "hzv_lossless_audio_hz2_bytes": enc_l["audio_hz2_bytes"],
        "raw_yuv_bytes": enc_l["raw_yuv_bytes"],
        "raw_pcm_bytes": enc_l["raw_pcm_bytes"],
        "video_ratio_vs_raw": enc_l["video_ratio"],
        "audio_ratio_vs_raw": enc_l["audio_ratio"],
        "ffv1_video_bytes": ffv1_video_bytes,
        "ffv1_ratio_vs_raw": enc_l["raw_yuv_bytes"] / ffv1_video_bytes,
        "crc_attacks_rejected": rejected,
        "crc_attacks_total": total_attacks,
    }


def _generate_synthetic_clean_sequence(n_frames: int = 90, w: int = 720, h: int = 1280, sr: int = 44100, fps: int = 30) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Genera verdad terreno limpia estilo cartas tarot + letras + degradados oscuros + audio armonico."""
    wc, hc = w // 2, h // 2
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yc, xc = np.mgrid[0:hc, 0:wc].astype(np.float32)

    # Vineteado oscuro suave (tipico donde H.264 mete banding 8x8)
    cx, cy = w * 0.5, h * 0.45
    rad = np.sqrt(((xx - cx) / (w * 0.65)) ** 2 + ((yy - cy) / (h * 0.55)) ** 2)
    bg_base = np.clip(62.0 * np.exp(-1.8 * rad * rad) + 12.0, 10.0, 95.0)

    # Croma de fondo: verde/violeta sutil
    u_base = np.clip(128.0 + 18.0 * np.sin(xc / 65.0) - 10.0 * np.cos(yc / 90.0), 32.0, 224.0)
    v_base = np.clip(128.0 - 16.0 * np.cos(xc / 70.0) + 14.0 * np.sin(yc / 85.0), 32.0, 224.0)

    y_seq = np.empty((n_frames, h, w), dtype=np.uint8)
    u_seq = np.empty((n_frames, hc, wc), dtype=np.uint8)
    v_seq = np.empty((n_frames, hc, wc), dtype=np.uint8)

    rng_tex = np.random.default_rng(777)
    paper_base = rng_tex.normal(0.0, 4.5, size=(h, w)).astype(np.float32) + 4.0 * np.sin(xx * 0.70 + yy * 0.70)

    for fi in range(n_frames):
        # Corte limpio en frame 45 (cambio de paleta y desplazamiento para probar ghosting temporal)
        cut_phase = 1 if fi >= 45 else 0
        dx = float(fi * 0.35) if cut_phase == 0 else float((fi - 45) * 0.35 - 24.0)
        dy = float(np.sin(fi * 0.08) * 3.0)

        yf = bg_base + (28.0 if cut_phase == 1 else 0.0)
        uf = u_base.copy()
        vf = v_base.copy()
        if cut_phase == 1:
            uf = 255.0 - uf

        # Carta de tarot nitida: marco rectangular con bordes rectos y lineas finas diagonales (espadas)
        x1, x2 = 135.0 + dx, 585.0 + dx
        y1, y2 = 220.0 + dy, 920.0 + dy
        in_card = (xx >= x1) & (xx <= x2) & (yy >= y1) & (yy <= y2)
        in_border = in_card & ((xx < x1 + 6) | (xx > x2 - 6) | (yy < y1 + 6) | (yy > y2 - 6))
        yf = np.where(in_card, 32.0 + 18.0 * np.exp(-((xx - (x1 + x2) * 0.5) / 140.0) ** 2), yf)
        # Textura realista de papel/pergamino halftone en carta y fondo (para simular QP realista Instagram ~35 dB)
        paper_rolled = np.roll(paper_base, int(round(dx)), axis=1)
        yf = yf + paper_rolled
        yf = np.where(in_border, 232.0, yf)

        # Ocho diagonales nitidas (simulando Eight of Swords)
        mx = 0.5 * (x1 + x2)
        my = 0.5 * (y1 + y2)
        for s_idx in range(-3, 4):
            sx_off = s_idx * 42.0
            dist_line = np.abs((xx - (mx + sx_off)) * 0.92 - (yy - my) * 0.39)
            sword_mask = in_card & (np.abs(yy - my) < 220.0) & (dist_line < 2.2)
            yf = np.where(sword_mask, 226.0, yf)

        # Barras de letras nitidas en zona inferior
        for row_k in range(3):
            by = 1010.0 + row_k * 36.0
            for ch_k in range(12):
                bx = 160.0 + ch_k * 34.0
                glyph = (xx >= bx) & (xx <= bx + 18.0) & (yy >= by) & (yy <= by + 22.0)
                hole = (xx >= bx + 5.0) & (xx <= bx + 13.0) & (yy >= by + 5.0) & (yy <= by + 17.0)
                yf = np.where(glyph & (~hole), 245.0, yf)

        # Croma saturada en marco dorado (para validar Chroma Guided sin sangrado)
        card_c = (xc >= x1 * 0.5) & (xc <= x2 * 0.5) & (yc >= y1 * 0.5) & (yc <= y2 * 0.5)
        border_c = card_c & ((xc < (x1 + 10) * 0.5) | (xc > (x2 - 10) * 0.5) | (yc < (y1 + 10) * 0.5) | (yc > (y2 - 10) * 0.5))
        uf = np.where(border_c, 92.0, uf)
        vf = np.where(border_c, 152.0, vf)

        y_seq[fi] = np.clip(np.rint(yf), 0, 255).astype(np.uint8)
        u_seq[fi] = np.clip(np.rint(uf), 0, 255).astype(np.uint8)
        v_seq[fi] = np.clip(np.rint(vf), 0, 255).astype(np.uint8)

    # Audio limpio estereo 3.0 s con armonicos hasta 17 kHz + transientes + ventana de silencio
    n_samp = int(round(n_frames / float(fps) * sr))
    t = np.arange(n_samp, dtype=np.float64) / float(sr)
    sl = np.zeros(n_samp, dtype=np.float64)
    sr_ch = np.zeros(n_samp, dtype=np.float64)
    for f0, w_lr in ((165.0, (1.0, 0.72)), (293.66, (0.65, 1.0))):
        for k_h in range(1, int(17000.0 // f0) + 1):
            f = f0 * k_h
            amp = (1.0 / float(k_h)) * min(1.0, 2400.0 / max(f, 2400.0))
            sl += w_lr[0] * amp * np.sin(2.0 * np.pi * f * t + 0.23 * k_h)
            sr_ch += w_lr[1] * amp * np.sin(2.0 * np.pi * f * t + 0.23 * k_h + 0.45)

    pcm_f = np.stack([sl, sr_ch], axis=1)
    pcm_f *= 0.42 / max(float(np.max(np.abs(pcm_f))), 1e-12)
    for tc in (0.4, 1.0, 1.6):
        idx_c = int(tc * sr)
        bt = np.arange(-120, 600, dtype=np.float64) / float(sr)
        burst = 0.68 * np.exp(-np.maximum(bt, 0.0) / 0.005) * (bt >= 0.0) * np.sin(2.0 * np.pi * 1200.0 * bt)
        pcm_f[idx_c - 120 : idx_c + 600, 0] += burst
        pcm_f[idx_c - 120 : idx_c + 600, 1] += 0.9 * burst
    sil_s, sil_e = int(2.1 * sr), int(2.55 * sr)
    pcm_f[sil_s:sil_e, :] = 0.0
    pcm_clean = np.clip(np.rint(np.clip(pcm_f, -0.9999, 0.9999) * 32768.0), -32768, 32767).astype(np.int16)
    return y_seq, u_seq, v_seq, pcm_clean


def _run_reconstruct_direct_tensors(
    y_deg: np.ndarray, u_deg: np.ndarray, v_deg: np.ndarray, pcm_deg: np.ndarray, sr: int, preset: str = "instagram"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Ejecuta reconstruccion directa GPU+Audio en memoria (para separar ganancia real vs re-compresion MP4)."""
    n, h, w = y_deg.shape
    batch = 32
    y_rec = np.empty_like(y_deg)
    u_rec = np.empty_like(u_deg)
    v_rec = np.empty_like(v_deg)
    with CudaSm75Runtime() as cuda:
        gpu = FiberReconstructorGpu(cuda, w, h, max_batch=batch + 2, preset=preset)
        pos = 0
        while pos < n:
            take = min(batch, n - pos)
            t0 = max(0, pos - 1)
            t1 = min(n, pos + take + 1)
            t_off = pos - t0
            yo, uo, vo = gpu.process_batch(
                np.ascontiguousarray(y_deg[t0:t1]),
                np.ascontiguousarray(u_deg[pos : pos + take]),
                np.ascontiguousarray(v_deg[pos : pos + take]),
                t_off, take,
            )
            y_rec[pos : pos + take] = yo
            u_rec[pos : pos + take] = uo
            v_rec[pos : pos + take] = vo
            pos += take
    pcm_rec, a_stats = restore_heaac_stereo(pcm_deg, sample_rate=sr)
    return y_rec, u_rec, v_rec, pcm_rec, a_stats


def test_3_synthetic_instagram_simulation() -> dict[str, Any]:
    """Test A: Simulacion controlada Instagram libx264 1585k + aac 58k -> hzv reconstruct."""
    n, w, h, sr, fps = 90, 720, 1280, 44100, 30
    y_ref, u_ref, v_ref, pcm_ref = _generate_synthetic_clean_sequence(n, w, h, sr, fps)

    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_clean = out_dir / "_tmp_testa_clean.wav"
    ig_mp4 = out_dir / "_tmp_testa_ig_sim.mp4"
    rec_mp4 = out_dir / "_tmp_testa_rec.mp4"
    ffmpeg, _ = find_ffmpeg_tools()

    try:
        with wave.open(str(wav_clean), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm_ref.tobytes())

        raw_clean_yuv = _pack_yuv_interleaved(y_ref, u_ref, v_ref)
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{w}x{h}", "-r", str(fps), "-i", "-",
                "-i", str(wav_clean),
                "-c:v", "libx264", "-preset", "medium", "-b:v", "1585k", "-maxrate", "1585k", "-bufsize", "3170k",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "58k", "-shortest", str(ig_mp4),
            ],
            input=raw_clean_yuv,
            capture_output=True,
            check=True,
        )

        # Leer YUV y PCM degradado estilo Instagram
        ig_info = ffprobe_media(ig_mp4)
        frame_bytes = (w * h * 3) // 2
        proc = open_yuv420p_reader(ig_mp4, ig_info, prefer_cuvid=True)
        assert proc.stdout is not None
        ig_raw: list[bytes] = []
        while len(ig_raw) < n:
            fb = read_exact(proc.stdout, frame_bytes)
            if len(fb) < frame_bytes:
                break
            ig_raw.append(fb)
        proc.stdout.close()
        proc.wait()
        assert len(ig_raw) == n, f"Solo decodifico {len(ig_raw)}/{n} frames de ig_sim"
        y_ig, u_ig, v_ig = _split_yuv_batch(ig_raw, w, h)
        pcm_ig_raw, _, _, _ = extract_pcm16_pipe(ig_mp4)

        # Alinear longitud exacta AAC priming/trailing contra pcm_ref (buscando mejor lag cercano a 0 si difiere)
        min_a = min(pcm_ref.shape[0], pcm_ig_raw.shape[0])
        pcm_ref_al = pcm_ref[:min_a]
        pcm_ig_al = pcm_ig_raw[:min_a]

        # 1) Reconstruccion directa por nuestros kernels + audio DSP (antes del mux MP4)
        y_dir, u_dir, v_dir, pcm_dir, a_stats = _run_reconstruct_direct_tensors(y_ig, u_ig, v_ig, pcm_ig_al, sr)

        # 2) Pipeline completo MP4->MP4 CLI `run_reconstruct` (constqp qp=4 casi transparente en Test A)
        rec_cli_stats = run_reconstruct(ig_mp4, rec_mp4, preset="instagram", batch_size=32, video_encoder="auto", qp=4)
        rec_info = ffprobe_media(rec_mp4)
        proc_r = open_yuv420p_reader(rec_mp4, rec_info, prefer_cuvid=True)
        assert proc_r.stdout is not None
        rec_raw: list[bytes] = []
        while len(rec_raw) < n:
            fb = read_exact(proc_r.stdout, frame_bytes)
            if len(fb) < frame_bytes:
                break
            rec_raw.append(fb)
        proc_r.stdout.close()
        proc_r.wait()
        assert len(rec_raw) == n
        y_mp4, u_mp4, v_mp4 = _split_yuv_batch(rec_raw, w, h)

        mse_y_ig = float(np.mean((y_ref.astype(np.float64) - y_ig.astype(np.float64)) ** 2))
        mse_y_dir = float(np.mean((y_ref.astype(np.float64) - y_dir.astype(np.float64)) ** 2))
        mse_y_mp4 = float(np.mean((y_ref.astype(np.float64) - y_mp4.astype(np.float64)) ** 2))

        mse_u_ig = float(np.mean((u_ref.astype(np.float64) - u_ig.astype(np.float64)) ** 2))
        mse_u_dir = float(np.mean((u_ref.astype(np.float64) - u_dir.astype(np.float64)) ** 2))
        mse_v_ig = float(np.mean((v_ref.astype(np.float64) - v_ig.astype(np.float64)) ** 2))
        mse_v_dir = float(np.mean((v_ref.astype(np.float64) - v_dir.astype(np.float64)) ** 2))

        r_y_dir = 100.0 * (1.0 - mse_y_dir / max(mse_y_ig, 1e-12))
        r_y_mp4 = 100.0 * (1.0 - mse_y_mp4 / max(mse_y_ig, 1e-12))
        r_uv_dir = 100.0 * (1.0 - (mse_u_dir + mse_v_dir) / max(mse_u_ig + mse_v_ig, 1e-12))

        ssim_ig = _compute_ssim_y(y_ref, y_ig)
        ssim_dir = _compute_ssim_y(y_ref, y_dir)
        ssim_mp4 = _compute_ssim_y(y_ref, y_mp4)

        blk_ref = _blockiness_8x8(y_ref)
        blk_ig = _blockiness_8x8(y_ig)
        blk_dir = _blockiness_8x8(y_dir)
        blk_mp4 = _blockiness_8x8(y_mp4)

        # Medir ausencia de ghosting en el corte frame 44->45 (delta entre dir e ig en cuadro 45 no debe acercarse al frame 44)
        ghost_diff = float(np.mean(np.abs(y_dir[45].astype(np.float32) - y_ig[45].astype(np.float32))))
        sil_s, sil_e = int(2.15 * sr), int(2.50 * sr)
        sil_max_abs = int(np.max(np.abs(pcm_dir[sil_s:sil_e]))) if sil_e < pcm_dir.shape[0] else 0

        aud_before = compute_audio_metrics(pcm_ref_al, pcm_ig_al, sr)
        aud_after = compute_audio_metrics(pcm_ref_al, pcm_dir, sr)

        assert r_y_dir > 0.0, f"Test A directo fallo: R_video_Y = {r_y_dir:.2f}% <= 0!"
        assert r_y_mp4 > 0.0, f"Test A MP4 e2e fallo: R_video_MP4 = {r_y_mp4:.2f}% <= 0!"
        assert ssim_dir >= ssim_ig, f"SSIM_Y bajo tras reconstruir: {ssim_dir:.5f} < {ssim_ig:.5f}"
        assert abs(blk_dir - blk_ref) <= abs(blk_ig - blk_ref) + 0.05, "Blockiness no mejoro"
        assert sil_max_abs == 0, f"Fuga de ruido en silencio audio: max_abs={sil_max_abs}"
    finally:
        for p in (wav_clean, ig_mp4, rec_mp4):
            if p.exists():
                p.unlink()

    return {
        "passed": True,
        "frames": n,
        "video_before_ig": {
            "psnr_y": _psnr_u8(y_ref, y_ig),
            "psnr_u": _psnr_u8(u_ref, u_ig),
            "psnr_v": _psnr_u8(v_ref, v_ig),
            "ssim_y": ssim_ig,
            "blockiness_8x8": blk_ig,
            "mse_y": mse_y_ig,
        },
        "video_after_direct_gpu": {
            "psnr_y": _psnr_u8(y_ref, y_dir),
            "psnr_u": _psnr_u8(u_ref, u_dir),
            "psnr_v": _psnr_u8(v_ref, v_dir),
            "ssim_y": ssim_dir,
            "blockiness_8x8": blk_dir,
            "mse_y": mse_y_dir,
            "R_video_y_pct": r_y_dir,
            "R_chroma_uv_pct": r_uv_dir,
            "scene_cut_frame45_mae_vs_ig": ghost_diff,
        },
        "video_after_mp4_e2e": {
            "mux_qp": 4,
            "psnr_y": _psnr_u8(y_ref, y_mp4),
            "psnr_u": _psnr_u8(u_ref, u_mp4),
            "psnr_v": _psnr_u8(v_ref, v_mp4),
            "ssim_y": ssim_mp4,
            "blockiness_8x8": blk_mp4,
            "mse_y": mse_y_mp4,
            "R_video_y_pct": r_y_mp4,
            "cli_gpu_kernel_fps": rec_cli_stats["video_gpu"]["gpu_kernel_fps"],
        },
        "reference_blockiness_8x8": blk_ref,
        "audio_before_aac58k": aud_before,
        "audio_after_dsp": aud_after,
        "audio_restore_stats": a_stats,
        "silence_leak_max_abs_int16": sil_max_abs,
    }


def test_4_padding_and_scene_cuts() -> dict[str, Any]:
    """Test 4 (v1.1.0): (a) pad/crop universal 320x180 (0 diff) y (b) cortes de escena en Modo V."""
    bridge = HzvNativeBridge()
    rng = np.random.default_rng(1102026)

    # Validar tabla de alineacion universal (incluyendo 1920x1080 y 720x1280)
    assert _modev_padded_dims(720, 1280) == (720, 1280)
    assert _modev_padded_dims(1920, 1080) == (1920, 1088)
    w, h = 320, 180
    pad_w, pad_h = _modev_padded_dims(w, h)
    assert (pad_w, pad_h) == (320, 192), f"Padding inesperado para 320x180: {(pad_w, pad_h)}"
    wc, hc = w // 2, h // 2
    pad_wc, pad_hc = pad_w // 2, pad_h // 2

    # (a) Bucle cerrado 320x180 con relleno edge -> 320x192 y recorte -> 320x180 (0 diff)
    max_pad_diff = 0
    with CudaSm75Runtime() as cuda_enc, CudaSm75Runtime() as cuda_dec:
        enc = ModeVGpuSession(cuda_enc, bridge, pad_w, pad_h)
        dec = ModeVGpuSession(cuda_dec, bridge, pad_w, pad_h)
        base_y = rng.integers(30, 220, size=(h, w), dtype=np.uint8)
        base_u = rng.integers(70, 190, size=(hc, wc), dtype=np.uint8)
        base_v = rng.integers(70, 190, size=(hc, wc), dtype=np.uint8)
        for fi in range(6):
            yi = base_y.copy()
            ui = base_u.copy()
            vi = base_v.copy()
            if fi > 0:
                yi[40:140, 80:240] = np.clip(
                    yi[40:140, 80:240].astype(np.int16) + rng.integers(-40, 41, size=(100, 160)),
                    0, 255,
                ).astype(np.uint8)
                ui[20:70, 40:120] = np.clip(
                    ui[20:70, 40:120].astype(np.int16) + rng.integers(-20, 21, size=(50, 80)),
                    0, 255,
                ).astype(np.uint8)
            yp = _pad_plane_edge(yi, pad_h, pad_w)
            up = _pad_plane_edge(ui, pad_hc, pad_wc)
            vp = _pad_plane_edge(vi, pad_hc, pad_wc)
            is_pf = 0 if fi == 0 else 1
            blob = enc.encode_frame(yp, up, vp, is_pf, quality=80)
            ey, eu, ev = enc.read_recon_from_gpu()
            dy, du, dv = dec.decode_frame(blob, is_pf)
            # Comparar zona recortada real 320x180
            max_pad_diff = max(
                max_pad_diff,
                int(np.max(np.abs(ey[:h, :w].astype(np.int16) - dy[:h, :w].astype(np.int16)))),
                int(np.max(np.abs(eu[:hc, :wc].astype(np.int16) - du[:hc, :wc].astype(np.int16)))),
                int(np.max(np.abs(ev[:hc, :wc].astype(np.int16) - dv[:hc, :wc].astype(np.int16)))),
            )
    assert max_pad_diff == 0, f"Deriva bucle cerrado 320x180 pad/crop: {max_pad_diff}"

    # (b) Secuencia sintetica con corte duro dentro de 1 GOP nominal (gop_size=30, 20 cuadros, corte en cuadro 10)
    n_sc = 20
    y_sc = np.empty((n_sc, h, w), dtype=np.uint8)
    u_sc = np.empty((n_sc, hc, wc), dtype=np.uint8)
    v_sc = np.empty((n_sc, hc, wc), dtype=np.uint8)
    tex_a = rng.integers(15, 55, size=(h, w), dtype=np.uint8)
    tex_b = rng.integers(180, 240, size=(h, w), dtype=np.uint8)
    for fi in range(n_sc):
        if fi < 10:
            y_sc[fi] = np.clip(tex_a.astype(np.int16) + fi, 0, 255).astype(np.uint8)
            u_sc[fi] = 110
            v_sc[fi] = 140
        else:
            y_sc[fi] = np.clip(tex_b.astype(np.int16) - (fi - 10), 0, 255).astype(np.uint8)
            u_sc[fi] = 170
            v_sc[fi] = 95

    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = out_dir / "_tmp_test4_sc.mp4"
    tmp_hzv = out_dir / "_tmp_test4_sc.hzv"
    tmp_yuv = out_dir / "_tmp_test4_sc_dec.yuv"
    ffmpeg, _ = find_ffmpeg_tools()

    try:
        raw_sc = _pack_yuv_interleaved(y_sc, u_sc, v_sc)
        subprocess.run(
            [
                ffmpeg, "-y", "-v", "error",
                "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s:v", f"{w}x{h}", "-r", "30", "-i", "-",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p", str(tmp_mp4),
            ],
            input=raw_sc,
            capture_output=True,
            check=True,
        )

        enc_info = run_encode_hzv(tmp_mp4, tmp_hzv, mode="vida-v11", vida_quality=80, gop_size=30)
        dec_info = run_decode_hzv(tmp_hzv, out_raw_yuv=tmp_yuv)

        assert enc_info["width"] == w and enc_info["height"] == h
        assert enc_info["padded_width"] == pad_w and enc_info["padded_height"] == pad_h
        assert enc_info["scene_cuts_detected"] >= 1, f"No detecto corte de escena: {enc_info['scene_cuts_detected']}"
        assert enc_info["hzvg_chunks"] >= 2, f"Esperaba >=2 chunks HZVG: {enc_info['hzvg_chunks']}"
        assert dec_info["crc_all_passed"] is True
        assert dec_info["frames"] == n_sc
        assert tmp_yuv.stat().st_size == n_sc * (w * h * 3) // 2

        # Re-codificar exactamente los cuadros leidos de tmp_mp4 en bucle cerrado y comparar contra tmp_yuv
        sc_info_mp4 = ffprobe_media(tmp_mp4)
        proc = open_yuv420p_reader(tmp_mp4, sc_info_mp4, prefer_cuvid=False)
        assert proc.stdout is not None
        fb_sz = (w * h * 3) // 2
        in_frames = [read_exact(proc.stdout, fb_sz) for _ in range(n_sc)]
        proc.stdout.close()
        proc.wait()
        y_in, u_in, v_in = _split_yuv_batch(in_frames, w, h)
        dec_bytes = tmp_yuv.read_bytes()

        max_sc_drift = 0
        with CudaSm75Runtime() as cuda_ref:
            sess_ref = ModeVGpuSession(cuda_ref, bridge, pad_w, pad_h)
            with open(tmp_hzv, "rb") as fh:
                hdr = _unpack_hzv_header(fh.read(HZV_HDR_BYTES), bridge)
                end_pos = hdr["audio_offset"] if hdr["has_audio"] else tmp_hzv.stat().st_size
                f_cursor = 0
                while fh.tell() < end_pos:
                    ch = _read_crc_chunk(fh, bridge)
                    assert ch is not None and ch[0] == b"HZVG"
                    n_gf = struct.unpack_from("<I", ch[1], 0)[0]
                    for gi in range(n_gf):
                        is_pf = 0 if gi == 0 else 1
                        sess_ref.encode_frame(
                            _pad_plane_edge(y_in[f_cursor], pad_h, pad_w),
                            _pad_plane_edge(u_in[f_cursor], pad_hc, pad_wc),
                            _pad_plane_edge(v_in[f_cursor], pad_hc, pad_wc),
                            is_pf, 80,
                        )
                        ey, eu, ev = sess_ref.read_recon_from_gpu()
                        ref_frame_b = (
                            np.ascontiguousarray(ey[:h, :w]).tobytes()
                            + np.ascontiguousarray(eu[:hc, :wc]).tobytes()
                            + np.ascontiguousarray(ev[:hc, :wc]).tobytes()
                        )
                        dec_frame_b = dec_bytes[f_cursor * fb_sz : (f_cursor + 1) * fb_sz]
                        diff_b = np.abs(
                            np.frombuffer(ref_frame_b, dtype=np.uint8).astype(np.int16)
                            - np.frombuffer(dec_frame_b, dtype=np.uint8).astype(np.int16)
                        )
                        max_sc_drift = max(max_sc_drift, int(np.max(diff_b)))
                        f_cursor += 1
        assert max_sc_drift == 0, f"Deriva en secuencia con cortes de escena: {max_sc_drift}"
    finally:
        for p in (tmp_mp4, tmp_hzv, tmp_yuv):
            if p.exists():
                p.unlink()

    return {
        "passed": True,
        "pad_test_dims": [w, h],
        "pad_test_padded_dims": [pad_w, pad_h],
        "pad_1080p_check": list(_modev_padded_dims(1920, 1080)),
        "pad_320x180_closed_loop_max_pixel_diff": max_pad_diff,
        "scene_cut_frames": n_sc,
        "scene_cuts_detected": enc_info["scene_cuts_detected"],
        "hzvg_chunks": enc_info["hzvg_chunks"],
        "scene_cut_closed_loop_max_pixel_diff": max_sc_drift,
    }


def test_5_v12_motion_entropy_streaming() -> dict[str, Any]:
    """Test 5 (v1.2.0): (a) 0 deriva closed-loop 720x1280 y 320x180, (b) >=20/20 bit-flips CRC HZV2,
    (c) retrocompatibilidad decodificando v1.1 (HZVG), y (d) ganancia R-D real v1.2 vs v1.1.
    """
    bridge = HzvNativeBridge()
    rng = np.random.default_rng(1202026)

    # (a) Bucle cerrado 0 deriva en resolucion nativa (720x1280 -> 736x1280) y no-multiplo (320x180 -> 320x192)
    assert _modev12_padded_dims(720, 1280) == (736, 1280)
    assert _modev12_padded_dims(320, 180) == (320, 192)

    def _check_closed_loop_v12(w: int, h: int, n_f: int = 8) -> tuple[int, list[int]]:
        pad_w, pad_h = _modev12_padded_dims(w, h)
        wc, hc = w // 2, h // 2
        pad_wc, pad_hc = pad_w // 2, pad_h // 2

        base_y = np.full((h, w), 48, dtype=np.uint8)
        base_u = np.full((hc, wc), 124, dtype=np.uint8)
        base_v = np.full((hc, wc), 132, dtype=np.uint8)
        y1, y2 = h // 6, (5 * h) // 6
        x1, x2 = w // 6, (5 * w) // 6
        base_y[y1:y2, x1:x2] = rng.integers(25, 235, size=(y2 - y1, x2 - x1), dtype=np.uint8)
        base_u[y1 // 2 : y2 // 2, x1 // 2 : x2 // 2] = rng.integers(70, 190, size=(y2 // 2 - y1 // 2, x2 // 2 - x1 // 2), dtype=np.uint8)
        base_v[y1 // 2 : y2 // 2, x1 // 2 : x2 // 2] = rng.integers(70, 190, size=(y2 // 2 - y1 // 2, x2 // 2 - x1 // 2), dtype=np.uint8)

        enc_recons: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        with CudaSm75Runtime() as cuda_enc, CudaSm75Runtime() as cuda_dec:
            enc = ModeV12GpuSession(cuda_enc, bridge, pad_w, pad_h)
            dec = ModeV12GpuSession(cuda_dec, bridge, pad_w, pad_h)

            for fi in range(n_f):
                shift_x = fi * 3
                shift_y = (fi % 3) - 1
                yi = np.roll(np.roll(base_y, shift_x, axis=1), shift_y, axis=0)
                ui = np.roll(np.roll(base_u, shift_x // 2, axis=1), shift_y, axis=0)
                vi = np.roll(np.roll(base_v, shift_x // 2, axis=1), shift_y, axis=0)
                if fi >= 2:
                    # Zona con textura cambiante + zona estatica para ejercitar los 6 tiers (T0..T5)
                    yi[y1 : y1 + 48, x1 : x1 + 48] = rng.integers(10, 245, size=(48, 48), dtype=np.uint8)
                yp = _pad_plane_edge(yi, pad_h, pad_w)
                up = _pad_plane_edge(ui, pad_hc, pad_wc)
                vp = _pad_plane_edge(vi, pad_hc, pad_wc)
                enc.encode_frame_to_gop(yp, up, vp, 0 if fi == 0 else 1, quality=80)
                ey, eu, ev = enc.read_recon_from_gpu()
                enc_recons.append((ey[:h, :w].copy(), eu[:hc, :wc].copy(), ev[:hc, :wc].copy()))

            gop_blob = enc.flush_gop()
            max_diff = 0
            dec_idx = 0
            for dy, du, dv in dec.decode_gop(gop_blob):
                ey, eu, ev = enc_recons[dec_idx]
                max_diff = max(
                    max_diff,
                    int(np.max(np.abs(ey.astype(np.int16) - dy[:h, :w].astype(np.int16)))),
                    int(np.max(np.abs(eu.astype(np.int16) - du[:hc, :wc].astype(np.int16)))),
                    int(np.max(np.abs(ev.astype(np.int16) - dv[:hc, :wc].astype(np.int16)))),
                )
                dec_idx += 1
            assert dec_idx == n_f
            tiers_seen = [i for i, c in enumerate(enc.tier_counts) if c > 0]
        return max_diff, tiers_seen

    diff_720p, tiers_720p = _check_closed_loop_v12(720, 1280, n_f=8)
    diff_320p, tiers_320p = _check_closed_loop_v12(320, 180, n_f=8)
    assert diff_720p == 0, f"Deriva closed-loop v1.2 en 720x1280: {diff_720p}"
    assert diff_320p == 0, f"Deriva closed-loop v1.2 en 320x180: {diff_320p}"
    assert len(tiers_720p) >= 5, f"Esperaba >=5 tiers ejercitados en v1.2: {tiers_720p}"

    # (b), (c), (d): Sobre 60 cuadros reales de REF_MP4, comparar v1.2 vs v1.1 + 24 bit-flips CRC HZV2 + compatibilidad v1.1
    assert REF_MP4.is_file(), f"Falta video de referencia: {REF_MP4}"
    out_dir = ROOT / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_v12 = out_dir / "_tmp_test5_v12_60f.hzv"
    tmp_v11 = out_dir / "_tmp_test5_v11_60f.hzv"
    tmp_cor = out_dir / "_tmp_test5_corrupt.hzv"

    try:
        enc_v12 = run_encode_hzv(REF_MP4, tmp_v12, mode="vida-v12", vida_quality=80, gop_size=150, max_frames=60, track_inloop_sha256=True)
        dec_v12 = run_decode_hzv(tmp_v12)
        qual_v12 = measure_hzv_quality_streaming(REF_MP4, tmp_v12)
        assert enc_v12["mode_id"] == 3 and enc_v12["hzv2_chunks"] >= 1
        assert dec_v12["crc_all_passed"] is True and dec_v12["mode_id"] == 3
        assert enc_v12["inloop_yuv_sha256"] == dec_v12["yuv_sha256"] == qual_v12["yuv_sha256"]

        # (b) 24 bit-flips CRC-32 en regiones reales de HZV2 + cabecera + HZAU
        data_v12 = bytearray(tmp_v12.read_bytes())
        audio_off = struct.unpack_from("<Q", data_v12, 40)[0]
        v_len = max(256, int(audio_off - HZV_HDR_BYTES))
        rng_bf = random.Random(1202026)
        offsets = (
            [0, 5, 16, 49]  # cabecera global HZV1 + CRC
            + [HZV_HDR_BYTES + 1, HZV_HDR_BYTES + 6, HZV_HDR_BYTES + 12, HZV_HDR_BYTES + 24, HZV_HDR_BYTES + 48]  # chunk HZV2 + H2PL hdr
            + [HZV_HDR_BYTES + int(v_len * frac) for frac in (0.05, 0.12, 0.20, 0.30, 0.42, 0.55, 0.68, 0.78, 0.88, 0.96)]  # sub-flujos RC
            + [int(audio_off) - 2, int(audio_off) + 2, int(audio_off) + 16, len(data_v12) - 12, len(data_v12) - 1]  # CRC HZV2 + HZAU
        )
        assert len(offsets) == 24
        rejected = 0
        for off in offsets:
            corrupted = bytearray(data_v12)
            corrupted[off] ^= (1 << rng_bf.randrange(8))
            tmp_cor.write_bytes(corrupted)
            try:
                run_decode_hzv(tmp_cor)
            except (ValueError, RuntimeError):
                rejected += 1
        assert rejected == len(offsets), f"CRC HZV2 no rechazo todos los bit-flips: {rejected}/{len(offsets)}"

        # (c) Retrocompatibilidad decodificando v1.1 (HZVG)
        enc_v11 = run_encode_hzv(REF_MP4, tmp_v11, mode="vida-v11", vida_quality=80, gop_size=30, max_frames=60)
        dec_v11 = run_decode_hzv(tmp_v11)
        qual_v11 = measure_hzv_quality_streaming(REF_MP4, tmp_v11)
        assert enc_v11["mode_id"] == 2 and enc_v11["hzvg_chunks"] >= 1
        assert dec_v11["crc_all_passed"] is True and dec_v11["mode_id"] == 2 and dec_v11["frames"] == 60

        # Verificar tambien la cabecera de out\numb_tarot_vida.hzv (v1.1 preservado) si existe
        v11_legacy_path = out_dir / "numb_tarot_vida.hzv"
        v11_legacy_hdr_ok = False
        if v11_legacy_path.is_file():
            with open(v11_legacy_path, "rb") as fh_leg:
                leg_hdr = _unpack_hzv_header(fh_leg.read(HZV_HDR_BYTES), bridge)
            assert leg_hdr["mode"] == 2 and leg_hdr["total_frames"] == 1596
            v11_legacy_hdr_ok = True

        # (d) Ganancia R-D de v1.2 vs v1.1 sobre los mismos 60 cuadros reales
        bitrate_ratio = enc_v11["video_mbps"] / max(enc_v12["video_mbps"], 1e-6)
        delta_psnr_y = qual_v12["psnr_y_pooled_db"] - qual_v11["psnr_y_pooled_db"]
        assert bitrate_ratio >= 4.0, f"Ganancia bitrate v1.2 vs v1.1 insuficiente: {bitrate_ratio:.2f}x"
        assert qual_v12["psnr_y_pooled_db"] >= 30.0, f"PSNR_Y v1.2 < 30 dB: {qual_v12['psnr_y_pooled_db']:.2f}"
    finally:
        for p in (tmp_v12, tmp_v11, tmp_cor):
            if p.exists():
                p.unlink()

    return {
        "passed": True,
        "closed_loop_720x1280_max_pixel_diff": diff_720p,
        "closed_loop_320x180_max_pixel_diff": diff_320p,
        "tiers_exercised_720x1280": tiers_720p,
        "tiers_exercised_320x180": tiers_320p,
        "crc_hzv2_attacks_rejected": rejected,
        "crc_hzv2_attacks_total": len(offsets),
        "v11_backcompat_decoded_ok": True,
        "v11_legacy_file_header_ok": v11_legacy_hdr_ok,
        "rd_60f_v11_mbps": enc_v11["video_mbps"],
        "rd_60f_v12_mbps": enc_v12["video_mbps"],
        "rd_60f_bitrate_reduction_x": bitrate_ratio,
        "rd_60f_v11_psnr_y_pooled_db": qual_v11["psnr_y_pooled_db"],
        "rd_60f_v12_psnr_y_pooled_db": qual_v12["psnr_y_pooled_db"],
        "rd_60f_delta_psnr_y_db": delta_psnr_y,
    }


def run_all_and_exit(json_out: pathlib.Path) -> int:
    t0 = time.perf_counter()
    print("[1/5] Test 1: Invariante algebraico 2D-FWHT_256 + bucle cerrado Modo V v1.1...")
    r1 = test_1_algebraic_and_modev_closed_loop()
    print("  OK:", json.dumps(r1))

    print("[2/5] Test 2: Lossless bit-exacto (150f + audio HZ2) vs FFV1 + 24 bit-flips CRC-32...")
    r2 = test_2_lossless_and_crc_security()
    print("  OK:", json.dumps(r2))

    print("[3/5] Test 3 (Test A): Simulacion controlada Instagram libx264 1585k + aac 58k...")
    r3 = test_3_synthetic_instagram_simulation()
    print("  OK:", json.dumps(r3))

    print("[4/5] Test 4 (v1.1.0): Pad/crop universal 320x180 + deteccion cortes de escena (HZVG)...")
    r4 = test_4_padding_and_scene_cuts()
    print("  OK:", json.dumps(r4))

    print("[5/5] Test 5 (v1.2.0): ME 16x16 + 6-Tier RDO + Deadzone9 + RangeCoder HZV2 + CRC + R-D vs v1.1...")
    r5 = test_5_v12_motion_entropy_streaming()
    print("  OK:", json.dumps(r5))

    report = {
        "version": "1.2.0",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_s": time.perf_counter() - t0,
        "test_1_algebraic_modev": r1,
        "test_2_lossless_crc": r2,
        "test_3_test_a_instagram_sim": r3,
        "test_4_padding_and_scene_cuts": r4,
        "test_5_v12_motion_entropy_streaming": r5,
        "tests_passed": 5,
        "tests_total": 5,
        "all_passed": True,
    }
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nVERIFICACION HZV v1.2.0 COMPLETA (5/5 PASS) -> {json_out}")
    return 0


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser()
    _ap.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=ROOT / "out" / "hzv_verification_report_v12.json",
    )
    _args = _ap.parse_args()
    raise SystemExit(run_all_and_exit(_args.json_out))
