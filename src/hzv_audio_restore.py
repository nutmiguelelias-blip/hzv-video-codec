"""Conservative HE-AAC stereo audio restoration module (pure NumPy).

Targets low-bitrate (~57.5 kbps stereo 44.1 kHz) HE-AAC/SBR audio:
  1. Conservative cubic Hermite de-clipping for short saturation islands (<= 16 samples)
     followed by transparent lookahead peak limiting to -0.5 dBFS (<= 0.944) while
     preserving integrated RMS within +/- 0.5 dB.
  2. SBR metallic spike smoothing (> 8.5 kHz) and bounded, phase-coherent 2nd/3rd-order
     harmonic excitation (9.0 - 15.5 kHz) gated by SNR-to-floor and spectral flatness,
     leaving 0 - 7.5 kHz completely intact.
  3. Objective audio metrics (`compute_audio_metrics`) and built-in unit self-test.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import time
from typing import Any

import numpy as np

CLIP_THRESHOLD = 0.985
CLIP_INT16_THRESH = 32277  # ceil(0.985 * 32768)
HEADROOM_CEILING = 0.9438  # Strictly <= 0.944 (-0.5 dBFS) even after 1e-5 dither
MAX_CLIP_ISLAND_LEN = 16
DECLIP_PEAK_CLAMP = 1.12
DITHER_AMPLITUDE = 1e-5
DITHER_SEED = 20261218

STFT_N_FFT = 2048
STFT_HOP = 512


def _hermite_basis_table(
    max_len: int = MAX_CLIP_ISLAND_LEN,
) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute cubic Hermite basis weights for island lengths 1..max_len."""
    table: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for length in range(1, max_len + 1):
        t = np.arange(1, length + 1, dtype=np.float32) / float(length + 1)
        t2 = t * t
        t3 = t2 * t
        table[length] = (2.0 * t3 - 3.0 * t2 + 1.0, t3 - 2.0 * t2 + t, -2.0 * t3 + 3.0 * t2, t3 - t2)
    return table


_HERMITE_TABLE = _hermite_basis_table(MAX_CLIP_ISLAND_LEN)


def _sliding_min_width5(arr: np.ndarray, stride: int) -> np.ndarray:
    """Compute centered sliding minimum of 5 taps separated by `stride`."""
    n = arr.shape[0]
    p = np.pad(arr, (2 * stride, 2 * stride), mode="constant", constant_values=np.float32(1.0))
    out = p[2 * stride : 2 * stride + n].copy()
    np.minimum(out, p[stride : stride + n], out=out)
    np.minimum(out, p[0:n], out=out)
    np.minimum(out, p[3 * stride : 3 * stride + n], out=out)
    np.minimum(out, p[4 * stride : 4 * stride + n], out=out)
    return out


def _box_smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(N) centered box average of width (2*radius + 1) with edge=1.0 padding."""
    width = 2 * radius + 1
    p = np.pad(arr.astype(np.float64), (radius + 1, radius), mode="constant", constant_values=1.0)
    csum = np.cumsum(p)
    return ((csum[width:] - csum[:-width]) / float(width)).astype(np.float32)


def _apply_headroom_ceiling(x: np.ndarray, ceiling: float = HEADROOM_CEILING) -> np.ndarray:
    """Enforce peak <= ceiling (-0.5 dBFS) via uniform trim or transparent lookahead limiter."""
    peak = float(max(abs(float(x.min())), abs(float(x.max()))))
    if peak <= ceiling:
        return x

    uniform_gain = ceiling / peak
    if 20.0 * np.log10(uniform_gain) >= -0.30:
        x *= np.float32(uniform_gain)
        return x

    abs_link = np.maximum(np.abs(x[0]), np.abs(x[1])) if x.shape[0] == 2 else np.max(np.abs(x), axis=0)
    g_inst = np.minimum(np.float32(1.0), np.float32(ceiling) / np.maximum(abs_link, np.float32(1e-12)))
    g_min = _sliding_min_width5(_sliding_min_width5(_sliding_min_width5(g_inst, 1), 5), 25)
    g_smooth = _box_smooth_1d(_box_smooth_1d(_box_smooth_1d(g_min, 20), 20), 20)
    np.minimum(g_smooth, g_inst, out=g_smooth)
    x *= g_smooth[None, :]
    return x


def _declip_cubic_hermite(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Interpolate clipped islands <= 16 samples using cubic Hermite polynomials."""
    n_channels, n_samples = x.shape
    clipped_mask = (x >= np.float32(CLIP_THRESHOLD)) | (x <= np.float32(-CLIP_THRESHOLD))
    clipped_before = int(np.count_nonzero(clipped_mask))
    if clipped_before == 0 or n_samples < 4:
        return x, clipped_before

    out = x.copy()
    for ch in range(n_channels):
        mask = clipped_mask[ch]
        if not np.any(mask):
            continue
        sig = out[ch]
        padded = np.concatenate(([False], mask, [False]))
        diff = np.diff(padded.astype(np.int8))
        starts = np.flatnonzero(diff == 1)
        ends = np.flatnonzero(diff == -1) - 1
        valid = (ends - starts + 1 <= MAX_CLIP_ISLAND_LEN) & (starts >= 1) & (ends <= n_samples - 2)
        for i0, i1 in zip(starts[valid], ends[valid]):
            i0, i1 = int(i0), int(i1)
            length = i1 - i0 + 1
            p0, p1 = float(sig[i0 - 1]), float(sig[i1 + 1])
            m0_s = float(sig[i0 - 1] - sig[i0 - 2]) if (i0 >= 2 and not mask[i0 - 2]) else 0.0
            m1_s = float(sig[i1 + 2] - sig[i1 + 1]) if (i1 + 2 < n_samples and not mask[i1 + 2]) else 0.0
            if p0 > 0.90 and p1 > 0.90:
                m0_s, m1_s = max(m0_s, 0.0), min(m1_s, 0.0)
            elif p0 < -0.90 and p1 < -0.90:
                m0_s, m1_s = min(m0_s, 0.0), max(m1_s, 0.0)
            scale = float(length + 1)
            h00, h10, h01, h11 = _HERMITE_TABLE[length]
            interp = (
                h00 * np.float32(p0)
                + h10 * np.float32(m0_s * scale)
                + h01 * np.float32(p1)
                + h11 * np.float32(m1_s * scale)
            )
            np.clip(interp, np.float32(-DECLIP_PEAK_CLAMP), np.float32(DECLIP_PEAK_CLAMP), out=interp)
            sig[i0 : i1 + 1] = interp
    return out, clipped_before


def _smooth_sbr_spikes_2d(mag_sbr: np.ndarray, X_sbr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Exact 7-bin median SBR spike smoothing (> 8.5 kHz) using candidate pre-filter."""
    p = np.pad(mag_sbr, ((0, 0), (3, 3)), mode="edge")
    n0, n1, n2, n4, n5, n6 = p[:, :-6], p[:, 1:-5], p[:, 2:-4], p[:, 4:-2], p[:, 5:-1], p[:, 6:]
    nbr_min = np.minimum(np.minimum(n0, n1), np.minimum(n2, n4))
    np.minimum(nbr_min, np.minimum(n5, n6), out=nbr_min)
    cand = (mag_sbr > np.float32(2.2) * nbr_min) & (nbr_min > np.float32(0.05))
    if not np.any(cand):
        return X_sbr, False

    c_idx = np.nonzero(cand)
    win7 = np.stack((n0[c_idx], n1[c_idx], n2[c_idx], mag_sbr[c_idx], n4[c_idx], n5[c_idx], n6[c_idx]), axis=-1)
    med7 = np.partition(win7, 3, axis=-1)[:, 3]
    nbr_mean = (win7[:, 0] + win7[:, 1] + win7[:, 2] + win7[:, 4] + win7[:, 5] + win7[:, 6]) * np.float32(1.0 / 6.0)
    flat_ok = (nbr_min[c_idx] / np.maximum(nbr_mean, np.float32(1e-12))) > np.float32(0.35)
    is_spike = flat_ok & (mag_sbr[c_idx] > np.float32(2.2) * med7) & (med7 > np.float32(0.05))
    if not np.any(is_spike):
        return X_sbr, False

    X_out = X_sbr.copy()
    sc = (c_idx[0][is_spike], c_idx[1][is_spike])
    m_orig = mag_sbr[sc]
    m_new = np.float32(0.85) * (np.float32(1.6) * med7[is_spike]) + np.float32(0.15) * m_orig
    X_out[sc] *= m_new / np.maximum(m_orig, np.float32(1e-12))
    return X_out, True


def _estimate_track_noise_floor_rms(x: np.ndarray, block_len: int = STFT_HOP) -> float:
    """Estimate conservative track noise-floor RMS from 512-sample blocks."""
    n_blocks = x.shape[1] // block_len
    if n_blocks < 4:
        return 1e-4
    trimmed = x[:, : n_blocks * block_len].reshape(x.shape[0], n_blocks, block_len)
    block_rms = np.sqrt(np.mean(trimmed * trimmed, axis=-1))
    return min(0.01, max(1e-4, float(np.percentile(block_rms, 10.0))))


def _sbr_smooth_and_excite(
    x: np.ndarray,
    sample_rate: int,
    chunk_frames: int = 1024,
) -> tuple[np.ndarray, float]:
    """Smooth SBR metallic spikes (>8.5 kHz) and add gated 2nd/3rd harmonics (9.0-15.5 kHz)."""
    n_channels, n_samples = x.shape
    n_fft, hop = STFT_N_FFT, STFT_HOP
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    if float(freqs[-1]) < 9500.0 or n_samples < hop:
        return x, 100.0

    win = np.sqrt(0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / float(n_fft)))).astype(np.float32)
    ola_norm = np.float32(2.0)

    mask_low = (freqs >= 2500.0) & (freqs <= 7500.0)
    mask_base = (freqs >= 1000.0) & (freqs <= 7500.0)
    idx_7500_max = int(np.searchsorted(freqs, 7500.0, side="right")) - 1
    idx_8500 = int(np.searchsorted(freqs, 8500.0, side="left"))
    hi_max_freq = min(16000.0, float(freqs[-1]) - 200.0)
    idx_hi_end = int(np.searchsorted(freqs, hi_max_freq, side="right"))
    if idx_hi_end <= idx_8500 or not np.any((freqs >= 9000.0) & (freqs <= 15500.0)):
        return x, 100.0

    hi_idx = np.arange(idx_8500, idx_hi_end, dtype=np.int64)
    hi_freqs = freqs[hi_idx].astype(np.float32)
    sub_hi_mask = (hi_freqs >= 9000.0) & (hi_freqs <= 15500.0)
    rolloff = (np.float32(9000.0) / np.maximum(hi_freqs, np.float32(9000.0))) ** np.float32(2.0)
    taper = np.ones_like(hi_freqs)
    lo_t, hi_t = hi_freqs < 9200.0, hi_freqs > 15000.0
    if np.any(lo_t):
        taper[lo_t] = 0.5 * (1.0 - np.cos(np.pi * (hi_freqs[lo_t] - 8500.0) / 700.0))
    if np.any(hi_t):
        taper[hi_t] = 0.5 * (1.0 + np.cos(np.pi * (hi_freqs[hi_t] - 15000.0) / max(float(hi_max_freq) - 15000.0, 200.0)))
    exc_envelope = (rolloff * taper).astype(np.float32)

    src_min = int(min(hi_idx[0] // 3, hi_idx[0] // 2))
    src_end = idx_7500_max + 2
    k0_2 = np.minimum(hi_idx // 2, idx_7500_max) - src_min
    k1_2 = np.minimum((hi_idx + 1) // 2, idx_7500_max) - src_min
    j0_3 = np.minimum(hi_idx // 3, idx_7500_max - 1) - src_min
    rem3 = hi_idx % 3
    j_a = j0_3
    j_b = np.where(rem3 == 0, j0_3, j0_3 + 1)
    j_m = np.where(rem3 <= 1, j0_3, j0_3 + 1)
    w3 = np.where(rem3 == 0, 1.0, np.where(rem3 == 1, 2.0 / 3.0, 1.0 / 3.0)).astype(np.float32)
    sgn_src = np.where(np.arange(src_min, src_end) % 2 == 0, 1.0, -1.0).astype(np.float32)
    sgn_hi = np.where(hi_idx % 2 == 0, 1.0, -1.0).astype(np.float32)

    pad_l = n_fft
    rem = (pad_l + n_samples + n_fft - n_fft) % hop
    pad_r = n_fft + ((hop - rem) % hop)
    xp = np.pad(x, ((0, 0), (pad_l, pad_r)), mode="constant")
    frames_view = np.lib.stride_tricks.sliding_window_view(xp, n_fft, axis=1)[:, ::hop, :]
    n_frames = frames_view.shape[1]

    floor_rms = _estimate_track_noise_floor_rms(x, block_len=hop)
    active_rms_thresh = np.float32(max(1e-3, 2.5 * floor_rms))
    eps = np.float32(1e-12)
    target_ratio = np.float32(0.08)
    n_sub_hi = idx_hi_end - idx_8500

    def process_slice(args: tuple[int, int, int]) -> tuple[int, int, int, int, np.ndarray | None]:
        ch, s, e = args
        k_len = e - s
        fr = frames_view[ch, s:e, :] * win
        frame_rms = np.sqrt(np.mean(fr * fr, axis=-1))
        X = np.fft.rfft(fr, axis=-1)
        mag = np.abs(X)

        E_low = np.sum(mag[:, mask_low] ** 2, axis=-1)
        P_base = mag[:, mask_base] ** 2
        sfm_base = np.exp(np.mean(np.log(np.maximum(P_base, np.float32(1e-18))), axis=-1)) / np.maximum(
            np.mean(P_base, axis=-1), np.float32(1e-18)
        )
        energy_ok = (frame_rms > active_rms_thresh) & (E_low > np.float32(1e-6 * n_fft))
        tonal_gate = np.clip((np.float32(0.42) - sfm_base) / np.float32(0.20), 0.0, 1.0)
        gate = np.where(energy_ok, tonal_gate, np.float32(0.0))
        abstained = int(np.count_nonzero(gate < 0.05))

        X_sbr_orig = X[:, idx_8500:]
        X_sbr_smooth, had_spikes = _smooth_sbr_spikes_2d(mag[:, idx_8500:], X_sbr_orig)

        if not had_spikes and not np.any(gate > 0.0):
            return ch, s, e, abstained, None

        dX = np.zeros_like(X)
        if had_spikes:
            dX[:, idx_8500:] = X_sbr_smooth - X_sbr_orig

        if np.any(gate > 0.0):
            mag_src = mag[:, src_min:src_end]
            u_src = (X[:, src_min:src_end] * sgn_src) / np.maximum(mag_src, eps)

            p2 = u_src[:, k0_2] * u_src[:, k1_2]
            m2 = np.float32(0.5) * (mag_src[:, k0_2] + mag_src[:, k1_2])
            p3 = u_src[:, j_a] * u_src[:, j_b] * u_src[:, j_m]
            m3 = w3 * mag_src[:, j0_3] + (np.float32(1.0) - w3) * mag_src[:, j0_3 + 1]

            exc = (np.float32(0.55) * m2 * p2 + np.float32(0.45) * m3 * p3) * exc_envelope * sgn_hi

            X_hi_curr = X_sbr_smooth[:, :n_sub_hi]
            E_hi_curr = np.sum(
                X_hi_curr[:, sub_hi_mask].real ** 2 + X_hi_curr[:, sub_hi_mask].imag ** 2, axis=-1, keepdims=True
            )
            E_exc = np.sum(exc[:, sub_hi_mask].real ** 2 + exc[:, sub_hi_mask].imag ** 2, axis=-1, keepdims=True)

            target_full = target_ratio * E_low[:, None]
            deficit = np.clip(np.float32(1.0) - E_hi_curr / np.maximum(target_full, np.float32(1e-18)), 0.0, 1.0)
            desired_E = target_full * deficit * (gate[:, None] ** 2)
            scale = np.minimum(np.sqrt(desired_E / np.maximum(E_exc, np.float32(1e-18))), np.float32(1.5))
            dX[:, hi_idx] += exc * scale

        dy = (np.fft.irfft(dX, axis=-1) * win).reshape(k_len, 4, hop)
        buf = np.zeros((k_len + 3, hop), dtype=np.float32)
        for blk in range(4):
            buf[blk : k_len + blk, :] += dy[:, blk, :]
        return ch, s, e, abstained, buf

    out_blocks = np.zeros((n_channels, n_frames + 3, hop), dtype=np.float32)
    n_workers = min(max(os.cpu_count() or 2, 2), 4)
    if n_frames >= 512 and n_channels * n_frames >= 1024:
        n_splits = max(1, min((n_frames + chunk_frames - 1) // chunk_frames, 4))
        if n_channels == 2 and n_splits < 2:
            n_splits = 2
        edges = np.linspace(0, n_frames, n_splits + 1, dtype=int)
        tasks = [
            (ch, int(edges[i]), int(edges[i + 1]))
            for ch in range(n_channels)
            for i in range(n_splits)
            if edges[i + 1] > edges[i]
        ]
        abstained_count = 0
        with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            for ch, s, e, abstained, buf in ex.map(process_slice, tasks):
                abstained_count += abstained
                if buf is not None:
                    out_blocks[ch, s : e + 3, :] += buf
    else:
        abstained_count = 0
        for ch in range(n_channels):
            _, s, e, abstained, buf = process_slice((ch, 0, n_frames))
            abstained_count += abstained
            if buf is not None:
                out_blocks[ch, s : e + 3, :] += buf

    y_hf_delta = (out_blocks.reshape(n_channels, -1)[:, pad_l : pad_l + n_samples]) / ola_norm
    x += y_hf_delta
    return x, 100.0 * float(abstained_count) / float(max(n_channels * n_frames, 1))


def restore_heaac_stereo(pcm_int16: np.ndarray, sample_rate: int = 44100) -> tuple[np.ndarray, dict[str, Any]]:
    """Conservatively restore low-bitrate HE-AAC stereo (or mono) int16 audio."""
    t0 = time.perf_counter()
    arr = np.asarray(pcm_int16)
    if arr.dtype != np.int16:
        arr = np.clip(np.rint(arr), -32768, 32767).astype(np.int16)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    was_1d = arr.ndim == 1
    work = arr[:, None] if was_1d else arr
    if work.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")
    if work.shape[0] == 0:
        return arr.copy(), {
            "clipped_samples_before": 0,
            "clipped_samples_after": 0,
            "abstained_frames_pct": 100.0,
            "rms_delta_db": 0.0,
            "peak_dbfs_before": -120.0,
            "peak_dbfs_after": -120.0,
            "elapsed_ms": float((time.perf_counter() - t0) * 1000.0),
        }

    x_in = np.ascontiguousarray(work.T, dtype=np.float32)
    x_in *= np.float32(1.0 / 32768.0)
    peak_before = float(max(abs(float(x_in.min())), abs(float(x_in.max()))))
    peak_dbfs_before = float(20.0 * np.log10(max(peak_before, 1e-12)))
    rms_in = float(np.sqrt(np.mean(x_in * x_in, dtype=np.float64)))

    x_step1, clipped_before = _declip_cubic_hermite(x_in)
    x_step1 = _apply_headroom_ceiling(x_step1, ceiling=HEADROOM_CEILING)
    x_step2, abstained_pct = _sbr_smooth_and_excite(x_step1, sample_rate=sample_rate)
    x_final = _apply_headroom_ceiling(x_step2, ceiling=HEADROOM_CEILING)

    rng = np.random.default_rng(DITHER_SEED)
    dither = np.float32(DITHER_AMPLITUDE) * (
        rng.random(x_final.shape, dtype=np.float32) - rng.random(x_final.shape, dtype=np.float32)
    )
    x_final += dither
    x_final *= np.float32(32768.0)
    np.rint(x_final, out=x_final)
    np.clip(x_final, -32768.0, 32767.0, out=x_final)
    out_i16_cn = x_final.astype(np.int16)

    clipped_after = int(np.count_nonzero((out_i16_cn >= CLIP_INT16_THRESH) | (out_i16_cn <= -CLIP_INT16_THRESH)))
    rms_out = float(np.sqrt(np.mean((out_i16_cn.astype(np.float32) * np.float32(1.0 / 32768.0)) ** 2, dtype=np.float64)))
    rms_delta_db = float(20.0 * np.log10((rms_out + 1e-12) / (rms_in + 1e-12)))
    peak_after = float(max(abs(int(out_i16_cn.min())), abs(int(out_i16_cn.max())))) / 32768.0
    peak_dbfs_after = float(20.0 * np.log10(max(peak_after, 1e-12)))

    restored = np.ascontiguousarray(out_i16_cn.T)
    if was_1d:
        restored = restored[:, 0]
    return restored, {
        "clipped_samples_before": clipped_before,
        "clipped_samples_after": clipped_after,
        "abstained_frames_pct": float(abstained_pct),
        "rms_delta_db": rms_delta_db,
        "peak_dbfs_before": peak_dbfs_before,
        "peak_dbfs_after": peak_dbfs_after,
        "elapsed_ms": float((time.perf_counter() - t0) * 1000.0),
    }


def compute_audio_metrics(ref_i16: np.ndarray, deg_i16: np.ndarray, sample_rate: int = 44100) -> dict[str, Any]:
    """Compute objective restoration quality metrics between reference and degraded int16 audio."""
    ref_arr = np.asarray(ref_i16)
    deg_arr = np.asarray(deg_i16)
    if ref_arr.shape != deg_arr.shape:
        raise ValueError(f"Shape mismatch: ref {ref_arr.shape} vs deg {deg_arr.shape}")
    ref_2d = ref_arr[:, None] if ref_arr.ndim == 1 else ref_arr
    deg_2d = deg_arr[:, None] if deg_arr.ndim == 1 else deg_arr
    ref = np.ascontiguousarray(ref_2d.T, dtype=np.float64) / 32768.0
    deg = np.ascontiguousarray(deg_2d.T, dtype=np.float64) / 32768.0
    snr_db = float(10.0 * np.log10((np.sum(ref * ref) + 1e-18) / (np.sum((ref - deg) ** 2) + 1e-18)))
    rms_db = float(20.0 * np.log10(np.sqrt(np.mean(deg * deg)) + 1e-12))
    clipped_samples = int(np.count_nonzero(np.abs(deg) >= CLIP_THRESHOLD))
    n_fft, hop = STFT_N_FFT, STFT_HOP
    if ref.shape[1] < n_fft:
        pad = n_fft - ref.shape[1]
        ref = np.pad(ref, ((0, 0), (0, pad)), mode="constant")
        deg = np.pad(deg, ((0, 0), (0, pad)), mode="constant")
    win = np.sqrt(0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft))))
    mag_ref = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(ref, n_fft, axis=1)[:, ::hop, :] * win, axis=-1))
    mag_deg = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(deg, n_fft, axis=1)[:, ::hop, :] * win, axis=-1))
    diff2 = (20.0 * np.log10(np.maximum(mag_ref, 1e-6)) - 20.0 * np.log10(np.maximum(mag_deg, 1e-6))) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))
    m_full = (freqs >= 20.0) & (freqs <= 18000.0)
    m_high = (freqs >= 8500.0) & (freqs <= 16000.0)
    return {
        "snr_db": snr_db,
        "lsd_full_db": float(np.mean(np.sqrt(np.mean(diff2[..., m_full], axis=-1)))) if np.any(m_full) else 0.0,
        "lsd_high_db": float(np.mean(np.sqrt(np.mean(diff2[..., m_high], axis=-1)))) if np.any(m_high) else 0.0,
        "rms_db": rms_db,
        "clipped_samples": clipped_samples,
    }


UNIVERSAL_PROFILES: dict[str, dict[str, Any]] = {
    "instagram": {
        "target_ratio": 0.08,
        "sfm_thresh": 0.42,
        "sfm_width": 0.20,
        "max_scale": 1.5,
        "sbr_smooth": True,
        "exc_lo_hz": 9000.0,
        "exc_hi_hz": 15500.0,
        "sbr_lo_hz": 8500.0,
        "base_lo_hz": 1000.0,
        "low_lo_hz": 2500.0,
        "base_hi_hz": 7500.0,
        "ceiling": HEADROOM_CEILING,
    },
    "voz-podcast": {
        "target_ratio": 0.055,
        "sfm_thresh": 0.36,
        "sfm_width": 0.18,
        "max_scale": 1.2,
        "sbr_smooth": True,
        "exc_lo_hz": 4200.0,
        "exc_hi_hz": 10500.0,
        "sbr_lo_hz": 4000.0,
        "base_lo_hz": 300.0,
        "low_lo_hz": 1000.0,
        "base_hi_hz": 3600.0,
        "ceiling": HEADROOM_CEILING,
    },
    "musica-baja-tasa": {
        "target_ratio": 0.095,
        "sfm_thresh": 0.44,
        "sfm_width": 0.20,
        "max_scale": 1.6,
        "sbr_smooth": True,
        "exc_lo_hz": 8000.0,
        "exc_hi_hz": 16500.0,
        "sbr_lo_hz": 7500.0,
        "base_lo_hz": 900.0,
        "low_lo_hz": 2200.0,
        "base_hi_hz": 7000.0,
        "ceiling": HEADROOM_CEILING,
    },
    "suave": {
        "target_ratio": 0.035,
        "sfm_thresh": 0.35,
        "sfm_width": 0.18,
        "max_scale": 1.0,
        "sbr_smooth": False,
        "exc_lo_hz": 9500.0,
        "exc_hi_hz": 15500.0,
        "sbr_lo_hz": 9000.0,
        "base_lo_hz": 1000.0,
        "low_lo_hz": 2500.0,
        "base_hi_hz": 7500.0,
        "ceiling": HEADROOM_CEILING,
    },
}


def _select_universal_stft_params(sample_rate: int) -> tuple[int, int]:
    """Scale power-of-2 STFT n_fft and hop (~42-64 ms window) to sample_rate."""
    if sample_rate <= 12000:
        n_fft = 512
    elif sample_rate <= 26000:
        n_fft = 1024
    elif sample_rate <= 56000:
        n_fft = 2048
    else:
        n_fft = 4096
    return n_fft, n_fft // 4


def _apply_headroom_ceiling_sr(
    x: np.ndarray,
    sample_rate: int,
    ceiling: float = HEADROOM_CEILING,
) -> np.ndarray:
    """Linked multi-channel headroom limiter scaled to sample_rate (peak <= ceiling)."""
    peak = float(max(abs(float(x.min())), abs(float(x.max()))))
    if peak <= ceiling:
        return x

    uniform_gain = ceiling / peak
    if 20.0 * np.log10(uniform_gain) >= -0.30:
        x *= np.float32(uniform_gain)
        return x

    abs_link = np.max(np.abs(x), axis=0)
    g_inst = np.minimum(np.float32(1.0), np.float32(ceiling) / np.maximum(abs_link, np.float32(1e-12)))
    sr_scale = max(0.18, float(sample_rate) / 44100.0)
    s1 = max(1, int(round(1 * sr_scale)))
    s2 = max(2, int(round(5 * sr_scale)))
    s3 = max(4, int(round(25 * sr_scale)))
    rad = max(4, int(round(20 * sr_scale)))
    g_min = _sliding_min_width5(_sliding_min_width5(_sliding_min_width5(g_inst, s1), s2), s3)
    g_smooth = _box_smooth_1d(_box_smooth_1d(_box_smooth_1d(g_min, rad), rad), rad)
    np.minimum(g_smooth, g_inst, out=g_smooth)
    x *= g_smooth[None, :]
    return x


def _universal_spectral_restore(
    x: np.ndarray,
    sample_rate: int,
    profile_cfg: dict[str, Any],
    skip_channels: set[int],
    chunk_frames: int = 1024,
) -> tuple[np.ndarray, float, dict[str, Any]]:
    """Sample-rate-adaptive spectral smoothing & Nyquist-safe harmonic excitation."""
    n_channels, n_samples = x.shape
    n_fft, hop = _select_universal_stft_params(sample_rate)
    nyq = 0.5 * float(sample_rate)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate))

    # Adapt crossover frequencies safely to Nyquist (works from 8 kHz to 96 kHz+)
    exc_hi_target = min(float(profile_cfg["exc_hi_hz"]), nyq * 0.90)
    exc_lo_target = float(profile_cfg["exc_lo_hz"])
    sbr_lo_target = float(profile_cfg["sbr_lo_hz"])
    base_hi_target = float(profile_cfg["base_hi_hz"])
    low_lo_target = float(profile_cfg["low_lo_hz"])
    base_lo_target = float(profile_cfg["base_lo_hz"])

    if exc_lo_target >= nyq * 0.72:
        # Low sample rates (e.g. 8 / 16 / 22.05 kHz): scale proportionally below Nyquist
        exc_lo_target = nyq * 0.56
        sbr_lo_target = nyq * 0.52
        exc_hi_target = nyq * 0.90
        base_hi_target = nyq * 0.46
        low_lo_target = nyq * 0.16
        base_lo_target = max(120.0, nyq * 0.07)
    else:
        base_hi_target = min(base_hi_target, exc_lo_target * 0.86)
        low_lo_target = min(low_lo_target, base_hi_target * 0.45)
        base_lo_target = min(base_lo_target, low_lo_target * 0.55)

    meta = {
        "n_fft": n_fft,
        "hop": hop,
        "nyquist_hz": nyq,
        "exc_band_hz": [round(exc_lo_target, 1), round(exc_hi_target, 1)],
        "lfe_channels_skipped": sorted(skip_channels),
    }

    if n_samples < hop or exc_hi_target <= exc_lo_target + 150.0:
        return x, 100.0, meta

    active_channels = [c for c in range(n_channels) if c not in skip_channels]
    if not active_channels:
        return x, 100.0, meta

    win = np.sqrt(
        0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float32) / float(n_fft)))
    ).astype(np.float32)
    ola_norm = np.float32(2.0)

    mask_low = (freqs >= low_lo_target) & (freqs <= base_hi_target)
    mask_base = (freqs >= base_lo_target) & (freqs <= base_hi_target)
    if not np.any(mask_low) or not np.any(mask_base):
        return x, 100.0, meta

    idx_base_max = int(np.searchsorted(freqs, base_hi_target, side="right")) - 1
    idx_sbr_lo = int(np.searchsorted(freqs, sbr_lo_target, side="left"))
    hi_max_freq = min(exc_hi_target + 0.04 * nyq, nyq * 0.95)
    idx_hi_end = int(np.searchsorted(freqs, hi_max_freq, side="right"))
    idx_hi_end = min(idx_hi_end, len(freqs) - 1)  # strictly below Nyquist bin!

    if idx_base_max < 2 or idx_hi_end <= idx_sbr_lo:
        return x, 100.0, meta

    hi_idx = np.arange(idx_sbr_lo, idx_hi_end, dtype=np.int64)
    hi_freqs = freqs[hi_idx].astype(np.float32)
    sub_hi_mask = (hi_freqs >= exc_lo_target) & (hi_freqs <= exc_hi_target)
    if not np.any(sub_hi_mask):
        return x, 100.0, meta

    rolloff = (np.float32(exc_lo_target) / np.maximum(hi_freqs, np.float32(exc_lo_target))) ** np.float32(2.0)
    taper = np.ones_like(hi_freqs)
    lo_span = max(float(exc_lo_target - sbr_lo_target), 100.0)
    hi_span = max(float(hi_max_freq - exc_hi_target), 100.0)
    lo_t = hi_freqs < exc_lo_target
    hi_t = hi_freqs > exc_hi_target
    if np.any(lo_t):
        taper[lo_t] = 0.5 * (1.0 - np.cos(np.pi * np.clip((hi_freqs[lo_t] - sbr_lo_target) / lo_span, 0.0, 1.0)))
    if np.any(hi_t):
        taper[hi_t] = 0.5 * (1.0 + np.cos(np.pi * np.clip((hi_freqs[hi_t] - exc_hi_target) / hi_span, 0.0, 1.0)))
    exc_envelope = (rolloff * taper).astype(np.float32)

    src_min = int(min(hi_idx[0] // 3, hi_idx[0] // 2))
    src_end = min(len(freqs), idx_base_max + 2)
    if src_end <= src_min + 1:
        return x, 100.0, meta

    max_src_rel = src_end - src_min - 1
    k0_2 = np.clip(np.minimum(hi_idx // 2, idx_base_max) - src_min, 0, max_src_rel)
    k1_2 = np.clip(np.minimum((hi_idx + 1) // 2, idx_base_max) - src_min, 0, max_src_rel)
    j0_3 = np.clip(np.minimum(hi_idx // 3, max(idx_base_max - 1, src_min)) - src_min, 0, max(0, max_src_rel - 1))
    rem3 = hi_idx % 3
    j_a = j0_3
    j_b = np.minimum(np.where(rem3 == 0, j0_3, j0_3 + 1), max_src_rel)
    j_m = np.minimum(np.where(rem3 <= 1, j0_3, j0_3 + 1), max_src_rel)
    j0_3_next = np.minimum(j0_3 + 1, max_src_rel)
    w3 = np.where(rem3 == 0, 1.0, np.where(rem3 == 1, 2.0 / 3.0, 1.0 / 3.0)).astype(np.float32)
    sgn_src = np.where(np.arange(src_min, src_end) % 2 == 0, 1.0, -1.0).astype(np.float32)
    sgn_hi = np.where(hi_idx % 2 == 0, 1.0, -1.0).astype(np.float32)

    pad_l = n_fft
    rem = (pad_l + n_samples) % hop
    pad_r = n_fft + ((hop - rem) % hop)
    xp = np.pad(x, ((0, 0), (pad_l, pad_r)), mode="constant")
    frames_view = np.lib.stride_tricks.sliding_window_view(xp, n_fft, axis=1)[:, ::hop, :]
    n_frames = frames_view.shape[1]

    floor_rms = _estimate_track_noise_floor_rms(x[active_channels, :], block_len=hop)
    active_rms_thresh = np.float32(max(1e-3, 2.5 * floor_rms))
    eps = np.float32(1e-12)
    target_ratio = np.float32(profile_cfg["target_ratio"])
    sfm_thresh = np.float32(profile_cfg["sfm_thresh"])
    sfm_width = np.float32(profile_cfg["sfm_width"])
    max_scale = np.float32(profile_cfg["max_scale"])
    do_sbr_smooth = bool(profile_cfg["sbr_smooth"])
    n_sub_hi = idx_hi_end - idx_sbr_lo

    def process_slice(args: tuple[int, int, int]) -> tuple[int, int, int, int, np.ndarray | None]:
        ch, s, e = args
        k_len = e - s
        fr = frames_view[ch, s:e, :] * win
        frame_rms = np.sqrt(np.mean(fr * fr, axis=-1))
        X = np.fft.rfft(fr, axis=-1)
        mag = np.abs(X)

        E_low = np.sum(mag[:, mask_low] ** 2, axis=-1)
        P_base = mag[:, mask_base] ** 2
        sfm_base = np.exp(np.mean(np.log(np.maximum(P_base, np.float32(1e-18))), axis=-1)) / np.maximum(
            np.mean(P_base, axis=-1), np.float32(1e-18)
        )
        energy_ok = (frame_rms > active_rms_thresh) & (E_low > np.float32(1e-6 * n_fft))
        tonal_gate = np.clip((sfm_thresh - sfm_base) / sfm_width, 0.0, 1.0)
        gate = np.where(energy_ok, tonal_gate, np.float32(0.0))
        abstained = int(np.count_nonzero(gate < 0.05))

        X_sbr_orig = X[:, idx_sbr_lo:]
        if do_sbr_smooth and X_sbr_orig.shape[1] >= 7:
            X_sbr_smooth, had_spikes = _smooth_sbr_spikes_2d(mag[:, idx_sbr_lo:], X_sbr_orig)
        else:
            X_sbr_smooth, had_spikes = X_sbr_orig, False

        if not had_spikes and not np.any(gate > 0.0):
            return ch, s, e, abstained, None

        dX = np.zeros_like(X)
        if had_spikes:
            # Gate spike smoothing off on silent frames so silence stays strictly 0
            active_f = (frame_rms > np.float32(1e-5))[:, None]
            dX[:, idx_sbr_lo:] = np.where(active_f, X_sbr_smooth - X_sbr_orig, np.complex64(0.0))

        if np.any(gate > 0.0):
            mag_src = mag[:, src_min:src_end]
            u_src = (X[:, src_min:src_end] * sgn_src) / np.maximum(mag_src, eps)

            p2 = u_src[:, k0_2] * u_src[:, k1_2]
            m2 = np.float32(0.5) * (mag_src[:, k0_2] + mag_src[:, k1_2])
            p3 = u_src[:, j_a] * u_src[:, j_b] * u_src[:, j_m]
            m3 = w3 * mag_src[:, j0_3] + (np.float32(1.0) - w3) * mag_src[:, j0_3_next]

            exc = (np.float32(0.55) * m2 * p2 + np.float32(0.45) * m3 * p3) * exc_envelope * sgn_hi

            X_hi_curr = X_sbr_smooth[:, :n_sub_hi]
            E_hi_curr = np.sum(
                X_hi_curr[:, sub_hi_mask].real ** 2 + X_hi_curr[:, sub_hi_mask].imag ** 2,
                axis=-1,
                keepdims=True,
            )
            E_exc = np.sum(
                exc[:, sub_hi_mask].real ** 2 + exc[:, sub_hi_mask].imag ** 2,
                axis=-1,
                keepdims=True,
            )

            target_full = target_ratio * E_low[:, None]
            deficit = np.clip(np.float32(1.0) - E_hi_curr / np.maximum(target_full, np.float32(1e-18)), 0.0, 1.0)
            desired_E = target_full * deficit * (gate[:, None] ** 2)
            scale = np.minimum(np.sqrt(desired_E / np.maximum(E_exc, np.float32(1e-18))), max_scale)
            dX[:, hi_idx] += exc * scale

        dy = (np.fft.irfft(dX, axis=-1) * win).reshape(k_len, 4, hop)
        buf = np.zeros((k_len + 3, hop), dtype=np.float32)
        for blk in range(4):
            buf[blk : k_len + blk, :] += dy[:, blk, :]
        return ch, s, e, abstained, buf

    out_blocks = np.zeros((n_channels, n_frames + 3, hop), dtype=np.float32)
    n_workers = min(max(os.cpu_count() or 2, 2), 4)
    if n_frames >= 256 and len(active_channels) * n_frames >= 1024:
        n_splits = max(1, min((n_frames + chunk_frames - 1) // chunk_frames, 4))
        edges = np.linspace(0, n_frames, n_splits + 1, dtype=int)
        tasks = [
            (ch, int(edges[i]), int(edges[i + 1]))
            for ch in active_channels
            for i in range(n_splits)
            if edges[i + 1] > edges[i]
        ]
        abstained_count = 0
        with ThreadPoolExecutor(max_workers=min(n_workers, len(tasks))) as ex:
            for ch, s, e, abstained, buf in ex.map(process_slice, tasks):
                abstained_count += abstained
                if buf is not None:
                    out_blocks[ch, s : e + 3, :] += buf
    else:
        abstained_count = 0
        for ch in active_channels:
            _, s, e, abstained, buf = process_slice((ch, 0, n_frames))
            abstained_count += abstained
            if buf is not None:
                out_blocks[ch, s : e + 3, :] += buf

    y_hf_delta = (out_blocks.reshape(n_channels, -1)[:, pad_l : pad_l + n_samples]) / ola_norm
    x += y_hf_delta
    abstained_pct = 100.0 * float(abstained_count) / float(max(len(active_channels) * n_frames, 1))
    return x, abstained_pct, meta


def restore_universal_audio(
    pcm: np.ndarray,
    sample_rate: int = 48000,
    profile: str = "instagram",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Universal multi-SR, multi-channel, multi-dtype conservative audio restoration.

    Supports:
      - Sample rates: 8000, 16000, 22050, 24000, 32000, 44100, 48000, 96000 Hz (and arbitrary >0)
      - Channels: 1..N (skips HF excitation on LFE index 3 when channels >= 6)
      - Dtypes: int16, int32, float32 (preserving exact input dtype & shape)
      - Profiles: "instagram", "voz-podcast", "musica-baja-tasa", "suave"
      - Guarantees: strict Nyquist safety, 0 leakage in silence, 0 clipping (peak <= -0.5 dBFS).
    """
    t0 = time.perf_counter()
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if profile not in UNIVERSAL_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}. Choose from {sorted(UNIVERSAL_PROFILES)}")

    arr = np.asarray(pcm)
    orig_dtype = arr.dtype
    if orig_dtype not in (np.int16, np.int32, np.float32, np.float64):
        raise ValueError(f"Unsupported audio dtype {orig_dtype}; expected int16, int32, or float32")

    was_1d = arr.ndim == 1
    work = arr[:, None] if was_1d else arr
    if work.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    n_samples, n_channels = work.shape
    prof = UNIVERSAL_PROFILES[profile]
    ceiling = float(prof["ceiling"])
    skip_channels = {3} if n_channels >= 6 else set()

    if n_samples == 0:
        return arr.copy(), {
            "profile": profile,
            "sample_rate": int(sample_rate),
            "channels": int(n_channels),
            "dtype": str(orig_dtype),
            "clipped_samples_before": 0,
            "clipped_samples_after": 0,
            "abstained_frames_pct": 100.0,
            "rms_delta_db": 0.0,
            "peak_dbfs_before": -120.0,
            "peak_dbfs_after": -120.0,
            "lfe_channels_skipped": sorted(skip_channels),
            "elapsed_ms": float((time.perf_counter() - t0) * 1000.0),
        }

    # Convert to normalized float32 (channels, samples)
    if orig_dtype == np.int16:
        x_in = np.ascontiguousarray(work.T, dtype=np.float32) * np.float32(1.0 / 32768.0)
    elif orig_dtype == np.int32:
        x_in = np.ascontiguousarray((work.T.astype(np.float64) / 2147483648.0), dtype=np.float32)
    else:
        x_in = np.ascontiguousarray(work.T, dtype=np.float32)
        if not np.all(np.isfinite(x_in)):
            x_in = np.nan_to_num(x_in, nan=0.0, posinf=1.0, neginf=-1.0)

    peak_before = float(max(abs(float(x_in.min())), abs(float(x_in.max()))))
    peak_dbfs_before = float(20.0 * np.log10(max(peak_before, 1e-12)))
    rms_in = float(np.sqrt(np.mean(x_in.astype(np.float64) ** 2)))

    # Pure-silence fast path: guaranteed 0 leakage
    if peak_before == 0.0:
        n_fft, hop = _select_universal_stft_params(sample_rate)
        return np.zeros_like(arr), {
            "profile": profile,
            "sample_rate": int(sample_rate),
            "channels": int(n_channels),
            "dtype": str(orig_dtype),
            "n_fft": n_fft,
            "hop": hop,
            "nyquist_hz": 0.5 * float(sample_rate),
            "clipped_samples_before": 0,
            "clipped_samples_after": 0,
            "abstained_frames_pct": 100.0,
            "rms_delta_db": 0.0,
            "peak_dbfs_before": -120.0,
            "peak_dbfs_after": -120.0,
            "lfe_channels_skipped": sorted(skip_channels),
            "elapsed_ms": float((time.perf_counter() - t0) * 1000.0),
        }

    # Track strictly silent islands so dither/STFT rounding can never leak into silence
    exact_zero_mask = (x_in == 0.0)

    x_step1, clipped_before = _declip_cubic_hermite(x_in)
    x_step1 = _apply_headroom_ceiling_sr(x_step1, sample_rate=sample_rate, ceiling=ceiling)
    x_step2, abstained_pct, spec_meta = _universal_spectral_restore(
        x_step1,
        sample_rate=sample_rate,
        profile_cfg=prof,
        skip_channels=skip_channels,
    )
    x_final = _apply_headroom_ceiling_sr(x_step2, sample_rate=sample_rate, ceiling=ceiling)
    # Hard safety guard ensuring peak <= ceiling (-0.5 dBFS) strictly
    np.clip(x_final, np.float32(-ceiling), np.float32(ceiling), out=x_final)

    # Convert back preserving exact input dtype and zero silence leakage
    if orig_dtype == np.int16:
        rng = np.random.default_rng(DITHER_SEED)
        dither = np.float32(DITHER_AMPLITUDE) * (
            rng.random(x_final.shape, dtype=np.float32) - rng.random(x_final.shape, dtype=np.float32)
        )
        # Do not add dither on samples that were strictly 0 and untouched
        still_silent = exact_zero_mask & (np.abs(x_final) < np.float32(1e-7))
        x_q = np.where(still_silent, np.float32(0.0), x_final + dither)
        x_q *= np.float32(32768.0)
        np.rint(x_q, out=x_q)
        np.clip(x_q, -32768.0, 32767.0, out=x_q)
        out_cn = x_q.astype(np.int16)
        norm_out = out_cn.astype(np.float64) / 32768.0
    elif orig_dtype == np.int32:
        still_silent = exact_zero_mask & (np.abs(x_final) < np.float32(1e-7))
        x_q64 = np.where(still_silent, 0.0, x_final.astype(np.float64)) * 2147483648.0
        np.rint(x_q64, out=x_q64)
        np.clip(x_q64, -2147483648.0, 2147483647.0, out=x_q64)
        out_cn = x_q64.astype(np.int32)
        norm_out = out_cn.astype(np.float64) / 2147483648.0
    elif orig_dtype == np.float32:
        still_silent = exact_zero_mask & (np.abs(x_final) < np.float32(1e-7))
        out_cn = np.where(still_silent, np.float32(0.0), x_final).astype(np.float32)
        norm_out = out_cn.astype(np.float64)
    else:
        still_silent = exact_zero_mask & (np.abs(x_final) < np.float32(1e-7))
        out_cn = np.where(still_silent, 0.0, x_final.astype(np.float64))
        norm_out = out_cn

    clipped_after = int(np.count_nonzero(np.abs(norm_out) >= CLIP_THRESHOLD))
    rms_out = float(np.sqrt(np.mean(norm_out * norm_out)))
    rms_delta_db = float(20.0 * np.log10((rms_out + 1e-12) / (rms_in + 1e-12)))
    peak_after = float(np.max(np.abs(norm_out)))
    peak_dbfs_after = float(20.0 * np.log10(max(peak_after, 1e-12)))

    restored = np.ascontiguousarray(out_cn.T)
    if was_1d:
        restored = restored[:, 0]
    return restored, {
        "profile": profile,
        "sample_rate": int(sample_rate),
        "channels": int(n_channels),
        "dtype": str(orig_dtype),
        **spec_meta,
        "clipped_samples_before": clipped_before,
        "clipped_samples_after": clipped_after,
        "abstained_frames_pct": float(abstained_pct),
        "rms_delta_db": rms_delta_db,
        "peak_dbfs_before": peak_dbfs_before,
        "peak_dbfs_after": peak_dbfs_after,
        "elapsed_ms": float((time.perf_counter() - t0) * 1000.0),
    }


def _run_self_test() -> None:
    sr = 44100
    dur_s = 6.0
    n_total = int(sr * dur_s)
    t = np.arange(n_total, dtype=np.float64) / float(sr)

    sig_l = np.zeros(n_total, dtype=np.float64)
    sig_r = np.zeros(n_total, dtype=np.float64)
    for f0, ch_weights in ((180.0, (1.0, 0.75)), (330.0, (0.6, 1.0))):
        for h in range(1, int(17000.0 // f0) + 1):
            f = f0 * h
            amp = (1.0 / float(h)) * min(1.0, 2200.0 / max(f, 2200.0))
            phase = 0.27 * h
            sig_l += ch_weights[0] * amp * np.sin(2.0 * np.pi * f * t + phase)
            sig_r += ch_weights[1] * amp * np.sin(2.0 * np.pi * f * t + phase + 0.4)

    ref = np.stack([sig_l, sig_r], axis=1)
    ref *= 0.35 / max(float(np.max(np.abs(ref))), 1e-12)

    for tc in (0.8, 1.6, 2.4):
        idx_c = int(tc * sr)
        burst_t = np.arange(-200, 800, dtype=np.float64) / float(sr)
        env = np.exp(-np.maximum(burst_t, 0.0) / 0.004) * (burst_t >= 0.0)
        burst = 0.82 * env * (np.sin(2.0 * np.pi * 1100.0 * burst_t) + 0.35 * np.sin(2.0 * np.pi * 3300.0 * burst_t))
        ref[idx_c - 200 : idx_c + 800, 0] += burst
        ref[idx_c - 200 : idx_c + 800, 1] += 0.9 * burst

    sil_start, sil_end = int(3.2 * sr), int(4.6 * sr)
    ref[sil_start:sil_end, :] = 0.0
    wn_start, wn_end = int(4.8 * sr), int(5.6 * sr)
    rng_test = np.random.default_rng(12345)
    ref[wn_start:wn_end, :] = 0.08 * rng_test.standard_normal((wn_end - wn_start, 2))

    ref_scaled = ref / max(1.0, float(np.max(np.abs(ref))) / 1.06)
    ref_i16 = np.clip(np.rint(np.clip(ref_scaled, -1.0, 0.9999) * 32768.0), -32768, 32767).astype(np.int16)

    deg = np.clip(ref_scaled, -0.992, 0.992)
    freqs_full = np.fft.rfftfreq(n_total, d=1.0 / float(sr))
    for ch in range(2):
        S = np.fft.rfft(deg[:, ch])
        S[freqs_full > 8500.0] *= 0.03
        deg[:, ch] = np.fft.irfft(S, n=n_total)
    deg = np.clip(deg, -0.992, 0.992)
    s_sbr, e_sbr = int(0.5 * sr), int(2.0 * sr)
    t_sbr = np.arange(e_sbr - s_sbr, dtype=np.float64) / float(sr)
    sbr_spikes = 0.035 * np.sin(2.0 * np.pi * 10800.0 * t_sbr) + 0.03 * np.sin(2.0 * np.pi * 13200.0 * t_sbr)
    deg[s_sbr:e_sbr, 0] += sbr_spikes
    deg[s_sbr:e_sbr, 1] += sbr_spikes
    deg[sil_start:sil_end, :] = 0.0
    deg_i16 = np.clip(np.rint(deg * 32768.0), -32768, 32767).astype(np.int16)

    metrics_before = compute_audio_metrics(ref_i16, deg_i16, sample_rate=sr)
    restored_i16, stats = restore_heaac_stereo(deg_i16, sample_rate=sr)
    metrics_after = compute_audio_metrics(ref_i16, restored_i16, sample_rate=sr)

    sil_max_abs = int(np.max(np.abs(restored_i16[sil_start + 2048 : sil_end - 2048, :])))
    print("Stats:", stats)
    print("Metrics before:", metrics_before)
    print("Metrics after :", metrics_after)
    print("Silence inner max_abs (int16):", sil_max_abs)

    assert sil_max_abs == 0
    assert stats["clipped_samples_before"] > 0
    assert stats["clipped_samples_after"] == 0
    assert stats["peak_dbfs_after"] <= -0.499
    assert abs(stats["rms_delta_db"]) <= 0.5
    assert stats["abstained_frames_pct"] > 20.0
    assert metrics_after["lsd_high_db"] < metrics_before["lsd_high_db"]
    assert metrics_after["lsd_full_db"] <= metrics_before["lsd_full_db"] + 0.2

    n_53s = 53 * sr
    bench_x = np.ascontiguousarray(np.broadcast_to(deg_i16[:sr], (53, sr, 2)).reshape(n_53s, 2))
    _, bench_stats = restore_heaac_stereo(bench_x, sample_rate=sr)
    print(f"53s stereo benchmark elapsed_ms: {bench_stats['elapsed_ms']:.2f} ms")
    print("ALL SELF-TESTS PASSED")


if __name__ == "__main__":
    _run_self_test()
