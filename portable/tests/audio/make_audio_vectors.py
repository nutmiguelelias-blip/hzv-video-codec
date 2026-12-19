#!/usr/bin/env python3
"""Generate small, deterministic golden audio vectors using the reference HZA2 + HZ2 implementation.

Uses ONLY CPU (`src/hzv_audio_cli.py` + `build/hzv_native.dll`), zero ffmpeg required,
and keeps total vector directory size strictly <= 1.5 MB.
"""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import math
import pathlib
import struct
import sys
from typing import Any

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import hzv_audio_cli as ref_hza  # noqa: E402

GUID_PCM = bytes([
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
])
GUID_IEEE_FLOAT = bytes([
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
])


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_wav_bytes(
    raw: bytes,
    sample_rate: int,
    channels: int,
    sample_fmt: int,
    channel_mask: int | None = None,
    rf64: bool = False,
) -> bytes:
    bps = ref_hza.HZA_FMT_BPS[sample_fmt]
    bits = bps * 8
    block_align = channels * bps
    byte_rate = sample_rate * block_align
    n_frames = len(raw) // block_align
    ch_mask = (
        ref_hza.DEFAULT_CHANNEL_MASKS.get(channels, (1 << min(channels, 63)) - 1)
        if channel_mask is None
        else channel_mask
    )
    extensible = channels > 2 or (channel_mask is not None and channels > 2)

    if extensible:
        guid = GUID_IEEE_FLOAT if sample_fmt == ref_hza.HZA_FMT_FLOAT32 else GUID_PCM
        fmt_body = struct.pack(
            "<HHIIHHHHI",
            0xFFFE, channels, sample_rate, byte_rate, block_align, bits,
            22, bits, ch_mask & 0xFFFFFFFF,
        ) + guid
    else:
        tag = 3 if sample_fmt == ref_hza.HZA_FMT_FLOAT32 else 1
        fmt_body = struct.pack(
            "<HHIIHH",
            tag, channels, sample_rate, byte_rate, block_align, bits,
        )

    fmt_chunk = b"fmt " + struct.pack("<I", len(fmt_body)) + fmt_body
    pad = b"\x00" if (len(raw) & 1) else b""
    if rf64:
        riff_body = 4 + 36 + len(fmt_chunk) + 8 + len(raw) + len(pad)
        ds64_body = struct.pack("<QQQI", riff_body, len(raw), n_frames, 0)
        ds64_chunk = b"ds64" + struct.pack("<I", len(ds64_body)) + ds64_body
        data_chunk = b"data" + struct.pack("<I", 0xFFFFFFFF) + raw + pad
        return b"RF64" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE" + ds64_chunk + fmt_chunk + data_chunk
    else:
        data_chunk = b"data" + struct.pack("<I", len(raw)) + raw + pad
        riff_body = 4 + len(fmt_chunk) + len(data_chunk)
        return b"RIFF" + struct.pack("<I", riff_body) + b"WAVE" + fmt_chunk + data_chunk


def synth_signal(
    n_frames: int,
    channels: int,
    sample_rate: int,
    seed: int,
) -> np.ndarray:
    """Generate correlated, realistic multi-channel float64 signal in [-0.85, 0.85]."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames, dtype=np.float64) / float(sample_rate)
    base = (
        0.45 * np.sin(2.0 * math.pi * 440.0 * t)
        + 0.22 * np.sin(2.0 * math.pi * 880.0 * t + 0.3)
        + 0.10 * np.cos(2.0 * math.pi * 1320.0 * t + 0.7)
    )
    out = np.zeros((n_frames, channels), dtype=np.float64)
    for c in range(channels):
        if channels in (6, 8) and c == 3:
            # LFE low-frequency channel
            sig = 0.60 * np.sin(2.0 * math.pi * 55.0 * t + 0.1) + 0.002 * rng.standard_normal(n_frames)
        else:
            freq = 440.0 * (1.0 + 0.125 * (c % 4))
            phase = 0.05 * c
            # Keep pairs correlated so adaptive Mid/Side triggers naturally
            shared = base if (c % 2 == 1 and c > 0) else 0.7 * base
            sig = (
                0.75 * shared
                + 0.15 * np.sin(2.0 * math.pi * freq * t + phase)
                + 0.005 * rng.standard_normal(n_frames)
            )
        out[:, c] = np.clip(sig, -0.95, 0.95)
    return out


def to_raw_bytes(sig: np.ndarray, sample_fmt: int) -> bytes:
    flat = sig.reshape(-1)
    if sample_fmt == ref_hza.HZA_FMT_PCM16:
        arr = np.clip(np.rint(flat * 32767.0), -32768, 32767).astype("<i2")
        return arr.tobytes()
    if sample_fmt == ref_hza.HZA_FMT_PCM24:
        v = np.clip(np.rint(flat * 8388607.0), -8388608, 8388607).astype(np.int32)
        u = v.astype(np.uint32)
        out = np.empty((u.size, 3), dtype=np.uint8)
        out[:, 0] = (u & 0xFF).astype(np.uint8)
        out[:, 1] = ((u >> 8) & 0xFF).astype(np.uint8)
        out[:, 2] = ((u >> 16) & 0xFF).astype(np.uint8)
        return out.tobytes()
    if sample_fmt == ref_hza.HZA_FMT_PCM32:
        arr = np.clip(np.rint(flat * 2147483647.0), -2147483648, 2147483647).astype("<i4")
        return arr.tobytes()
    if sample_fmt == ref_hza.HZA_FMT_FLOAT32:
        arr = flat.astype("<f4")
        return arr.tobytes()
    raise ValueError(f"Unsupported fmt {sample_fmt}")


def encode_legacy_hz2(bridge: ref_hza.HzaNativeBridge, pcm16_raw: bytes, channels: int, sample_rate: int) -> bytes:
    lib = bridge.hz2_lib
    assert lib is not None, "hzv_native.dll missing hz2_encode_pcm16_mem"
    lib.hz2_encode_pcm16_mem.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    lib.hz2_encode_pcm16_mem.restype = ctypes.c_int
    n_frames = len(pcm16_raw) // (channels * 2)
    out_ptr = ctypes.POINTER(ctypes.c_uint8)()
    out_len = ctypes.c_size_t(0)
    rc = int(lib.hz2_encode_pcm16_mem(
        pcm16_raw,
        n_frames,
        channels,
        sample_rate,
        ctypes.byref(out_ptr),
        ctypes.byref(out_len),
    ))
    if rc != 0:
        raise RuntimeError(f"hz2_encode_pcm16_mem failed rc={rc}")
    try:
        return ctypes.string_at(out_ptr, int(out_len.value))
    finally:
        if out_ptr:
            lib.hz2_free(out_ptr)


def make_float32_edge_raw(n_frames: int = 512) -> bytes:
    """Stereo float32 containing -0.0, +0.0, +-Inf, NaN with custom payloads, subnormals, tiny normals, and normal audio."""
    u32 = np.zeros((n_frames, 2), dtype="<u4")
    t = np.arange(n_frames, dtype=np.float32) / 48000.0
    l_f = (0.5 * np.sin(2.0 * np.pi * 1000.0 * t)).astype("<f4")
    r_f = (0.45 * np.sin(2.0 * np.pi * 1000.0 * t + 0.1)).astype("<f4")
    u32[:, 0] = l_f.view("<u4")
    u32[:, 1] = r_f.view("<u4")

    edge_patterns = [
        0x00000000,  # +0.0
        0x80000000,  # -0.0
        0x7F800000,  # +Inf
        0xFF800000,  # -Inf
        0x7FC00001,  # qNaN payload 1
        0x7FC12345,  # qNaN payload 2
        0xFFC0BEEF,  # negative qNaN payload
        0x7F800001,  # sNaN payload
        0xFF800001,  # negative sNaN payload
        0x00000001,  # smallest +subnormal
        0x80000001,  # smallest -subnormal
        0x007FFFFF,  # largest +subnormal
        0x807FFFFF,  # largest -subnormal
        0x00800000,  # smallest +normal (d >> 23)
        0x80800000,  # smallest -normal
        0x33800000,  # tiny normal (2^-24)
        0x3F800000,  # +1.0
        0xBF800000,  # -1.0
        0x7F7FFFFF,  # FLT_MAX
        0xFF7FFFFF,  # -FLT_MAX
    ]
    for idx, pat in enumerate(edge_patterns):
        u32[idx * 4, 0] = pat
        u32[idx * 4 + 1, 1] = pat
    return u32.tobytes()


def main() -> int:
    bridge = ref_hza.HzaNativeBridge.get()
    vec_dir = THIS_DIR / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)

    # Clean old generated vectors
    for old in vec_dir.iterdir():
        if old.is_file():
            old.unlink()

    # Core matrix: covers {1,2,6,8} channels x {PCM16,PCM24,PCM32,FLOAT32} x {16k,44.1k,48k,96k}
    # Full 16-case orthogonal Latin-hypercube + all format/channel/SR pairings + special edge vectors
    specs: list[dict[str, Any]] = [
        # 16 combinations covering every (channels, sample_fmt) pair AND all 4 sample rates
        {"name": "m1_pcm16_16k",    "ch": 1, "fmt": ref_hza.HZA_FMT_PCM16,   "sr": 16000, "frames": 1024, "blk": 32768, "seed": 101},
        {"name": "m1_pcm24_44k",    "ch": 1, "fmt": ref_hza.HZA_FMT_PCM24,   "sr": 44100, "frames": 1023, "blk": 32768, "seed": 102},  # odd byte length!
        {"name": "m1_pcm32_48k",    "ch": 1, "fmt": ref_hza.HZA_FMT_PCM32,   "sr": 48000, "frames": 1024, "blk": 32768, "seed": 103},
        {"name": "m1_float32_96k",  "ch": 1, "fmt": ref_hza.HZA_FMT_FLOAT32, "sr": 96000, "frames": 1024, "blk": 32768, "seed": 104},

        {"name": "s2_pcm16_44k",    "ch": 2, "fmt": ref_hza.HZA_FMT_PCM16,   "sr": 44100, "frames": 1536, "blk": 32768, "seed": 201},
        {"name": "s2_pcm24_48k",    "ch": 2, "fmt": ref_hza.HZA_FMT_PCM24,   "sr": 48000, "frames": 1024, "blk": 32768, "seed": 202},
        {"name": "s2_pcm32_96k",    "ch": 2, "fmt": ref_hza.HZA_FMT_PCM32,   "sr": 96000, "frames": 1024, "blk": 32768, "seed": 203},
        {"name": "s2_float32_16k",  "ch": 2, "fmt": ref_hza.HZA_FMT_FLOAT32, "sr": 16000, "frames": 1024, "blk": 32768, "seed": 204},

        {"name": "c51_pcm16_48k",   "ch": 6, "fmt": ref_hza.HZA_FMT_PCM16,   "sr": 48000, "frames": 768,  "blk": 32768, "seed": 301},
        {"name": "c51_pcm24_96k",   "ch": 6, "fmt": ref_hza.HZA_FMT_PCM24,   "sr": 96000, "frames": 512,  "blk": 32768, "seed": 302},
        {"name": "c51_pcm32_16k",   "ch": 6, "fmt": ref_hza.HZA_FMT_PCM32,   "sr": 16000, "frames": 512,  "blk": 32768, "seed": 303},
        {"name": "c51_float32_44k", "ch": 6, "fmt": ref_hza.HZA_FMT_FLOAT32, "sr": 44100, "frames": 512,  "blk": 32768, "seed": 304},

        {"name": "c71_pcm16_96k",   "ch": 8, "fmt": ref_hza.HZA_FMT_PCM16,   "sr": 96000, "frames": 512,  "blk": 32768, "seed": 401},
        {"name": "c71_pcm24_16k",   "ch": 8, "fmt": ref_hza.HZA_FMT_PCM24,   "sr": 16000, "frames": 512,  "blk": 32768, "seed": 402},
        {"name": "c71_pcm32_44k",   "ch": 8, "fmt": ref_hza.HZA_FMT_PCM32,   "sr": 44100, "frames": 512,  "blk": 32768, "seed": 403},
        {"name": "c71_float32_48k", "ch": 8, "fmt": ref_hza.HZA_FMT_FLOAT32, "sr": 48000, "frames": 512,  "blk": 32768, "seed": 404},

        # Special cases: silence, multi-block with seek, float32 IEEE-754 edge cases, RF64 WAV container
        {"name": "silence_s2_pcm16_48k",   "ch": 2, "fmt": ref_hza.HZA_FMT_PCM16,   "sr": 48000, "frames": 2048, "blk": 1024, "special": "silence"},
        {"name": "multiblk_s2_pcm16_48k",  "ch": 2, "fmt": ref_hza.HZA_FMT_PCM16,   "sr": 48000, "frames": 4500, "blk": 1024, "seed": 501, "seek_test": (1500, 1200)},
        {"name": "float32_edges_s2_48k",   "ch": 2, "fmt": ref_hza.HZA_FMT_FLOAT32, "sr": 48000, "frames": 512,  "blk": 256,  "special": "float_edges", "seek_test": (128, 256)},
        {"name": "rf64_s2_pcm24_48k",      "ch": 2, "fmt": ref_hza.HZA_FMT_PCM24,   "sr": 48000, "frames": 512,  "blk": 32768, "seed": 601, "rf64": True},
    ]

    entries: list[dict[str, Any]] = []
    for sp in specs:
        ch = sp["ch"]
        fmt = sp["fmt"]
        sr = sp["sr"]
        nf = sp["frames"]
        blk = sp["blk"]
        bps = ref_hza.HZA_FMT_BPS[fmt]
        fb = ch * bps
        ch_mask = ref_hza.DEFAULT_CHANNEL_MASKS.get(ch, (1 << min(ch, 63)) - 1)

        if sp.get("special") == "silence":
            raw = bytes(nf * fb)
        elif sp.get("special") == "float_edges":
            raw = make_float32_edge_raw(nf)
        else:
            sig = synth_signal(nf, ch, sr, sp["seed"])
            raw = to_raw_bytes(sig, fmt)

        assert len(raw) == nf * fb
        raw_sha = sha256_hex(raw)

        wav_bytes = build_wav_bytes(raw, sr, ch, fmt, channel_mask=ch_mask, rf64=bool(sp.get("rf64", False)))
        hza_bytes, e_stats = ref_hza.encode_stream_to_hza2_bytes(
            raw, sr, ch, sample_fmt=fmt, block_frames=blk, tags={}, channel_mask=ch_mask
        )

        # Verify reference decode matches raw bit-exact
        dec_raw, d_stats = ref_hza.decode_hza2_bytes_to_raw(hza_bytes)
        assert dec_raw == raw, f"Reference roundtrip failed on {sp['name']}"

        wav_rel = f"vectors/{sp['name']}.wav"
        hza_rel = f"vectors/{sp['name']}.hza"
        (THIS_DIR / wav_rel).write_bytes(wav_bytes)
        (THIS_DIR / hza_rel).write_bytes(hza_bytes)

        rec: dict[str, Any] = {
            "name": sp["name"],
            "kind": "hza2",
            "wav_file": wav_rel,
            "hza_file": hza_rel,
            "sample_rate": sr,
            "channels": ch,
            "sample_fmt": fmt,
            "sample_fmt_name": ref_hza.HZA_FMT_NAME[fmt],
            "total_frames": nf,
            "block_frames": blk,
            "channel_mask": ch_mask,
            "is_rf64_wav": bool(sp.get("rf64", False)),
            "raw_bytes": len(raw),
            "raw_sha256": raw_sha,
            "ref_hza_bytes": len(hza_bytes),
            "ref_hza_sha256": sha256_hex(hza_bytes),
        }

        if "seek_test" in sp:
            sf, cf = sp["seek_test"]
            sl = raw[sf * fb : (sf + cf) * fb]
            rec["seek_test"] = {
                "start_frame": sf,
                "count_frames": cf,
                "slice_raw_bytes": len(sl),
                "slice_raw_sha256": sha256_hex(sl),
            }
        entries.append(rec)

    # Legacy HZ2 vectors (mono + stereo) using reference hz2_encode_pcm16_mem / hz2_decode_pcm16_mem
    hz2_specs = [
        {"name": "legacy_hz2_mono_16k",   "ch": 1, "sr": 16000, "frames": 4096, "seed": 701},
        {"name": "legacy_hz2_stereo_44k", "ch": 2, "sr": 44100, "frames": 4096, "seed": 702},
    ]
    for sp in hz2_specs:
        ch = sp["ch"]
        sr = sp["sr"]
        nf = sp["frames"]
        sig = synth_signal(nf, ch, sr, sp["seed"])
        raw = to_raw_bytes(sig, ref_hza.HZA_FMT_PCM16)
        hz2_bytes = encode_legacy_hz2(bridge, raw, ch, sr)

        # Verify reference decode
        dec_raw, d_nf, d_ch, d_sr = bridge.decode_legacy_hz2(hz2_bytes)
        assert dec_raw == raw and d_nf == nf and d_ch == ch and d_sr == sr

        hz2_rel = f"vectors/{sp['name']}.hz2"
        (THIS_DIR / hz2_rel).write_bytes(hz2_bytes)
        entries.append({
            "name": sp["name"],
            "kind": "hz2_legacy",
            "hz2_file": hz2_rel,
            "sample_rate": sr,
            "channels": ch,
            "sample_fmt": ref_hza.HZA_FMT_PCM16,
            "sample_fmt_name": "pcm16",
            "total_frames": nf,
            "raw_bytes": len(raw),
            "raw_sha256": sha256_hex(raw),
            "hz2_bytes": len(hz2_bytes),
            "hz2_sha256": sha256_hex(hz2_bytes),
        })

    total_vec_bytes = sum(p.stat().st_size for p in vec_dir.iterdir() if p.is_file())
    assert total_vec_bytes <= 1500 * 1024, f"Vectors exceed 1.5 MB budget: {total_vec_bytes} bytes"

    manifest = {
        "schema": "libhz-audio-reference-v1",
        "reference_lib": bridge.hza_lib_path,
        "vector_count": len(entries),
        "total_vector_bytes": total_vec_bytes,
        "vectors": entries,
    }
    ref_json_path = THIS_DIR / "REFERENCE-AUDIO.json"
    ref_json_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Generated {len(entries)} golden audio vectors ({total_vec_bytes / 1024.0:.1f} KB) -> {ref_json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
