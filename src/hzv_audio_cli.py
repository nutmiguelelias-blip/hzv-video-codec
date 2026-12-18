#!/usr/bin/env python3
"""HZV v2.0 Universal Audio Codec (.hza / HZA2) CLI & Multi-Track Engine Bridge.

Co-Creator & Orchestrator: Miguel Elias Flores.
License: Apache-2.0.

Provides:
  1. Portable C11 bridge (`HzaNativeBridge`) loading `hza_*_c11` from `hzv_native`
     (.dll/.so/.dylib) with transparent fallback to `hza_test_only`, plus legacy
     `.hz2` decoding via `hz2_decode_pcm16_mem`.
  2. Unlimited 64-bit streaming `.hza` (`HZA2`) container with:
       - 64B header + 4B CRC-32 (`total_frames` uint64_t, no 4 GB RIFF ceiling)
       - Independent `HZAB` blocks (default 32,768 frames, each with CRC-32)
       - 64-bit `HZAI` seek table for instant `--ss` / `--duration` block skipping
       - Optional `HZAM` JSON UTF-8 metadata + ReplayGain/loudness chunk (+ CRC-32)
       - Streaming pipe (`-` stdin/stdout) support
  3. Clean Python API for `hzv_engine.py`:
       - `encode_stream_to_hza2_bytes`
       - `decode_hza2_bytes_to_raw`
       - `extract_all_audio_tracks_hza2`
       - `add_audio_subparser` / `run_audio_cli`
  4. Standalone CLI subcommands:
       - `hzv audio encode`
       - `hzv audio decode`
       - `hzv audio restore`
       - `hzv audio verify`
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import math
import os
import pathlib
import platform
import shutil
import stat
import struct
import subprocess
import sys
import time
from typing import Any, BinaryIO

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(pathlib.Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from hzv_audio_restore import (  # noqa: E402
    UNIVERSAL_PROFILES,
    restore_universal_audio,
)

# ============================================================================
# Constants & Format Metadata
# ============================================================================

HZA_VERSION = "2.0.0"

HZA_FMT_PCM16 = 1
HZA_FMT_PCM24 = 2
HZA_FMT_PCM32 = 3
HZA_FMT_FLOAT32 = 4

HZA_FMT_NAME: dict[int, str] = {
    HZA_FMT_PCM16: "pcm16",
    HZA_FMT_PCM24: "pcm24",
    HZA_FMT_PCM32: "pcm32",
    HZA_FMT_FLOAT32: "float32",
}

HZA_NAME_TO_FMT: dict[str, int] = {
    "pcm16": HZA_FMT_PCM16,
    "s16le": HZA_FMT_PCM16,
    "16": HZA_FMT_PCM16,
    "pcm24": HZA_FMT_PCM24,
    "s24le": HZA_FMT_PCM24,
    "24": HZA_FMT_PCM24,
    "pcm32": HZA_FMT_PCM32,
    "s32le": HZA_FMT_PCM32,
    "32": HZA_FMT_PCM32,
    "float32": HZA_FMT_FLOAT32,
    "f32le": HZA_FMT_FLOAT32,
    "float": HZA_FMT_FLOAT32,
}

HZA_FMT_BPS: dict[int, int] = {
    HZA_FMT_PCM16: 2,
    HZA_FMT_PCM24: 3,
    HZA_FMT_PCM32: 4,
    HZA_FMT_FLOAT32: 4,
}

HZA_FMT_FFMPEG_RAW: dict[int, tuple[str, str]] = {
    HZA_FMT_PCM16: ("s16le", "pcm_s16le"),
    HZA_FMT_PCM24: ("s24le", "pcm_s24le"),
    HZA_FMT_PCM32: ("s32le", "pcm_s32le"),
    HZA_FMT_FLOAT32: ("f32le", "pcm_f32le"),
}

HZA_MAGIC = b"HZA2"
HZA_BLOCK_MAGIC = b"HZAB"
HZA_SEEK_MAGIC = b"HZAI"
HZA_META_MAGIC = b"HZAM"

HZA_FLAG_HAS_SEEK = 1 << 0
HZA_FLAG_HAS_META = 1 << 1
HZA_FLAG_STREAMING = 1 << 2
HZA_UNKNOWN_FRAMES = 0xFFFFFFFFFFFFFFFF

# 64 bytes body + 4 bytes CRC-32 = 68 bytes total
# magic(4) ver(2) sample_fmt(1) flags(1) total_frames(8) sample_rate(4)
# channels(2) res0(2) block_frames(4) res1(4) channel_mask(8)
# seek_offset(8) meta_offset(8) res2(8)
HZA_HDR_STRUCT = struct.Struct("<4sHBBQIHHIIQQQQ")
assert HZA_HDR_STRUCT.size == 64
HZA_HDR_TOTAL_BYTES = 68

# HZAB chunk header: magic(4) comp_len(4) start_frame(8) n_frames(4) = 20 bytes
HZA_BLK_CHUNK_STRUCT = struct.Struct("<4sIQI")
assert HZA_BLK_CHUNK_STRUCT.size == 20

# HZAI seek entry: start_frame(8) file_offset(8) block_frames(4) comp_bytes(4) = 24 bytes
HZA_SEEK_ENTRY_STRUCT = struct.Struct("<QQII")
assert HZA_SEEK_ENTRY_STRUCT.size == 24

DEFAULT_BLOCK_FRAMES = 32768

DEFAULT_CHANNEL_MASKS: dict[int, int] = {
    1: 0x04,      # FC (mono)
    2: 0x03,      # FL | FR (stereo)
    3: 0x0B,      # FL | FR | LFE (2.1)
    4: 0x33,      # quad
    5: 0x37,      # 5.0
    6: 0x3F,      # 5.1 (FL FR FC LFE BL BR)
    8: 0x63F,     # 7.1 (5.1 + SL SR)
}


# ============================================================================
# Portable FFmpeg / FFprobe Auto-Detection
# ============================================================================

def find_ffmpeg_tools() -> tuple[str, str]:
    """Locate ffmpeg and ffprobe portably across Windows, Linux, and macOS."""
    exe_suffix = ".exe" if os.name == "nt" else ""
    ffm_name = f"ffmpeg{exe_suffix}"
    ffp_name = f"ffprobe{exe_suffix}"

    # 1. Explicit env override
    env_dir = os.environ.get("HZV_FFMPEG_DIR")
    if env_dir:
        p_dir = pathlib.Path(env_dir)
        f1, f2 = p_dir / ffm_name, p_dir / ffp_name
        if f1.is_file() and f2.is_file():
            return str(f1), str(f2)

    # 2. PATH lookup
    w_ffm = shutil.which("ffmpeg")
    w_ffp = shutil.which("ffprobe")
    if w_ffm and w_ffp:
        return w_ffm, w_ffp

    # 3. Dynamic platform fallback locations (no hardcoded username!)
    candidates: list[pathlib.Path] = []
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            winget_root = pathlib.Path(local_app) / "Microsoft" / "WinGet" / "Packages"
            if winget_root.is_dir():
                for pkg in sorted(winget_root.glob("Gyan.FFmpeg*"), reverse=True):
                    for bin_dir in sorted(pkg.glob("ffmpeg*/bin"), reverse=True):
                        candidates.append(bin_dir)
        candidates.extend([
            pathlib.Path(r"C:\ffmpeg\bin"),
            pathlib.Path(r"D:\Herramientas\ffmpeg\bin"),
        ])
    else:
        candidates.extend([
            pathlib.Path("/opt/homebrew/bin"),
            pathlib.Path("/usr/local/bin"),
            pathlib.Path("/usr/bin"),
        ])

    for cand in candidates:
        f1, f2 = cand / ffm_name, cand / ffp_name
        if f1.is_file() and f2.is_file():
            return str(f1), str(f2)

    raise FileNotFoundError(
        "No se encontraron ffmpeg/ffprobe. Define HZV_FFMPEG_DIR o agregalos al PATH."
    )


# ============================================================================
# C11 Native Library Bridge (hzv_native -> fallback hza_test_only)
# ============================================================================

class HzaNativeBridge:
    """C11 bridge for HZA2 universal audio blocks + legacy HZ2 decoding."""

    _instance: HzaNativeBridge | None = None

    def __init__(self) -> None:
        build_dir = ROOT / "build"
        sys_name = platform.system().lower()
        if sys_name == "windows":
            primary_names = ["hzv_native.dll"]
            fallback_names = ["hza_test_only.dll"]
        elif sys_name == "darwin":
            primary_names = ["libhzv_native.dylib", "hzv_native.dylib"]
            fallback_names = ["libhza_test_only.dylib", "hza_test_only.dylib"]
        else:
            primary_names = ["libhzv_native.so", "hzv_native.so"]
            fallback_names = ["libhza_test_only.so", "hza_test_only.so"]

        self.native_lib: ctypes.CDLL | None = None
        self.hza_lib: ctypes.CDLL | None = None
        self.hza_lib_path: str = ""
        self.hz2_lib: ctypes.CDLL | None = None

        for name in primary_names:
            p = build_dir / name
            if p.is_file():
                try:
                    lib = ctypes.CDLL(str(p))
                    self.native_lib = lib
                    if hasattr(lib, "hz2_decode_pcm16_mem") and hasattr(lib, "hz2_free"):
                        self.hz2_lib = lib
                    if hasattr(lib, "hza_encode_block_c11") and hasattr(lib, "hza_decode_block_c11"):
                        self.hza_lib = lib
                        self.hza_lib_path = str(p)
                        break
                except OSError:
                    pass

        if self.hza_lib is None:
            for name in fallback_names:
                p = build_dir / name
                if p.is_file():
                    lib = ctypes.CDLL(str(p))
                    if hasattr(lib, "hza_encode_block_c11") and hasattr(lib, "hza_decode_block_c11"):
                        self.hza_lib = lib
                        self.hza_lib_path = str(p)
                        break

        if self.hza_lib is None:
            raise RuntimeError(
                f"No se encontro biblioteca nativa HZA2 en {build_dir}. "
                "Compila scripts/build_native.bat o build_native.sh."
            )

        self._bind_hza(self.hza_lib)
        if self.hz2_lib is not None:
            self._bind_hz2(self.hz2_lib)

    @classmethod
    def get(cls) -> HzaNativeBridge:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _bind_hza(self, lib: ctypes.CDLL) -> None:
        lib.hza_crc32_c11.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.hza_crc32_c11.restype = ctypes.c_uint32

        lib.hza_bytes_per_sample.argtypes = [ctypes.c_uint8]
        lib.hza_bytes_per_sample.restype = ctypes.c_size_t

        lib.hza_max_block_compressed_size.argtypes = [
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint8,
        ]
        lib.hza_max_block_compressed_size.restype = ctypes.c_size_t

        lib.hza_encode_block_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint16,
            ctypes.c_uint8,
            ctypes.c_uint32,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.hza_encode_block_c11.restype = ctypes.c_int

        lib.hza_decode_block_c11.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.hza_decode_block_c11.restype = ctypes.c_int

    def _bind_hz2(self, lib: ctypes.CDLL) -> None:
        lib.hz2_decode_pcm16_mem.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int16)),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.hz2_decode_pcm16_mem.restype = ctypes.c_int
        lib.hz2_free.argtypes = [ctypes.c_void_p]
        lib.hz2_free.restype = None

    def crc32(self, data: bytes | bytearray | memoryview) -> int:
        assert self.hza_lib is not None
        if len(data) == 0:
            return int(self.hza_lib.hza_crc32_c11(None, 0))
        buf = (ctypes.c_uint8 * len(data)).from_buffer_copy(data) if not isinstance(data, bytes) else data
        return int(self.hza_lib.hza_crc32_c11(buf, len(data)))

    def encode_block(
        self,
        raw_bytes: bytes | bytearray | memoryview,
        n_frames: int,
        channels: int,
        sample_fmt: int,
        sample_rate: int,
    ) -> bytes:
        assert self.hza_lib is not None
        cap = int(self.hza_lib.hza_max_block_compressed_size(n_frames, channels, sample_fmt))
        if cap <= 0:
            raise ValueError(f"Parametros invalidos: frames={n_frames}, ch={channels}, fmt={sample_fmt}")
        out_buf = (ctypes.c_uint8 * cap)()
        out_len = ctypes.c_size_t(0)
        src = raw_bytes if isinstance(raw_bytes, bytes) else bytes(raw_bytes)
        rc = int(
            self.hza_lib.hza_encode_block_c11(
                src if len(src) > 0 else None,
                n_frames,
                channels,
                sample_fmt,
                sample_rate,
                out_buf,
                cap,
                ctypes.byref(out_len),
            )
        )
        if rc != 0:
            raise RuntimeError(f"hza_encode_block_c11 fallo con rc={rc}")
        return bytes(memoryview(out_buf)[: out_len.value])

    def decode_block(
        self,
        comp_bytes: bytes,
        expected_frames: int | None = None,
        expected_channels: int | None = None,
        expected_fmt: int | None = None,
    ) -> tuple[bytes, int, int, int]:
        assert self.hza_lib is not None
        if len(comp_bytes) < 16:
            raise ValueError("Bloque HZA truncado (<16 B)")
        fmt_h = comp_bytes[4]
        ch_h = struct.unpack_from("<H", comp_bytes, 6)[0]
        nf_h = struct.unpack_from("<I", comp_bytes, 8)[0]
        bps = HZA_FMT_BPS.get(fmt_h, 0)
        if bps == 0 or ch_h == 0 or ch_h > 64:
            raise ValueError(f"Cabecera de bloque HZA corrupta: fmt={fmt_h}, ch={ch_h}")
        if expected_frames is not None and nf_h != expected_frames:
            raise ValueError(f"Mismatch de frames en bloque HZA: {nf_h} != {expected_frames}")
        if expected_channels is not None and ch_h != expected_channels:
            raise ValueError(f"Mismatch de canales en bloque HZA: {ch_h} != {expected_channels}")
        if expected_fmt is not None and fmt_h != expected_fmt:
            raise ValueError(f"Mismatch de formato en bloque HZA: {fmt_h} != {expected_fmt}")

        raw_cap = max(1, nf_h * ch_h * bps)
        out_buf = (ctypes.c_uint8 * raw_cap)()
        out_frames = ctypes.c_uint32(0)
        out_ch = ctypes.c_uint16(0)
        out_fmt = ctypes.c_uint8(0)
        out_len = ctypes.c_size_t(0)
        rc = int(
            self.hza_lib.hza_decode_block_c11(
                comp_bytes,
                len(comp_bytes),
                ctypes.byref(out_frames),
                ctypes.byref(out_ch),
                ctypes.byref(out_fmt),
                out_buf,
                raw_cap,
                ctypes.byref(out_len),
            )
        )
        if rc != 0:
            raise ValueError(f"hza_decode_block_c11 fallo con rc={rc}")
        return (
            bytes(memoryview(out_buf)[: out_len.value]),
            int(out_frames.value),
            int(out_ch.value),
            int(out_fmt.value),
        )

    def decode_legacy_hz2(self, hz_bytes: bytes) -> tuple[bytes, int, int, int]:
        """Decode legacy HZ1/HZ2 stream via hz2_decode_pcm16_mem (strict CRC-32)."""
        if self.hz2_lib is None:
            raise RuntimeError("Biblioteca nativa sin simbolo legacy hz2_decode_pcm16_mem")
        out_pcm = ctypes.POINTER(ctypes.c_int16)()
        out_frames = ctypes.c_size_t(0)
        out_ch = ctypes.c_int(0)
        out_rate = ctypes.c_uint32(0)
        rc = int(
            self.hz2_lib.hz2_decode_pcm16_mem(
                hz_bytes,
                len(hz_bytes),
                ctypes.byref(out_pcm),
                ctypes.byref(out_frames),
                ctypes.byref(out_ch),
                ctypes.byref(out_rate),
            )
        )
        if rc != 0:
            raise ValueError(f"hz2_decode_pcm16_mem rechazo flujo HZ2 (rc={rc})")
        try:
            n_bytes = int(out_frames.value) * int(out_ch.value) * 2
            raw = ctypes.string_at(out_pcm, n_bytes) if n_bytes > 0 else b""
            return raw, int(out_frames.value), int(out_ch.value), int(out_rate.value)
        finally:
            if out_pcm:
                self.hz2_lib.hz2_free(out_pcm)


# ============================================================================
# Streaming Loudness & ReplayGain Accumulator
# ============================================================================

class _LoudnessTracker:
    """Incrementally measures integrated RMS, true peak (dBFS), and ReplayGain."""

    def __init__(self, channels: int, sample_fmt: int) -> None:
        self.channels = channels
        self.sample_fmt = sample_fmt
        self.sum_sq: float = 0.0
        self.n_samples_total: int = 0
        self.peak_abs: float = 0.0

    def update(self, raw_chunk: bytes) -> None:
        if not raw_chunk:
            return
        if self.sample_fmt == HZA_FMT_PCM16:
            arr = np.frombuffer(raw_chunk, dtype="<i2").astype(np.float64) / 32768.0
        elif self.sample_fmt == HZA_FMT_PCM24:
            u8 = np.frombuffer(raw_chunk, dtype=np.uint8).reshape(-1, 3)
            v = (
                u8[:, 0].astype(np.int32)
                | (u8[:, 1].astype(np.int32) << 8)
                | (u8[:, 2].astype(np.int32) << 16)
            )
            v = np.where((v & 0x800000) != 0, v | ~0xFFFFFF, v)
            arr = v.astype(np.float64) / 8388608.0
        elif self.sample_fmt == HZA_FMT_PCM32:
            arr = np.frombuffer(raw_chunk, dtype="<i4").astype(np.float64) / 2147483648.0
        else:
            arr = np.frombuffer(raw_chunk, dtype="<f4").astype(np.float64)
            if not np.all(np.isfinite(arr)):
                arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        self.sum_sq += float(np.dot(arr, arr))
        self.n_samples_total += int(arr.size)
        p = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
        if p > self.peak_abs:
            self.peak_abs = p

    def finalize(self) -> dict[str, float]:
        if self.n_samples_total == 0:
            return {
                "integrated_rms_dbfs": -120.0,
                "true_peak_dbfs": -120.0,
                "replaygain_track_gain_db": 0.0,
            }
        rms = math.sqrt(self.sum_sq / float(self.n_samples_total))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))
        peak_db = 20.0 * math.log10(max(self.peak_abs, 1e-6))
        # ReplayGain reference level (-18.0 dBFS RMS ~= -18 LUFS / 89 dB SPL)
        rg_gain = -18.0 - rms_db if rms > 1e-6 else 0.0
        return {
            "integrated_rms_dbfs": round(rms_db, 4),
            "true_peak_dbfs": round(peak_db, 4),
            "replaygain_track_gain_db": round(rg_gain, 4),
        }


# ============================================================================
# HZA2 Container Reader / Writer (64-bit, Streaming, Seekable, CRC-32)
# ============================================================================

def _read_exact(stream: BinaryIO, n: int) -> bytes:
    """Read up to n bytes reliably even across short pipe reads."""
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        part = stream.read(remaining)
        if not part:
            break
        chunks.append(part)
        remaining -= len(part)
    return b"".join(chunks)


def _pack_hza2_header(
    bridge: HzaNativeBridge,
    *,
    sample_fmt: int,
    flags: int,
    total_frames: int,
    sample_rate: int,
    channels: int,
    block_frames: int,
    channel_mask: int,
    seek_offset: int,
    meta_offset: int,
) -> bytes:
    body = HZA_HDR_STRUCT.pack(
        HZA_MAGIC,
        2,
        sample_fmt,
        flags,
        total_frames,
        sample_rate,
        channels,
        0,
        block_frames,
        0,
        channel_mask,
        seek_offset,
        meta_offset,
        0,
    )
    crc = bridge.crc32(body)
    return body + struct.pack("<I", crc)


def _unpack_hza2_header(bridge: HzaNativeBridge, hdr_bytes: bytes) -> dict[str, Any]:
    if len(hdr_bytes) != HZA_HDR_TOTAL_BYTES:
        raise ValueError(f"Cabecera HZA2 incompleta ({len(hdr_bytes)} != {HZA_HDR_TOTAL_BYTES})")
    body = hdr_bytes[:64]
    crc_stored = struct.unpack_from("<I", hdr_bytes, 64)[0]
    crc_calc = bridge.crc32(body)
    if crc_stored != crc_calc:
        raise ValueError(
            f"CRC-32 invalido en cabecera HZA2 (stored=0x{crc_stored:08X} != calc=0x{crc_calc:08X})"
        )
    (
        magic,
        ver,
        sample_fmt,
        flags,
        total_frames,
        sample_rate,
        channels,
        _res0,
        block_frames,
        _res1,
        channel_mask,
        seek_offset,
        meta_offset,
        _res2,
    ) = HZA_HDR_STRUCT.unpack(body)
    if magic != HZA_MAGIC or ver != 2:
        raise ValueError(f"Magic/version HZA2 invalido: {magic!r} v{ver}")
    if sample_fmt not in HZA_FMT_BPS or channels < 1 or channels > 64 or sample_rate == 0:
        raise ValueError(f"Parametros de cabecera HZA2 invalidos: fmt={sample_fmt}, ch={channels}, sr={sample_rate}")
    return {
        "version": ver,
        "sample_fmt": sample_fmt,
        "sample_fmt_name": HZA_FMT_NAME[sample_fmt],
        "flags": flags,
        "total_frames": total_frames,
        "sample_rate": sample_rate,
        "channels": channels,
        "block_frames": block_frames,
        "channel_mask": channel_mask,
        "seek_offset": seek_offset,
        "meta_offset": meta_offset,
    }


def _is_really_seekable(stream: BinaryIO) -> bool:
    """Return True only for genuine seekable buffers or regular files (not Windows pipes!)."""
    if stream is sys.stdout.buffer or stream is sys.stdin.buffer:
        return False
    if isinstance(stream, io.BytesIO):
        return True
    try:
        if not stream.seekable():
            return False
        if hasattr(stream, "fileno"):
            fd = stream.fileno()
            return stat.S_ISREG(os.fstat(fd).st_mode)
        return True
    except Exception:
        return False


def encode_raw_stream_to_hza2(
    raw_in: BinaryIO,
    hza_out: BinaryIO,
    *,
    sample_rate: int,
    channels: int,
    sample_fmt: int = HZA_FMT_PCM16,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    tags: dict[str, Any] | None = None,
    channel_mask: int | None = None,
    source_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Stream raw interleaved PCM/float32 bytes into an HZA2 container.

    Works on BOTH seekable files (patches final total_frames, seek_offset, meta_offset)
    and non-seekable pipes (`stdout` `-`).
    """
    bridge = HzaNativeBridge.get()
    if sample_fmt not in HZA_FMT_BPS:
        raise ValueError(f"Formato HZA no soportado: {sample_fmt}")
    if channels < 1 or channels > 64:
        raise ValueError(f"Numero de canales invalido (1..64): {channels}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate invalido: {sample_rate}")
    if block_frames < 1:
        raise ValueError(f"block_frames invalido: {block_frames}")

    bps = HZA_FMT_BPS[sample_fmt]
    frame_bytes = channels * bps
    ch_mask = DEFAULT_CHANNEL_MASKS.get(channels, (1 << min(channels, 63)) - 1) if channel_mask is None else channel_mask

    seekable = _is_really_seekable(hza_out)
    start_pos = hza_out.tell() if seekable else 0

    t0 = time.perf_counter()
    init_flags = HZA_FLAG_HAS_META | (HZA_FLAG_HAS_SEEK if seekable else HZA_FLAG_STREAMING)
    hdr0 = _pack_hza2_header(
        bridge,
        sample_fmt=sample_fmt,
        flags=init_flags,
        total_frames=HZA_UNKNOWN_FRAMES,
        sample_rate=sample_rate,
        channels=channels,
        block_frames=block_frames,
        channel_mask=ch_mask,
        seek_offset=0,
        meta_offset=0,
    )
    hza_out.write(hdr0)
    cur_offset = HZA_HDR_TOTAL_BYTES

    loudness = _LoudnessTracker(channels, sample_fmt)
    raw_sha = hashlib.sha256()
    seek_entries: list[tuple[int, int, int, int]] = []
    total_frames = 0
    total_raw_bytes = 0
    total_comp_payload = 0

    chunk_target = block_frames * frame_bytes
    while True:
        chunk = _read_exact(raw_in, chunk_target)
        if not chunk:
            break
        rem = len(chunk) % frame_bytes
        if rem != 0:
            chunk = chunk[: len(chunk) - rem]
            if not chunk:
                break
        n_frames = len(chunk) // frame_bytes
        raw_sha.update(chunk)
        loudness.update(chunk)

        payload = bridge.encode_block(chunk, n_frames, channels, sample_fmt, sample_rate)
        blk_hdr = HZA_BLK_CHUNK_STRUCT.pack(HZA_BLOCK_MAGIC, len(payload), total_frames, n_frames)
        blk_body = blk_hdr + payload
        blk_crc = bridge.crc32(blk_body)
        blk_full = blk_body + struct.pack("<I", blk_crc)

        seek_entries.append((total_frames, cur_offset, n_frames, len(payload)))
        hza_out.write(blk_full)
        cur_offset += len(blk_full)
        total_frames += n_frames
        total_raw_bytes += len(chunk)
        total_comp_payload += len(payload)

    # Emit HZAM metadata + ReplayGain/loudness chunk (+ CRC-32)
    loud_dict = loudness.finalize()
    meta_obj: dict[str, Any] = {
        "codec": "HZA2",
        "version": HZA_VERSION,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_fmt": HZA_FMT_NAME[sample_fmt],
        "total_frames": total_frames,
        "duration_s": round(total_frames / float(sample_rate), 6),
        "tags": dict(tags or {}),
        "loudness": loud_dict,
    }
    if source_info:
        meta_obj["source_info"] = source_info

    meta_json = json.dumps(meta_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    meta_offset = cur_offset
    meta_body = struct.pack("<4sI", HZA_META_MAGIC, len(meta_json)) + meta_json
    meta_crc = bridge.crc32(meta_body)
    meta_chunk = meta_body + struct.pack("<I", meta_crc)
    hza_out.write(meta_chunk)
    cur_offset += len(meta_chunk)

    # Emit HZAI seek table chunk (+ CRC-32)
    seek_offset = cur_offset
    seek_parts = [struct.pack("<4sI", HZA_SEEK_MAGIC, len(seek_entries))]
    for sf, foff, nf, clen in seek_entries:
        seek_parts.append(HZA_SEEK_ENTRY_STRUCT.pack(sf, foff, nf, clen))
    seek_body = b"".join(seek_parts)
    seek_crc = bridge.crc32(seek_body)
    seek_chunk = seek_body + struct.pack("<I", seek_crc)
    hza_out.write(seek_chunk)
    cur_offset += len(seek_chunk)

    if seekable:
        end_pos = hza_out.tell()
        final_flags = HZA_FLAG_HAS_SEEK | HZA_FLAG_HAS_META
        hdr_final = _pack_hza2_header(
            bridge,
            sample_fmt=sample_fmt,
            flags=final_flags,
            total_frames=total_frames,
            sample_rate=sample_rate,
            channels=channels,
            block_frames=block_frames,
            channel_mask=ch_mask,
            seek_offset=seek_offset,
            meta_offset=meta_offset,
        )
        hza_out.seek(start_pos)
        hza_out.write(hdr_final)
        hza_out.seek(end_pos)

    elapsed = max(time.perf_counter() - t0, 1e-9)
    return {
        "codec": "HZA2",
        "native_lib": bridge.hza_lib_path,
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_fmt": sample_fmt,
        "sample_fmt_name": HZA_FMT_NAME[sample_fmt],
        "total_frames": total_frames,
        "duration_s": round(total_frames / float(sample_rate), 6),
        "blocks": len(seek_entries),
        "raw_bytes": total_raw_bytes,
        "compressed_bytes": cur_offset,
        "payload_bytes": total_comp_payload,
        "compression_ratio": round(total_raw_bytes / max(1, cur_offset), 4),
        "encode_mb_s": round((total_raw_bytes / 1e6) / elapsed, 2),
        "elapsed_s": round(elapsed, 4),
        "raw_sha256": raw_sha.hexdigest(),
        "loudness": loud_dict,
        "tags": dict(tags or {}),
    }


def _read_and_verify_seek_table(bridge: HzaNativeBridge, stream: BinaryIO, seek_offset: int) -> list[tuple[int, int, int, int]]:
    stream.seek(seek_offset)
    hdr = _read_exact(stream, 8)
    if len(hdr) != 8:
        raise ValueError("Chunk HZAI truncado")
    magic, n_entries = struct.unpack("<4sI", hdr)
    if magic != HZA_SEEK_MAGIC:
        raise ValueError(f"Magic HZAI invalido: {magic!r}")
    body_bytes = _read_exact(stream, n_entries * HZA_SEEK_ENTRY_STRUCT.size)
    crc_bytes = _read_exact(stream, 4)
    if len(body_bytes) != n_entries * HZA_SEEK_ENTRY_STRUCT.size or len(crc_bytes) != 4:
        raise ValueError("Tabla de salto HZAI truncada")
    crc_stored = struct.unpack("<I", crc_bytes)[0]
    crc_calc = bridge.crc32(hdr + body_bytes)
    if crc_stored != crc_calc:
        raise ValueError(f"CRC-32 invalido en HZAI (0x{crc_stored:08X} != 0x{crc_calc:08X})")
    entries: list[tuple[int, int, int, int]] = []
    for i in range(n_entries):
        entries.append(HZA_SEEK_ENTRY_STRUCT.unpack_from(body_bytes, i * HZA_SEEK_ENTRY_STRUCT.size))
    return entries


def _read_and_verify_meta_chunk(bridge: HzaNativeBridge, stream: BinaryIO, meta_offset: int) -> dict[str, Any]:
    stream.seek(meta_offset)
    hdr = _read_exact(stream, 8)
    if len(hdr) != 8:
        raise ValueError("Chunk HZAM truncado")
    magic, jlen = struct.unpack("<4sI", hdr)
    if magic != HZA_META_MAGIC:
        raise ValueError(f"Magic HZAM invalido: {magic!r}")
    jbytes = _read_exact(stream, jlen)
    crc_bytes = _read_exact(stream, 4)
    if len(jbytes) != jlen or len(crc_bytes) != 4:
        raise ValueError("Payload HZAM truncado")
    crc_stored = struct.unpack("<I", crc_bytes)[0]
    crc_calc = bridge.crc32(hdr + jbytes)
    if crc_stored != crc_calc:
        raise ValueError(f"CRC-32 invalido en HZAM (0x{crc_stored:08X} != 0x{crc_calc:08X})")
    return json.loads(jbytes.decode("utf-8"))


def decode_hza2_stream_to_raw(
    hza_in: BinaryIO,
    raw_out: BinaryIO | None,
    *,
    ss: float = 0.0,
    duration: float | None = None,
    verify_all_chunks: bool = False,
) -> dict[str, Any]:
    """Decode an HZA2 (or legacy HZ1/HZ2) stream to raw interleaved bytes.

    Uses 64-bit `HZAI` seeking on seekable streams when `ss > 0` or `duration` is set,
    skipping blocks outside `[ss, ss + duration)` without reading or decoding them!
    """
    bridge = HzaNativeBridge.get()
    t0 = time.perf_counter()

    # Peek magic to detect legacy HZ1/HZ2 vs HZA2
    prefix = _read_exact(hza_in, 4)
    if len(prefix) < 3:
        raise ValueError("Archivo de audio vacio o truncado")
    if prefix[:3] in (b"HZ2", b"HZ1"):
        rest = hza_in.read()
        hz_bytes = prefix + rest
        raw_all, n_frames, channels, sr = bridge.decode_legacy_hz2(hz_bytes)
        frame_bytes = channels * 2
        start_f = max(0, int(round(ss * sr)))
        end_f = n_frames if duration is None else min(n_frames, start_f + max(0, int(round(duration * sr))))
        sliced = raw_all[start_f * frame_bytes : end_f * frame_bytes]
        if raw_out is not None:
            raw_out.write(sliced)
        elapsed = max(time.perf_counter() - t0, 1e-9)
        return {
            "codec": "HZ2_LEGACY",
            "sample_rate": sr,
            "channels": channels,
            "sample_fmt": HZA_FMT_PCM16,
            "sample_fmt_name": "pcm16",
            "total_frames_header": n_frames,
            "decoded_frames": max(0, end_f - start_f),
            "decoded_bytes": len(sliced),
            "blocks_decoded": 1,
            "blocks_skipped": 0,
            "raw_sha256": hashlib.sha256(sliced).hexdigest(),
            "decode_mb_s": round((len(sliced) / 1e6) / elapsed, 2),
            "elapsed_s": round(elapsed, 4),
            "metadata": {},
        }

    hdr_rest = _read_exact(hza_in, HZA_HDR_TOTAL_BYTES - 4)
    hdr = _unpack_hza2_header(bridge, prefix + hdr_rest)
    sr = hdr["sample_rate"]
    channels = hdr["channels"]
    sample_fmt = hdr["sample_fmt"]
    bps = HZA_FMT_BPS[sample_fmt]
    frame_bytes = channels * bps

    seekable = _is_really_seekable(hza_in)

    start_frame = max(0, int(round(ss * sr))) if ss > 0.0 else 0
    end_frame = (
        start_frame + max(0, int(round(duration * sr)))
        if duration is not None
        else None
    )

    meta_dict: dict[str, Any] = {}
    dec_sha = hashlib.sha256()
    decoded_frames = 0
    decoded_bytes = 0
    blocks_decoded = 0
    blocks_skipped = 0

    use_seek_table = (
        seekable
        and hdr["seek_offset"] > 0
        and (start_frame > 0 or end_frame is not None)
        and not verify_all_chunks
    )

    if use_seek_table:
        if hdr["meta_offset"] > 0:
            meta_dict = _read_and_verify_meta_chunk(bridge, hza_in, hdr["meta_offset"])
        entries = _read_and_verify_seek_table(bridge, hza_in, hdr["seek_offset"])

        for sf, foff, nf, comp_len_idx in entries:
            blk_end = sf + nf
            if blk_end <= start_frame:
                blocks_skipped += 1
                continue
            if end_frame is not None and sf >= end_frame:
                blocks_skipped += 1
                continue

            hza_in.seek(foff)
            blk_hdr = _read_exact(hza_in, HZA_BLK_CHUNK_STRUCT.size)
            if len(blk_hdr) != HZA_BLK_CHUNK_STRUCT.size:
                raise ValueError("Cabecera HZAB truncada durante seek")
            b_magic, comp_len, b_sf, b_nf = HZA_BLK_CHUNK_STRUCT.unpack(blk_hdr)
            if b_magic != HZA_BLOCK_MAGIC or b_sf != sf or b_nf != nf or comp_len != comp_len_idx:
                raise ValueError("Inconsistencia entre indice HZAI y bloque HZAB")
            payload = _read_exact(hza_in, comp_len)
            crc_bytes = _read_exact(hza_in, 4)
            if len(payload) != comp_len or len(crc_bytes) != 4:
                raise ValueError("Bloque HZAB truncado")
            crc_stored = struct.unpack("<I", crc_bytes)[0]
            crc_calc = bridge.crc32(blk_hdr + payload)
            if crc_stored != crc_calc:
                raise ValueError(f"CRC-32 invalido en bloque HZAB frame={sf}")

            raw_blk, d_nf, d_ch, d_fmt = bridge.decode_block(payload, b_nf, channels, sample_fmt)
            blocks_decoded += 1

            lo = max(0, start_frame - sf)
            hi = min(d_nf, end_frame - sf) if end_frame is not None else d_nf
            if hi > lo:
                sliced = raw_blk[lo * frame_bytes : hi * frame_bytes]
                dec_sha.update(sliced)
                if raw_out is not None:
                    raw_out.write(sliced)
                decoded_frames += (hi - lo)
                decoded_bytes += len(sliced)
    else:
        # Sequential streaming decode (works on stdin pipe and full verify)
        while True:
            ch_magic = _read_exact(hza_in, 4)
            if not ch_magic:
                break
            if len(ch_magic) != 4:
                raise ValueError("Flujo HZA2 truncado en limite de chunk")

            if ch_magic == HZA_BLOCK_MAGIC:
                rest_hdr = _read_exact(hza_in, HZA_BLK_CHUNK_STRUCT.size - 4)
                if len(rest_hdr) != HZA_BLK_CHUNK_STRUCT.size - 4:
                    raise ValueError("Cabecera HZAB truncada")
                blk_hdr = ch_magic + rest_hdr
                _, comp_len, sf, nf = HZA_BLK_CHUNK_STRUCT.unpack(blk_hdr)
                payload = _read_exact(hza_in, comp_len)
                crc_bytes = _read_exact(hza_in, 4)
                if len(payload) != comp_len or len(crc_bytes) != 4:
                    raise ValueError("Bloque HZAB truncado")
                crc_stored = struct.unpack("<I", crc_bytes)[0]
                crc_calc = bridge.crc32(blk_hdr + payload)
                if crc_stored != crc_calc:
                    raise ValueError(
                        f"CRC-32 invalido en bloque HZAB frame={sf} (0x{crc_stored:08X} != 0x{crc_calc:08X})"
                    )

                blk_end = sf + nf
                if not verify_all_chunks and (blk_end <= start_frame or (end_frame is not None and sf >= end_frame)):
                    blocks_skipped += 1
                    continue

                raw_blk, d_nf, _, _ = bridge.decode_block(payload, nf, channels, sample_fmt)
                blocks_decoded += 1

                lo = max(0, start_frame - sf)
                hi = min(d_nf, end_frame - sf) if end_frame is not None else d_nf
                if hi > lo:
                    sliced = raw_blk[lo * frame_bytes : hi * frame_bytes]
                    dec_sha.update(sliced)
                    if raw_out is not None:
                        raw_out.write(sliced)
                    decoded_frames += (hi - lo)
                    decoded_bytes += len(sliced)

            elif ch_magic == HZA_META_MAGIC:
                sz_b = _read_exact(hza_in, 4)
                if len(sz_b) != 4:
                    raise ValueError("Cabecera HZAM truncada")
                jlen = struct.unpack("<I", sz_b)[0]
                jbytes = _read_exact(hza_in, jlen)
                crc_bytes = _read_exact(hza_in, 4)
                if len(jbytes) != jlen or len(crc_bytes) != 4:
                    raise ValueError("Payload HZAM truncado")
                crc_stored = struct.unpack("<I", crc_bytes)[0]
                crc_calc = bridge.crc32(ch_magic + sz_b + jbytes)
                if crc_stored != crc_calc:
                    raise ValueError("CRC-32 invalido en chunk HZAM")
                meta_dict = json.loads(jbytes.decode("utf-8"))

            elif ch_magic == HZA_SEEK_MAGIC:
                cnt_b = _read_exact(hza_in, 4)
                if len(cnt_b) != 4:
                    raise ValueError("Cabecera HZAI truncada")
                n_ent = struct.unpack("<I", cnt_b)[0]
                ent_bytes = _read_exact(hza_in, n_ent * HZA_SEEK_ENTRY_STRUCT.size)
                crc_bytes = _read_exact(hza_in, 4)
                if len(ent_bytes) != n_ent * HZA_SEEK_ENTRY_STRUCT.size or len(crc_bytes) != 4:
                    raise ValueError("Tabla HZAI truncada")
                crc_stored = struct.unpack("<I", crc_bytes)[0]
                crc_calc = bridge.crc32(ch_magic + cnt_b + ent_bytes)
                if crc_stored != crc_calc:
                    raise ValueError("CRC-32 invalido en chunk HZAI")
            else:
                raise ValueError(f"Chunk desconocido en flujo HZA2: {ch_magic!r}")

    elapsed = max(time.perf_counter() - t0, 1e-9)
    return {
        "codec": "HZA2",
        "native_lib": bridge.hza_lib_path,
        "sample_rate": sr,
        "channels": channels,
        "sample_fmt": sample_fmt,
        "sample_fmt_name": HZA_FMT_NAME[sample_fmt],
        "total_frames_header": hdr["total_frames"],
        "decoded_frames": decoded_frames,
        "decoded_bytes": decoded_bytes,
        "blocks_decoded": blocks_decoded,
        "blocks_skipped": blocks_skipped,
        "seek_used": use_seek_table,
        "raw_sha256": dec_sha.hexdigest(),
        "decode_mb_s": round((decoded_bytes / 1e6) / elapsed, 2),
        "elapsed_s": round(elapsed, 4),
        "metadata": meta_dict,
    }


# ============================================================================
# Clean Python Engine Bridge API (for v20-video-neon / hzv_engine.py)
# ============================================================================

def encode_stream_to_hza2_bytes(
    raw_source: bytes | bytearray | memoryview | np.ndarray | BinaryIO,
    sample_rate: int,
    channels: int,
    sample_fmt: int | str = HZA_FMT_PCM16,
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    tags: dict[str, Any] | None = None,
    channel_mask: int | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Encode raw PCM/float32 bytes, numpy array, or binary stream to HZA2 bytes."""
    fmt_id = HZA_NAME_TO_FMT[sample_fmt.lower()] if isinstance(sample_fmt, str) else int(sample_fmt)
    if isinstance(raw_source, np.ndarray):
        if raw_source.dtype == np.int16:
            fmt_id = HZA_FMT_PCM16
            in_stream: BinaryIO = io.BytesIO(np.ascontiguousarray(raw_source, dtype="<i2").tobytes())
        elif raw_source.dtype == np.int32:
            fmt_id = HZA_FMT_PCM32
            in_stream = io.BytesIO(np.ascontiguousarray(raw_source, dtype="<i4").tobytes())
        elif raw_source.dtype == np.float32:
            fmt_id = HZA_FMT_FLOAT32
            in_stream = io.BytesIO(np.ascontiguousarray(raw_source, dtype="<f4").tobytes())
        else:
            raise ValueError(f"dtype numpy no soportado: {raw_source.dtype}")
    elif isinstance(raw_source, (bytes, bytearray, memoryview)):
        in_stream = io.BytesIO(bytes(raw_source))
    else:
        in_stream = raw_source

    out_buf = io.BytesIO()
    stats = encode_raw_stream_to_hza2(
        in_stream,
        out_buf,
        sample_rate=sample_rate,
        channels=channels,
        sample_fmt=fmt_id,
        block_frames=block_frames,
        tags=tags,
        channel_mask=channel_mask,
    )
    return out_buf.getvalue(), stats


def decode_hza2_bytes_to_raw(
    hza_bytes: bytes,
    ss: float = 0.0,
    duration: float | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Decode HZA2 (or legacy HZ2) bytes in memory to raw interleaved PCM/float32 bytes."""
    in_buf = io.BytesIO(hza_bytes)
    out_buf = io.BytesIO()
    stats = decode_hza2_stream_to_raw(in_buf, out_buf, ss=ss, duration=duration)
    return out_buf.getvalue(), stats


def _detect_hza_fmt_from_ffprobe_stream(stream_info: dict[str, Any]) -> int:
    """Choose the lossless HZA sample format matching an ffprobe audio stream."""
    codec_name = str(stream_info.get("codec_name", "")).lower()
    sample_fmt = str(stream_info.get("sample_fmt", "")).lower()
    bits_raw = int(stream_info.get("bits_per_raw_sample") or 0)
    bits_samp = int(stream_info.get("bits_per_sample") or 0)
    bits = max(bits_raw, bits_samp)

    if codec_name in ("pcm_f32le", "pcm_f32be", "pcm_f64le", "pcm_f64be"):
        return HZA_FMT_FLOAT32
    if codec_name in ("pcm_s32le", "pcm_s32be"):
        return HZA_FMT_PCM32
    if codec_name in ("pcm_s24le", "pcm_s24be"):
        return HZA_FMT_PCM24
    if codec_name in ("pcm_s16le", "pcm_s16be"):
        return HZA_FMT_PCM16

    if sample_fmt in ("flt", "fltp", "dbl", "dblp"):
        # Lossy decoders (aac/mp3/opus/vorbis) decode natively to fltp;
        # for true PCM24/32 lossless codecs bits>16, whereas AAC/MP3 is 16-bit target unless float requested
        if codec_name in ("wavpack", "mlp", "truehd", "alac", "flac"):
            return HZA_FMT_FLOAT32
        return HZA_FMT_PCM16
    if sample_fmt in ("s32", "s32p"):
        if bits == 24:
            return HZA_FMT_PCM24
        return HZA_FMT_PCM32
    if bits == 24:
        return HZA_FMT_PCM24
    if bits >= 32:
        return HZA_FMT_PCM32
    return HZA_FMT_PCM16


def probe_audio_tracks(media_path: str | pathlib.Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Inspect all audio streams and container tags of any media file via ffprobe."""
    _, ffprobe = find_ffmpeg_tools()
    cmd = [ffprobe, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(media_path)]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    fmt_tags = dict(info.get("format", {}).get("tags", {}) or {})
    tracks: list[dict[str, Any]] = []
    audio_idx = 0
    for st in info.get("streams", []):
        if st.get("codec_type") != "audio":
            continue
        st_tags = dict(fmt_tags)
        st_tags.update(st.get("tags", {}) or {})
        tracks.append({
            "audio_index": audio_idx,
            "stream_index": int(st.get("index", audio_idx)),
            "codec_name": str(st.get("codec_name", "")),
            "sample_rate": int(st.get("sample_rate") or 48000),
            "channels": int(st.get("channels") or 2),
            "channel_layout": str(st.get("channel_layout", "")),
            "sample_fmt_ff": str(st.get("sample_fmt", "")),
            "bits_per_raw_sample": int(st.get("bits_per_raw_sample") or 0),
            "bits_per_sample": int(st.get("bits_per_sample") or 0),
            "hza_sample_fmt": _detect_hza_fmt_from_ffprobe_stream(st),
            "language": str(st_tags.get("language", "und")),
            "title": str(st_tags.get("title", "")),
            "tags": st_tags,
        })
        audio_idx += 1
    return tracks, fmt_tags


def extract_all_audio_tracks_hza2(
    media_path: str | pathlib.Path,
    track_selection: str = "all",
    block_frames: int = DEFAULT_BLOCK_FRAMES,
    sample_fmt_override: int | str | None = None,
) -> list[dict[str, Any]]:
    """Extract 0, 1, or N audio tracks from any media file directly into HZA2 bytes."""
    sel = (track_selection or "all").strip().lower()
    if sel in ("none", "off", "0_tracks"):
        return []

    ffmpeg, _ = find_ffmpeg_tools()
    tracks, _ = probe_audio_tracks(media_path)
    if not tracks:
        return []

    if sel == "all":
        chosen = tracks
    else:
        wanted = {int(tok.strip()) for tok in sel.split(",") if tok.strip().isdigit()}
        chosen = [t for t in tracks if t["audio_index"] in wanted]

    out_tracks: list[dict[str, Any]] = []
    for t in chosen:
        if sample_fmt_override is not None and str(sample_fmt_override).lower() != "auto":
            fmt_id = (
                HZA_NAME_TO_FMT[str(sample_fmt_override).lower()]
                if isinstance(sample_fmt_override, str)
                else int(sample_fmt_override)
            )
        else:
            fmt_id = int(t["hza_sample_fmt"])

        ff_fmt, ff_codec = HZA_FMT_FFMPEG_RAW[fmt_id]
        sr = int(t["sample_rate"])
        ch = int(t["channels"])
        cmd = [
            ffmpeg,
            "-v", "error",
            "-i", str(media_path),
            "-map", f"0:a:{t['audio_index']}",
            "-vn", "-sn", "-dn",
            "-f", ff_fmt,
            "-acodec", ff_codec,
            "-ar", str(sr),
            "-ac", str(ch),
            "-",
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None and proc.stderr is not None
        out_buf = io.BytesIO()
        try:
            stats = encode_raw_stream_to_hza2(
                proc.stdout,
                out_buf,
                sample_rate=sr,
                channels=ch,
                sample_fmt=fmt_id,
                block_frames=block_frames,
                tags=t["tags"],
                source_info={
                    "codec_name": t["codec_name"],
                    "channel_layout": t["channel_layout"],
                    "stream_index": t["stream_index"],
                },
            )
        finally:
            proc.stdout.close()
            stderr_msg = proc.stderr.read().decode("utf-8", errors="replace")
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg fallo extrayendo pista a:{t['audio_index']}: {stderr_msg.strip()}")

        out_tracks.append({
            "track_id": t["audio_index"],
            "stream_index": t["stream_index"],
            "sample_rate": sr,
            "channels": ch,
            "sample_fmt": fmt_id,
            "sample_fmt_name": HZA_FMT_NAME[fmt_id],
            "channel_layout": t["channel_layout"],
            "language": t["language"],
            "title": t["title"],
            "tags": t["tags"],
            "total_frames": stats["total_frames"],
            "compressed_bytes": len(out_buf.getvalue()),
            "compression_ratio": stats["compression_ratio"],
            "raw_sha256": stats["raw_sha256"],
            "loudness": stats["loudness"],
            "hza2_bytes": out_buf.getvalue(),
        })
    return out_tracks


# ============================================================================
# CLI Subcommand Implementations
# ============================================================================

def _cmd_audio_encode(args: argparse.Namespace) -> int:
    in_path = str(args.input)
    out_path = str(args.output)
    is_stdin = in_path == "-"
    is_stdout = out_path == "-"

    extra_tags: dict[str, str] = {}
    for k in ("title", "artist", "album", "date", "genre", "track"):
        val = getattr(args, k, None)
        if val:
            extra_tags[k] = str(val)

    if is_stdin:
        fmt_name = (args.in_fmt or args.fmt or "pcm16").lower()
        if fmt_name == "auto":
            fmt_name = "pcm16"
        fmt_id = HZA_NAME_TO_FMT[fmt_name]
        sr = int(args.sr or 48000)
        ch = int(args.channels or 2)
        raw_in = sys.stdin.buffer
        if is_stdout:
            stats = encode_raw_stream_to_hza2(
                raw_in,
                sys.stdout.buffer,
                sample_rate=sr,
                channels=ch,
                sample_fmt=fmt_id,
                block_frames=int(args.block_frames),
                tags=extra_tags,
            )
            print(json.dumps(stats, ensure_ascii=False), file=sys.stderr)
        else:
            pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as fout:
                stats = encode_raw_stream_to_hza2(
                    raw_in,
                    fout,
                    sample_rate=sr,
                    channels=ch,
                    sample_fmt=fmt_id,
                    block_frames=int(args.block_frames),
                    tags=extra_tags,
                )
            print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    src = pathlib.Path(in_path)
    if not src.is_file():
        raise FileNotFoundError(f"Archivo de entrada no encontrado: {src}")

    ffmpeg, _ = find_ffmpeg_tools()
    tracks, _ = probe_audio_tracks(src)
    if not tracks:
        raise ValueError(f"No se encontraron pistas de audio en {src}")
    t_idx = int(args.track)
    if t_idx < 0 or t_idx >= len(tracks):
        raise ValueError(f"Pista de audio {t_idx} fuera de rango (0..{len(tracks)-1})")
    t = tracks[t_idx]

    sr = int(args.sr or t["sample_rate"])
    ch = int(args.channels or t["channels"])
    if args.fmt and args.fmt.lower() != "auto":
        fmt_id = HZA_NAME_TO_FMT[args.fmt.lower()]
    else:
        fmt_id = int(t["hza_sample_fmt"])

    tags = dict(t["tags"])
    tags.update(extra_tags)

    ff_fmt, ff_codec = HZA_FMT_FFMPEG_RAW[fmt_id]
    cmd = [
        ffmpeg,
        "-v", "error",
        "-i", str(src),
        "-map", f"0:a:{t_idx}",
        "-vn", "-sn", "-dn",
        "-f", ff_fmt,
        "-acodec", ff_codec,
        "-ar", str(sr),
        "-ac", str(ch),
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None

    try:
        if is_stdout:
            stats = encode_raw_stream_to_hza2(
                proc.stdout,
                sys.stdout.buffer,
                sample_rate=sr,
                channels=ch,
                sample_fmt=fmt_id,
                block_frames=int(args.block_frames),
                tags=tags,
                source_info={"codec_name": t["codec_name"], "channel_layout": t["channel_layout"]},
            )
        else:
            pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "wb") as fout:
                stats = encode_raw_stream_to_hza2(
                    proc.stdout,
                    fout,
                    sample_rate=sr,
                    channels=ch,
                    sample_fmt=fmt_id,
                    block_frames=int(args.block_frames),
                    tags=tags,
                    source_info={"codec_name": t["codec_name"], "channel_layout": t["channel_layout"]},
                )
    finally:
        proc.stdout.close()
        err_s = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg fallo decodificando entrada: {err_s.strip()}")

    if is_stdout:
        print(json.dumps(stats, ensure_ascii=False), file=sys.stderr)
    else:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def _cmd_audio_decode(args: argparse.Namespace) -> int:
    in_path = str(args.input)
    out_path = str(args.output)
    is_stdin = in_path == "-"
    is_stdout = out_path == "-"
    ss = float(args.ss or 0.0)
    dur = float(args.duration) if args.duration is not None else None

    if is_stdout or (args.out_fmt and args.out_fmt.lower() == "raw") or out_path.lower().endswith(".raw"):
        if is_stdin:
            hza_f: BinaryIO = sys.stdin.buffer
            if is_stdout:
                stats = decode_hza2_stream_to_raw(hza_f, sys.stdout.buffer, ss=ss, duration=dur)
                print(json.dumps(stats, ensure_ascii=False), file=sys.stderr)
            else:
                pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                with open(out_path, "wb") as fout:
                    stats = decode_hza2_stream_to_raw(hza_f, fout, ss=ss, duration=dur)
                print(json.dumps(stats, indent=2, ensure_ascii=False))
        else:
            with open(in_path, "rb") as fin:
                if is_stdout:
                    stats = decode_hza2_stream_to_raw(fin, sys.stdout.buffer, ss=ss, duration=dur)
                    print(json.dumps(stats, ensure_ascii=False), file=sys.stderr)
                else:
                    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
                    with open(out_path, "wb") as fout:
                        stats = decode_hza2_stream_to_raw(fin, fout, ss=ss, duration=dur)
                    print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    # Output to WAV/FLAC/etc. via ffmpeg pipe (no temp raw files on disk!)
    ffmpeg, _ = find_ffmpeg_tools()
    raw_mem = io.BytesIO()
    if is_stdin:
        stats = decode_hza2_stream_to_raw(sys.stdin.buffer, raw_mem, ss=ss, duration=dur)
    else:
        with open(in_path, "rb") as fin:
            stats = decode_hza2_stream_to_raw(fin, raw_mem, ss=ss, duration=dur)

    fmt_id = int(stats["sample_fmt"])
    sr = int(stats["sample_rate"])
    ch = int(stats["channels"])
    ff_in_fmt, ff_in_codec = HZA_FMT_FFMPEG_RAW[fmt_id]

    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    ext = out_p.suffix.lower()

    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-f", ff_in_fmt,
        "-ar", str(sr),
        "-ac", str(ch),
        "-i", "-",
    ]
    if ext == ".wav":
        cmd.extend(["-c:a", ff_in_codec])
    elif ext == ".flac":
        cmd.extend(["-c:a", "flac"])
    elif ext == ".wv":
        cmd.extend(["-c:a", "wavpack"])
    # Preserve metadata tags if present
    tags = (stats.get("metadata") or {}).get("tags") or {}
    for tk, tv in tags.items():
        if isinstance(tv, str) and tk.isascii():
            cmd.extend(["-metadata", f"{tk}={tv}"])
    cmd.append(str(out_p))

    res = subprocess.run(cmd, input=raw_mem.getvalue(), capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg fallo escribiendo {out_p}: {res.stderr.decode('utf-8', errors='replace')}")

    stats["output"] = str(out_p)
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def _cmd_audio_restore(args: argparse.Namespace) -> int:
    in_path = str(args.input)
    out_path = str(args.output)
    profile = str(args.profile)
    ffmpeg, _ = find_ffmpeg_tools()

    # Load input into numpy array (int16, int32, or float32)
    if in_path.lower().endswith((".hza", ".hz2", ".hz")):
        with open(in_path, "rb") as fin:
            raw_buf = io.BytesIO()
            d_stats = decode_hza2_stream_to_raw(fin, raw_buf)
        sr = int(d_stats["sample_rate"])
        ch = int(d_stats["channels"])
        fmt_id = int(d_stats["sample_fmt"])
        raw_bytes = raw_buf.getvalue()
        tags = (d_stats.get("metadata") or {}).get("tags") or {}
    else:
        tracks, _ = probe_audio_tracks(in_path)
        if not tracks:
            raise ValueError(f"Sin pista de audio en {in_path}")
        t = tracks[0]
        sr = int(args.sr or t["sample_rate"])
        ch = int(args.channels or t["channels"])
        fmt_id = int(t["hza_sample_fmt"])
        tags = dict(t["tags"])
        if fmt_id == HZA_FMT_PCM24:
            # Promote 24-bit to int32 for restoration, then save in chosen output format
            ff_fmt, ff_codec = ("s32le", "pcm_s32le")
            fmt_id = HZA_FMT_PCM32
        else:
            ff_fmt, ff_codec = HZA_FMT_FFMPEG_RAW[fmt_id]
        raw_bytes = subprocess.check_output([
            ffmpeg, "-v", "error", "-i", in_path, "-map", "0:a:0",
            "-vn", "-sn", "-dn", "-f", ff_fmt, "-acodec", ff_codec,
            "-ar", str(sr), "-ac", str(ch), "-",
        ])

    if fmt_id == HZA_FMT_PCM16:
        arr = np.frombuffer(raw_bytes, dtype="<i2").reshape(-1, ch)
    elif fmt_id == HZA_FMT_PCM24:
        u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(-1, 3)
        v = u8[:, 0].astype(np.int32) | (u8[:, 1].astype(np.int32) << 8) | (u8[:, 2].astype(np.int32) << 16)
        v = np.where((v & 0x800000) != 0, v | ~0xFFFFFF, v)
        arr = (v << 8).reshape(-1, ch).astype(np.int32)
        fmt_id = HZA_FMT_PCM32
    elif fmt_id == HZA_FMT_PCM32:
        arr = np.frombuffer(raw_bytes, dtype="<i4").reshape(-1, ch)
    else:
        arr = np.frombuffer(raw_bytes, dtype="<f4").reshape(-1, ch)

    restored, r_stats = restore_universal_audio(arr, sample_rate=sr, profile=profile)
    out_p = pathlib.Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if out_p.suffix.lower() == ".hza":
        hza_bytes, e_stats = encode_stream_to_hza2_bytes(restored, sr, ch, sample_fmt=fmt_id, tags=tags)
        out_p.write_bytes(hza_bytes)
        r_stats["hza2_stats"] = e_stats
    else:
        ff_in_fmt, ff_in_codec = HZA_FMT_FFMPEG_RAW[fmt_id]
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-f", ff_in_fmt, "-ar", str(sr), "-ac", str(ch), "-i", "-",
        ]
        if out_p.suffix.lower() == ".wav":
            cmd.extend(["-c:a", ff_in_codec])
        elif out_p.suffix.lower() == ".flac":
            cmd.extend(["-c:a", "flac"])
        cmd.append(str(out_p))
        res = subprocess.run(cmd, input=np.ascontiguousarray(restored).tobytes(), capture_output=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"ffmpeg fallo guardando audio restaurado: {res.stderr.decode('utf-8', errors='replace')}")

    r_stats["output"] = str(out_p)
    print(json.dumps(r_stats, indent=2, ensure_ascii=False))
    return 0


def _cmd_audio_verify(args: argparse.Namespace) -> int:
    in_path = pathlib.Path(args.input)
    if not in_path.is_file():
        raise FileNotFoundError(f"Archivo no encontrado: {in_path}")
    with open(in_path, "rb") as fin:
        stats = decode_hza2_stream_to_raw(fin, None, verify_all_chunks=True)
    stats["verified_crc32"] = True
    stats["file"] = str(in_path)
    stats["file_bytes"] = in_path.stat().st_size
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


def add_audio_subparser(subparsers: argparse._SubParsersAction[Any]) -> argparse.ArgumentParser:
    """Register `audio` command group (`encode|decode|restore|verify`) onto an argparse subparser."""
    p_audio = subparsers.add_parser(
        "audio",
        help="Codec universal lossless HZA2 (.hza) y restauracion universal de audio",
    )
    a_sub = p_audio.add_subparsers(dest="audio_cmd", required=True)

    # encode
    pe = a_sub.add_parser("encode", help="Codifica cualquier audio o stdin (-) a .hza (HZA2 lossless)")
    pe.add_argument("input", help="Archivo de entrada (.wav/.flac/.mp3/.aac/.mp4/...) o '-' para stdin raw")
    pe.add_argument("-o", "--output", required=True, help="Archivo .hza de salida o '-' para stdout")
    pe.add_argument("--fmt", default="auto", choices=["auto", "pcm16", "pcm24", "pcm32", "float32"], help="Formato lossless")
    pe.add_argument("--in-fmt", default=None, choices=["s16le", "s24le", "s32le", "f32le", "pcm16", "pcm24", "pcm32", "float32"], help="Formato raw de stdin")
    pe.add_argument("--sr", type=int, default=None, help="Sample rate (Hz)")
    pe.add_argument("--channels", type=int, default=None, help="Numero de canales (1..64)")
    pe.add_argument("--block-frames", type=int, default=DEFAULT_BLOCK_FRAMES, help="Frames por bloque HZAB (default 32768)")
    pe.add_argument("--track", type=int, default=0, help="Indice de pista de audio si la entrada es video/multi-track")
    pe.add_argument("--title", default=None)
    pe.add_argument("--artist", default=None)
    pe.add_argument("--album", default=None)
    pe.add_argument("--date", default=None)
    pe.add_argument("--genre", default=None)
    pe.add_argument("--track-num", dest="track_num", default=None)
    pe.set_defaults(func=_cmd_audio_encode)

    # decode
    pd = a_sub.add_parser("decode", help="Decodifica .hza (HZA2) o .hz2 legacy con soporte --ss/--duration y pipes")
    pd.add_argument("input", help="Archivo .hza/.hz2 o '-' para stdin")
    pd.add_argument("-o", "--output", required=True, help="Salida (.wav/.flac/.raw o '-' stdout)")
    pd.add_argument("--ss", type=float, default=0.0, help="Inicio en segundos (seeking instantaneo via HZAI)")
    pd.add_argument("--duration", type=float, default=None, help="Duracion en segundos")
    pd.add_argument("--out-fmt", default="auto", choices=["auto", "wav", "flac", "raw"])
    pd.set_defaults(func=_cmd_audio_decode)

    # restore
    pr = a_sub.add_parser("restore", help="Restauracion universal multi-SR/multicanal sin clipping")
    pr.add_argument("input", help="Archivo de audio o .hza de entrada")
    pr.add_argument("-o", "--output", required=True, help="Salida (.wav/.flac/.hza)")
    pr.add_argument("--profile", default="instagram", choices=sorted(UNIVERSAL_PROFILES.keys()))
    pr.add_argument("--sr", type=int, default=None)
    pr.add_argument("--channels", type=int, default=None)
    pr.set_defaults(func=_cmd_audio_restore)

    # verify
    pv = a_sub.add_parser("verify", help="Verifica integridad estricta CRC-32 y SHA-256 de .hza / .hz2")
    pv.add_argument("input", help="Archivo .hza o .hz2 a verificar")
    pv.set_defaults(func=_cmd_audio_verify)

    return p_audio


def run_audio_cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="hzv audio",
        description="HZV v2.0 Universal Audio Codec (.hza / HZA2) & Restoration CLI",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_audio_subparser(sub)
    arg_list = list(sys.argv[1:] if argv is None else argv)
    if not arg_list or arg_list[0] != "audio":
        arg_list = ["audio"] + arg_list
    ns = parser.parse_args(arg_list)
    return int(ns.func(ns))


if __name__ == "__main__":
    raise SystemExit(run_audio_cli())
