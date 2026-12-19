#!/usr/bin/env python3
"""Generate golden video test vectors & REFERENCE-VIDEO.json using the reference HZV engine (--device cpu).

Total output size is kept well under 1.5 MB.
"""
from __future__ import annotations

import hashlib
import io
import json
import pathlib
import struct
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))

import hzv_engine as eng  # noqa: E402

OUT_DIR = pathlib.Path(__file__).resolve().parent


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def make_synth_frames(
    w: int,
    h: int,
    pix_fmt: str,
    n_frames: int,
    cut_frames: tuple[int, ...] = (),
    seed: int = 42,
) -> list[bytes]:
    """Generate deterministic rich synthetic frames (gradients, edges, motion, cuts)."""
    geom = eng.plane_geometry(w, h, pix_fmt)
    cw, ch = geom["cw"], geom["ch"]
    bd = geom["bit_depth"]
    max_v = (1 << bd) - 1
    scale = 4 if bd == 10 else 1
    dtype = np.uint16 if bd == 10 else np.uint8

    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = np.mgrid[0:ch, 0:cw]
    rng = np.random.default_rng(seed)
    noise_y = rng.integers(-6, 7, size=(h, w), dtype=np.int32) * scale

    frames: list[bytes] = []
    scene = 0
    for f in range(n_frames):
        if f in cut_frames:
            scene += 1
        dx = (f * 3) % max(1, w)
        dy = (f * 2) % max(1, h)
        if scene % 3 == 0:
            y = ((xx + dx) * 3 + (yy + dy) * 2 + 20) % 220
            # Add sharp rectangle + checker for high-frequency AC energy
            mask = ((xx >= w // 5) & (xx < (w * 3) // 5) & (yy >= h // 5) & (yy < (h * 3) // 5))
            checker = (((xx + f) // 4 + (yy // 4)) & 1) * 140 + 40
            y = np.where(mask, checker, y)
            y = np.clip(y * scale + noise_y, 0, max_v).astype(dtype)
            u = np.clip((((cx + f * 2) * 4 + 60) % 200 + 28) * scale, 0, max_v).astype(dtype)
            v = np.clip((((cy + f) * 5 + 90) % 180 + 38) * scale, 0, max_v).astype(dtype)
        elif scene % 3 == 1:
            # High-contrast inverted scene (triggers scene cut)
            y = np.clip((240 - ((xx * 5 + yy * 3 + f * 7) % 200)) * scale, 0, max_v).astype(dtype)
            u = np.clip((190 - ((cx * 3 + f * 4) % 100)) * scale, 0, max_v).astype(dtype)
            v = np.clip((60 + ((cy * 4 + f * 3) % 120)) * scale, 0, max_v).astype(dtype)
        else:
            # Flat + moving bright stripe (exercises T0/T1/T2 + edges)
            y = np.full((h, w), 32 * scale, dtype=np.int32)
            stripe = ((xx + f * 4) % max(8, w // 3)) < 6
            y = np.where(stripe, 220 * scale, y)
            y = np.clip(y, 0, max_v).astype(dtype)
            u = np.full((ch, cw), 128 * scale, dtype=dtype)
            v = np.clip((128 + ((cx + cy + f) % 32) - 16) * scale, 0, max_v).astype(dtype)

        if bd == 10:
            fb = y.astype("<u2").tobytes() + u.astype("<u2").tobytes() + v.astype("<u2").tobytes()
        else:
            fb = y.tobytes() + u.tobytes() + v.tobytes()
        frames.append(fb)
    return frames


def write_y4m(path: pathlib.Path, w: int, h: int, pix_fmt: str, fps_num: int, fps_den: int, frames: list[bytes]) -> None:
    ctag = {
        "yuv420p": "420",
        "yuv422p": "422",
        "yuv444p": "444",
        "yuv420p10le": "420p10",
    }[pix_fmt]
    with open(path, "wb") as f:
        f.write(f"YUV4MPEG2 W{w} H{h} F{fps_num}:{fps_den} Ip A0:0 C{ctag}\n".encode("ascii"))
        for fb in frames:
            f.write(b"FRAME\n")
            f.write(fb)


def encode_frames_ref(
    frames: list[bytes],
    out_hzv: pathlib.Path,
    w: int,
    h: int,
    pix_fmt: str,
    mode: str,
    fps_num: int = 30,
    fps_den: int = 1,
    gop_size: int | None = None,
    sub_gop: int = 15,
    vida_quality: int = 75,
    pts_us_list: list[int] | None = None,
    is_vfr: bool = False,
) -> dict:
    """Encode raw frames using the exact reference engine (HzvNativeBridge + ModeV20Session, CPU)."""
    bridge = eng.HzvNativeBridge()
    geom = eng.plane_geometry(w, h, pix_fmt)
    cw, ch, bd = geom["cw"], geom["ch"], geom["bit_depth"]
    frame_bytes = geom["frame_bytes"]

    mode_map = {
        "lossless-v11": eng.HZV_MODE_L,
        "lossless": eng.HZV_MODE_L20,
        "vida-v12": eng.HZV_MODE_V12,
        "vida": eng.HZV_MODE_V20,
    }
    mode_id = mode_map[mode]
    if gop_size is None:
        gop_size = 150 if mode_id in (eng.HZV_MODE_V12, eng.HZV_MODE_V20) else 30
    is_v20 = mode_id in (eng.HZV_MODE_V20, eng.HZV_MODE_L20)

    if mode_id == eng.HZV_MODE_V12:
        pad_wy, pad_hy = eng._modev12_padded_dims(w, h)
        pad_wc, pad_hc = pad_wy // 2, pad_hy // 2
    else:
        pad_wy, pad_hy, pad_wc, pad_hc = geom["pad_wy"], geom["pad_hy"], geom["pad_wc"], geom["pad_hc"]

    fps = fps_num / max(1, fps_den)

    def _fpts(fi: int) -> int:
        if pts_us_list is not None and fi < len(pts_us_list):
            return int(pts_us_list[fi])
        return int(round(fi * 1_000_000.0 / fps))

    hdr_flags = (2 if is_v20 else 0) | (4 if is_v20 else 0)
    hzvm_meta = {
        "hzv_version": eng.HZV_VERSION,
        "pix_fmt": pix_fmt,
        "bit_depth": bd,
        "width": w,
        "height": h,
        "chroma_w": cw,
        "chroma_h": ch,
        "pad_w_y": pad_wy,
        "pad_h_y": pad_hy,
        "pad_w_c": pad_wc,
        "pad_h_c": pad_hc,
        "color_primaries": "unknown",
        "color_trc": "unknown",
        "colorspace": "unknown",
        "color_range": "unknown",
        "sar": "1:1",
        "rotation": 0,
        "is_vfr": bool(is_vfr),
        "time_base_num": 1,
        "time_base_den": 1_000_000,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "audio_tracks": [],
        "subtitle_tracks": [],
    }

    gop_index_entries: list[tuple[int, int, int, int, int]] = []
    with open(out_hzv, "w+b") as f_out:
        init_hdr = eng._pack_hzv_header(
            mode_id, False, w, h, fps_num, fps_den,
            0, gop_size, 0, 0,
            vida_quality if mode_id in (eng.HZV_MODE_V12, eng.HZV_MODE_V20) else 0,
            0, bridge, pix_fmt_id=eng.PIX_FMT_INFO[pix_fmt]["id"], flags=hdr_flags,
        )
        f_out.write(init_hdr)
        if is_v20:
            eng._write_crc_chunk(f_out, b"HZVM", json.dumps(hzvm_meta, ensure_ascii=False).encode("utf-8"), bridge)

        if mode_id == eng.HZV_MODE_L:
            batch_limit = max(gop_size, 32)
            for i in range(0, len(frames), batch_limit):
                batch = frames[i : i + batch_limit]
                arr = np.frombuffer(b"".join(batch), dtype=np.uint8).reshape(len(batch), frame_bytes)
                blob = bridge.encode_lossless_batch(arr, w, h, gop_size=sub_gop, n_threads=1)
                eng._write_crc_chunk(f_out, b"HZLG", blob, bridge)
        elif mode_id == eng.HZV_MODE_L20:
            batch_limit = max(gop_size, 1)
            for i in range(0, len(frames), batch_limit):
                batch = frames[i : i + batch_limit]
                nf_b = len(batch)
                b_pts = [_fpts(i + k) for k in range(nf_b)]
                arr = np.frombuffer(b"".join(batch), dtype=np.uint8).reshape(nf_b, frame_bytes)
                blob = bridge.encode_lossless_v2_batch(arr, w, h, cw, ch, bit_depth=bd, gop_size=min(sub_gop, nf_b), n_threads=1)
                off = int(f_out.tell())
                pl = struct.pack("<III", nf_b, len(blob), 1) + struct.pack(f"<{nf_b}q", *b_pts) + blob
                eng._write_crc_chunk(f_out, b"HZL2", pl, bridge)
                dur = (b_pts[-1] - b_pts[0]) if nf_b > 1 else int(round(1_000_000.0 / fps))
                gop_index_entries.append((off, b_pts[0], dur, i, nf_b))
        else:
            sess = eng.ModeV20Session(None, bridge, pad_wy, pad_hy, pad_wc, pad_hc, bit_depth=bd, n_threads=1)
            prev_y_orig = None
            cur_gop_count = 0
            gop_first = 0

            def _flush():
                nonlocal cur_gop_count
                off = int(f_out.tell())
                if mode_id == eng.HZV_MODE_V12:
                    gb = sess.flush_gop()
                    eng._write_crc_chunk(f_out, b"HZV2", gb, bridge)
                else:
                    gb, nf_g, g_pts = sess.flush_gop_v3()
                    eng._write_crc_chunk(f_out, b"HZV3", gb, bridge)
                    pts0 = g_pts[0] if g_pts else 0
                    dur = (g_pts[-1] - g_pts[0]) if len(g_pts) > 1 else int(round(1_000_000.0 / fps))
                    gop_index_entries.append((off, pts0, dur, gop_first, nf_g))
                cur_gop_count = 0

            for idx, fb in enumerate(frames):
                y_orig, u_orig, v_orig = eng._unpack_raw_frame(fb, geom)
                y_pad = eng._pad_plane_edge(y_orig, pad_hy, pad_wy)
                u_pad = eng._pad_plane_edge(u_orig, pad_hc, pad_wc)
                v_pad = eng._pad_plane_edge(v_orig, pad_hc, pad_wc)
                y_me_ready = False
                if cur_gop_count >= gop_size:
                    _flush()
                elif cur_gop_count > 0 and prev_y_orig is not None:
                    is_cut, _, _ = sess.check_scene_cut_and_me_y(y_pad, y_orig, prev_y_orig, vida_quality)
                    if is_cut:
                        _flush()
                    else:
                        y_me_ready = True
                if cur_gop_count == 0:
                    gop_first = idx
                is_pf = 0 if cur_gop_count == 0 else 1
                sess.encode_frame_to_gop(y_pad, u_pad, v_pad, is_pf, vida_quality, y_me_ready=y_me_ready, pts_us=_fpts(idx))
                prev_y_orig = y_orig
                cur_gop_count += 1
            if cur_gop_count > 0:
                _flush()

        if is_v20:
            idx_off = int(f_out.tell())
            eng._write_crc_chunk(f_out, b"HZVI", eng._pack_hzvi_index(gop_index_entries, []), bridge)
            eng._write_crc_chunk(f_out, b"HZVF", struct.pack("<Q", idx_off), bridge)

        f_out.seek(0)
        final_hdr = eng._pack_hzv_header(
            mode_id, False, w, h, fps_num, fps_den,
            len(frames), gop_size, 0, 0,
            vida_quality if mode_id in (eng.HZV_MODE_V12, eng.HZV_MODE_V20) else 0,
            0, bridge, pix_fmt_id=eng.PIX_FMT_INFO[pix_fmt]["id"], flags=hdr_flags,
        )
        f_out.write(final_hdr)

    dec = eng.run_decode_hzv(out_hzv, device="cpu")
    return {
        "hzv_file": out_hzv.name,
        "hzv_bytes": out_hzv.stat().st_size,
        "hzv_sha256": sha256_file(out_hzv),
        "mode": mode,
        "mode_id": mode_id,
        "pix_fmt": pix_fmt,
        "width": w,
        "height": h,
        "fps_num": fps_num,
        "fps_den": fps_den,
        "frames": dec["frames"],
        "gop_size": gop_size,
        "sub_gop": sub_gop,
        "vida_quality": vida_quality if mode_id in (eng.HZV_MODE_V12, eng.HZV_MODE_V20) else 0,
        "is_vfr": bool(is_vfr),
        "ref_yuv_sha256": dec["yuv_sha256"],
        "raw_input_sha256": sha256_bytes(b"".join(frames)),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vectors: list[dict] = []

    specs = [
        ("vec_l20_8bit_420",        64,  48, "yuv420p",     8, (),      "lossless",     4, 4, 0,  "in_64x48_420.y4m"),
        ("vec_l20_10bit_420",       64,  48, "yuv420p10le", 6, (),      "lossless",     3, 3, 0,  "in_64x48_420p10.y4m"),
        ("vec_l20_odd_321x181",    321, 181, "yuv420p",     4, (),      "lossless",     4, 2, 0,  "in_321x181_420.y4m"),
        ("vec_l20_422",             64,  48, "yuv422p",     6, (),      "lossless",     6, 3, 0,  "in_64x48_422.y4m"),
        ("vec_l20_444",             64,  48, "yuv444p",     6, (),      "lossless",     6, 3, 0,  "in_64x48_444.y4m"),
        ("vec_l11_hzlg",            64,  64, "yuv420p",     6, (),      "lossless-v11", 6, 3, 0,  "in_64x64_420.y4m"),
        ("vec_v12_hzv2",            64,  64, "yuv420p",     8, (4,),    "vida-v12",    10, 15, 75, None),
        ("vec_v20_8bit_multicut",   64,  48, "yuv420p",    12, (4, 8),  "vida",        10, 15, 75, "in_64x48_420_multicut.y4m"),
        ("vec_v20_odd_321x181",    321, 181, "yuv420p",     4, (2,),    "vida",        10, 15, 75, None),
        ("vec_v20_422",             64,  48, "yuv422p",     6, (3,),    "vida",        10, 15, 75, None),
        ("vec_v20_444",             64,  48, "yuv444p",     6, (3,),    "vida",        10, 15, 75, None),
        ("vec_v20_10bit_420",       64,  48, "yuv420p10le", 6, (3,),    "vida",        10, 15, 75, None),
    ]

    for idx, (name, w, h, pf, nf, cuts, mode, gop, sg, q, y4m_name) in enumerate(specs):
        frames = make_synth_frames(w, h, pf, nf, cut_frames=cuts, seed=100 + idx)
        if y4m_name:
            write_y4m(OUT_DIR / y4m_name, w, h, pf, 30, 1, frames)
        rec = encode_frames_ref(
            frames, OUT_DIR / f"{name}.hzv", w, h, pf, mode,
            fps_num=30, fps_den=1, gop_size=gop, sub_gop=sg, vida_quality=q,
        )
        rec["name"] = name
        if y4m_name:
            rec["y4m_input"] = y4m_name
        elif name == "vec_v20_odd_321x181":
            # Also save compact Y4M? We already have in_321x181_420.y4m for odd test
            pass
        vectors.append(rec)

    # VFR + multi-GOP seek vector
    vfr_pts = [
        0, 33333, 83333, 116667,
        200000, 233333, 290000, 340000,
        450000, 500000, 560000, 620000,
    ]
    vfr_frames = make_synth_frames(64, 48, "yuv420p", len(vfr_pts), cut_frames=(4, 8), seed=777)
    vfr_rec = encode_frames_ref(
        vfr_frames, OUT_DIR / "vec_v20_vfr_seek.hzv", 64, 48, "yuv420p", "vida",
        fps_num=30, fps_den=1, gop_size=4, sub_gop=15, vida_quality=75,
        pts_us_list=vfr_pts, is_vfr=True,
    )
    vfr_rec["name"] = "vec_v20_vfr_seek"
    # Reference seek windows using HZVI
    s1 = eng.run_decode_hzv(OUT_DIR / "vec_v20_vfr_seek.hzv", device="cpu", ss=0.20, duration=0.25)
    s2 = eng.run_decode_hzv(OUT_DIR / "vec_v20_vfr_seek.hzv", device="cpu", ss=0.45, duration=None)
    vfr_rec["seek_tests"] = [
        {"ss": 0.20, "duration": 0.25, "frames": s1["frames"], "ref_yuv_sha256": s1["yuv_sha256"]},
        {"ss": 0.45, "duration": None, "frames": s2["frames"], "ref_yuv_sha256": s2["yuv_sha256"]},
    ]
    vectors.append(vfr_rec)

    # Check total size of generated assets
    tot_bytes = sum(p.stat().st_size for p in OUT_DIR.iterdir() if p.is_file() and p.suffix in (".hzv", ".y4m"))
    ref_doc = {
        "generator": "make_video_vectors.py",
        "device": "cpu",
        "total_vector_bytes": tot_bytes,
        "external_hard_criterion": {
            "path": "out/numb_tarot_vida_v12.hzv",
            "frames": 1596,
            "width": 720,
            "height": 1280,
            "ref_yuv_sha256": "a418f8eb1944be53985595287ddec939487269633a03abf58963c649aaad0d70",
        },
        "vectors": vectors,
    }
    (OUT_DIR / "REFERENCE-VIDEO.json").write_text(json.dumps(ref_doc, indent=2), encoding="utf-8")
    print(f"Generated {len(vectors)} golden vectors, total_vector_bytes={tot_bytes} ({tot_bytes/1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
