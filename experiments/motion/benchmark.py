"""Paired video-only rate/distortion benchmark for HZV's experimental HZVH mode."""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
import random
import statistics
import struct
import subprocess
import sys
import zlib

import numpy as np
import scipy
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.benchmark_hzv import bd_rate, run_measured, sha
from experiments.vida.bench import read_y4m

QUALITIES = (24, 35, 45, 55, 65, 75, 85, 95)
CRFS = (46, 40, 34, 28, 22, 16)
SEED = 196703
GOP = 24


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def payload_stats(path, mode):
    """Read actual H2PL lengths, including MV bytes and AC magnitude/sign bytes."""
    stream = path.read_bytes()
    expected = {"v20": (4, b"HZV3"), "vhalf": (128, b"HZVH")}[mode]
    if stream[:4] != b"HZV1" or stream[5] != expected[0]:
        raise ValueError("Incorrect HZV mode")
    offset = 52
    gops = []
    sizes = [0] * 5
    while offset < len(stream):
        kind, length = struct.unpack_from("<4sI", stream, offset)
        end = offset + 8 + length
        if zlib.crc32(stream[offset:end]) != struct.unpack_from("<I", stream, end)[0]:
            raise ValueError("Bad chunk CRC")
        if kind == expected[1]:
            pos = offset + 8
            count, y, u, v, flags = struct.unpack_from("<5I", stream, pos)
            gops.append(count)
            pos += 20 + (8 * count if flags & 1 else 0)
            for size in (y, u, v):
                if stream[pos:pos+4] != b"H2PL":
                    raise ValueError("Not an H2PL plane")
                parts = struct.unpack_from("<5I", stream, pos + 36)
                if sum(parts) + 60 != size:
                    raise ValueError("Inconsistent substream lengths")
                sizes = [a+b for a, b in zip(sizes, parts)]
                pos += size
            if pos != end:
                raise ValueError("Bad GOP length")
        offset = end + 4
    return dict(gop_frames=gops, overhead_bytes=len(stream)-sum(sizes),
                **dict(zip(("tiers_bytes", "mv_bytes", "dc_bytes", "scales_bytes", "ac_bytes"), sizes)))


def planes(path, info):
    header, frames = read_y4m(path)
    if (header["width"], header["height"], header["fps"], len(frames)) != (
        info["width"], info["height"], str(info["fps"]) + ":1", info["frames"]
    ):
        raise ValueError("Frame rate, geometry or count differs")
    if header["color_range"] == "FULL":
        raise ValueError("Unexpected range conversion")
    return tuple(np.stack(plane) for plane in zip(*frames))


def score(reference, decoded):
    """Pooled raw code-value error. No RGB conversion or display processing."""
    from skimage.metrics import structural_similarity

    values = {}
    for name, a, b in zip("yuv", reference, decoded):
        d = a.astype(np.float64) - b
        mse = float(np.mean(d*d))
        values["psnr_" + name] = 10 * math.log10(255**2/mse) if mse else None
        if name == "y":
            values["temporal_delta_mse_y"] = float(np.mean(np.diff(d, axis=0)**2))
            values["ssim_y"] = float(np.mean([
                structural_similarity(x, y, data_range=255, gaussian_weights=True,
                                      sigma=1.5, use_sample_covariance=False)
                for x, y in zip(a, b)
            ]))
    return values


def commands(hz, mode, quality, source, encoded, decoded):
    if mode == "x264":
        common = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y"]
        return (
            common + ["-i", source, "-an", "-c:v", "libx264", "-preset", "medium", "-crf", quality,
                      "-g", GOP, "-keyint_min", GOP, "-sc_threshold", "0", "-bf", "0", "-refs", "1",
                      "-threads", "1", "-flags:v", "+bitexact", "-fflags", "+bitexact",
                      "-map_metadata", "-1", "-pix_fmt", "yuv420p", encoded],
            common + ["-threads", "1", "-i", encoded, "-an", "-pix_fmt", "yuv420p",
                      "-threads", "1", "-f", "yuv4mpegpipe", decoded],
        )
    return (
        [hz, "video", "encode", source, encoded, "--mode", mode, "--quality", quality, "--gop", GOP],
        [hz, "video", "decode", encoded, decoded],
    )


def compute_curves(rows):
    """Never extrapolate. Report a second interpolation for sensitivity."""
    results = []
    for clip in sorted({r["clip"] for r in rows}):
        groups = {mode: [r for r in rows if r["clip"] == clip and r["mode"] == mode]
                  for mode in ("v20", "vhalf", "x264")}
        for mode in ("vhalf", "x264"):
            if not groups[mode]:
                continue
            base, candidate = groups["v20"], groups[mode]
            result = bd_rate(base, candidate)
            if result["status"] == "ok":
                lo, hi = result["psnr_interval"]
                integrals = []
                averages = []
                for group in (base, candidate):
                    group = sorted((p for p in group if p["psnr_y"] is not None
                                    and math.isfinite(p["psnr_y"]) and p["file_bytes"] > 0),
                                   key=lambda p: p["psnr_y"])
                    quality = np.array([p["psnr_y"] for p in group])
                    log_rate = np.log([p["file_bytes"] for p in group])
                    x = np.r_[lo, quality[(quality > lo) & (quality < hi)], hi]
                    y = np.interp(x, quality, log_rate)
                    integrals.append(float(np.sum(np.diff(x)*(y[1:]+y[:-1])/2)/(hi-lo)))
                    averages.append(float(PchipInterpolator(quality, [p["ssim_y"] for p in group],
                                                            extrapolate=False).integrate(lo, hi)/(hi-lo)))
                result["linear_percent"] = 100*math.expm1(integrals[1]-integrals[0])
                result["mean_ssim_y_delta_same_psnr"] = averages[1]-averages[0]
            results.append(dict(clip=clip, reference="v20", mode=mode, **result))
    return results


def equal_rate(rows):
    """Secondary analysis of quality at equal rate over a common log-rate interval."""
    comparisons = []
    for clip in sorted({r["clip"] for r in rows}):
        groups = [sorted((p for p in rows if p["clip"] == clip and p["mode"] == mode),
                         key=lambda p: p["kbps"]) for mode in ("v20", "vhalf")]
        result = dict(clip=clip, status="not_comparable")
        comparisons.append(result)
        if any(len(g) < 4 or g[0]["kbps"] <= 0 or
               any(a["kbps"] >= b["kbps"] for a, b in zip(g, g[1:])) for g in groups):
            continue
        lo = max(g[0]["kbps"] for g in groups)
        hi = min(g[-1]["kbps"] for g in groups)
        if hi <= lo:
            continue
        result.update(status="ok", kbps_interval=[lo, hi])
        x, y = math.log(lo), math.log(hi)
        for key in ("psnr_y", "ssim_y", "psnr_u", "psnr_v"):
            if any(p[key] is None or not math.isfinite(p[key]) for g in groups for p in g):
                result[key] = None
                continue
            base, half = [PchipInterpolator([math.log(p["kbps"]) for p in g],
                                             [p[key] for p in g], extrapolate=False)
                          for g in groups]
            result[key] = float((half.integrate(x, y)-base.integrate(x, y))/(y-x))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--x264", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Choose at least one timed repetition.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    hz = out / "build/hz"
    log = out / "logs"
    work = out / "media"
    work.mkdir()
    run_measured(["make", "-C", "portable", "-j2", "CC=cc", "BUILD_DIR="+str(hz.parent),
                  "CPPFLAGS=", "CFLAGS=-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off",
                  "all"], log, "build")
    manifest = json.loads(args.manifest.read_text())
    clips = manifest["clips"]
    files = {c["id"]: (args.manifest.resolve().parent / c["y4m"]).resolve() for c in clips}
    if len(files) != len(clips) or not files:
        raise ValueError("Empty corpus or duplicated clip identifier")
    for c in clips:
        if sha(files[c["id"]]) != c["sha256"]:
            raise ValueError("Changed Y4M input: " + c["id"])
    src = sorted(p for name in ("src", "include", "cli") for p in
                 (ROOT / "portable" / name).glob("*") if p.is_file())
    env = dict(compiler=subprocess.check_output(["cc", "--version"], text=True).splitlines()[0],
               corpus_ffmpeg=manifest["ffmpeg"], python=platform.python_version(), machine=platform.machine(),
               ffmpeg=(subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0]
                       if args.x264 else None), scikit_image=version("scikit-image"),
               numpy=np.__version__, scipy=scipy.__version__, executable_sha256=sha(hz),
               sources={str(p.relative_to(ROOT)): sha(p) for p in src},
               inputs={c["id"]: c["sha256"] for c in clips}, gop=GOP, seed=SEED,
               warmups=1, repeats=args.repeats, qualities=QUALITIES, crfs=CRFS if args.x264 else [])
    write_json(out/"environment.json", env)
    jobs = [(mode, q) for mode in ("v20", "vhalf") for q in QUALITIES]
    if args.x264:
        jobs += [("x264", q) for q in CRFS]
    rng = random.Random(SEED)
    rows, timings = [], []
    for clip in clips:
        name = clip["id"]
        source = files[name]
        points = {}
        for rep in range(args.repeats+1):
            order = jobs.copy()
            rng.shuffle(order)
            for mode, q in order:
                stem = f"{name}-{mode}-{q}"
                dest = work / (stem + (".mkv" if mode == "x264" else ".hzv"))
                decoded = work / (stem+".y4m")
                enc, dec = commands(hz, mode, q, source, dest, decoded)
                e = run_measured(enc, log, stem+f"-r{rep}-enc")
                d = run_measured(dec, log, stem+f"-r{rep}-dec")
                if not rep:
                    points[mode, q] = dict(clip=name, mode=mode, quality=q, file_bytes=dest.stat().st_size,
                        archive_sha256=sha(dest), decoded_sha256=sha(decoded))
                point = points[mode, q]
                if (sha(dest), sha(decoded)) != (point["archive_sha256"], point["decoded_sha256"]):
                    raise ValueError("Non-repeatable output: "+stem)
                if rep:
                    timings.append(dict(clip=name, mode=mode, quality=q, repeat=rep, encode=e, decode=d))
            print(f"{name}, pass {rep}/{args.repeats}", flush=True)
        reference = planes(source, clip)
        for (mode, q), row in points.items():
            stem = f"{name}-{mode}-{q}"
            if mode != "x264":
                row.update(payload_stats(work / (stem+".hzv"), mode))
                if sum(row["gop_frames"]) != clip["frames"]:
                    raise ValueError("Unexpected GOP frames")
            row.update(score(reference, planes(work/(stem+".y4m"), clip)))
            selected = [t for t in timings if (t["clip"], t["mode"], t["quality"]) == (name, mode, q)]
            for key in ("encode", "decode"):
                row[key+"_s"] = statistics.median(t[key]["seconds"] for t in selected)
            row["kbps"] = row["file_bytes"]*8*clip["fps"]/clip["frames"]/1000
            rows.append(row)
        write_json(out/"timings.json", timings)
        write_json(out/"points.json", rows)
    rows.sort(key=lambda row: (row["clip"], row["mode"], row["quality"]))
    with (out/"points.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(out/"curves.json", compute_curves(rows))


if __name__ == "__main__":
    main()
