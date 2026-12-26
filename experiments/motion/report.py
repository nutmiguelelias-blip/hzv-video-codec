"""Validate an HZV motion run and publish just its aggregate data and timings."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil
import statistics as stats

from benchmark import ROOT, bd_rate, compute_curves, equal_rate, sha, write_json

LABELS = {"blue_sky": "Giro de cámara", "pedestrian_area": "Peatones",
          "rush_hour": "Tráfico", "tractor": "Seguimiento", "station2": "Estación",
          "sunflower": "Flor y abeja"}


def summarize(run):
    env = json.loads((run / "environment.json").read_text())
    rows = json.loads((run / "points.json").read_text())
    times = json.loads((run / "timings.json").read_text())
    for path, digest in env["sources"].items():
        if sha(ROOT / path) != digest:
            raise ValueError("Source changed since benchmark: " + path)
    points = {(p["clip"], p["mode"], p["quality"]): p for p in rows}
    expected = {(name, mode, q) for name in env["inputs"]
                for mode in ("v20", "vhalf", "x264")
                for q in env["crfs" if mode == "x264" else "qualities"]}
    if len(points) != len(rows) or set(points) != expected:
        raise ValueError("Incomplete run or duplicate point")
    repeats = set(range(1, 1 + env["repeats"]))
    if len(times) != len(points) * len(repeats):
        raise ValueError("Unexpected timing count")
    for key, p in points.items():
        records = [t for t in times if (t["clip"], t["mode"], t["quality"]) == key]
        if {t["repeat"] for t in records} != repeats:
            raise ValueError("Missing timed pass")
        for op in ("encode", "decode"):
            if any(t[op]["returncode"] or t[op]["seconds"] <= 0 for t in records):
                raise ValueError("Failed command")
            if stats.median(t[op]["seconds"] for t in records) != p[op+"_s"]:
                raise ValueError("Timing mismatch")
    curves = compute_curves(rows)
    if curves != json.loads((run / "curves.json").read_text()):
        raise ValueError("Curve mismatch")
    half = [r for r in curves if r["mode"] == "vhalf" and r["status"] == "ok"]
    summary = dict(points=len(rows), timed_pairs=len(times), clips=len(env["inputs"]),
                   comparable=len(half), wins=sum(r["percent"] < 0 for r in half))
    summary["vhalf_minus_v20_at_same_kbps"] = equal_rate(rows)
    if half:
        summary.update(mean_bd_percent=stats.mean(r["percent"] for r in half),
                       median_bd_percent=stats.median(r["percent"] for r in half),
                       mean_linear_percent=stats.mean(r["linear_percent"] for r in half),
                       mean_ssim_delta_at_same_psnr=stats.mean(r["mean_ssim_y_delta_same_psnr"] for r in half))
    pairs = [(points[name, "v20", q], points[name, "vhalf", q])
             for name in env["inputs"] for q in env["qualities"]]
    summary["same_q"] = dict(pairs=len(pairs), identical_gops=sum(a["gop_frames"] == b["gop_frames"]
                                                               for a, b in pairs))
    for col in ("encode_s", "decode_s", "file_bytes", "temporal_delta_mse_y"):
        summary["same_q"]["median_change_pct_" + col] = stats.median(
            100*(b[col]/a[col]-1) for a, b in pairs if a[col])
    for col in ("psnr_y", "ssim_y", "psnr_u", "psnr_v"):
        summary["same_q"]["lower_" + col] = sum(b[col] < a[col] for a, b in pairs)
    # A direct comparison avoids subtracting two BD-rates with different intervals.
    if env["crfs"]:
        comparisons = []
        for name in sorted(env["inputs"]):
            base, candidate = ([r for r in rows if r["clip"] == name and r["mode"] == m]
                               for m in ("vhalf", "x264"))
            comparisons.append(dict(clip=name, reference="vhalf", mode="x264", **bd_rate(base, candidate)))
        summary["x264_vs_vhalf"] = comparisons
    return summary, half


def plot(half, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    half = sorted(half, key=lambda p: p["percent"])
    saving = [-p["percent"] for p in half]
    colors = ["#08756d" if y > 0 else "#bf4b26" for y in saving]
    fig, ax = plt.subplots(figsize=(10, 4.9), dpi=150)
    fig.subplots_adjust(left=.23, top=.76, right=.94, bottom=.21)
    ink = "#142f44"
    fig.text(.055, .885, "HZV   /   Ahorro de tasa a igual PSNR de luminancia", fontsize=18,
             weight="bold", color=ink)
    fig.text(.055, .812, "Medio píxel (vhalf) frente a píxel entero (v20)    ·    Media por escena  "
             + f"{stats.mean(saving):.1f} %".replace(".", ","), fontsize=12, color=ink)
    ax.barh(range(len(half)), saving, height=.57, color=colors, zorder=2)
    for i, y in enumerate(saving):
        ax.annotate(f"{y:.1f} %".replace(".", ","), (y, i), xytext=(6 if y >= 0 else -6, 0),
                    textcoords="offset points", va="center", ha="right" if y < 0 else "left",
                    color=ink, fontsize=10, weight="bold")
    ax.set_yticks(range(len(half)), [LABELS.get(p["clip"], p["clip"]) for p in half], fontsize=11)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    span = max(1, max(saving) - min(0, min(saving)))
    ax.set_xlim(min(0, min(saving) - .17 * span), max(0, max(saving)) + .17 * span)
    ax.grid(axis="x", color="#dee7eb", zorder=0)
    ax.tick_params(length=0, pad=9, colors=ink)
    ax.spines[:].set_visible(False)
    fig.text(.055, .05, "−BD-rate   ·   PCHIP en el intervalo común de cada escena   ·   48 cuadros a 320 × 180   ·   Taurus / Xiph.Org",
             fontsize=10, color="#476372")
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    summary, half = summarize(args.run)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "summary.json", summary)
    for filename in ("points.csv", "environment.json", "curves.json"):
        shutil.copyfile(args.run / filename, args.out / filename)
    data = (args.run / "timings.json").read_bytes()
    (args.out / "timings.json.gz").write_bytes(gzip.compress(data, mtime=0))
    if args.plot and half:
        plot(half, args.out / "motion.png")


if __name__ == "__main__":
    main()
