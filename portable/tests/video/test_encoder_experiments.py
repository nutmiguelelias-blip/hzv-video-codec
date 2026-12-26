#!/usr/bin/env python3
"""Build all independent encoder flags and verify compatibility, not speed.

Uses only the repository's small video vectors. An optional unmodified CLI
adds a byte-for-byte baseline regression check. No Python codec dependencies.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess

PORTABLE = Path(__file__).resolve().parents[2]
VECTORS = Path(__file__).resolve().parent
FLAGS = ("HZ_EXPERIMENT_RD_CONTEXT", "HZ_EXPERIMENT_RICE_COST", "HZ_EXPERIMENT_COPY_ELISION")
CASES = [
    ("in_64x48_420.y4m", "l20", 80, 4, 4),
    ("in_64x48_420p10.y4m", "l20", 80, 3, 3),
    ("in_321x181_420.y4m", "l20", 80, 4, 2),
    ("in_64x48_422.y4m", "l20", 80, 6, 3),
    ("in_64x48_444.y4m", "l20", 80, 6, 3),
    ("in_64x64_420.y4m", "l11", 80, 6, 3),
    ("in_64x48_420_multicut.y4m", "v20", 75, 10, 15),
    ("in_321x181_420.y4m", "v20", 75, 2, 15),
    ("in_64x48_422.y4m", "v20", 75, 1, 15),
    ("in_64x48_444.y4m", "v20", 75, 3, 15),
    ("in_64x48_420p10.y4m", "v20", 75, 2, 15),
    ("in_64x64_420.y4m", "v12", 75, 2, 15),
]


def run(args: list[str]) -> str:
    result = subprocess.run(args, cwd=PORTABLE, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"Command failed: {args}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def verify(cli: Path, path: Path) -> tuple[int, str]:
    result = run([str(cli), "video", "verify", str(path)])
    match = re.search(r"frames=(\d+) yuv_sha256=([0-9a-f]{64})", result)
    if not match:
        raise AssertionError(f"No verification result: {result}")
    return int(match[1]), match[2]


def encode(cli: Path, case: tuple, output: Path) -> bytes:
    src, mode, quality, gop, subgop = case
    run([str(cli), "video", "encode", str(VECTORS / src), str(output),
         "--mode", mode, "--quality", str(quality), "--gop", str(gop),
         "--sub-gop", str(subgop)])
    return output.read_bytes()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-cli", type=Path, help="Unmodified portable hz CLI")
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--build-root", type=Path, default=PORTABLE / "build-experiment-check")
    args = parser.parse_args()
    build_root = args.build_root.resolve()
    build_root.mkdir(parents=True, exist_ok=True)
    combos = list(itertools.product((0, 1), repeat=3))
    binaries = {}
    for combo in combos:
        name = "".join(map(str, combo))
        build = build_root / name
        # Distinct directories prevent accidental reuse of objects from other flags.
        defs = " ".join(f"-D{flag}={value}" for flag, value in zip(FLAGS, combo))
        run(["make", "-j2", f"CC={args.cc}", f"BUILD_DIR={build}", f"CPPFLAGS={defs}"])
        binaries[combo] = build / "hz"
    base = binaries[(0, 0, 0)]
    manifest = json.loads((VECTORS / "REFERENCE-VIDEO.json").read_text())
    golden_count = 0
    for vector in manifest["vectors"]:
        expected = (vector["frames"], vector["ref_yuv_sha256"])
        for cli in binaries.values():
            assert verify(cli, VECTORS / vector["hzv_file"]) == expected, vector["hzv_file"]
            golden_count += 1

    lossless_sha = {v["y4m_input"]: v["raw_input_sha256"] for v in manifest["vectors"]
                    if v["mode_id"] in (1, 5) and v.get("y4m_input")}
    # Source-rate regression: the Y4M adapter must inherit both integer and
    # rational rates; decoder output must not silently become 30/1.
    source = (VECTORS / "in_64x48_420.y4m").read_bytes()
    rate_checks = 0
    for rate in (b"24:1", b"30000:1001"):
        header, payload = source.split(b"\n", 1)
        header = re.sub(rb"F\d+:\d+", b"F" + rate, header)
        rate_input = build_root / ("rate-" + rate.decode().replace(":", "-") + ".y4m")
        rate_input.write_bytes(header + b"\n" + payload)
        for combo, cli in binaries.items():
            for mode in ("l20", "v20"):
                out = build_root / "rate.hzv"
                decoded = build_root / "rate-decoded.y4m"
                encode(cli, (str(rate_input), mode, 75, 4, 4), out)
                run([str(base), "video", "decode", str(out), str(decoded)])
                assert b"F" + rate in decoded.read_bytes().split(b"\n", 1)[0].split(), (rate, combo, mode)
                rate_checks += 1

    # A gradient plus a one-level temporal offset makes SAD and Rice disagree.
    # This asserts that the experiment is actually exercised, without locking
    # the test to a particular file-size constant.
    cur = bytes(160 - x - y - int(x >= 8) - int(y >= 8)
                for y in range(32) for x in range(32))
    prev = bytes(v - 1 for v in cur)
    uv = bytes([128]) * 512
    rice_input = build_root / "rice-divergence.y4m"
    rice_input.write_bytes(b"YUV4MPEG2 W32 H32 F30:1 Ip C420jpeg\nFRAME\n" +
                           prev + uv + b"FRAME\n" + cur + uv)
    lossless_sha[str(rice_input)] = hashlib.sha256(prev + uv + cur + uv).hexdigest()
    cases = [*CASES, (str(rice_input), "l20", 80, 2, 2)]
    reference = args.reference_cli.resolve() if args.reference_cli else None
    rows = []
    for index, case in enumerate(cases):
        outputs = {}
        for combo in combos:
            label = "".join(map(str, combo))
            out = build_root / f"case-{index}-{label}.hzv"
            data = encode(binaries[combo], case, out)
            # The unchanged decoder must accept every encoder experiment.
            decoded = verify(base, out)
            assert decoded == verify(binaries[combo], out), (case, combo, "decoder disagreement")
            if case[1].startswith("l"):
                assert decoded[1] == lossless_sha[case[0]], (case, combo, "lossless mismatch")
            outputs[combo] = data
        if reference:
            reference_bytes = encode(reference, case, build_root / f"reference-{index}.hzv")
            assert outputs[(0, 0, 0)] == reference_bytes, (case, "default bytes changed")
        for rd, rice, copy in combos:
            canonical = (0, rice, 0) if case[1].startswith("l") else (rd, 0, 0)
            assert outputs[(rd, rice, copy)] == outputs[canonical], (case, "flags interfere or copy output differs")
            if case[1].startswith("l"):
                assert len(outputs[(rd, rice, copy)]) <= len(outputs[(0, 0, 0)]), (case, "Rice grew file")
        if case[0] == str(rice_input):
            assert len(outputs[(0, 1, 0)]) < len(outputs[(0, 0, 0)]), "Rice fixture did not exercise improvement"
        rows.append({"input": case[0], "mode": case[1], "gop": case[3],
                     "bytes": {"".join(map(str, k)): len(v) for k, v in outputs.items()}})
    report = {"flag_order": list(FLAGS), "combinations": len(combos),
              "golden_decoder_checks": golden_count, "encoded_cases": len(cases) * len(combos),
              "frame_rate_checks": rate_checks,
              "unmodified_reference_cli": str(reference) if reference else None, "results": rows}
    report_path = build_root / "results.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"PASS: {golden_count} golden decodes, {len(cases) * len(combos)} encodes, {rate_checks} frame-rate checks, 8 flag combinations")
    print(report_path)


if __name__ == "__main__":
    main()
