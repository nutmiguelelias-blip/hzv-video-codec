#!/usr/bin/env python3
"""Build with a host C compiler and verify the checked-in portable vectors.

Uses the existing audio and video harnesses, including malformed input checks.
The separate run_matrix.py remains the cross-target/WASM verification driver.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


PORTABLE = Path(__file__).resolve().parents[1]
FLAGS = "-std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off"


def run(command: list[str]) -> None:
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=PORTABLE, check=True, timeout=300)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--build-dir", type=Path, default=Path("build-host"))
    parser.add_argument("--extra-cflags", default="")
    args = parser.parse_args()
    build = args.build_dir.resolve() if args.build_dir.is_absolute() else PORTABLE / args.build_dir
    flags = shlex.split(FLAGS) + shlex.split(args.extra_cflags)
    run(["make", "-j2", f"CC={args.cc}", f"BUILD_DIR={build}", f"CFLAGS={shlex.join(flags)}", "test"])

    executables = {}
    for kind, source in (("audio", "test_hza_portable.c"), ("video", "test_video_portable.c")):
        executable = build / f"test_{kind}"
        run([args.cc, *flags, "-DHZ_NO_THREADS", "-DHZ_HAVE_HZA", "-DHZV_ENABLE_HZA",
             "-DHZ_HAVE_HZV", "-Iinclude", f"tests/{kind}/{source}", str(build / "libhz.a"),
             "-lm", "-o", str(executable)])
        executables[kind] = str(executable)

    run([executables["audio"], "tests/audio"])
    vectors = json.loads((PORTABLE / "tests/video/REFERENCE-VIDEO.json").read_text())
    for vector in vectors["vectors"]:
        run([executables["video"], "verify", f"tests/video/{vector['hzv_file']}",
             vector["ref_yuv_sha256"]])
    for name in ("vec_l20_8bit_420.hzv", "vec_v20_8bit_multicut.hzv"):
        run([executables["video"], "bitflips", f"tests/video/{name}"])
        run([executables["video"], "fuzz", f"tests/video/{name}"])
    run([args.cc, *flags, "-Iinclude", "-Isrc", "tests/video/test_half_pixel.c",
         str(build / "libhz.a"), "-lm", "-o", str(build / "test_half_pixel")])
    run([str(build / "test_half_pixel")])
    run([sys.executable, "-B", "tests/video/test_half_profile.py", str(build / "hz")])
    print(f"PASS: {args.cc}, all audio and {len(vectors['vectors'])} video reference vectors")


if __name__ == "__main__":
    main()
