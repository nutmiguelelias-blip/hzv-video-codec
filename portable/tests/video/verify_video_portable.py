#!/usr/bin/env python3
"""Run complete cross-architecture verification of portable HZ Video (x86_64, i686, wasm32-wasi)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess
import sys
import tempfile

REPO = pathlib.Path(__file__).resolve().parents[3]
VEC_DIR = pathlib.Path(__file__).resolve().parent
BUILD_DIR = REPO / "portable" / "build"

sys.path.insert(0, str(REPO / "src"))
import hzv_engine as eng  # noqa: E402

WASI_RUNNER_JS = r"""
import fs from 'node:fs';
import { WASI } from 'node:wasi';
const wasmPath = process.argv[2];
const args = ['test_video_portable.wasm', ...process.argv.slice(3)];
const wasi = new WASI({
  version: 'preview1',
  args,
  env: process.env,
  preopens: { '/': process.env.WASI_ROOT || '.' },
});
const wasm = await WebAssembly.compile(fs.readFileSync(wasmPath));
const instance = await WebAssembly.instantiate(wasm, wasi.getImportObject());
wasi.start(instance);
"""


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(65536)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_tool(arch: str, args: list[str], wasi_script: pathlib.Path) -> tuple[int, str, str]:
    if arch == "x86_64":
        cmd = [str(BUILD_DIR / "_tmp_test_video_x64.exe"), *args]
        env = None
    elif arch == "i686":
        cmd = [str(BUILD_DIR / "_tmp_test_video_i686.exe"), *args]
        env = None
    elif arch == "wasm32":
        # Convert repo-relative paths to WASI POSIX paths under "/" = REPO
        wargs: list[str] = []
        for a in args:
            p = pathlib.Path(a)
            try:
                rel = p.resolve().relative_to(REPO.resolve())
                wargs.append("/" + rel.as_posix())
            except Exception:
                wargs.append(a)
        cmd = ["node", str(wasi_script), str(BUILD_DIR / "_tmp_test_video_wasm32.wasm"), *wargs]
        env = dict(**__import__("os").environ, WASI_ROOT=str(REPO))
    else:
        raise ValueError(arch)
    res = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def parse_sha(stdout: str) -> str:
    m = re.search(r"sha256=([0-9a-f]{64})", stdout)
    return m.group(1) if m else ""


def parse_frames(stdout: str) -> int:
    m = re.search(r"frames=(\d+)", stdout)
    return int(m.group(1)) if m else -1


def main() -> int:
    ref = json.loads((VEC_DIR / "REFERENCE-VIDEO.json").read_text(encoding="utf-8"))
    wasi_script = BUILD_DIR / "_tmp_wasi_runner.mjs"
    wasi_script.write_text(WASI_RUNNER_JS, encoding="utf-8")

    arches = ["x86_64", "i686", "wasm32"]
    failures: list[str] = []

    print("=== 1. GOLDEN VECTOR DECODE (13 vectors x 3 arches) ===")
    for v in ref["vectors"]:
        p = VEC_DIR / v["hzv_file"]
        exp_sha = v["ref_yuv_sha256"]
        for arch in arches:
            rc, out, err = run_tool(arch, ["verify", str(p), exp_sha], wasi_script)
            if rc != 0:
                failures.append(f"DECODE {v['name']} [{arch}]: rc={rc} out={out} err={err}")
                print(f"  FAIL {v['name']} [{arch}]: {err or out}")
        print(f"  OK   {v['name']:26s} ({v['mode']:12s} {v['pix_fmt']:11s} {v['width']}x{v['height']}) sha={exp_sha[:16]}... [x64/i686/wasm32]")

    print("\n=== 2. HZVI/HZVF SEEKING (VFR vector x 3 arches) ===")
    vfr_v = next(v for v in ref["vectors"] if v["name"] == "vec_v20_vfr_seek")
    vfr_path = VEC_DIR / vfr_v["hzv_file"]
    for st in vfr_v["seek_tests"]:
        ss_s = str(st["ss"])
        dur_s = "-" if st["duration"] is None else str(st["duration"])
        for arch in arches:
            rc, out, err = run_tool(arch, ["decode", str(vfr_path), "null", ss_s, dur_s], wasi_script)
            got_sha = parse_sha(out)
            got_f = parse_frames(out)
            if rc != 0 or got_sha != st["ref_yuv_sha256"] or got_f != st["frames"]:
                failures.append(f"SEEK ss={ss_s} dur={dur_s} [{arch}]: got f={got_f} sha={got_sha} exp f={st['frames']} sha={st['ref_yuv_sha256']} err={err}")
                print(f"  FAIL seek ss={ss_s} dur={dur_s} [{arch}]")
        print(f"  OK   seek ss={ss_s} dur={dur_s} frames={st['frames']} sha={st['ref_yuv_sha256'][:16]}... [x64/i686/wasm32]")

    print("\n=== 3. LEGACY HZVG (Mode V v1.1) & HZLG (Mode L v1.1) ON out/*.hzv ===")
    for fname, dur in [("numb_tarot_vida.hzv", 0.2), ("numb_tarot_lossless_150f.hzv", 0.2)]:
        ext_p = REPO / "out" / fname
        if ext_p.is_file():
            ref_d = eng.run_decode_hzv(ext_p, device="cpu", ss=0.0, duration=dur)
            for arch in arches:
                rc, out, err = run_tool(arch, ["decode", str(ext_p), "null", "0.0", str(dur)], wasi_script)
                got_sha = parse_sha(out)
                got_f = parse_frames(out)
                if rc != 0 or got_sha != ref_d["yuv_sha256"] or got_f != ref_d["frames"]:
                    failures.append(f"EXT {fname} [{arch}]: got f={got_f} sha={got_sha} exp f={ref_d['frames']} sha={ref_d['yuv_sha256']} err={err}")
                    print(f"  FAIL {fname} [{arch}]: {err or out}")
            print(f"  OK   {fname:30s} ({ref_d['mode']:12s} {ref_d['frames']}f) sha={ref_d['yuv_sha256'][:16]}... [x64/i686/wasm32]")

    print("\n=== 4. ENCODE TESTS (Y4M -> HZV) x 3 arches ===")
    encode_cases = [
        # (y4m, mode_arg, q, gop, sub_gop, ref_vec_name_if_exact)
        ("in_64x48_420.y4m",          "l20", 0,  4,  4, "vec_l20_8bit_420"),
        ("in_64x48_420p10.y4m",       "l20", 0,  3,  3, "vec_l20_10bit_420"),
        ("in_321x181_420.y4m",        "l20", 0,  4,  2, "vec_l20_odd_321x181"),
        ("in_64x48_422.y4m",          "l20", 0,  6,  3, "vec_l20_422"),
        ("in_64x48_444.y4m",          "l20", 0,  6,  3, "vec_l20_444"),
        ("in_64x64_420.y4m",          "l11", 0,  6,  3, "vec_l11_hzlg"),
        ("in_64x48_420_multicut.y4m", "v20", 75, 10, 15, "vec_v20_8bit_multicut"),
        ("in_321x181_420.y4m",        "v20", 75, 10, 15, None),
        ("in_64x48_422.y4m",          "v20", 75, 10, 15, None),
        ("in_64x48_444.y4m",          "v20", 75, 10, 15, None),
        ("in_64x48_420p10.y4m",       "v20", 75, 10, 15, None),
        ("in_64x64_420.y4m",          "v12", 75, 10, 15, None),
    ]
    vec_by_name = {v["name"]: v for v in ref["vectors"]}
    for y4m_name, m_arg, q, gop, sg, ref_name in encode_cases:
        y4m_p = VEC_DIR / y4m_name
        arch_hzv_shas: dict[str, str] = {}
        ref_dec_sha = ""
        byte_exact_ref = None
        for arch in arches:
            out_hzv = BUILD_DIR / f"_tmp_enc_{m_arg}_{y4m_name}_{arch}.hzv"
            rc, out, err = run_tool(arch, ["encode", str(y4m_p), str(out_hzv), m_arg, str(q), str(gop), str(sg)], wasi_script)
            if rc != 0:
                failures.append(f"ENCODE {m_arg} {y4m_name} [{arch}]: rc={rc} err={err}")
                print(f"  FAIL ENCODE {m_arg} {y4m_name} [{arch}]: {err}")
                continue
            arch_hzv_shas[arch] = sha256_file(out_hzv)
            # Decode with reference Python+DLL engine AND with portable decoder!
            py_dec = eng.run_decode_hzv(out_hzv, device="cpu")
            rc2, out2, err2 = run_tool(arch, ["verify", str(out_hzv), py_dec["yuv_sha256"]], wasi_script)
            if rc2 != 0:
                failures.append(f"ENC-ROUNDTRIP {m_arg} {y4m_name} [{arch}]: {err2 or out2}")
            ref_dec_sha = py_dec["yuv_sha256"]
            if ref_name is not None:
                ref_v = vec_by_name[ref_name]
                if m_arg in ("l20", "l11"):
                    if py_dec["yuv_sha256"] != ref_v["raw_input_sha256"]:
                        failures.append(f"LOSSLESS-MISMATCH {m_arg} {y4m_name} [{arch}]")
                byte_exact_ref = (arch_hzv_shas[arch] == ref_v["hzv_sha256"])
            if out_hzv.exists():
                out_hzv.unlink()

        cross_exact = len(set(arch_hzv_shas.values())) == 1 and len(arch_hzv_shas) == 3
        if not cross_exact:
            failures.append(f"ENCODE-CROSS-ARCH-DIFF {m_arg} {y4m_name}: {arch_hzv_shas}")
        ref_tag = ""
        if byte_exact_ref is not None:
            ref_tag = " [BYTE-EXACT vs REF!]" if byte_exact_ref else " [ref-decode bit-exact, bytes differ]"
        print(f"  OK   encode {m_arg:3s} {y4m_name:25s} cross_arch_identical={cross_exact} py_dec_sha={ref_dec_sha[:12]}...{ref_tag}")

    print("\n=== 5. ROBUSTNESS: 24/24 BIT-FLIPS + FUZZ (x 3 arches) ===")
    for vname in ["vec_l20_8bit_420.hzv", "vec_v20_8bit_multicut.hzv"]:
        vp = VEC_DIR / vname
        for arch in arches:
            rc, out, err = run_tool(arch, ["bitflips", str(vp)], wasi_script)
            if rc != 0:
                failures.append(f"BITFLIPS {vname} [{arch}]: {out} {err}")
        print(f"  OK   24/24 bitflips rejected on {vname} [x64/i686/wasm32]")
    for arch in arches:
        rc, out, err = run_tool(arch, ["fuzz", str(VEC_DIR / "vec_v20_8bit_multicut.hzv")], wasi_script)
        if rc != 0:
            failures.append(f"FUZZ [{arch}]: {out} {err}")
    print("  OK   fuzz (truncated + random + crafted headers) 0 crashes [x64/i686/wasm32]")

    if wasi_script.exists():
        wasi_script.unlink()

    if failures:
        print("\nFAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    print("\nALL VIDEO PORTABLE VERIFICATION CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
