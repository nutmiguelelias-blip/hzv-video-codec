#!/usr/bin/env python3
"""
Portable C99 build & verification matrix for libhz (portable/).

- Cross-compiles libhz + hz CLI across 13 targets with:
    -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
  (plus -msse2 -mfpmath=sse on i686; also checks -std=c11 on x86_64).
- Runs built-in selftest, all audio golden vectors (REFERENCE-AUDIO.json),
  all video golden vectors (REFERENCE-VIDEO.json + VFR seek tests),
  external hard criterion (out/numb_tarot_vida_v12.hzv, 1596 frames),
  24 bit-flips on .hza + 24 bit-flips on .hzv, and short truncation/random
  fuzz (0 crashes) on the three executable targets on this Windows host:
    * x86_64-w64-mingw32 (native)
    * i686-w64-mingw32 (WoW64 32-bit)
    * wasm32-wasi (Node 24 node:wasi)
- Writes honest results to portable/tests/PORTABLE-MATRIX.json.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

PORTABLE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = PORTABLE_DIR.parent
INC_DIR = PORTABLE_DIR / "include"
SRC_DIR = PORTABLE_DIR / "src"
CLI_FILE = PORTABLE_DIR / "cli" / "hz_main.c"
BUILD_DIR = PORTABLE_DIR / "build"
AUDIO_DIR = PORTABLE_DIR / "tests" / "audio"
VIDEO_DIR = PORTABLE_DIR / "tests" / "video"
OUT_JSON = Path(__file__).resolve().parent / "PORTABLE-MATRIX.json"
WASI_RUNNER = PORTABLE_DIR / "wasm" / "run_wasi.mjs"

MINGW_BIN = Path(r"D:\Herramientas\llvm-mingw\llvm-mingw-20261117-ucrt-x86_64\bin")
ZIG_EXE = Path(r"D:\Herramientas\zig-0.17.1\zig.exe")

COMMON_FLAGS = [
    "-std=c99",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Werror",
    "-ffp-contract=off",
    "-DHZ_NO_THREADS",
]

TARGETS = [
    {"name": "x86_64-windows", "kind": "mingw", "triple": "x86_64-w64-mingw32", "mode": "exe", "exec": "native", "endian": "little", "extra": []},
    {"name": "i686-windows", "kind": "mingw", "triple": "i686-w64-mingw32", "mode": "exe", "exec": "native", "endian": "little", "extra": ["-msse2", "-mfpmath=sse"]},
    {"name": "wasm32-wasi", "kind": "zig", "triple": "wasm32-wasi", "mode": "exe", "exec": "wasi", "endian": "little", "extra": []},
    {"name": "aarch64-windows", "kind": "mingw", "triple": "aarch64-w64-mingw32", "mode": "exe", "exec": None, "endian": "little", "extra": []},
    {"name": "armv7-windows", "kind": "mingw", "triple": "armv7-w64-mingw32", "mode": "exe", "exec": None, "endian": "little", "extra": []},
    {"name": "aarch64-linux-musl", "kind": "zig", "triple": "aarch64-linux-musl", "mode": "exe", "exec": None, "endian": "little", "extra": []},
    {"name": "arm-linux-musleabihf", "kind": "zig", "triple": "arm-linux-musleabihf", "mode": "exe", "exec": None, "endian": "little", "extra": []},
    {"name": "riscv64-linux-musl", "kind": "zig", "triple": "riscv64-linux-musl", "mode": "exe", "exec": None, "endian": "little", "extra": []},
    {"name": "powerpc64-linux-musl", "kind": "zig", "triple": "powerpc64-linux-musl", "mode": "exe", "exec": None, "endian": "big", "extra": []},
    {"name": "s390x-linux-musl", "kind": "zig", "triple": "s390x-linux-musl", "mode": "exe", "exec": None, "endian": "big", "extra": []},
    {"name": "aarch64-macos", "kind": "zig", "triple": "aarch64-macos", "mode": "obj", "exec": None, "endian": "little", "extra": []},
    {"name": "x86_64-macos", "kind": "zig", "triple": "x86_64-macos", "mode": "obj", "exec": None, "endian": "little", "extra": []},
    {"name": "aarch64-linux-android", "kind": "zig", "triple": "aarch64-linux-android", "mode": "obj", "exec": None, "endian": "little", "extra": []},
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_sources() -> tuple[list[Path], list[str], bool, bool]:
    srcs = [SRC_DIR / "hz_common.c"]
    defs: list[str] = []
    has_hza = False
    has_hzv = False
    if (INC_DIR / "hza.h").is_file():
        hza_srcs = sorted(SRC_DIR.glob("hza_*.c"))
        if hza_srcs:
            srcs.extend(hza_srcs)
            defs.extend(["-DHZ_HAVE_HZA", "-DHZV_ENABLE_HZA"])
            has_hza = True
    if (INC_DIR / "hzv.h").is_file():
        hzv_srcs = sorted(SRC_DIR.glob("hzv_*.c"))
        if hzv_srcs:
            srcs.extend(hzv_srcs)
            defs.append("-DHZ_HAVE_HZV")
            has_hzv = True
    return srcs, defs, has_hza, has_hzv


def compile_target(target: dict[str, Any], srcs: list[Path], defs: list[str], obj_dir: Path) -> dict[str, Any]:
    name = target["name"]
    kind = target["kind"]
    triple = target["triple"]
    mode = target["mode"]
    extra = target["extra"]

    t0 = time.monotonic()
    res: dict[str, Any] = {
        "target": name,
        "triple": triple,
        "endian": target["endian"],
        "mode": mode,
        "compiled": False,
        "warnings_as_errors": True,
        "artifact": None,
        "size_bytes": None,
        "compile_sec": 0.0,
        "compile_error": None,
        "executable_here": target["exec"] is not None,
        "exec_note": "runnable on host" if target["exec"] else "compile-only on this Windows host (no QEMU/WSL/macOS/NDK)",
        "c11_ok": None,
        "selftest_ok": None,
        "version_output": None,
    }

    if kind == "mingw":
        cc = MINGW_BIN / f"{triple}-clang.exe"
        if not cc.is_file():
            res["compile_error"] = f"compiler not found: {cc}"
            return res
        base_cmd = [str(cc)]
    else:
        if not ZIG_EXE.is_file():
            res["compile_error"] = f"zig not found: {ZIG_EXE}"
            return res
        base_cmd = [str(ZIG_EXE), "cc", "-target", triple]

    if mode == "exe":
        if name.endswith("-windows"):
            out_file = BUILD_DIR / f"hz-{name}.exe"
        elif name == "wasm32-wasi":
            out_file = BUILD_DIR / "hz-wasm32-wasi.wasm"
        else:
            out_file = obj_dir / f"hz-{name}"
        cmd = base_cmd + COMMON_FLAGS + extra + defs + [f"-I{INC_DIR}"] + [str(s) for s in srcs] + [str(CLI_FILE), "-lm", "-o", str(out_file)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        res["compile_sec"] = round(time.monotonic() - t0, 3)
        if proc.returncode != 0:
            res["compile_error"] = (proc.stderr or proc.stdout).strip()[:1000]
            return res
        res["compiled"] = True
        res["artifact"] = str(out_file)
        res["size_bytes"] = out_file.stat().st_size if out_file.is_file() else None
    else:
        t_obj_dir = obj_dir / name
        t_obj_dir.mkdir(parents=True, exist_ok=True)
        total_sz = 0
        for s in srcs + [CLI_FILE]:
            out_obj = t_obj_dir / f"{s.stem}.o"
            cmd = base_cmd + COMMON_FLAGS + extra + defs + [f"-I{INC_DIR}", "-c", str(s), "-o", str(out_obj)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                res["compile_sec"] = round(time.monotonic() - t0, 3)
                res["compile_error"] = f"{s.name}: {(proc.stderr or proc.stdout).strip()[:800]}"
                return res
            if out_obj.is_file():
                total_sz += out_obj.stat().st_size
        res["compile_sec"] = round(time.monotonic() - t0, 3)
        res["compiled"] = True
        res["size_bytes"] = total_sz

    if name == "x86_64-windows":
        c11_flags = [("-std=c11" if f == "-std=c99" else f) for f in COMMON_FLAGS]
        c11_out = obj_dir / "hz-x86_64-c11.exe"
        c11_cmd = base_cmd + c11_flags + extra + defs + [f"-I{INC_DIR}"] + [str(s) for s in srcs] + [str(CLI_FILE), "-lm", "-o", str(c11_out)]
        p11 = subprocess.run(c11_cmd, capture_output=True, text=True)
        res["c11_ok"] = (p11.returncode == 0)

    return res


def run_cli(
    target: dict[str, Any],
    artifact: Path,
    args: list[str],
    mounts: dict[str, Path] | None = None,
    timeout: int = 180,
) -> subprocess.CompletedProcess[str]:
    if target["exec"] == "wasi":
        cmd = ["node", str(WASI_RUNNER), str(artifact)]
        if mounts:
            for guest, host in mounts.items():
                cmd.extend(["--mount", f"{guest}={host}"])
        cmd.extend(args)
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return subprocess.run([str(artifact)] + args, capture_output=True, text=True, timeout=timeout)


def map_path(target: dict[str, Any], guest_prefix: str, base_dir: Path, rel: str) -> str:
    if target["exec"] == "wasi":
        return f"{guest_prefix}/{rel.replace(chr(92), '/')}"
    return str(base_dir / rel)


def run_audio_vectors(target: dict[str, Any], artifact: Path, tmp_dir: Path) -> dict[str, Any]:
    ref_path = AUDIO_DIR / "REFERENCE-AUDIO.json"
    if not ref_path.is_file():
        return {"status": "missing"}
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    vecs = ref.get("vectors", [])
    mounts = {"/aud": AUDIO_DIR, "/work": tmp_dir}

    dec_ok = 0
    enc_ok = 0
    enc_total = 0
    ver_ok = 0
    failures: list[str] = []

    for v in vecs:
        name = v["name"]
        kind = v["kind"]
        raw_out = tmp_dir / f"_tmp_{name}.raw"
        raw_arg = map_path(target, "/work", tmp_dir, raw_out.name)
        if kind == "hza2":
            in_rel = v["hza_file"]
            in_arg = map_path(target, "/aud", AUDIO_DIR, in_rel)
            pv = run_cli(target, artifact, ["audio", "verify", in_arg], mounts=mounts, timeout=60)
            if pv.returncode == 0:
                ver_ok += 1
            else:
                failures.append(f"{name}:verify rc={pv.returncode}")
            pd = run_cli(target, artifact, ["audio", "decode", in_arg, raw_arg, "--raw"], mounts=mounts, timeout=60)
            if pd.returncode == 0 and raw_out.is_file() and sha256_file(raw_out) == v["raw_sha256"]:
                dec_ok += 1
            else:
                failures.append(f"{name}:decode mismatch")
            raw_out.unlink(missing_ok=True)

            # Encode WAV -> HZA2 and compare byte-exact SHA-256
            enc_total += 1
            wav_arg = map_path(target, "/aud", AUDIO_DIR, v["wav_file"])
            hza_out = tmp_dir / f"_tmp_{name}.hza"
            hza_arg = map_path(target, "/work", tmp_dir, hza_out.name)
            bf = str(v.get("block_frames", 32768))
            pe = run_cli(target, artifact, ["audio", "encode", wav_arg, hza_arg, "--block-frames", bf], mounts=mounts, timeout=60)
            if pe.returncode == 0 and hza_out.is_file() and sha256_file(hza_out) == v["ref_hza_sha256"]:
                enc_ok += 1
            else:
                failures.append(f"{name}:encode mismatch")
            hza_out.unlink(missing_ok=True)
        else:
            in_rel = v["hz2_file"]
            in_arg = map_path(target, "/aud", AUDIO_DIR, in_rel)
            pv = run_cli(target, artifact, ["audio", "verify", in_arg], mounts=mounts, timeout=60)
            if pv.returncode == 0:
                ver_ok += 1
            else:
                failures.append(f"{name}:verify rc={pv.returncode}")
            pd = run_cli(target, artifact, ["audio", "decode", in_arg, raw_arg, "--raw"], mounts=mounts, timeout=60)
            if pd.returncode == 0 and raw_out.is_file() and sha256_file(raw_out) == v["raw_sha256"]:
                dec_ok += 1
            else:
                failures.append(f"{name}:decode mismatch")
            raw_out.unlink(missing_ok=True)

    return {
        "status": "PASS" if (dec_ok == len(vecs) and enc_ok == enc_total and ver_ok == len(vecs)) else "FAIL",
        "decode_ok": dec_ok,
        "decode_total": len(vecs),
        "encode_byte_exact_ok": enc_ok,
        "encode_total": enc_total,
        "verify_ok": ver_ok,
        "verify_total": len(vecs),
        "failures": failures[:10],
    }


def parse_sha_frames(output: str) -> tuple[str | None, int | None]:
    m_sha = re.search(r"yuv_sha256=([0-9a-f]{64})", output)
    m_fr = re.search(r"frames=(\d+)", output)
    return (m_sha.group(1) if m_sha else None, int(m_fr.group(1)) if m_fr else None)


def run_video_vectors(target: dict[str, Any], artifact: Path) -> dict[str, Any]:
    ref_path = VIDEO_DIR / "REFERENCE-VIDEO.json"
    if not ref_path.is_file():
        return {"status": "missing"}
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    vecs = ref.get("vectors", [])
    mounts = {"/vid": VIDEO_DIR}

    dec_ok = 0
    ver_ok = 0
    seek_ok = 0
    seek_total = 0
    failures: list[str] = []

    for v in vecs:
        name = v["name"]
        in_arg = map_path(target, "/vid", VIDEO_DIR, v["hzv_file"])
        pv = run_cli(target, artifact, ["video", "verify", in_arg], mounts=mounts, timeout=120)
        sha, fr = parse_sha_frames(pv.stdout)
        if pv.returncode == 0:
            ver_ok += 1
        else:
            failures.append(f"{name}:verify rc={pv.returncode}")
        if pv.returncode == 0 and sha == v["ref_yuv_sha256"] and fr == v["frames"]:
            dec_ok += 1
        else:
            failures.append(f"{name}:sha={sha} exp={v['ref_yuv_sha256']} fr={fr}")

        for st in v.get("seek_tests", []):
            seek_total += 1
            args = ["video", "decode", in_arg, "-", "--sha256-only", "--ss", str(st["ss"])]
            if st.get("duration") is not None:
                args.extend(["--duration", str(st["duration"])])
            ps = run_cli(target, artifact, args, mounts=mounts, timeout=60)
            s_sha, s_fr = parse_sha_frames(ps.stdout)
            if ps.returncode == 0 and s_sha == st["ref_yuv_sha256"] and s_fr == st["frames"]:
                seek_ok += 1
            else:
                failures.append(f"{name}:seek({st['ss']}) sha={s_sha} fr={s_fr}")

    return {
        "status": "PASS" if (dec_ok == len(vecs) and ver_ok == len(vecs) and seek_ok == seek_total) else "FAIL",
        "decode_ok": dec_ok,
        "decode_total": len(vecs),
        "verify_ok": ver_ok,
        "verify_total": len(vecs),
        "seek_ok": seek_ok,
        "seek_total": seek_total,
        "failures": failures[:10],
    }


def run_hard_criterion(target: dict[str, Any], artifact: Path) -> dict[str, Any]:
    ref_path = VIDEO_DIR / "REFERENCE-VIDEO.json"
    if not ref_path.is_file():
        return {"status": "missing"}
    ext = json.loads(ref_path.read_text(encoding="utf-8")).get("external_hard_criterion")
    if not ext:
        return {"status": "missing"}
    hzv_path = REPO_DIR / ext["path"]
    if not hzv_path.is_file():
        return {"status": "file_missing", "path": str(hzv_path)}

    mounts = {"/ext": hzv_path.parent}
    in_arg = map_path(target, "/ext", hzv_path.parent, hzv_path.name)
    t0 = time.monotonic()
    p = run_cli(target, artifact, ["video", "decode", in_arg, "-", "--sha256-only"], mounts=mounts, timeout=300)
    dt = time.monotonic() - t0
    sha, fr = parse_sha_frames(p.stdout)
    ok = (p.returncode == 0 and sha == ext["ref_yuv_sha256"] and fr == ext["frames"])
    return {
        "status": "PASS" if ok else "FAIL",
        "frames": fr,
        "expected_frames": ext["frames"],
        "yuv_sha256": sha,
        "expected_sha256": ext["ref_yuv_sha256"],
        "elapsed_sec": round(dt, 3),
        "fps": round(fr / dt, 2) if (fr and dt > 0) else 0.0,
    }


def check_bitflips_and_fuzz(
    target: dict[str, Any],
    artifact: Path,
    sample_files: list[tuple[str, Path]],
    tmp_dir: Path,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bitflips_total": 0,
        "bitflips_rejected": 0,
        "bitflip_details": [],
        "fuzz_total": 0,
        "fuzz_crashes": 0,
    }
    rng = random.Random(20261219)
    mounts = {"/work": tmp_dir}

    for kind, src_file in sample_files:
        data = src_file.read_bytes()
        if len(data) < 32:
            continue
        sub = "audio" if kind == "audio" else "video"
        flips = 0
        rejected = 0
        for i in range(24):
            pos = int((i * (len(data) - 1)) / 23) if i < 23 else len(data) - 1
            bit = 1 << (i % 8)
            mut = bytearray(data)
            mut[pos] ^= bit
            mut_path = tmp_dir / f"_tmp_bf_{kind}_{i}{src_file.suffix}"
            mut_path.write_bytes(mut)
            guest_arg = map_path(target, "/work", tmp_dir, mut_path.name)
            proc = run_cli(target, artifact, [sub, "verify", guest_arg], mounts=mounts, timeout=30)
            flips += 1
            if proc.returncode != 0 and 0 < proc.returncode < 128:
                rejected += 1
            mut_path.unlink(missing_ok=True)
        out["bitflips_total"] += flips
        out["bitflips_rejected"] += rejected
        out["bitflip_details"].append({"kind": kind, "file": src_file.name, "rejected": rejected, "total": flips})

        for i in range(30):
            if i < 15:
                cut = rng.randint(0, max(1, min(len(data) - 1, 256 if i < 8 else len(data) - 1)))
                payload = data[:cut]
            else:
                payload = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 200)))
            fz_path = tmp_dir / f"_tmp_fz_{kind}_{i}{src_file.suffix}"
            fz_path.write_bytes(payload)
            guest_arg = map_path(target, "/work", tmp_dir, fz_path.name)
            proc = run_cli(target, artifact, [sub, "verify", guest_arg], mounts=mounts, timeout=30)
            out["fuzz_total"] += 1
            if proc.returncode < 0 or proc.returncode >= 128 or proc.returncode in (0xC0000005, 0xC00000FD):
                out["fuzz_crashes"] += 1
            fz_path.unlink(missing_ok=True)

    return out


def main() -> int:
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    srcs, defs, has_hza, has_hzv = collect_sources()
    print(f"libhz sources ({len(srcs)} files): {[s.name for s in srcs]}")
    print(f"features: hza={has_hza}, hzv={has_hzv}")

    report: dict[str, Any] = {
        "schema": "libhz-portable-matrix-v1",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "flags": COMMON_FLAGS,
        "i686_extra_flags": ["-msse2", "-mfpmath=sse"],
        "features": {"hza": has_hza, "hzv": has_hzv},
        "targets": [],
        "verification": {},
    }

    sample_files: list[tuple[str, Path]] = []
    hza_sample = AUDIO_DIR / "vectors" / "s2_pcm16_44k.hza"
    if not hza_sample.is_file():
        cands = sorted((AUDIO_DIR / "vectors").glob("*.hza")) if (AUDIO_DIR / "vectors").is_dir() else []
        if cands:
            hza_sample = cands[0]
    if hza_sample.is_file():
        sample_files.append(("audio", hza_sample))
    hzv_sample = VIDEO_DIR / "vec_v20_8bit_multicut.hzv"
    if hzv_sample.is_file():
        sample_files.append(("video", hzv_sample))

    with tempfile.TemporaryDirectory(prefix="_tmp_hz_matrix_", dir=str(PORTABLE_DIR)) as tmp_s:
        tmp_dir = Path(tmp_s)
        obj_dir = tmp_dir / "objs"
        obj_dir.mkdir(parents=True, exist_ok=True)

        for target in TARGETS:
            print(f"[compile] {target['name']} ({target['triple']})...")
            tres = compile_target(target, srcs, defs, obj_dir)
            if tres["compiled"] and target["exec"] is not None and tres["artifact"] is not None:
                art = Path(tres["artifact"])
                pv = run_cli(target, art, ["version"])
                tres["version_output"] = (pv.stdout or pv.stderr).strip()
                ps = run_cli(target, art, ["selftest"])
                tres["selftest_ok"] = (ps.returncode == 0)
                print(f"  -> OK ({tres['compile_sec']}s) | selftest={'PASS' if tres['selftest_ok'] else 'FAIL'}")

                vrec: dict[str, Any] = {}
                if has_hza:
                    print(f"  [audio] {target['name']}...")
                    vrec["audio"] = run_audio_vectors(target, art, tmp_dir)
                    a = vrec["audio"]
                    print(f"    -> {a['status']} dec={a.get('decode_ok')}/{a.get('decode_total')} enc={a.get('encode_byte_exact_ok')}/{a.get('encode_total')}")
                if has_hzv:
                    print(f"  [video] {target['name']}...")
                    vrec["video"] = run_video_vectors(target, art)
                    v = vrec["video"]
                    print(f"    -> {v['status']} dec={v.get('decode_ok')}/{v.get('decode_total')} seek={v.get('seek_ok')}/{v.get('seek_total')}")
                    if target["name"] == "x86_64-windows":
                        print(f"  [hard-criterion] {target['name']} numb_tarot_vida_v12.hzv (1596f)...")
                        hc = run_hard_criterion(target, art)
                        vrec["hard_criterion_1596f"] = hc
                        print(f"    -> {hc['status']} frames={hc.get('frames')} fps={hc.get('fps')} ({hc.get('elapsed_sec')}s)")
                if sample_files:
                    print(f"  [robustness] {target['name']} bit-flips + fuzz...")
                    rb = check_bitflips_and_fuzz(target, art, sample_files, tmp_dir)
                    vrec["robustness"] = rb
                    print(f"    -> bitflips={rb['bitflips_rejected']}/{rb['bitflips_total']} fuzz_crashes={rb['fuzz_crashes']}/{rb['fuzz_total']}")
                report["verification"][target["name"]] = vrec
            else:
                print(f"  -> {'OK (compile-only)' if tres['compiled'] else 'FAIL'} ({tres['compile_sec']}s)")
            report["targets"].append(tres)

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    compiled_ok = sum(1 for t in report["targets"] if t["compiled"])
    exec_ok = sum(1 for t in report["targets"] if t["selftest_ok"] is True)
    print(f"\nSummary: compiled={compiled_ok}/{len(TARGETS)}, selftest_exec_ok={exec_ok}/3")
    print(f"Wrote {OUT_JSON}")
    return 0 if compiled_ok == len(TARGETS) and exec_ok == 3 else 1


if __name__ == "__main__":
    raise SystemExit(main())
