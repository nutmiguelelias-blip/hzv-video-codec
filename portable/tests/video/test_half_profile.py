"""Black-box checks for HZVH signaling, compatibility, seeking and pipes."""
from pathlib import Path
import argparse
import struct
import subprocess
import tempfile
import zlib


VECTORS = Path(__file__).resolve().parent


def run(cli, *args, data=None, reject=False):
    p = subprocess.run([str(cli), "video", *map(str, args)], input=data, capture_output=True, timeout=30)
    if reject:
        if p.returncode != 1 or b"fail" not in p.stderr.lower():
            raise AssertionError(f"Expected clean rejection: {args}, rc={p.returncode}, {p.stderr!r}")
    elif p.returncode:
        raise AssertionError(f"{args}: {p.stderr!r}")
    return p.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cli", type=Path)
    ap.add_argument("--previous", type=Path)
    args = ap.parse_args()
    cli = args.cli.resolve()
    odd = VECTORS / "in_321x181_420.y4m"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        half = root / "half.hzv"
        integer = root / "integer.hzv"
        altered = root / "altered.hzv"
        for source in (odd, VECTORS/"in_64x48_420_multicut.y4m"):
            enc = ["--quality", 75, "--gop", 2]
            run(cli, "encode", source, integer, *enc)
            run(cli, "encode", source, half, "--mode", "vhalf", *enc)
            before, after = integer.read_bytes(), half.read_bytes()
            assert before[5] == 4 and b"HZV3" in before
            assert after[5] == 128 and b"HZVH" in after
            info = run(cli, "info", half)
            assert b"mode=vhalf(128)" in info and b"has_index=1" in info
            current = run(cli, "decode", half, "-")
            assert current != run(cli, "decode", integer, "-"), "Motion fixture did not exercise HZVH"
            if args.previous:
                old = root / "original.hzv"
                run(args.previous, "encode", source, old, *enc)
                assert old.read_bytes() == before
                run(args.previous, "verify", half, reject=True)

            # Changing the mode byte must not silently reinterpret vectors.
            # Recompute only the outer header CRC so the mode/tag check is exercised.
            for stream, mode in [(before, 128), (after, 4), (after, 129)]:
                raw = bytearray(stream)
                raw[5] = mode
                struct.pack_into("<I", raw, 48, zlib.crc32(raw[:48]))
                altered.write_bytes(raw)
                run(cli, "verify", altered, reject=True)

            # Incompatible formats are rejected even with valid CRCs, and a
            # metadata override must not enable a different reconstruction path.
            for fmt in (1, 2, 3):
                raw = bytearray(after)
                raw[6] = fmt
                struct.pack_into("<I", raw, 48, zlib.crc32(raw[:48]))
                altered.write_bytes(raw)
                run(cli, "verify", altered, reject=True)
            raw = bytearray(after)
            assert raw[52:56] == b"HZVM"
            end = 60 + struct.unpack_from("<I", raw, 56)[0]
            assert b"yuv420p" in raw[60:end]
            raw[60:end] = raw[60:end].replace(b"yuv420p", b"yuv444p")
            struct.pack_into("<I", raw, end, zlib.crc32(raw[52:end]))
            altered.write_bytes(raw)
            run(cli, "verify", altered, reject=True)
            damaged = bytearray(after)
            damaged[after.index(b"HZVH")+12] ^= 1
            altered.write_bytes(damaged)
            run(cli, "verify", altered, reject=True)

            source_bytes = source.read_bytes()
            piped = run(cli, "encode", "-", "-", "--mode", "vhalf", *enc, data=source_bytes)
            assert run(cli, "decode", "-", "-", data=piped) == current

            # With all frames intra the profile must leave reconstruction unchanged.
            run(cli, "encode", source, integer, "--mode", "v20", "--gop", 1)
            run(cli, "encode", source, half, "--mode", "vhalf", "--gop", 1)
            assert run(cli, "decode", half, "-") == run(cli, "decode", integer, "-")

        for fmt in ["420p10", "422", "444"]:
            run(cli, "encode", VECTORS / f"in_64x48_{fmt}.y4m", half, "--mode", "vhalf", reject=True)

        run(cli, "encode", VECTORS/"in_64x48_420_multicut.y4m", half,
            "--mode", "vhalf", "--gop", 3, "--vfr")
        full = run(cli, "decode", half, "-")
        start = full.index(b"\n")+1
        stride = len(b"FRAME\n") + 64*48*3//2
        assert len(full) == start+12*stride
        # [0.125, 0.275) selects frames 4..8 inclusive at 30 fps.
        part = run(cli, "decode", half, "-", "--ss", "0.125", "--duration", "0.15")
        assert part == full[:start]+full[start+4*stride:start+9*stride], "Indexed seek disagrees with linear decode"
    print("HZVH: modes, format limits, CRC, pipes, odd size, all-intra and seek OK")


if __name__ == "__main__":
    main()
