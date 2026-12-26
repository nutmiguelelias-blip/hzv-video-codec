"""Synthetic HZV corpus and evaluation; no network, external media, or audio.

python -m experiments.vida.bench generate --output /path --width 256 --frames 8
python -m experiments.vida.bench evaluate --reference a.y4m --candidate b.y4m --metadata clip.json
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "hzv-vida-lego-1"
FAMILIES = ("static", "motion", "cuts")
SPLIT_SEEDS = {"dev": 290173, "exam": 831527}


def _vendor_module(name):
    path = HERE / "vendor" / "vida-forge" / "vida_forge" / (name + ".py")
    spec = importlib.util.spec_from_file_location("hzv_forge_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _node(request):
    run = subprocess.run(["node", str(HERE / "carta.cjs")],
                         input=json.dumps(request), text=True, capture_output=True)
    if run.returncode:
        raise RuntimeError("Carta adapter failed: " + run.stderr.strip())
    return json.loads(run.stdout)


def _save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _bits(namespace, n):
    # Same SHA-256/bit order construction as carta.cjs target; round-trip tested.
    values = []
    counter = 0
    while len(values) < n*n:
        chunk = hashlib.sha256(f"{namespace}/tile/{n}/{counter}".encode()).digest()
        values.extend((byte >> bit) & 1 for byte in chunk for bit in range(7, -1, -1))
        counter += 1
    return np.asarray(values[:n*n], dtype=np.uint8).reshape(n, n)


def write_y4m(path, frames, *, fps=24):
    """Write unambiguous grayscale, full-range 8-bit 4:2:0 Y4M test material."""
    frames = iter(frames)
    first = next(frames)
    height, width = first.shape
    if width % 2 or height % 2 or first.dtype != np.uint8:
        raise ValueError("Even uint8 Y planes required")
    uv = bytes([128]) * (width*height//2)
    with open(path, "wb") as target:
        target.write(f"YUV4MPEG2 W{width} H{height} F{fps}:1 Ip A1:1 C420jpeg XCOLORRANGE=FULL\n".encode())
        def write(y):
            if y.shape != first.shape or y.dtype != np.uint8:
                raise ValueError("Frame shape/dtype mismatch")
            target.write(b"FRAME\n" + y.tobytes() + uv)
        write(first)
        for y in frames:
            write(y)


def read_y4m(path):
    """Strict experiment reader for 8-bit 4:2:0, including per-frame tags."""
    with open(path, "rb") as source:
        header = source.readline(8192)
        if not header.startswith(b"YUV4MPEG2 ") or not header.endswith(b"\n"):
            raise ValueError("Invalid Y4M header")
        tokens = header.decode("ascii").strip().split()[1:]
        tags = {token[0]: token[1:] for token in tokens if token[0] != "X"}
        range_tags = [token.split("=", 1)[1] for token in tokens if token.startswith("XCOLORRANGE=")]
        if len(set(range_tags)) > 1:
            raise ValueError("Conflicting Y4M color-range tags")
        color_range = range_tags[0] if range_tags else "unspecified"
        if color_range not in ("FULL", "LIMITED", "unspecified"):
            raise ValueError("Unsupported Y4M color-range tag")
        width, height = int(tags["W"]), int(tags["H"])
        if width < 8 or height < 8 or width % 2 or height % 2:
            raise ValueError("Only positive even dimensions >=8 supported")
        if tags.get("C", "420jpeg") not in ("420", "420jpeg", "420mpeg2", "420paldv"):
            raise ValueError("Evaluation supports 8-bit 4:2:0 only; no silent conversion")
        frame_bytes = width*height*3//2
        result = []
        while True:
            mark = source.readline(8192)
            if not mark:
                break
            if not (mark == b"FRAME\n" or mark.startswith(b"FRAME ") and mark.endswith(b"\n")):
                raise ValueError("Invalid/truncated frame marker")
            data = source.read(frame_bytes)
            if len(data) != frame_bytes:
                raise ValueError("Truncated Y4M frame")
            p = np.frombuffer(data, np.uint8)
            ysize = width*height
            result.append((p[:ysize].reshape(height,width),
                           p[ysize:ysize+ysize//4].reshape(height//2,width//2),
                           p[ysize+ysize//4:].reshape(height//2,width//2)))
        return {"width":width,"height":height,"fps":tags.get("F"),
                "color_range":color_range}, result


def generate_corpus(output, *, width=256, frames=8, splits=("dev", "exam"), fps=24):
    """Return manifest and write three procedural families per disjoint split.

    Development and exam have distinct seeds AND Carta bit patterns. This is a
    public deterministic holdout, not a blind challenge or natural-video corpus.
    """
    if width < 128 or width > 1024 or width % 32:
        raise ValueError("width must be a multiple of 32 in 128..1024")
    if frames < 2 or frames > 1000 or fps <= 0:
        raise ValueError("Require 2..1000 frames and positive fps")
    if not splits or len(set(splits)) != len(splits) or any(s not in SPLIT_SEEDS for s in splits):
        raise ValueError("splits must be unique dev/exam labels")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    patterns = _vendor_module("patterns")
    manifest = {"protocol":PROTOCOL,"scope":"procedural grayscale SDR; not natural video",
                "split_seeds":{s:SPLIT_SEEDS[s] for s in splits},"clips":[],
                "vendor_manifest_sha256":_sha(HERE/"vendor"/"manifest.json")}
    for split in splits:
        for family_index, family in enumerate(FAMILIES):
            clip_id = f"{split}_{family}"
            clipdir = output / clip_id
            if clipdir.exists():
                raise FileExistsError(f"Refusing to overwrite {clipdir}; use a fresh output directory")
            clipdir.mkdir()
            seed = SPLIT_SEEDS[split] + family_index*1009
            # Actual Forge procedural chart provides fine edges/noise/grids.
            rgb, _ = patterns.make_chart(seed, width)
            background = np.rint(np.asarray(rgb,dtype=np.float64).mean(-1)*223+16).astype(np.uint8)
            side = max(40, (width*5//8)//40*40)
            patch_n = 40
            patch_scale = side//patch_n
            margin = (width-side)//2
            motion_radius = max(1, min(12, margin//2))
            meta = {"protocol":PROTOCOL,"id":clip_id,"split":split,"family":family,
                    "seed":seed,"width":width,"height":width,"frame_count":frames,
                    "fps":fps,"bit_depth":8,"chroma":"420","color_range":"full",
                    "content":"grayscale procedural; neutral U and V",
                    "carta_scope":"known-position patches, modified targets; no page registration",
                    "frames":[]}
            ys = []
            for frame in range(frames):
                section = int(family == "cuts" and frame >= frames//2)
                namespace = f"{PROTOCOL}/{split}/{family}/{seed}/scene{section}"
                bits = _bits(namespace, patch_n)
                tile = (239-223*bits).repeat(patch_scale,0).repeat(patch_scale,1)
                dx = (frame*3 % (2*motion_radius+1))-motion_radius if family == "motion" else 0
                dy = (frame*2 % (2*motion_radius+1))-motion_radius if family == "motion" else 0
                left, top = margin+dx, margin+dy
                canvas = np.roll(background,(dy,dx),(0,1)).copy()
                if section:
                    canvas = (255-canvas).astype(np.uint8)
                canvas[top:top+side,left:left+side] = tile
                ys.append(canvas)
                meta["frames"].append({"index":frame,"pts_us":round(frame*1e6/fps),
                    "patches":[{"left":left,"top":top,"side":side,"n":patch_n,
                                "namespace":namespace}]})
            y4m = clipdir / "input.y4m"
            write_y4m(y4m, ys, fps=fps)
            meta["input_sha256"] = _sha(y4m)
            metadata_path = clipdir / "metadata.json"
            _save_json(metadata_path, meta)
            manifest["clips"].append({"id":clip_id,"split":split,"family":family,
                "input":str(y4m),"y4m":str(y4m),"metadata":meta,"metadata_path":str(metadata_path),
                "width":width,"height":width,"frames":frames,"fps":fps,
                "sha256":meta["input_sha256"]})
    _save_json(output/"manifest.json",manifest)
    return manifest


def _rgb_from_yuv(planes):
    """BT.601 full-range display conversion, explicit for this SDR-only corpus."""
    y,u,v = (p.astype(np.float64) for p in planes)
    u = u.repeat(2,0).repeat(2,1)-128
    v = v.repeat(2,0).repeat(2,1)-128
    return np.clip(np.stack((y+1.402*v,y-.344136*u-.714136*v,y+1.772*u),-1),0,255)/255


def evaluate_y4m(reference, candidate, metadata):
    """Score raw decoded samples separately from codec execution timing.

    Raises on missing dependencies/mismatched video. No silent metric fallback.
    `psnr_y=None` is exact only when `mse_y=0` and `exact_y=True`.
    """
    from skimage.metrics import structural_similarity
    import skimage
    import scipy
    if not isinstance(metadata,dict):
        metadata = json.loads(Path(metadata).read_text())
    rh, refs = read_y4m(reference)
    ch, outs = read_y4m(candidate)
    if any(rh[k] != ch[k] for k in ("width","height","fps")) or not refs or len(refs)!=len(outs):
        raise ValueError("Reference/candidate geometry, frame rate or frame count mismatch")
    if len(metadata["frames"]) != len(refs) or metadata.get("frame_count") != len(refs):
        raise ValueError("Metadata/frame count mismatch")
    if (metadata.get("width"),metadata.get("height")) != (rh["width"],rh["height"]):
        raise ValueError("Metadata geometry mismatch")
    if metadata.get("bit_depth") != 8 or metadata.get("color_range") != "full":
        raise ValueError("This evaluator requires the declared full-range 8-bit corpus")
    if rh["color_range"] == "LIMITED" or ch["color_range"] == "LIMITED":
        raise ValueError("Explicit LIMITED header conflicts with the full-range corpus; no implicit rescaling")
    if metadata.get("input_sha256") and _sha(reference) != metadata["input_sha256"]:
        raise ValueError("Reference bytes differ from the sealed corpus metadata")
    evaluator = _vendor_module("evaluator")
    errors = {p:{"sse":0.,"samples":0,"max_abs":0,"ssim":[]} for p in "yuv"}
    forge_rows=[]
    per_frame=[]
    temporal_sse=0.
    temporal_samples=0
    prev_ref=prev_out=None
    for i,(ref,out) in enumerate(zip(refs,outs)):
        row={"frame":i}
        for p,a,b in zip("yuv",ref,out):
            diff=b.astype(np.int32)-a.astype(np.int32)
            sse=float(np.square(diff.astype(np.float64)).sum())
            errors[p]["sse"]+=sse
            errors[p]["samples"]+=diff.size
            errors[p]["max_abs"]=max(errors[p]["max_abs"],int(np.abs(diff).max()))
            score=float(structural_similarity(a,b,data_range=255,gaussian_weights=True,
                sigma=1.5,use_sample_covariance=False))
            errors[p]["ssim"].append(score)
            mse=sse/diff.size
            row[f"mse_{p}"]=mse
            row[f"psnr_{p}"]=10*math.log10(255**2/mse) if mse else None
            row[f"ssim_{p}"]=score
        fm,_ = evaluator.evaluate(_rgb_from_yuv(ref),_rgb_from_yuv(out))
        forge_rows.append(fm)
        per_frame.append(row)
        if prev_ref is not None:
            # Diagnostic in fixed pixel coordinates, not a perceptual guarantee.
            delta=(out[0].astype(float)-prev_out)-(ref[0].astype(float)-prev_ref)
            temporal_sse+=float(np.square(delta).sum());temporal_samples+=delta.size
        prev_ref=ref[0].astype(float);prev_out=out[0].astype(float)
    result={"protocol":PROTOCOL,"id":metadata.get("id"),"frames":len(refs),
            "exact":all(e["max_abs"]==0 for e in errors.values()),
            "per_frame":per_frame,"reference_sha256":_sha(reference),"candidate_sha256":_sha(candidate),
            "temporal_delta_mse_y":temporal_sse/temporal_samples if temporal_samples else None,
            "metric_config":{"range":255,"ssim":"gaussian sigma=1.5 population covariance",
                "reference_color_range_tag":rh["color_range"],
                "candidate_color_range_tag":ch["color_range"],
                "color_range_policy":"full-range raw samples from sealed corpus metadata; missing header tags are recorded, not rescaled",
                "forge_ssim":"RGB uniform7 sample covariance; not same as SSIM_Y",
                "rgb_conversion":"BT.601 full range, nearest chroma upsample, clipped display RGB",
                "temporal":"fixed-coordinate error of differences; not validated perceptual metric"},
            "versions":{"python":platform.python_version(),"numpy":np.__version__,
                        "scipy":scipy.__version__,"scikit_image":skimage.__version__}}
    for p,e in errors.items():
        mse=e["sse"]/e["samples"]
        result.update({f"mse_{p}":mse,f"psnr_{p}":10*math.log10(255**2/mse) if mse else None,
                       f"psnr_{p}_pooled_db":10*math.log10(255**2/mse) if mse else None,
                       f"sse_{p}":e["sse"],f"samples_{p}":e["samples"],
                       f"max_abs_diff_{p}":e["max_abs"],f"exact_{p}":e["max_abs"]==0,
                       f"ssim_{p}_mean":float(np.mean(e["ssim"]))})
    forge={}
    for key in forge_rows[0]:
        if key=="exact":
            forge[key]=all(r[key] for r in forge_rows)
        else:
            values=[r[key] for r in forge_rows if r[key] is not None]
            forge[key]=float(np.mean(values)) if values else None
    result["forge"]=forge
    def encode(frame):
        y=frame[0]
        return {"width":y.shape[1],"height":y.shape[0],
                "gray_base64":base64.b64encode(y.tobytes()).decode("ascii")}
    result["carta"]=_node({"reference":[encode(f) for f in refs],
                           "candidate":[encode(f) for f in outs],"metadata":metadata})
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    sub=cli.add_subparsers(dest="command",required=True)
    gen=sub.add_parser("generate")
    gen.add_argument("--output",required=True)
    gen.add_argument("--width",type=int,default=256)
    gen.add_argument("--frames",type=int,default=8)
    gen.add_argument("--split",action="append",choices=tuple(SPLIT_SEEDS))
    ev=sub.add_parser("evaluate")
    for name in ("reference","candidate","metadata"):
        ev.add_argument("--"+name,required=True)
    ev.add_argument("--output")
    args=cli.parse_args()
    if args.command=="generate":
        result=generate_corpus(args.output,width=args.width,frames=args.frames,
                               splits=tuple(args.split or SPLIT_SEEDS))
    else:
        result=evaluate_y4m(args.reference,args.candidate,args.metadata)
    if getattr(args,"output",None) and args.command=="evaluate":
        _save_json(args.output,result)
    else:
        print(json.dumps(result,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
