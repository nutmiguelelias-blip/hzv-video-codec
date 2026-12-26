"""Acquire licensed natural-video-only samples for HZV motion research.

Downloads the first 48 frames from six explicitly permitted Taurus test Y4M
sequences. No audio-capable container is requested. Media stays outside Git.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import urllib.request


BASE = "https://media.xiph.org/video/derf/"
INDEX_URL = BASE
NOTICE_URL = BASE + "ftp.ldv.e-technik.tu-muenchen.de/pub/test_sequences/1080p/ReadMe_1080p.txt"
NOTICE_NAME = "Taurus-ReadMe_1080p.txt"
FRAMES = 48
SOURCE_WIDTH, SOURCE_HEIGHT = 1920, 1080
OUTPUT_WIDTH, OUTPUT_HEIGHT = 320, 180
SAMPLES_PER_FRAME = SOURCE_WIDTH * SOURCE_HEIGHT * 3 // 2
HEADER = b"YUV4MPEG2 W1920 H1080 F25:1 Ip A1:1\n"
PREFIX_BYTES = len(HEADER) + FRAMES * (len(b"FRAME\n") + SAMPLES_PER_FRAME)
SCENES = {
    "blue_sky": ("blue_sky_1080p25.y4m", "Trees and sky, camera rotation"),
    "pedestrian_area": ("pedestrian_area_1080p25.y4m", "People passing a stationary low camera"),
    "rush_hour": ("rush_hour_1080p25.y4m", "Traffic, stationary camera"),
    "tractor": ("tractor_1080p25.y4m", "Tractor, following camera and zoom"),
    "station2": ("station2_1080p25.y4m", "Railway station, camera zoom-out"),
    "sunflower": ("sunflower_1080p25.y4m", "Sunflower and bee, fine detail and small movement"),
}
# SHA-256 is used for ordinary reproducibility/integrity, not authentication.
# Filled from the first licensed acquisition; these hash the finite Y4M prefix,
# NOT the complete upstream multi-gigabyte file.
PREFIX_SHA256 = {
    "blue_sky": "bd97cef8a9bc454bafdf1a032bf232f7cee606a02c1afc5104b0966fa8afad6e",
    "pedestrian_area": "c7fb7b9216eb559015f35f0ee06bf734379709144b5e699edce06b118493a9dc",
    "rush_hour": "46662f2f6f3f4c8a2422d0ec763164f58c406a5bd7fd5c22b6cfd945073abc67",
    "tractor": "92f2e9e41a088dd0770ec1ac4b652cacb8f891be77af22737985b1fa81c067ce",
    "station2": "6e9fe2eaf7f85ef05b2cae47b63c3dec3d8e5837bdb11e665ff3db827041559d",
    "sunflower": "cf036dacc74c7107890b25610cefebcc9b9729764176587381d75fc2fa16af45",
}
NOTICE_SHA256 = "a85fd483696e68365705e3952d981d19b4004405b937a126ee5bb52843969b36"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for part in iter(lambda: source.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def acquire_notice(root):
    dest = root / NOTICE_NAME
    if not dest.exists():
        with urllib.request.urlopen(NOTICE_URL, timeout=30) as response:
            data = response.read(65537)
        if len(data) > 65536:
            raise ValueError("Unexpectedly long permission notice")
        # Preserve its original bytes, including the original character encoding.
        if b"Restrictions of use: No restrictions" not in data or b"Copyright: No Copyright" not in data:
            raise ValueError("Source permission changed: inspect it before downloading video")
        dest.write_bytes(data)
    digest = sha(dest)
    if NOTICE_SHA256 and digest != NOTICE_SHA256:
        raise ValueError("Permission notice digest changed")
    return digest


def validate_prefix(path):
    with Path(path).open("rb") as source:
        if source.readline(4096) != HEADER:
            raise ValueError("Unexpected source geometry, frame rate, scan or aspect ratio")
        for _ in range(FRAMES):
            if source.readline(4096) != b"FRAME\n":
                raise ValueError("Unexpected Y4M frame marker")
            if len(source.read(SAMPLES_PER_FRAME)) != SAMPLES_PER_FRAME:
                raise ValueError("Truncated source frame")
        if source.read(1):
            raise ValueError("Unexpected extra bytes in 48-frame prefix")


def download_prefix(root, scene):
    filename, _ = SCENES[scene]
    url = BASE + "y4m/" + filename
    dest = root / "source-prefixes" / filename
    dest.parent.mkdir(exist_ok=True)
    http_info = {}
    if not dest.exists():
        temporary = dest.with_suffix(".partial")
        request = urllib.request.Request(url, headers={
            "Range": f"bytes=0-{PREFIX_BYTES-1}",
            "Accept-Encoding": "identity", "User-Agent": "HZV-motion-research/1"})
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                if response.status != 206:
                    raise ValueError("Server did not honor the bounded byte range; download cancelled")
                content_range = response.headers.get("Content-Range", "")
                if not content_range.startswith(f"bytes 0-{PREFIX_BYTES-1}/"):
                    raise ValueError("Server returned a different range; download cancelled")
                http_info = {"status":response.status,"content_range":content_range,
                             "etag":response.headers.get("ETag"),
                             "last_modified":response.headers.get("Last-Modified")}
                header = response.readline(4096)
                if header != HEADER:
                    raise ValueError("The remote object is not the expected video-only Y4M")
                with temporary.open("wb") as target:
                    target.write(header)
                    remaining = PREFIX_BYTES-len(header)
                    while remaining:
                        part = response.read(min(1024*1024,remaining))
                        if not part:
                            raise ValueError("Truncated HTTP response")
                        target.write(part)
                        remaining -= len(part)
                if response.read(1):
                    raise ValueError("Server sent beyond the requested byte range")
            validate_prefix(temporary)
            digest = sha(temporary)
            if scene in PREFIX_SHA256 and digest != PREFIX_SHA256[scene]:
                raise ValueError("Source prefix SHA-256 changed: " + scene)
            temporary.replace(dest)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    validate_prefix(dest)
    digest = sha(dest)
    if scene in PREFIX_SHA256 and digest != PREFIX_SHA256[scene]:
        raise ValueError("Cached source prefix SHA-256 mismatch: " + scene)
    return dest, digest, http_info


def prepare_one(root, scene, notice_digest):
    source, source_digest, http_info = download_prefix(root, scene)
    outdir = root / "clips"
    outdir.mkdir(exist_ok=True)
    target = outdir / (scene + "_320x180_25fps_48f.y4m")
    # Pure spatial reduction, 16:9 -> 16:9, with no generated/duplicated frames.
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-i", str(source), "-map", "0:v:0", "-an", "-sn", "-dn",
               "-vf", "scale=320:180:flags=lanczos+accurate_rnd,setsar=1",
               "-frames:v", str(FRAMES), "-fps_mode", "passthrough",
               "-pix_fmt", "yuv420p", "-color_range", "tv",
               "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-threads", "1", "-f", "yuv4mpegpipe", str(target)]
    subprocess.run(command, check=True)
    probe_cmd = ["ffprobe", "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(target)]
    streams = json.loads(subprocess.check_output(probe_cmd))["streams"]
    if len(streams) != 1 or streams[0]["codec_type"] != "video":
        raise ValueError("Output is not video-only")
    stream = streams[0]
    if (stream["width"],stream["height"],stream["pix_fmt"],stream["r_frame_rate"],
            int(stream["nb_read_frames"]),stream["sample_aspect_ratio"]) != (320,180,"yuv420p","25/1",48,"1:1"):
        raise ValueError("Output geometry, rate, frame count or pixel format changed")
    clip = {"id":scene,"family":"natural","split":"evaluation","frames":48,"fps":25,
            "width":320,"height":180,"y4m":target.relative_to(root).as_posix(),"path":str(target),
            "sha256":sha(target),"source_url":BASE+"y4m/"+SCENES[scene][0],
            "source_prefix":str(source),"source_prefix_sha256":source_digest,
            "source_prefix_bytes":PREFIX_BYTES,"source_frame_indices":[0,47],
            "source_size":[1920,1080],"source_fps":"25/1","source_sar":"1:1",
            "source_audio":"absent by YUV4MPEG2 format; no audio-capable container downloaded",
            "description":SCENES[scene][1],"color_space":"BT.709 SDR",
            "color_range":"limited (8-bit video convention; source Y4M has no explicit range tag)",
            "permission_notice_url":NOTICE_URL,"permission_notice_file":str(root/NOTICE_NAME),
            "permission_notice_sha256":notice_digest,
            "rights_statement":"Restrictions of use: No restrictions; Copyright: No Copyright (provider README)",
            "attribution":"Taurus Media Technik, summer 2001; source contact Dr. Karl Mauthe; producer Martin Kreitl; distributed by Xiph.Org",
            "modification":"First 48 consecutive frames only; spatial Lanczos 1920x1080 -> 320x180; unchanged 25fps; no temporal interpolation or audio",
            "command":command,"probe":stream,"http":http_info}
    save_json(outdir/(scene+".json"),clip)
    print(f"Prepared {scene}: 48 frames, 320x180, 25fps, SHA-256 {clip['sha256']}",flush=True)
    return clip


def prepare(root, jobs=2):
    root = Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    notice_digest=acquire_notice(root)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        clips=list(pool.map(lambda scene: prepare_one(root,scene,notice_digest),SCENES))
    manifest={"schema":"hzv-natural-motion-corpus-v1","created_utc":datetime.now(timezone.utc).isoformat(),
              "scope":"Six distinct natural scenes, short spatially downscaled video-only excerpts; not a comprehensive natural-video benchmark",
              "index_url":INDEX_URL,"permission_notice":NOTICE_URL,
              "ffmpeg":subprocess.check_output(["ffmpeg","-version"],text=True).splitlines()[0],
              "frames_per_clip":FRAMES,"clips":clips}
    save_json(root/"manifest.json",manifest)
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("/workspace/hzv-motion-data"))
    p.add_argument("--jobs",type=int,choices=(1,2,3),default=2)
    a=p.parse_args()
    prepare(a.out,a.jobs)
