# Natural motion corpus for HZV

Six distinct natural video scenes are prepared locally for motion-compensation
experiments. Each excerpt contains the **first 48 consecutive frames**, lasts
**1.92 seconds at the source's 25 fps**, and is spatially reduced from
1920x1080 to **320x180**, YUV420p, 8-bit SDR. There is no frame interpolation,
frame duplication, cadence conversion, audio or music. The spatial filter is
Lanczos; square pixels and the source 16:9 display aspect ratio are preserved.

## Permission and attribution

The primary rights statement is the provider's original
[ReadMe_1080p.txt, mirrored by Xiph.Org](https://media.xiph.org/video/derf/ftp.ldv.e-technik.tu-muenchen.de/pub/test_sequences/1080p/ReadMe_1080p.txt).
It states **“Restrictions of use: No restrictions”** and **“Copyright: No
Copyright”**. This is the provider's explicit permission statement, not an
inferred Creative Commons license or a claim that every Xiph sequence has the
same terms. The original README bytes are retained with the local corpus as
`Taurus-ReadMe_1080p.txt` and are pinned by SHA-256 in the downloader.

Attribution: **Taurus Media Technik, recorded in summer 2001**. Source contact:
Dr. Karl Mauthe. Producer: Martin Kreitl. The notice identifies camera operator
Jürgen Würzinger and camera assistant Yean Ives Diss. Distributor of these
YUV4MPEG2 versions: **Xiph.Org, Derf's Test Media Collection**.

The same README records Sony HDW-F900/HDCam capture, 1920x1080 progressive,
25 fps, 4:2:0, and BT.709 conversion. These are natural camera recordings, not
procedural images. They are not guaranteed uncompressed camera originals:
the documented acquisition includes HDCam tape.

## Scenes and sources

Descriptions below are from the provider README. Each named scene contributes
one excerpt; no scene is reused under another name.

| ID | Content / movement | Video-only source |
|---|---|---|
| `blue_sky` | Trees and sky; camera rotation | [Y4M](https://media.xiph.org/video/derf/y4m/blue_sky_1080p25.y4m) |
| `pedestrian_area` | People close to a fixed, low camera | [Y4M](https://media.xiph.org/video/derf/y4m/pedestrian_area_1080p25.y4m) |
| `rush_hour` | Cars in Munich; fixed camera | [Y4M](https://media.xiph.org/video/derf/y4m/rush_hour_1080p25.y4m) |
| `tractor` | Tractor in a field; tracking camera and zoom | [Y4M](https://media.xiph.org/video/derf/y4m/tractor_1080p25.y4m) |
| `station2` | Railway station; zoom-out and detailed regular structures | [Y4M](https://media.xiph.org/video/derf/y4m/station2_1080p25.y4m) |
| `sunflower` | Flower and bee; fine detail and small motion | [Y4M](https://media.xiph.org/video/derf/y4m/sunflower_1080p25.y4m) |

The [Xiph collection index](https://media.xiph.org/video/derf/) links each
file to this original README. It cautions that some collection-wide frame rates
were inferred. For these six files, both the source-specific README and the
actual Y4M headers independently specify 25 fps. The headers are checked exactly.
`station2` is the Xiph filename for the README's Station sequence. The complete
Blue Sky file contains a different total frame count from the historical README;
this experiment only claims the first 48 frames of the precisely hashed Xiph
version, not equivalence of the full archives.

## Reproduce without downloading audio

Python standard library plus FFmpeg/ffprobe are required. Run from the repository:

```sh
python experiments/motion/corpus.py --out /workspace/hzv-motion-data --jobs 2
```

The script requests **only `.y4m` objects**, a video-only raw format. It downloads
an HTTP byte range containing exactly the header and first 48 frames:
149,299,524 bytes per source, about 854 MiB for all six source prefixes. It
requires HTTP 206 and the exact requested range; it does not fall back to
downloading an entire media file. It rejects unexpected headers, frame markers,
lengths or SHA-256 digests. No audio-bearing container is downloaded or stripped.

Output:

```
hzv-motion-data/
  Taurus-ReadMe_1080p.txt
  source-prefixes/<original-filename>.y4m
  clips/<id>_320x180_25fps_48f.y4m
  clips/<id>.json
  manifest.json
```

The output videos are about 4 MiB each. `manifest.json` provides a `clips` list
with `id`, relative `y4m`, `frames`, `fps`, `width`, `height`, and final-file
`sha256`, plus complete provenance. Resolve `y4m` relative to the manifest's
directory. `path` is an absolute convenience path for the current workspace.
Per-clip JSON records the source-prefix hash, original URL, permission-notice
hash, command, source frame interval, HTTP headers and ffprobe output. Hashes of
prefixes refer to the downloaded 48-frame prefix, **not the complete upstream
video**. No video data belongs in Git or an uploaded report.

Source Y4M does not explicitly tag code-value range. This preparation uses the
8-bit limited-range SDR video convention and tags the output accordingly, with
no intended range expansion. Measurements should compare decoded **raw YUV
samples against these prepared Y4M references**; do not silently apply the
full-range assumption used by the separate procedural VIDA corpus.

First preparation used FFmpeg `7.1.5-0+deb13u1`. Its output hashes are below.
The script records the actual FFmpeg version and output hashes on every run;
different scaling implementations/versions may change output rounding. Inputs
and permission text have independently pinned hashes and cannot silently change.

| ID | Prepared Y4M SHA-256 |
|---|---|
| blue_sky | `1ff2626589b5cce37f7a2e97b606ebaaee883c4385556cc550a897ec1b660169` |
| pedestrian_area | `e58545f8647e2c3a435ef02903f8fd13ffbe1a77a52b65a9a47e171fe878d73b` |
| rush_hour | `6314278943729337b4f32b112543340ddac0f700cc8d70051fdcd638d8d03c0a` |
| tractor | `fdd6facccb4e5d29e1583c5149ffac5213f787dd8eb1728c007e27757bba0495` |
| station2 | `334e8a0cb7ab671cc64a4625627b3efc1297115675201ad8f88bea5c5b054f5a` |
| sunflower | `ad6ce8622742893f0ef339f04bc427a2a8cfd869416a8705f40c3d0fc76ef705` |

## Interpretation

This is a small, deliberately varied natural-motion check, not a representative
population benchmark. Spatial downscaling reduces high-frequency detail;
48 frames cover only 1.92 seconds and may not show every motion type described
for the full scene. Do not count individual frames as independent clips or tune
on the six excerpts and then call them unseen validation. Preserve source frame
order, use identical reference samples for all encoders, and report every scene,
including regressions.

No measurements of HZV compression or speed are included in this acquisition.
Preparation verifies format, one video stream, no audio, sample aspect, frame
count, cadence and hashes only.
