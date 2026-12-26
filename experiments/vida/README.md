# HZV + VIDA: small, reproducible fidelity experiments

This package integrates **actual, pinned source** from VIDA Forge and VIDA Carta.
It contains no external images, sound or video and makes no general compression
claim. Codec execution and timing belong to the caller; evaluation is separate.

## Run

From the HZV repository root, with Python 3.11+, Node.js, NumPy, Pillow, SciPy and
scikit-image installed:

```sh
python -m experiments.vida.bench generate --output /path/to/new-corpus
python -m experiments.vida.bench generate --output /path/to/larger-corpus --width 512 --frames 24
python -m experiments.vida.bench evaluate --reference reference.y4m --candidate decoded.y4m --metadata metadata.json --output scores.json
python -m unittest experiments.vida.test_bench
```

The measured Python dependency versions are pinned in
[`../requirements.txt`](../requirements.txt). Install them with
`python -m pip install -r experiments/requirements.txt` in a fresh environment.

The current workspace installed scikit-image 0.25.2 in
`/workspace/hzv-python-deps`; prepend `PYTHONPATH=/workspace/hzv-python-deps` here.
Dependencies are required: there is no silent metric fallback. Versions are
recorded in every evaluation. Upstream Forge was developed with scikit-image
0.26.0; the source is unchanged and the runtime version difference is explicit.

Python API:

```python
from experiments.vida import generate_corpus, evaluate_y4m
manifest = generate_corpus(output, width=256, frames=8)
clip = manifest['clips'][0]
report = evaluate_y4m(clip['y4m'], decoded_y4m, clip['metadata'])
```

Every manifest clip has `id`, `split`, `family`, absolute `y4m`/`input`, a
`metadata` dictionary plus `metadata_path`, dimensions, frame count, FPS and input
SHA-256. Existing clip directories are never overwritten. Clip metadata seals
the precise reference file; scoring rejects a changed reference or mismatched
geometry, frame rate, frame count or color convention.
An explicit `XCOLORRANGE=LIMITED` conflicts with this full-range corpus and is
rejected. The portable HZV decoder omits the range tag without rescaling sample
values; a missing tag is therefore accepted under the sealed corpus metadata's
full-range convention. Both input and output range tags are recorded in
`metric_config`. No implicit rescaling or color-range conversion is performed.

## What the first corpus tests

Six clips: static, moving and scene-cut content for development and examination.
The default is 256x256, eight frames, 24 FPS. `--width 512 --frames 24` generates
the same families at larger dimensions and duration. Widths are multiples of 32
between 128 and 1024. No audio is included. Each frame is grayscale SDR in
8-bit full-range YUV420 with neutral chroma. This initial corpus does **not**
evaluate chromatic content, HDR, natural-video complexity or long-GOP behavior.

Forge `patterns.make_chart` generates the background; its noise, slanted edges,
grids and text provide structure. A Carta binary patch is overlaid. Static clips
exercise unchanged samples; moving clips shift the frame and patch; cut clips
replace the patch and invert the background halfway through. Ground truth is
known for every frame.

Development seed 290173 and examination seed 831527 use distinct namespaces and
distinct Carta bit patterns. These are publicly reproducible splits, **not a
blind study**. Freeze codec choices on development before evaluating examination;
do not retune on the examination result. Frames from one clip are correlated;
six clips are not evidence of broad codec superiority. Keep results by split,
family and clip, and report failures.

## Carta integration and limits

`vendor/vida-chart/app/measure.js`, `geometry.js` and `target.js` are exact
upstream files. `carta.cjs` invokes the original `VidaRead.score` and
`VidaRead.compare`, uses Carta's `VidaGeometry.pixel` bilinear sampler and its
exported thresholds (`cut=.36`, `minSampling=1.2`).

The full-page locator requires a much larger image. This adapter instead uses
**known-position patches**: location, size and grid geometry come from benchmark
metadata, not from correct answers. It samples each cell with Carta's center
weight pattern and normalizes against the digital patch's fixed black/white
levels 16/239. It preserves low-density, outside-image and flat-image abstention.
Then, and only then, the unmodified Carta scorer sees the key.

The initial corpus uses 40x40 patches. Their pixel scale increases with canvas
size. Patterns use the bit construction of Carta's `tests/fixture.cjs`, with new
explicit namespaces for every split/scene; they are **derived HZV targets, not
the official VIDA-01-r1 sheet**. The included official target and original
fixture document the source; no sheet PDF is needed. The code does not test full
sheet recognition, camera capture, printer resolution or general OCR. The
40/80/160 grid options are supported by the adapter; 1 pixel/cell intentionally
abstains. A sampling test verifies this behavior.

Output includes correct, wrong and unread counts, coverage, density and reasons,
plus reference-versus-candidate transitions. Reference input is scored too:
poorly readable source material cannot be credited as codec recovery. Identical
inputs should score identically; an inverted pattern must score wrong, not
"sharp and correct".

## Metrics

- `sse_y`, `samples_y`, `mse_y`, `psnr_y_pooled_db` describe pooled raw luma error.
  Equivalent U/V fields are included. Zero error has PSNR `null` and `exact_y`
  true (finite JSON); it is not a missing measurement. `exact` tests all planes.
- `ssim_y_mean` averages per-frame Gaussian SSIM: sigma 1.5, population
  covariance, explicit range 255. Frame-level values are retained.
- `forge` calls the unmodified Forge `evaluate`: RGB PSNR/MAE/RMSE, SSIM,
  chroma/edge/halo/contrast diagnostics. It uses full-range BT.601 display RGB
  conversion with nearest chroma upsampling. Forge SSIM is uniform 7x7 with
  sample covariance, a different named configuration from Gaussian SSIM_Y.
  Forge fields are frame means; the raw pooled fields above are preferred for
  rate-distortion comparison. Clipping display RGB can conceal out-of-gamut
  errors, so raw plane errors remain primary.
- `temporal_delta_mse_y` is the error of successive differences in fixed pixel
  coordinates, with no motion compensation. It is a diagnostic, not a validated
  perceptual or flicker score. No restoration guarantee is inferred from it.

Do not include metric computation in codec decode time. Compare complete output
bytes at equal input format, declared settings and overlapping quality ranges;
nominal q values from different codecs are not comparable. This package does not
compute BD-rate itself.

## Provenance and primary references

`vendor/manifest.json` fixes repositories, commits, paths, Git blob hashes and
source URLs. A test verifies every vendored file byte for byte. Original current
and previous licenses accompany each source set.

- [VIDA Forge evaluator](https://github.com/nutmiguelelias-blip/vida-forge/blob/e400a7a1118400659a29c18924278e5fde07543b/vida_forge/evaluator.py),
  [Forge procedural patterns](https://github.com/nutmiguelelias-blip/vida-forge/blob/e400a7a1118400659a29c18924278e5fde07543b/vida_forge/patterns.py).
- [VIDA Carta reader](https://github.com/nutmiguelelias-blip/vida-chart/blob/817cb653bed4a37b9260ba2d6cfa26e9719ebaf0/app/measure.js),
  [Carta fixture](https://github.com/nutmiguelelias-blip/vida-chart/blob/817cb653bed4a37b9260ba2d6cfa26e9719ebaf0/tests/fixture.cjs).
- Wang, Bovik, Sheikh and Simoncelli (2004), *Image Quality Assessment: From
  Error Visibility to Structural Similarity*, IEEE TIP 13(4), 600-612,
  DOI 10.1109/TIP.2003.819861. [Author page](https://eceweb.uwaterloo.ca/~z70wang/publications/ssim.html).
- [scikit-image metric API](https://scikit-image.org/docs/0.26.x/api/skimage.metrics.html)
  documents the explicit SSIM parameters and data-range requirement.
- [ITU-T HSTP-VID-WPOM, 3 July 2020](https://www.itu.int/dms_pub/itu-t/opb/tut/T-TUT-ASC-2020-HSTP1-PDF-E.pdf)
  explains video coding efficiency evaluation and BD-rate practices, including
  quality-domain overlap and limits; it cites Bjøntegaard VCEG-M33 (2001).
