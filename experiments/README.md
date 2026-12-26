# HZV × VIDA: reproducible experiments

The implementation integrates the actual Forge evaluator and Carta modules,
with pinned source commits and licenses in `vida/vendor/`. Three encoder
experiments are opt-in, off by default; see [portable/EXPERIMENTS.md](../portable/EXPERIMENTS.md).

The prior [literature review](../docs/research/HZV-LEGO-RESEARCH.md),
[BibTeX](../docs/research/references.bib), [mathematical hypotheses](../docs/research/HYPOTHESES.md)
and [recorded results](../docs/research/results/RESULTADOS.md) accompany the code.
These results include negative findings. They do not establish general codec
superiority or a cosmological explanation of compression.

## Requirements and commands

Use Python 3.12, Node 18+ and a C99 compiler plus Make. Recorded measurements
used GCC 14.2.0 on Linux; CUDA is not used. FFmpeg is required only with
`--external`. Install evaluation dependencies in your own virtual environment:

```sh
python -m pip install -r experiments/requirements.txt
python -m unittest experiments.vida.test_bench experiments.test_benchmark -v
python -m unittest discover -s tests -p test_ci_rejection.py -v
python portable/tests/run_host_tests.py --cc gcc
python portable/tests/video/test_encoder_experiments.py
python experiments/benchmark_hzv.py --out /path/to/new-results --width 256 --frames 8 --repeats 5 --external
python experiments/benchmark_copy.py --builds /path/to/new-results/builds --out /path/to/new-copy-results --repeats 11
```

Each corpus output directory must be new. To reuse an unchanged corpus, pass
`--manifest /path/to/manifest.json`. `--skip-build` requires existing matching
source/flag/binary provenance; it is not an instruction to reuse arbitrary
old executables. Each flag combination has a separate build directory because
Make does not track changes in compiler flags automatically.

`benchmark_hzv.py` builds all eight combinations, runs one warmup followed by
five measured repetitions in randomized order, and decodes every experimental
file with the baseline decoder. Output hashes must be repeatable. Lossless
samples must match exactly, copy-only output must be byte-identical, and the
Rice experiment must not grow the tested files. Timings include CLI startup
and filesystem I/O, while metrics are computed in separate calls afterwards.

Outputs include input manifests, source and binary hashes, exact commands,
per-repeat wall/CPU time, child-process peak RSS (where `wait4` is available),
full-file bytes, pooled plane PSNR, declared SSIM variants, Forge diagnostics,
and Carta correct/wrong/unread counts. No reference answers are supplied to
the encoder. See [the evaluator contract](vida/README.md).

## Interpreting the experiment

- The initial corpus is six short, procedural grayscale SDR clips: three
  families each for development and held-out examination. Different seeds
  also change Carta's correct bit patterns. It is not natural-video evidence.
- The original Carta full-page detector is not tested by the patch adapter;
  digital positions are known. Abstentions remain part of the score.
- Four quality settings produce a curve. BD-rate uses PCHIP in log(bytes)
  over shared PSNR only; non-monotone/insufficient curves are reported rather
  than repaired or extrapolated. See Herglotz et al. [R8] and ITU-T [R14].
- x264 uses preset medium, CRF 36/30/24/18, its default GOP/B-frame policy and
  one encoder thread. HZV uses GOP 4. These are declared reference settings,
  not matched latency profiles. FFV1 is a separate lossless comparison.
- More accurate lossless bit selection can cost CPU; fewer memory copies can
  fail to accelerate the whole pipeline. Both outcomes must be reported.

To render saved results, install Matplotlib and run
`python experiments/report_hzv.py /path/to/results --output /path/to/report --copy-results /path/to/new-copy-results/copy-results.json`.
The dedicated copy results are optional and explicitly selected. `results.json.gz` is the complete raw JSON compressed without
discarding per-frame metrics or commands. The CSV provides a smaller table.
