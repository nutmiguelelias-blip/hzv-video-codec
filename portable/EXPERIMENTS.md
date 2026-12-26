# Portable encoder experiments

These encoder-only experiments are **off by default**. They preserve the
existing HZLG/HZL2/HZV2/HZV3 bitstream syntax and require no decoder changes.
They are hypotheses to measure, not new default quality or speed claims.

Use a different build directory for each flag combination. Make does not track
changes to compiler flags as dependencies:

```sh
make -C portable BUILD_DIR=build-rd CPPFLAGS='-DHZ_EXPERIMENT_RD_CONTEXT=1'
make -C portable BUILD_DIR=build-rice CPPFLAGS='-DHZ_EXPERIMENT_RICE_COST=1'
make -C portable BUILD_DIR=build-copy CPPFLAGS='-DHZ_EXPERIMENT_COPY_ELISION=1'
```

Each macro accepts `0` or `1` and defaults to `0` in `src/hzv_internal.h`.
All eight combinations are valid. The baseline path retains the reference
encoder's decisions. Experimental encodes may differ from CUDA/native C11
encodes; all continue to use the unchanged portable decoder.

## RD_CONTEXT: adaptive magnitude-rate proxy

`HZ_EXPERIMENT_RD_CONTEXT` changes Mode V 8-bit and 10-bit AC quantization and
the resulting band/tier decisions. It does not change the transform, scalar
reconstruction levels, scale candidates, decoder, or file syntax.

The candidate magnitude cost is `log2(total / count[magnitude])`, plus exactly
one sign bit for a nonzero magnitude. Context consists of sub-band (four
choices) and FP16 scale-exponent bin (four choices). Counts reset for each
plane/frame encode call, start positive, and observe only selected, emitted AC
magnitudes from previously encoded tiles. Per-band zero pseudocounts are
16/32/64/128; magnitude 1..4 pseudocounts are 8/4/2/1. These are explicit
heuristic priors, not fitted or independently validated data. Counts are
halved with upward rounding at total 4096 to bound memory and arithmetic.

A cost snapshot is frozen for all candidate trials and reconstruction in a
tile. Rejected candidates never train the model. State is local to the call,
so there is no new global state or initialization dependency.

**Adaptive:** the five magnitude costs for each band/scale context, used both
when testing four candidate scales and when producing the chosen symbols.

**Still heuristic:** motion-vector bit estimates, DC bit estimates, tier
overheads, sub-band overheads, the quality-to-lambda mapping, and luma/chroma
lambda factors. Distortion is still the existing transform-domain proxy.

**Not modeled exactly:** the actual range coder's adaptive binary trees,
neighbor contexts, grouped-zero flags, last-significant positions, startup and
termination bytes, scale coding, or dependencies spanning an entire GOP.
Consequently this is a probability-based rate proxy, **not an exact bit-cost
oracle**. Different `log2f` implementations can also change encoder decisions
near ties; no new cross-platform encoder-byte-identity claim is made for this
experimental flag.

Measure complete rate-distortion curves, bytes, quality, and encode time. A
smaller file at the same quality setting alone is not evidence of improvement:
quality can fall. Runtime can increase because estimating rates has a cost.
Keep the flag off if held-out measurements show a worse tradeoff.

## RICE_COST: exact selection between existing lossless predictors

`HZ_EXPERIMENT_RICE_COST` changes only Mode L encoder selection between the
existing spatial MED and co-located temporal predictors. For each non-identical
P tile, both ZigZag residual arrays are built and scored using the same Rice
parameter-selection helper as the writer. The score includes each group's
parameter bits, quotient/remainder bits, quotient limit, and raw escape cost.
For equal bit costs, the original SAD decision breaks the tie.

Skip bits, mode bits, predictors, decoder, and residual syntax do not change.
The two candidates reconstruct the same source; selecting the lower exact
cost cannot increase the encoded plane size relative to the previous choice.
Measure the encoding-time tradeoff: evaluating both candidates costs work.

## COPY_ELISION: direct Mode V GOP metadata output

`HZ_EXPERIMENT_COPY_ELISION` directs encoder output for tier, motion x/y, DC,
and sub-band mask to the already allocated frame slices inside the GOP arrays.
It removes five copies totaling six bytes per encoded tile. Previous-motion
copies remain; AC compaction, input padding, endianness conversion, decoder,
scratch-buffer ownership, and allocations are unchanged.

This flag must produce byte-identical files for the same other flags. It does
not promise lower peak allocation or a measurable speedup: the removed work
may be small compared with motion search and quantization.

## Compatibility checks

```sh
python3 portable/tests/video/test_encoder_experiments.py
# Also compare default bytes against a separately built, unmodified CLI:
python3 portable/tests/video/test_encoder_experiments.py --reference-cli /path/to/original/hz
```

The script builds eight distinct configurations, decodes the existing golden
vectors with all of them, and encodes fixtures covering lossless/Mode V,
8/10-bit, 4:2:0/4:2:2/4:4:4, odd dimensions, short GOPs, and multiple cuts.
It checks that the baseline decoder accepts experimental outputs, lossless
pixels remain exact, Rice never grows the tested files, unrelated flags do
not change their output, and copy elision is byte-identical. An optional old
CLI checks baseline encoder bytes as well. Results are saved under
`portable/build-experiment-check/results.json`; this is a correctness test,
not a timing benchmark or evidence of compression performance on real video.

A synthetic two-frame gradient explicitly exercises a case in which choosing
by SAD costs more bits than choosing by Rice. Tests also encode/decode Y4M
at 24/1 and 30000/1001 with every flag combination. The parameter default now
uses `fps_num=0` to inherit the source rate through the Y4M adapter; raw API
encoder-open still falls back to 30/1. This fixes the previous silent
conversion of non-30-fps Y4M timing to 30/1 and is independent of the flags.
The original 30-fps baseline fixtures remain byte-identical.

## Bibliographic grounding

See [the prior literature review](../docs/research/HZV-LEGO-RESEARCH.md) and
[BibTeX R1–R13](../docs/research/references.bib). R1/R2/R4 motivate measuring
actual Rice/escape costs; R5 motivates context-dependent rate estimates but
does not make this simplified model equivalent to rav1e; R7/R10 motivate
explicit buffer ownership and reducing data movement. R8 grounds the
rate-distortion comparison protocol. The implementation here is new HZV code;
no FLAC, rav1e or FFmpeg implementation was copied. Formal hypotheses and
assumptions are in [HYPOTHESES.md](../docs/research/HYPOTHESES.md).
