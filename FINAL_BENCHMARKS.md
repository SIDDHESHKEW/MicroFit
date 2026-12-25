# MicroFit · Final performance validation

Memory First reduced tracked activation peaks by **25.00–37.72%**. Median process peak RSS savings ranged from **-0.0015% to +1.7464%**. Median latency changes ranged from **-9.2% to +38.0%**.

Loading had already reached the final process peak for both source and Memory First in both rounds on 3 of 5 models. This limits what activation savings can change in the end-to-end RSS measurement. The largest Memory First latency change was on MobileNetV2 0.5 (+38.0%). Balanced selected baseline there.

**Interpretation.** Positive RSS savings mean a smaller resident high-water mark. Negative savings mean the process used more resident memory. A positive latency change means slower inference. Neither the tracked payload reduction nor the host process measurements establish an embedded SRAM requirement.

[All candidates in CSV](benchmarks/final.csv) · [Raw worker measurements in JSON](benchmarks/final.json) · [Pinned models](benchmarks/models.json) · [Additional models](benchmarks/additional.json) · [Reproduction commands](README.md#phase-83--validated-performance-profiles)

## Measured profile choices

| Model | Performance First | Balanced | Memory First |
|---|---|---|---|
| MobileNetV2 0.5 | baseline | baseline | selective |
| SqueezeNet 1.0 | reuse | selective | selective |
| SqueezeNet 1.1 | selective | selective | selective |
| GoogLeNet | baseline | selective | selective |
| Inception v3 | reuse | selective | selective |

All profiles include the original order and ordinary allocations as fallback. Candidates must pass reference and trace checks and must not increase activation, unique store or combined accounted peak relative to baseline. Performance First minimizes median latency. Memory First minimizes simultaneous accounted storage, then activation peak, then latency. Balanced gives equal weight to latency and accounted peak normalized to source values. RSS is an independently reported outcome. None of these three profiles guarantees lower RSS.

The following three tables use **baseline → Memory First** consistently, even where another profile is faster. Each model has its own profile recommendations. Each recommendation references an already measured policy in the CSV and JSON. These tables use the current calibration sample. The final section evaluates earlier decisions on this run independently. Choices can vary with host load.

## Physical process memory

| Model | Source peaks MiB | Chosen peaks MiB | Median RSS saved | Load set peak¹ |
|---|---|---|---|---|
| MobileNetV2 0.5 | 98.164 / 98.395 | 98.133 / 98.102 | +0.1649% | 2 → 2 |
| SqueezeNet 1.0 | 85.809 / 85.746 | 84.367 / 84.191 | +1.7464% | 0 → 0 |
| SqueezeNet 1.1 | 83.938 / 83.973 | 83.777 / 84.043 | +0.0535% | 0 → 0 |
| GoogLeNet | 186.863 / 186.691 | 186.621 / 186.535 | +0.1067% | 2 → 2 |
| Inception v3 | 515.312 / 515.207 | 515.309 / 515.227 | -0.0015% | 2 → 2 |

¹ Number of the two workers in which the high-water mark recorded immediately after loading did not increase by the end of inference, source → chosen. Each pair of MiB readings shows the two fresh workers, in run order. Savings use the two-worker medians before rounding. Small differences between overlapping ranges should be treated as inconclusive.

Linux VmHWM measures the maximum resident set from process startup through the final timed run. It includes imports, model parsing and shape inference, Python, retained feeds or outputs, tracing metadata, native libraries, allocator effects and shared pages. It excludes the coordinator, later allocation profiling and the ONNX Runtime session. VmRSS snapshots at setup and completion and the earlier VmHWM are retained in JSON. Loading may dominate peak RSS. Subtracting the setup value would not isolate an inference peak. The resident set is neither private allocation size nor whole-machine usage.

## Runtime payloads and workspace

| Model | Activation B | Saved | Unique store B | Workspace B | Store + scratch peak B |
|---|---|---|---|---|---|
| MobileNetV2 0.5 | 4,816,904 → 3,010,560 | 37.50% | 12,654,536 → 10,848,192 | 2,495,232 → 464,640 | 13,343,424 → 11,306,304 |
| SqueezeNet 1.0 | 9,124,608 → 5,971,968 | 34.55% | 14,118,304 → 10,965,664 | 6,986,028 → 1,196,032 | 17,144,140 → 11,559,712 |
| SqueezeNet 1.1 | 6,308,352 → 3,928,576 | 37.72% | 11,250,336 → 8,870,560 | 3,211,264 → 600,064 | 12,081,824 → 9,470,624 |
| GoogLeNet | 6,422,528 → 4,014,080 | 37.50% | 32,893,024 → 30,484,576 | 8,086,528 → 1,524,736 | 38,294,544 → 31,206,496 |
| Inception v3 | 11,063,808 → 8,297,856 | 25.00% | 106,333,216 → 103,567,264 | 27,735,296 → 2,072,064 | 131,302,560 → 105,413,792 |

Bytes are observed from live arrays, with logical tensor lifetime ending at last use. Activation includes feeds, intermediate results and outputs. Unique store counts backing storage once, including weights. These exports showed matching named-total and unique-store peaks. Workspace is the largest separately accounted operator scratch estimate. The simultaneous peak is the maximum over steps of unique live storage plus explicit scratch at that same step. The two column maxima must not be added.

## Latency and calibration cost

| Model | Source ms ± MAD | Chosen ms ± MAD | Latency change | Load ms | Search ms | Calibration s | Rank ms |
|---|---|---|---|---|---|---|---|
| MobileNetV2 0.5 | 114.31 ± 8.70 | 157.76 ± 22.55 | +38.0% | 143.1 → 173.6 | 258.22 | 32.4 | 0.272 |
| SqueezeNet 1.0 | 202.62 ± 17.71 | 187.55 ± 24.34 | -7.4% | 60.6 → 84.0 | 16.17 | 37.3 | 0.169 |
| SqueezeNet 1.1 | 135.59 ± 13.83 | 123.11 ± 10.82 | -9.2% | 95.8 → 186.7 | 95.90 | 41.2 | 0.229 |
| GoogLeNet | 512.95 ± 75.02 | 521.82 ± 63.10 | +1.7% | 719.3 → 449.5 | 45.90 | 65.7 | 0.246 |
| Inception v3 | 899.46 ± 136.02 | 852.55 ± 64.74 | -5.2% | 8670.8 → 1688.1 | 42.06 | 133.7 | 0.249 |

Latency is median ± median absolute deviation (MAD) of ten wall-clock measurements, in milliseconds. MAD is unscaled and is not a confidence interval. Loading is median model import time in milliseconds across two workers per policy, excluding interpreter startup. Search is the scheduler's one-time planning cost. Calibration seconds include the entire worker sweep, including startup, imports, timed trials, additional profiling and reference validation. Ranking milliseconds cover aggregation and profile selection. These costs are distinct from repeated inference. Use a saved verified policy when recalibration is unnecessary.

## Latency experiment

| Model | Pooled ms | Selective ms | Tiles per run | Accounted B |
|---|---|---|---|---|
| MobileNetV2 0.5 | 186.04 | 157.76 | 176 → 68 | 11,306,304 → 11,306,304 |
| SqueezeNet 1.0 | 221.71 | 187.55 | 146 → 66 | 11,559,712 → 11,559,712 |
| SqueezeNet 1.1 | 179.67 | 123.11 | 119 → 57 | 9,470,624 → 9,470,624 |
| GoogLeNet | 563.75 | 521.82 | 167 → 88 | 31,206,496 → 31,206,496 |
| Inception v3 | 962.24 | 852.55 | 329 → 200 | 105,413,792 → 105,413,792 |

Reuse transfers exclusively owned, last-use ReLU or Clip inputs. Pooled adds eight-row convolution and padded MaxPool tiling. Selective keeps pool tiling but skips tiling contiguous unpadded 1×1 convolutions with unit stride, where packed columns already share input storage. This removes some tile calls and copies. Selective was faster on 5 of the five models. The benefit is empirical and model-specific. The previous streaming option remains available separately. It tied convolution tiling on payloads in Phase 8.2 and was outside this four-candidate sweep. No algorithm is claimed to be optimal across unseen inputs or hosts.

## Correctness and accounting audit

All 280 warmup and timed executions across 40 fresh processes passed the reference checks. Maximum absolute output error was 5.722046e-06. The unchanged ONNX Runtime CPU session used one thread and disabled graph optimization. Every named output had to match shape and dtype and pass the existing float32 bound of 2e-5 + 1e-5 × absolute reference. Inputs came from NumPy default_rng with seed 0. SHA-256 input digests agreed across policies and process blocks. These are synthetic correctness inputs for pretrained classifiers, not an accuracy study.

- **Aliasing.** Transfers require a sole remaining consumer, one input slot, no pin, no external feed or initializer, a writable contiguous full allocation and no possible overlap with another live name. Regression tests cover protected outputs, fan-out, borrowed memory, read-only values and shared views. Separate NumPy wrappers around a common bytes, bytearray or memoryview owner now count the full owner once. A further regression test exposed nested NumPy views wrapped through memoryview. A 40-byte allocation plus a 32-byte view was counted as 72 bytes. The ownership walk was corrected after the repeat timings. Neither sweep supplied nested external views. Arbitrary foreign allocators remain outside this guarantee.
- **Copies.** Flatten now makes one explicit C-order copy before reshaping, avoiding a possible second copy for strided arrays. The accounting includes copied convolution filter reshapes, padding, packed columns, per-tile results, pool masks and reductions, Gemm scaling and a conservative allowance for Constant decoding. Temporary lifetimes may overlap less than these allowances assume.
- **Independent checks.** A separate post-measurement execution in each worker compares live and released names with adjusted simulator lifetimes. The worker checks the same peak counters across warmup and timed executions. Tracemalloc diagnostic fields capture visible operator transients on that separate pass. They may include Python bookkeeping and omit native scratch or caching. Unique backing bytes after release now anchor the traced increment. No claim is made that all native allocations are observable.
- **Timing boundary.** The controlled executor validates the schedule, dispatches NumPy operations, manages storage and builds its ordinary trace inside the timer. Input generation, reference execution, result serialization and tracemalloc are excluded. Workers retain classifier output arrays for later comparison, discarding per-run traces after extracting peaks.

## Reproducibility and limits

The study ran on a shared Linux x86-64 CPU host (AMD EPYC 7763). The five original model files were checked against pinned SHA-256 digests. Each worker used a fresh interpreter, one thread for OpenBLAS, MKL and OpenMP, two warmups and five timed executions. The second block reversed candidate order. Each candidate therefore has ten latency samples and two process peaks. Libraries, raw samples, settings, model hashes, orders and numerical checks are in JSON. The earlier adaptive run used a different timing protocol. Compare candidates within this study before drawing conclusions about latency. No physical edge device was tested.

## Repeat validation of the original choices

All 20 model and policy pairs reproduced the same schedules, input hashes, activation peaks, unique buffer peaks and explicit workspace counts. Recalibration chose the same policy for 4 of 15 profile decisions. Timing differences can change the winner even when tensor sizes are identical.

The table below holds the [first run](FIRST_BENCHMARKS.md) choices fixed. Each change compares a previously selected policy with baseline in the **repeat run**. Negative latency means faster. Negative RSS means a smaller process peak. These are fresh timing observations on the same seeded inputs, not a new accuracy dataset.

| Model | Profile | First choice | New choice | Latency change | RSS change |
| --- | --- | --- | --- | ---: | ---: |
| MobileNetV2 0.5 | performance-first | selective | baseline | +38.0% | -0.1649% |
| MobileNetV2 0.5 | balanced | selective | baseline | +38.0% | -0.1649% |
| MobileNetV2 0.5 | memory-first | selective | selective | +38.0% | -0.1649% |
| SqueezeNet 1.0 | performance-first | reuse | reuse | -13.9% | -0.1594% |
| SqueezeNet 1.0 | balanced | pooled | selective | +9.4% | -1.6941% |
| SqueezeNet 1.0 | memory-first | pooled | selective | +9.4% | -1.6941% |
| SqueezeNet 1.1 | performance-first | baseline | selective | +0.0% | +0.0000% |
| SqueezeNet 1.1 | balanced | baseline | selective | +0.0% | +0.0000% |
| SqueezeNet 1.1 | memory-first | pooled | selective | +32.5% | -0.2931% |
| GoogLeNet | performance-first | reuse | baseline | +9.4% | -0.1443% |
| GoogLeNet | balanced | pooled | selective | +9.9% | -0.0638% |
| GoogLeNet | memory-first | pooled | selective | +9.9% | -0.0638% |
| Inception v3 | performance-first | baseline | reuse | +0.0% | +0.0000% |
| Inception v3 | balanced | selective | selective | -5.2% | +0.0015% |
| Inception v3 | memory-first | selective | selective | -5.2% | +0.0015% |

[Frozen-profile CSV](benchmarks/repeatability.csv) · [Frozen-profile JSON](benchmarks/repeatability.json) · [First run CSV](benchmarks/first.csv) · [First run JSON](benchmarks/first.json)
