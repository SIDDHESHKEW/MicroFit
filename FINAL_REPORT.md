# MicroFit · Final engineering report

**Result.** The five pinned classifiers already reached the lowest peak possible under the separate full-tensor scheduling model. The effective intervention was to change how controlled execution stores and computes values. Across these classifiers, Memory First lowered peak live activation payload by **25.00–37.72%** in both the isolated study and the Phase 10 API rerun. There is no evidence here for a comparable reduction in physical RAM.

[Run the demonstration](DEMO_GUIDE.md) · [Deploy](DEPLOYMENT.md) · [Limits](LIMITATIONS.md) · [Release data](benchmarks/release.json) · [Study CSV](benchmarks/final.csv)

## From model to measured plan

1. Validate a static ONNX model, infer shapes, index the original operations and construct the tensor dependency DAG. Keep weights, operator attributes, precision and topology unchanged.
2. Count distinct consumers. Allocate outputs while inputs are live, release expired values after dispatch and retain outputs through handoff. Simulate the source order and valid alternatives. Unknown sizes cannot produce exact estimates.
3. Compare ready-operation heuristics and bounded beam search. Exhaustive enumeration supplies a reference on small graphs. The five classifiers met the mandatory-overlap bound in source order. The synthetic branching fixture instead benefits from scheduling alone, from 132 B to 72 B.
4. Measure controlled NumPy execution with the original order, a proposed alternative if different, protected buffer transfers and supported tiled policies. Each policy uses a new worker and the same seeded inputs. The engine records actual operation IDs, live arrays and release events. ONNX Runtime independently evaluates the unchanged whole model.
5. Reject failed candidates and regressions in activation, unique storage or simultaneous accounted peaks. Performance First ranks median latency. Memory First ranks accounted peak, activation peak, then latency. Balanced sums normalised latency and accounted peak. A tighter budget can override the requested profile if an eligible plan fits. The baseline remains available. A budget miss is reported.
6. The FastAPI worker records the original and selected traces, compares every named output and checks storage lifetimes. A baseline choice reuses its identical measured trace. The client renders these events and exports the plan or full report. Historical examples remain explicitly labelled.

## Release validation

The Phase 10 rerun used the five SHA-256 checked local models, seed 0, one CPU thread per numerical library, a 128 MiB comparison budget and Memory First. Each model had four policies with one warm-up and three timed executions. All **80** passes across 20 fresh policy workers matched the CPU reference. All policy trace and peak consistency checks passed. The largest absolute error was **5.722046 × 10⁻⁶**. Every output required matching shape and dtype, finite values and elementwise float32 error no larger than 2 × 10⁻⁵ + 10⁻⁵ × |reference|.

| Model | Live selection | Activation bytes, original → selected | Saved | Accounted bytes, original → selected |
|---|---|---:|---:|---:|
| MobileNetV2 0.5 | Selective | 4,816,904 → 3,010,560 | 37.50% | 13,343,424 → 11,306,304 |
| SqueezeNet 1.0 | Pooled | 9,124,608 → 5,971,968 | 34.55% | 17,144,140 → 11,559,712 |
| SqueezeNet 1.1 | Selective | 6,308,352 → 3,928,576 | 37.72% | 12,081,824 → 9,470,624 |
| GoogLeNet | Selective | 6,422,528 → 4,014,080 | 37.50% | 38,294,544 → 31,206,496 |
| Inception v3 | Pooled | 11,063,808 → 8,297,856 | 25.00% | 131,302,560 → 105,413,792 |

The rerun shared CPU resources with builds and tests. Its timings fluctuated substantially. For example, Inception v3 took 1,747.35 → 6,041.64 ms median. Do not interpret that as a controlled policy penalty. The [raw release file](benchmarks/release.json) retains all candidates, trial times, numerical errors, schedules, settings and hashes. The [runner](benchmarks/revalidate.py) checks dispatch IDs and peak values before dropping bulky traces and graph data. Export a live report for full playback events. Recalibration selected different policies in two cases with matching peak storage.

## Latency and physical memory

Use the independent [Phase 8.3 performance study](FINAL_BENCHMARKS.md) for comparison. It used two process blocks in reversed order, two warm-ups and five measured passes per policy per block. Its 280 warm-up and timed executions passed. The measurements below belong to that study only.

| Model | Median latency in ms | Median process high-water RSS saved |
|---|---:|---:|
| MobileNetV2 0.5 | 114.31 → 157.76 | +0.1649% |
| SqueezeNet 1.0 | 202.62 → 187.55 | +1.7464% |
| SqueezeNet 1.1 | 135.59 → 123.11 | +0.0535% |
| GoogLeNet | 512.95 → 521.82 | +0.1067% |
| Inception v3 | 899.46 → 852.55 | −0.0015% |

The largest median slowdown was 38.0% on MobileNetV2. Balanced retained its baseline, giving zero savings. Loading had already set the process peak for three classifiers in both policies and both blocks. Small overlapping RSS differences are inconclusive. The Inception RSS change was slightly adverse.

Activation counts live non-weight data. Unique backing storage also includes weights. Accounted peak takes the largest simultaneous sum of unique storage and explicit workspace. Operator scratch is estimated and native temporaries can remain unobserved. Worker RSS includes loading through timed inference. Coordinator RSS separately measures the parent process through calibration, excluding children. There is no device deployment, measured embedded SRAM use or task-accuracy claim.

## Relationship to prior work

MicroFit implements established methods. Dependency-ready execution relates to one-shot scheduling and pebbling as discussed in [Ordering Chaos](https://arxiv.org/abs/2003.02369) and [New Tools for Peak Memory Scheduling](https://arxiv.org/abs/2312.13526). The implementation uses bounded search and greedy choices with inexpensive replay. It does not reproduce those papers’ full algorithms. The [effectiveness investigation](EFFECTIVENESS.md) explains the bounds and zero-savings cases.

An unshared, last-use ReLU or Clip input can transfer storage to the output. Eight-row convolution and selected padded MaxPool tiles bound explicit scratch while retaining the full destination. Selective tiling skips favourable unpadded pointwise cases. [The earlier ablation](ADAPTIVE.md) found that safe unary reuse alone reached the selected activation peak, but further scratch reduction required tiling. Streaming eligible Conv–ReLU pairs tied ordinary tiling on peak storage. It remains an optional experiment outside the dashboard profile menu. No technique is presented as novel.

## Release evidence and scope

The clean Python installation passed 148 tests, including the previous 142 and six additional release checks. Chromium exercised all recorded models, responsive layouts, cancellation, malformed and unsupported files, recovery, uploaded branch optimisation and a fresh pretrained run with report download. External browser requests were blocked. The application remains a private single-user CPU demonstration. See [deployment diagnostics](DEPLOYMENT.md#hosted-preview-diagnosis) for the authenticated portal restriction and [technical limits](LIMITATIONS.md) for the security and compatibility boundary.
