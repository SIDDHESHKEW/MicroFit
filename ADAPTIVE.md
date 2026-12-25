# MicroFit Phase 8.2 · Adaptive memory results

All five pretrained models used less live activation payload under the selected policies. The measured reduction ranged from **25.00% to 37.72%**. Including weights and explicit simultaneous scratch, the accounted peak decreased by **15.27% to 32.57%**. These are controlled CPU array measurements and workspace estimates. They do not establish physical RAM savings or edge-device performance.

[Reproduction steps](README.md#phase-82--adaptive-memory-policies) · [All 25 candidate rows](benchmarks/adaptive.csv) · [Orders, allocation events and checks](benchmarks/adaptive.json)

## Why the previous bound changed

Each peak below was unavoidable when the original simulator required a new allocation for every output. The new backend transfers ownership of a last-use input during an elementwise operation. The old name then expires. Each listed pair used two distinct arrays in baseline and one in the reuse run. Full tensor names are in peak_live_event in the JSON.

| Source classifier | Peak node ID and operation | Simultaneous baseline activation allocations |
| --- | --- | --- |
| MobileNetV2 0.5 | 12 Clip | conv_pw and Clip result, 2,408,448 B each, plus two 4 B bounds |
| SqueezeNet 1.0 | 1 ReLU | features.0 Conv and features.1 ReLU, 4,562,304 B each |
| SqueezeNet 1.1 | 1 ReLU | features.0 Conv and features.1 ReLU, 3,154,176 B each |
| GoogLeNet | 26 ReLU | conv1 Conv and ReLU, 3,211,264 B each |
| Inception v3 | 5 ReLU | Conv2d_2b_3x3 Conv and ReLU, 5,531,904 B each |

## Baseline → selected policy

The scheduler retained source order for every model. Gains came from established storage and kernel techniques. All sizes below are bytes. The first table reports actual live array payload, with model weights included only in the last column. Array roots are counted once. Named total payload and unique root bytes agreed for these exports.

| Classifier | Policy | Live activation peak | Reduction | Unique store peak incl. weights |
| --- | --- | ---: | ---: | ---: |
| MobileNetV2 0.5 | tiled | 4,816,904 → 3,010,560 | 37.50% | 12,654,536 → 10,848,192 |
| SqueezeNet 1.0 | pooled | 9,124,608 → 5,971,968 | 34.55% | 14,118,304 → 10,965,664 |
| SqueezeNet 1.1 | pooled | 6,308,352 → 3,928,576 | 37.72% | 11,250,336 → 8,870,560 |
| GoogLeNet | pooled | 6,422,528 → 4,014,080 | 37.50% | 32,893,024 → 30,484,576 |
| Inception v3 | tiled | 11,063,808 → 8,297,856 | 25.00% | 106,333,216 → 103,567,264 |

| Classifier | Explicit workspace peak | Simultaneous accounted peak | Reduction | With allocation tracing, diagnostic |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 0.5 | 2,495,232 → 464,640 | 13,343,424 → 11,306,304 | 15.27% | 13,371,749 → 11,344,490 |
| SqueezeNet 1.0 | 6,986,028 → 1,196,032 | 17,144,140 → 11,559,712 | 32.57% | 17,147,417 → 11,563,641 |
| SqueezeNet 1.1 | 3,211,264 → 600,064 | 12,081,824 → 9,470,624 | 21.61% | 12,084,677 → 9,474,308 |
| GoogLeNet | 8,086,528 → 1,524,736 | 38,294,544 → 31,206,496 | 18.51% | 38,298,053 → 31,243,179 |
| Inception v3 | 27,735,296 → 2,072,064 | 131,302,560 → 105,413,792 | 19.72% | 131,305,964 → 105,447,179 |

The simultaneous peak is the maximum of unique live store bytes plus explicit workspace **at each operation**. Adding separate column maxima would overstate simultaneous usage. Conv scratch includes local padded input, packed columns when they do not share storage, and a tile result when applicable. Pool padding, applicable mask and reduction storage, and Gemm scaling temporaries are included. Mask accounting is conservative. Views cost no additional payload. The destination remains fully counted.

A separate calibration pass records tracemalloc high water around dispatch, including visible Python and NumPy temporaries. The last column uses the larger of explicit accounting and the preceding live store plus the traced increment, sampled per dispatch. It avoids counting newly allocated outputs twice. The CSV also gives transient high water above the larger of pre- and post-dispatch traced allocations. Neither technique captures every native BLAS workspace, allocator cache, thread stack, object overhead or caller-owned array. The external harness retains feeds and reference outputs. These figures are not RSS. Phase 8 RSS used a different experiment and cannot substantiate backend savings here.

## Latency and optimization cost

| Classifier | Median execution ms | Change | Scheduling ms | All policy profile passes ms |
| --- | ---: | ---: | ---: | ---: |
| MobileNetV2 0.5 | 124.15 → 120.25 | -3.1% | 282.5 | 1492.2 |
| SqueezeNet 1.0 | 208.30 → 209.00 | +0.3% | 11.1 | 1315.5 |
| SqueezeNet 1.1 | 108.12 → 106.75 | -1.3% | 12.1 | 725.0 |
| GoogLeNet | 377.94 → 448.37 | +18.6% | 32.6 | 2848.8 |
| Inception v3 | 784.26 → 850.62 | +8.5% | 33.5 | 4875.2 |

Scheduling includes the baseline and heuristic replays. Calibration sums one allocation-instrumented warmup per candidate. Both are one-time costs if a validated plan is reused. These figures exclude loading, reference inference and verification runs. Execution timings cover the NumPy executor and its live-store instrumentation with tracemalloc off. Three timed trials on a shared CPU are descriptive. Extra slicing, copying and smaller matrix calls can increase latency, especially on GoogLeNet and Inception v3. The selection objective favors memory, with no speed guarantee.

## Ablations and safety

- **Reuse** alone reached the selected live activation peak on all five models. It never improved the simultaneous accounted peak by itself. The bottleneck moved to other operations or their scratch. No external feed, initializer, pinned output or still-shared input was overwritten.
- **Tiled** adds eight-row convolution with halo handling. Inception v3's largest explicit scratch fell from 27,735,296 to 2,072,064 bytes. MobileNetV2 also selected this policy.
- **Streamed** evaluates eligible adjacent convolution and ReLU pairs per tile directly into the final destination through bounded tile scratch. This avoided a separate full preactivation, but ordinary tiled execution already reused that allocation. Streaming delivered no further peak improvement. MobileNetV2 had no eligible ReLU pair. A stream event represents two operators, with its original source IDs preserved.
- **Pooled** adds padded MaxPool tiling to reuse and tiled convolution. SqueezeNet 1.1 previously had a 12,081,824-byte simultaneous peak under both baseline and convolution tiling. Local pool padding lowered it to 9,470,624 bytes. This policy also won on SqueezeNet 1.0 and GoogLeNet.

The planner compares a finite menu and retains baseline on equal scores or failed eligibility. This does not prove global optimality. It excludes arbitrary in-place operations, reassociation of reductions, general producer-consumer fusion and cross-layer tiling beyond the supported pair. See [architecture](ARCHITECTURE.md) for the exact checks.

## Verification

The suite checks the [original](benchmarks/models.json) and [additional](benchmarks/additional.json) pinned hashes. Each policy used identical seed-0 inputs, one profiled warmup and three timed executions. All 100 controlled executions passed the independent CPU ONNX Runtime comparison with shape and dtype checks and the existing float32 absolute and relative tolerances of 2e-5 and 1e-5. Maximum absolute error was 5.7221e-6. All adjusted lifetime checks passed. The input stream tests numerical agreement, not classification accuracy or bitwise equality. No graph, parameter, precision or reference threshold changes were needed.

## Phase 8.3 validation

See [the isolated profile comparison](FINAL_BENCHMARKS.md) for process high-water RSS, latency variability, workspace accounting and verified profile selection. Earlier results retain their original measurement boundaries.
