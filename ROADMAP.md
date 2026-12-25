# Development roadmap

Each phase ends at its acceptance criteria. Use small local fixtures so modules can be tested without the full pipeline.

| Phase | Deliverable | Acceptance criteria |
| --- | --- | --- |
| 1 | Foundation | Four linked planning and guidance documents exist. Module, test and benchmark directories contain placeholders only. Execution control and independent checks are specified. |
| 2 | Graph import | Pin a laptop Python environment and add Pytest fixtures. Chain, diamond, repeated-input and multi-output models yield expected edges, slots, sizes and roles. Invalid and unsupported models fail with reasons. |
| 3 | Computational graph extraction | Preserve operation slots and tensor dependencies, verify DAG structure and legal orders, reject invalid orders and export graph JSON through the CLI. |
| 4 | Tensor lifetimes | Check inclusive allocation and release intervals against hand calculations across legal orders. Verify reference counts, pinned outputs, unknown sizes, disjoint category totals and CLI JSON. |
| 5 | Memory simulation | Replay hand-authored plans without runtime dependencies. Per-step totals match manual calculations and an independent interval oracle for fan-out, unused outputs, scalars and pinned outputs. Reject illegal plans and unknown sizes. Verify total budgets and signed peak comparisons against the original ONNX order. Export labeled theoretical timelines. |
| 6 | Scheduling | Test deterministic ready-set choices against enumerated legal orders on tiny graphs. Record gaps to optimum. Demonstrate a strict simulated reduction on a hand-checkable order-sensitive fixture and a tie on a chain. Selected plans never exceed baseline under replay. Verify budget outcomes, limits, regression fallback and exported JSON. |
| 7 | Controlled NumPy execution | Execute both schedules on identical seeded inputs for 100 trials per fixture. Check all eight operators, call order, store payloads, releases and three output pairs against whole-model ONNX Runtime and simulation. Reject corrupted traces and incorrect results. |
| 8 | Reproducible evaluation | Run baseline, greedy and beam orders on three pinned pretrained classifiers with isolated workers and ONNX Runtime output checks. Publish local reproduction commands, manifests, validation results, payload peaks, process peaks and timings. Repeat in fresh worker processes and compare plans and payloads. Report unchanged or worse outcomes. |
| 8.1 | Scheduling effectiveness | Compare old and experimental policies on five pinned models. Verify lower bounds, interval sums, tracked payloads and reference outputs. Retain regressions and document exclusions. |
| 8.2 | Adaptive execution | Verify protected last-use transfers, convolution and pooling tiles, streamed ReLU, scratch accounting and fallback against unchanged CPU references on five models. |
| 8.3 | Final validation | Measure isolated process peaks and repeated latency separately from payload, scratch, loading and calibration. Verify every profile candidate, source fallback and complete suite. |
| 9 | Backend and interactive dashboard | Inspect uploads, simulate and verify isolated jobs, cancel work, replay both traces, compare profiles and export plans and reports. Check API contracts and browser workflow. See [dashboard guide](DASHBOARD.md). |
| 10 | Release and demonstration | Validate a clean install, restricted preview framing, cancellation, deadlines, recovery, Chromium layouts, offline execution, container configuration and five-model numerical agreement. |

## Release status

Phases 1–9 are implemented. Phase 10 is the final planned phase. The [release report](FINAL_REPORT.md) records five-model revalidation, 148 passing tests, the [judge walkthrough](DEMO_GUIDE.md) and deployment checks. The [managed portal](DEPLOYMENT.md#hosted-preview-diagnosis) still requires an authenticated end-to-end check. Local delivery is independent of it. No further development phase is planned.
