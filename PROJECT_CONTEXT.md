# MicroFit — Making Edge AI Fit

Central India Hackathon 4.0 · Phase 1 design

MicroFit asks whether changing the order of independent inference operations can reduce the largest simultaneous activation footprint of an existing ONNX model. In a branched graph, finishing one branch can release a large intermediate before another branch needs storage. A chain may offer no scheduling choice.

Preserve architecture, operator semantics, weights, precision and output interfaces. Execute each original operation once. Exclude retraining, graph rewrites, quantization, spilling and recomputation. Development, testing and demonstrations must run locally on a CPU laptop without devices or paid services.

## What counts as evidence

Compare the original valid node order with a proposed order under the same executor, inputs and accounting rules. Report peak live activation bytes and the step responsible for each peak. Show both execution traces and output checks against original-model inference. Report ties, regressions, unsupported cases and overhead. A smaller simulated peak alone establishes only a prediction. Device feasibility and lower process memory require separate evidence.

## Initial assumptions and risks

- Start with trusted, deterministic, single-graph inference models with concrete dense tensor shapes and fixed-width numeric types. Support only tested operator and opset combinations. Reject unresolved shapes, control flow, random operations, custom domains and mutable state with a specific reason.
- Shape inference can be incomplete. Never assume a missing dimension equals one or zero. A future shape-specific plan must be bound to its input signature.
- Fan-out extends lifetimes. Aliasing, allocator caching, kernel workspaces and session overhead can obscure savings. Dispatching individual operators can increase latency and memory.
- Greedy choices can miss better orders. Exhaustive search grows rapidly. Use small graphs for exact checks and retain the baseline as a fallback.
- CPU kernels can differ across builds. Record the environment and comparison policy. Output agreement applies only to tested inputs.

See [architecture](ARCHITECTURE.md), [roadmap](ROADMAP.md) and [development rules](AGENTS.md). Phase 1 contains no implementation or performance results.

## Phase 2

The [importer guide](README.md) lists the tested scope and commands. Inspection preserves unresolved dimensions for diagnostics. Static planning still requires concrete shapes.

## Phase 8 evidence

The first three pretrained classifiers retained baseline under the simulated activation objective. The [benchmark report](BENCHMARKS.md) distinguishes measured tensor payloads from process RSS. Synthetic improvements alone do not establish savings on pretrained networks.

## Phase 8.1

[Five pretrained classifiers](EFFECTIVENESS.md) attain an order-independent activation lower bound in source order. Keep the demonstrated fixture savings separate from these zero-savings results.

## Phase 8.2

[Adaptive execution](ADAPTIVE.md) changes allocation and tiling policy under the same mathematical graph. Its payload reductions must be distinguished from scheduling alone and from physical RAM savings.

## Phase 8.3 validation

See [the isolated profile comparison](FINAL_BENCHMARKS.md) for process high-water RSS, latency variability, workspace accounting and verified profile selection. Earlier results retain their original measurement boundaries.

## Phase 9

[MicroFit workspace](DASHBOARD.md) provides local uploads, trace inspection, simulation, verified adaptive runs and historical profile comparisons on a Linux CPU. The dashboard keeps run provenance and estimated budgets visible. The underlying model and execution contracts remain unchanged.

## Phase 10 · Final planned release

The [release report](FINAL_REPORT.md) consolidates the evidence and identifies deployment boundaries. Use [Live demo](DEMO_GUIDE.md) for fresh results. Preserve the distinction between simulated tensors, observed activations, explicit scratch, measured worker RSS and unverified hardware requirements.
