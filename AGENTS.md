# MicroFit development rules

Read [context](PROJECT_CONTEXT.md), [architecture](ARCHITECTURE.md) and [roadmap](ROADMAP.md) before editing. Inspect existing work and preserve unrelated changes. Work only on the requested phase. Phase 1 ends with documentation and empty scaffolding.

- Keep everything reproducible on a CPU laptop without paid services or special hardware. Add dependencies only when used and pin tested versions.
- Preserve original model files, topology, operators, weights, precision and interfaces. Only change the execution order of independent operations. Fail explicitly on unsupported inputs.
- Keep graph analysis, scheduling, memory replay, execution and validation separate. Use stable IDs, deterministic tie breaks and explicit seeds. Keep presentation code outside the library.
- Require actual dispatch evidence for order claims. Never infer execution order from ONNX serialization. Compare both controlled orders against unchanged whole-model inference.
- Label simulated bytes, observed logical bytes and process memory separately. Retain failures and ties. Never invent results or generalize fixture improvements to deployed devices.
- Add Pytest unit tests in tests/unit and cross-module checks in tests/integration. Keep small reproducible inputs in tests/fixtures and experiment recipes in benchmarks. Once tests exist, run python -m pytest and report failures or skipped checks. Keep large model binaries and generated runs out of source control.
- Update affected documents when contracts change. Report files changed, checks performed, assumptions and unresolved limitations. Stop at the requested milestone.
