# Scope and limitations

## Model compatibility

The dashboard accepts one self-contained, dense, static, inference-only ONNX graph using the default domain at opset 18. Tensor metadata may include booleans, integer widths 8–64 and floating widths 16, 32 or 64. Each operator must also support the input types. The CLI can inspect some symbolic graphs, but dashboard calibration needs every tensor size. Successful static inspection does not guarantee an executable kernel or a matching reference.

| Implemented group | Restrictions |
|---|---|
| Add, Mul, Neg, MatMul, Relu, Identity | Standard supported NumPy semantics with checked output shapes and dtypes. Identity materialises independent storage. |
| Clip, Split | Scalar Clip bounds. Split requires int64 lengths or a matching output count. Splits make independent arrays. |
| Conv, MaxPool, AveragePool | Two spatial dimensions, float32 NCHW, explicit padding, floor mode, default storage order. Conv supports tested groups and depthwise cases. No MaxPool indices. |
| GlobalAveragePool, Flatten, Gemm, Concat | Tested dense classifier cases. Attributes and dtypes must match the implemented semantics. |
| Gather, Unsqueeze, Constant | Valid indices and axes, dense tensor-valued Constant. Generated inputs may be unsuitable for models expecting specially constrained indices. |

Other operators, custom domains, local functions, control flow, training graphs, external weights, sparse tensors and overridable initializers are unsupported. Common attention, transformer, recurrent, detection and segmentation exports may need unsupported operators, dynamic shapes or postprocessing. Even variants of the five classifiers can differ. The five pinned files establish compatibility only for their tested exports. The engine never silently substitutes a different graph, numerical precision or unsupported operation.

## What the numbers mean

- Scheduling permutes independent operations under the original dependency constraints. A chain can offer no freedom. Greedy and beam search have no general optimality guarantee. Tiny exhaustive cases and matching lower bounds certify only the corresponding model and accounting assumptions.
- A tracked activation peak includes live feeds, intermediates and outputs. The theoretical simulator assumes separate, coexisting full inputs and outputs. Last-use transfer and tiling alter the storage contract. The caller may retain feeds and outputs after the executor drops its references.
- Unique storage includes weights and identified backing buffers once. Not all foreign allocations expose ownership. Explicit scratch is an estimate. Combined storage is the maximum at a common step. Native BLAS allocations, allocator caches and process overhead can change real memory. A budget is a selection target, never a memory limit or proof of hardware fit.
- Inference worker high-water RSS includes interpreter startup, model loading and timed passes. It is sampled before diagnostic replay and ONNX Runtime. The live coordinator high-water mark runs from process startup through calibration and excludes child RSS and final reference replay. These separately sampled maxima cannot be added to estimate a simultaneous system peak.
- The controlled NumPy executor is an instrumented CPU reference implementation. This work does not establish a speedup over ONNX Runtime, accelerator throughput or physical device SRAM usage. No embedded device was tested.
- Synthetic seeded inputs validate numerical agreement for the trials performed. Floating-point tolerances are fixed in validation/verify.py. They do not establish bitwise identity, classification accuracy, universal correctness or robustness to distribution shift.

## Safety and capacity

Use trusted files. Separate processes, fixed thread counts, resource caps, ONNX checking and no external tensor loading reduce risk. They do not isolate native libraries from the filesystem or network. No multi-user authorisation is provided. Production deployments for untrusted users would require stronger isolation and authentication.

The dashboard limits jobs to 1,000 operations, 2,000 initializers, 20,000 tensor slots and 256 MiB per inferred tensor. It caps each worker at 4 GiB address space, 180 CPU seconds soft limit, 185 hard, 32 MiB per output file and no core dumps. The service runs one job at a time, accepts up to eight active or queued jobs and retains up to 32 recent records and 12 uploads. A model can still exceed wall time, memory or disk limits. See [deployment](DEPLOYMENT.md) for configuration and recovery.
