# MicroFit · Pretrained classifier benchmarks

**The recommended schedule saved 0 bytes on all three pretrained classifiers.** Both SqueezeNets tied the original peak. Greedy and beam search each made MobileNetV2's peak 256 bytes larger. MicroFit retained the original order on all three. These results apply to the tested orders and inputs. No exhaustive optimality claim is made.

## What determined the peaks

- SqueezeNet 1.0 and 1.1 reached their peaks at step 2, before the first parallel fire-module branches. The initial convolution result must coexist with the separately allocated ReLU result. Beam reordered later branches without changing this peak.
- MobileNetV2 reached its peak at source node 12 in every run. Original order held 8 bytes of Constant results at this point. Both searches produced small constants early and held 264 bytes of them at the same operation. The extra 64 float32 scalars explain the increase. This is a regression of approximately 0.0053% in activation payload.
- Only SqueezeNet 1.1 met the illustrative 12 MiB total tensor budget. Budget compliance does not establish that an application fits in 12 MiB of physical memory.

## Results

| Model | Order | Activation B | Total B | Saved B | Median ms | Plan ms | Peak RSS MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mobilenetv2_050 | baseline | 4,816,904 | 12,654,536 | 0 | 74.06 | 1.229 | 98.09 |
| mobilenetv2_050 | greedy | 4,817,160 | 12,654,792 | -256 | 118.22 | 6.099 | 98.20 |
| mobilenetv2_050 | beam | 4,817,160 | 12,654,792 | -256 | 120.94 | 19.499 | 98.32 |
| squeezenet1_0 | baseline | 9,124,608 | 14,118,304 | 0 | 155.51 | 0.786 | 86.32 |
| squeezenet1_0 | greedy | 9,124,608 | 14,118,304 | 0 | 129.70 | 1.978 | 86.62 |
| squeezenet1_0 | beam | 9,124,608 | 14,118,304 | 0 | 159.94 | 4.493 | 86.04 |
| squeezenet1_1 | baseline | 6,308,352 | 11,250,336 | 0 | 83.38 | 0.508 | 86.26 |
| squeezenet1_1 | greedy | 6,308,352 | 11,250,336 | 0 | 108.30 | 1.124 | 85.91 |
| squeezenet1_1 | beam | 6,308,352 | 11,250,336 | 0 | 81.54 | 4.674 | 86.12 |

Saved bytes are source minus candidate for both activation and total payloads. All 45 timed outputs passed name, shape, dtype and numerical checks against the unchanged whole-model ONNX Runtime CPU reference with graph optimizations disabled and one thread. Maximum absolute error was 4.768372e-06 and maximum relative error was 0.0003696386. The final run used the Phase 7 float32 criterion of absolute error ≤ 2e-5 + 1e-5 × absolute reference value. Near zero, the absolute term dominates. The preliminary run used a looser classifier threshold and was repeated with the original stricter criterion. The tables and reports use the final run only.

All measurements are from CPU processes in a shared Linux environment. The tracked figures are sums of actual array nbytes in the runtime tensor store. The simulator independently predicted the same peaks, live names, releases and step totals on every timed invocation. Inputs, intermediates and outputs count as activations. Total adds persistent initializer weights. Produced Constant tensors count as activations.

## Protocol and interpretation

Run the [reproduction commands](README.md#phase-8--pretrained-classifiers) from the repository root. The [manifest](benchmarks/models.json) pins filenames, exact URLs, repository revisions, publisher license labels and SHA-256 digests. For manual acquisition, save each source URL under its manifest filename in benchmarks/models/. The [JSON report](benchmarks/pretrained.json) contains all orders, observed IDs, per-trial times, verification errors and input hashes. The [CSV table](benchmarks/pretrained.csv) contains nine comparison rows.

Each original ONNX graph has one static float32 input of shape 1 × 3 × 224 × 224. No model conversion, folding, precision changes or retraining were performed. Source, greedy and width-four beam schedules each ran in a fresh interpreter. NumPy default_rng seed 0 generated uniform values in [-2, 2). Two warmups preceded five distinct timed inputs, identical across strategies. This tests computation and output agreement, with no claim about classification accuracy. Repeated runs reproduced the schedules and payloads.

Latency is the median of five synchronous instrumented NumPy executions, including schedule validation, tensor bookkeeping and tracing. It excludes loading, random input generation, scheduling and reference inference. Planning time includes schedule selection and simulator replay for each strategy. Baseline planning covers source order and replay. BLAS and OpenMP thread limits were set to one. Timings vary with system load. Even identical orders can differ in latency. No speedup is established.

Setup RSS is current resident memory after import and simulation. Peak RSS is Linux VmHWM in a fresh process before starting the independent reference session. It includes interpreter, imports, loading, simulation, NumPy workspaces, retained outputs and trace metadata, allocator caching and shared pages. It can peak during setup. Subtracting setup RSS cannot isolate activation memory. This is host process evidence only, with no edge hardware validation.

## Operator audit

The earlier opset-18 implementation handled Add, Mul, MatMul, Neg, Relu, Identity, Clip with optional scalar bounds, and Split by sizes or output count. It requires dense fixed-width types, known shapes for execution and standard ONNX domains. Dynamic metadata remains inspectable. Operator support does not cover arbitrary opsets or every dtype.

| Model | Node inventory |
| --- | --- |
| SqueezeNet 1.0 and 1.1, each | 26 Conv, 26 Relu, 8 Concat, 3 MaxPool, 1 GlobalAveragePool, 1 Flatten |
| MobileNetV2 0.5 | 52 Conv, 70 Constant, 35 Clip, 10 Add, 1 GlobalAveragePool, 1 Flatten, 1 Gemm |

Seven additions follow the [ONNX operator specifications](https://onnx.ai/onnx/operators/). Conv and MaxPool support explicit padding, stride and dilation on NCHW float32 inputs. Conv supports optional bias, groups and depthwise filters. Pooling uses floor mode without index outputs. Automatic padding and ceil mode are rejected. Concat uses the supplied axis, Flatten copies the reshaped result, GlobalAveragePool averages spatial axes, Gemm supports transposes and alpha/beta scaling, and Constant requires a tensor value. Regression tests compare composed kernels with ONNX Runtime, including grouped and depthwise convolutions.

## Pretrained provenance

The three ONNX Model Zoo cards label these exports Apache-2.0. This records publisher metadata. Original training data and checkpoints may carry separate terms. Selection used static input dimensions, small model files, branch or residual structure and compatibility with opset 18. All selected models are included.

Each SqueezeNet export matched all 52 initializer byte arrays against the corresponding official PyTorch checkpoint archives for [1.0](https://download.pytorch.org/models/squeezenet1_0-b66bff10.pth) and [1.1](https://download.pytorch.org/models/squeezenet1_1-b8a52dc0.pth). MobileNetV2 classifier weight and bias bytes matched the [timm ImageNet checkpoint](https://huggingface.co/timm/mobilenetv2_050.lamb_in1k/tree/8990230b131c231ad38b217b23cf9d2e7e70e8d0). This last check covers only the classifier parameters.

## Phase 8.1 follow-up

See the [scheduling investigation](EFFECTIVENESS.md) for schedule-independent bounds, the five-model study and the constant-deferral ablation. The original measurements above are preserved.

## Phase 8.2

[Adaptive results](ADAPTIVE.md) report measured storage changes under a different execution contract. The original scheduling-only baseline above remains unchanged.

## Phase 8.3 validation

See [the isolated profile comparison](FINAL_BENCHMARKS.md) for process high-water RSS, latency variability, workspace accounting and verified profile selection. Earlier results retain their original measurement boundaries.
