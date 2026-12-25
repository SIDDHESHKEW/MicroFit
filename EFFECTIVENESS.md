# Phase 8.1 · Can reordering lower the peak?

**Each of the five pretrained source orders already achieves the minimum possible peak under MicroFit's current tensor rules.** Every model has an early operator whose required input and output payloads alone equal the measured baseline peak. More search cannot eliminate those payloads. This conclusion covers serial, single-execution orders with fixed tensor shapes, fresh outputs, persistent weights and no aliasing.

## Evidence from the original orders

| Classifier | Operations | Choice steps excluding constants | Ready at peak incl. constants | Peak operation ID | Necessary activation bytes | Tracked baseline bytes |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| SqueezeNet 1.0 | 65 | 16 | 1 | 1 ReLU | 2 × 4,562,304 | 9,124,608 |
| SqueezeNet 1.1 | 65 | 16 | 1 | 1 ReLU | 2 × 3,154,176 | 6,308,352 |
| MobileNetV2 0.5 | 170 | 0 | 65 | 12 Clip | 2 × 2,408,448 + 8 | 4,816,904 |
| GoogLeNet | 164 | 94 | 1 | 26 ReLU | 2 × 3,211,264 | 6,422,528 |
| Inception v3 | 215 | 160 | 1 | 5 ReLU | 2 × 5,531,904 | 11,063,808 |

A choice step has at least two ready nonconstant operations immediately before source dispatch. It describes this particular traversal. SqueezeNet's fire modules and the inception blocks allow different orders after the large stem activations. MobileNetV2 has residual edges, but only one nonconstant operation was ready at a time in the source traversal. At its peak the alternatives were future scalar constants.

The lower bound is independent of this choice count. At any operation, its outputs, every distinct nonweight input and any earlier mandatory tensors still needed downstream must coexist. Take the largest such sum over operations and the entry payload. Any legal order must reach it. A validated schedule attaining the bound certifies optimality even without enumerating every order. A positive gap alone would not establish achievable savings. Resident weight bytes are constant, so the conclusion also holds for total named tensor bytes.

## Comparison

The entries below are excess peak activation bytes over the source order. A negative value would be an improvement.

| Classifier | Greedy | Beam 4 | Beam 16 | Defer | Release | Branch | Critical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SqueezeNet 1.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| SqueezeNet 1.1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| MobileNetV2 0.5 | +256 | +256 | +256 | 0 | 0 | 0 | 0 |
| GoogLeNet | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Inception v3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

The recommendation retained baseline on ties. Savings were **0 bytes (0%)** for each model. No solution was discarded for exceeding the illustrative 12 MiB total budget. Only SqueezeNet 1.1 fit.

Greedy ranks small early allocations favorably and does not charge for their future duration. MobileNetV2 consequently carried 64 extra four-byte constants through Clip. Beam search uses the same short-horizon score. Increasing width from 4 to 16 increased explored extensions from 10,407 to 41,415 without changing the peak. The new defer rule alone eliminated this regression. It reproduced source order here. Release, branch and critical priorities also use deferral and added no further peak benefit. Branch priority is a one-step continuation preference. Critical priority measures remaining dependency depth, not kernel duration.

## Verification and scope

The [CSV](benchmarks/effectiveness.csv) and [JSON](benchmarks/effectiveness.json) retain all 40 model and strategy pairs including ties, excesses, timings, actual orders, budget outcomes and bound witnesses. With seed 0, each strategy received one warmup and the same three timed inputs per model. The controlled NumPy executor used original weights and precision. All 120 timed executions passed whole-model CPU ONNX Runtime checks under the existing float32 rule (absolute tolerance 2e-5, relative tolerance 1e-5). Maximum absolute error was 4.77e-6.

Every simulated step agreed with an independent inclusive interval sum from producer and consumer positions. Runtime store names, sizes, releases and call order matched simulation. No accounting error was found in these checks. The store counts payloads, excluding allocator behavior and temporary workspaces. This study timed sequential strategies in one process and did not repeat isolated RSS measurement. See [Phase 8](BENCHMARKS.md) for separate host RSS measurements. Three timing samples are descriptive only.

## Model selection and provenance

[Original manifest](benchmarks/models.json) · [Additional manifest](benchmarks/additional.json)

GoogLeNet and Inception v3 were selected for parallel multiscale paths, static inputs and tractable CPU inference. Both are standard opset 18 ONNX Model Zoo exports with Apache-2.0 card labels. The manifest pins source URLs and SHA-256 digests. Gather, Unsqueeze and AveragePool were added for their operator requirements. No conversion or graph editing was performed.
For both added classifiers, the raw fc.weight and fc.bias bytes were found in their upstream checkpoint files for [GoogLeNet](https://download.pytorch.org/models/googlenet-1378be20.pth) and [Inception v3](https://huggingface.co/timm/inception_v3.tv_in1k/resolve/393d84cc85c467d8fbc0dc81a65c04e87a32572c/model.safetensors). This provenance check covers the classifier heads only.

- ShuffleNet V2 x0.5 was downloaded and inspected. Its opset-17 graph also requires Reshape, Slice, Transpose, Shape, Div and ReduceMean support. It remains a compatibility exclusion.
- The [FPN search](https://huggingface.co/api/models?author=onnxmodelzoo&search=fpn) returned full detection or instance segmentation pipelines. These would require a separate audit of proposal, variable-output and postprocessing support. No standalone static pyramid was selected.
- The same catalog's [LRASPP](https://huggingface.co/api/models?author=onnxmodelzoo&search=lraspp) and [DeepLab](https://huggingface.co/api/models?author=onnxmodelzoo&search=deeplab) searches yielded no matching lightweight exports. This bounded screen cannot establish results for segmentation, other repositories or multi-head networks.

## Related techniques and next experiments

[Ordering Chaos](https://arxiv.org/abs/2003.02369) uses dynamic programming for memory-aware scheduling of irregular networks. For a future graph with a positive bound gap, consider merging prefixes with identical completed operation sets and retaining the smallest historical peak. [New Tools for Peak Memory Scheduling](https://arxiv.org/abs/2312.13526) studies one-shot pebbling and structured graph decomposition. MicroFit's inclusive lifetimes are related, with explicit external feeds, pinned outputs and multiple output slots. [Checkmate](https://arxiv.org/abs/1910.02653) explores rematerialization in training. Recomputing values would change MicroFit's one-execution constraint and would not remove an unavoidable single-operation overlap.

For these five models, investigate last-use in-place ReLU or Clip only after proving unique ownership and alias safety. A backend supporting tiled producer and activation execution could avoid materializing both full arrays at once. Such work needs new memory contracts and numerical checks. Arena reuse may reduce allocator overhead but cannot reduce a compulsory simultaneous payload sum. None of these alternatives was implemented. For scheduling alone, screen future multi-head and encoder-decoder graphs for a baseline above the lower bound before investing in deeper search.
