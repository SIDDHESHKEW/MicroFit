# MicroFit · Making Edge AI Fit

MicroFit is a CPU-based experiment and interactive demonstration for Central India Hackathon 4.0. It tests whether an unchanged ONNX network can run with a smaller peak of live intermediate data. It measures schedules and storage policies under a controlled NumPy executor and checks the outputs against the original model in ONNX Runtime.

[Three-minute demo](DEMO_GUIDE.md) · [Deployment](DEPLOYMENT.md) · [Final report](FINAL_REPORT.md) · [Supported models and limits](LIMITATIONS.md) · [API guide](DASHBOARD.md) · [Architecture](ARCHITECTURE.md)

## Quick start

Use Linux or WSL2, Python 3.12, Node.js 24 and npm. Run these commands from the MicroFit directory. The first installation needs network access for packages and missing models. Downloaded weights stay local. See the deployment guide for Docker and offline setup.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
python tests/fixtures/models.py
python -m benchmarks.prepare_demos
(cd web && npm ci && npm run build)
python -m uvicorn microfit.api.app:app --host 127.0.0.1 --port 8765 --no-proxy-headers --no-access-log
```

On the machine running the server open [Live demo](http://127.0.0.1:8765/#demo) to inspect a local classifier and generate new results. [Workspace](http://127.0.0.1:8765/) opens a labelled recorded example. Benchmark lab reads the Phase 8.3 archive. The web build contains the UI, icons and fonts. FastAPI serves it and all API requests from one origin.

On a Cloud computer, localhost belongs to the remote machine. Open the dashboard inside Cloud Desktop or use the authenticated portal described in [Deployment](DEPLOYMENT.md#hosted-preview-diagnosis). Keep the service single-user and private. It does not implement authentication.

## What to expect

- Inspect tensor dependencies and step through both execution traces. Change the profile or estimated budget and start a fresh run to get a new measured plan.
- Original scheduling already reached a proven full-tensor lower bound on the five pretrained classifiers. Adaptive execution changes storage lifetimes using safe transfers and tiles. The controlled Memory First study recorded 25.00–37.72% lower peak activation payload. Process RSS savings in that study ranged from −0.0015% to +1.7464%. Some plans ran slower.
- The unchanged graph, operations, weights and precision remain part of the experiment. Outputs are checked on generated inputs. Estimated budget satisfaction does not certify a device or imply the process will fit in that amount of RAM.
- Backend modules live under src/microfit. The UI lives under web/src. Tests, model manifests and raw study reports are under tests and benchmarks. Use the [final report](FINAL_REPORT.md) to locate the evidence behind the numbers.

## Verify the installation

Use a second terminal from the project root. The last two checks need the running API and prepared models. The browser test also needs local Chromium.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
python -m pip check
python -m pytest -q
(cd web && CHROMIUM=/usr/bin/chromium npm test)
python -m benchmarks.revalidate
```

The validation command replaces benchmarks/release.json. Run it on an idle server. Existing study scripts below can overwrite their own benchmark files. Keep copies when comparing runs.

## ONNX importer

From the MicroFit directory, use Python 3.12 (tested on Linux with 3.12.14).

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python tests/fixtures/models.py
export PYTHONPATH="$PWD/src"
python -m microfit.graph tests/fixtures/chain.onnx
python -m microfit.graph tests/fixtures/diamond.onnx
python -m microfit.graph tests/fixtures/split.onnx
```

Replace the last argument with a trusted local .onnx path. The generator overwrites only its six example files. The CLI prints JSON metadata, omits weight values and exits with status 2 on import errors.

```python
from microfit.graph.importer import import_model

model = import_model("tests/fixtures/chain.onnx")
print(model.graph.tensors["z"], list(model.dag.edges))
print(model.weights["w"])
```

The importer checks the original graph and performs strict ONNX shape inference on a copy. It supports standard opset 18 Add, Clip, Identity, MatMul, Mul, Neg, Relu and Split. It accepts dense Boolean, conventional 8/16/32/64-bit integer and float16/32/64 tensors. Other operators, custom domains, sparse or overridable initializers, local functions and training graphs are outside this first scope. Catch ModelError for invalid or unsupported models.

Operation IDs are source indices. Empty strings preserve omitted slots. Dependencies and consumers are distinct IDs. Initializer arrays are read-only. A scalar has shape [] and one element. Zero dimensions are literal. Symbolic dimensions retain their names, anonymous dimensions and unknown ranks use null, and unresolved sizes use null. Missing inferred element types fail import. Only fully resolved graphs qualify for future static planning.

These commands inspect models without executing inference or measuring runtime memory.

## Phase 3 · Computational graph inspection

After the setup above, inspect a diamond with an alternative legal order or export the two-input model.

```bash
python -m microfit.graph tests/fixtures/diamond.onnx --graph --order 0 2 1 3
python -m microfit.graph tests/fixtures/multi.onnx --graph > multi.json
```

The default output remains unchanged. With `--graph`, JSON includes operation predecessors and successors, edges with source and target IDs and tensor names, and a deterministic topological order. The optional `--order` checks the supplied permutation before printing. It leaves the canonical order unchanged. Invalid orders exit with status 2 and a diagnostic on stderr.

```python
from microfit.graph.importer import import_model
from microfit.graph.builder import build_graph, graph_json, topological_order, validate_order

model = import_model("tests/fixtures/diamond.onnx")
dag = model.dag  # Already built. build_graph(model.graph) rebuilds from records.
print(list(dag.predecessors(3)), list(dag.successors(0)))
print(dag.nodes[1]["operation"], dag[0][1]["tensors"])
validate_order(dag, topological_order(dag))
validate_order(dag, [0, 2, 1, 3])
report = graph_json(dag)
```

Validation raises ValueError for missing, duplicate, unknown or out-of-order IDs. It verifies dependency constraints only. Actual runtime dispatch remains untested.

## Phase 4 · Tensor lifetimes

After the setup above, omit `--order` for the canonical order or pass any valid permutation.

```bash
python -m microfit.graph tests/fixtures/diamond.onnx --lifetimes --order 0 2 1 3 > lifetimes.json
python -m pytest -q
```

```python
from microfit.graph.importer import import_model
from microfit.memory.lifetime import analyze_lifetimes

dag = import_model("tests/fixtures/diamond.onnx").dag
report = analyze_lifetimes(dag, [0, 2, 1, 3])
print(report.tensors["a"].live_at(3))
print(report.to_json())
```

Operation IDs start at zero. Step 0 marks entry, steps 1 through N follow the supplied order, and N + 1 marks output handoff. Release occurs **after** the indicated step. In this example, operation 0 produces a at step 1. Operations 2 and 1 consume it at steps 2 and 3. Its 16 bytes remain logically required through step 3, including while b is produced. Output y stays through step 5.

Category totals sum each named tensor once across the graph. They do not measure concurrent usage, process memory, allocator overhead or operator workspaces. Unresolved sizes and affected totals are null. See the [accounting rules](ARCHITECTURE.md) for persistent weights and overlapping roles.

## Phase 5 · Theoretical tensor memory simulation

Run from MicroFit after the environment setup above. These commands generate local ONNX files, replay the original node order, replay a supplied order, and save the comparison.

```bash
python tests/fixtures/models.py
export PYTHONPATH="$PWD/src"
python -m microfit.graph tests/fixtures/branches.onnx --simulate
python -m microfit.graph tests/fixtures/branches.onnx --simulate --order 0 2 1 3 4
python -m microfit.graph tests/fixtures/branches.onnx --compare 0 2 1 3 4 --budget-bytes 200 > branches-comparison.json
python -m pytest -q
```

```python
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate, compare

dag = import_model("tests/fixtures/branches.onnx").dag
source = simulate(dag)
comparison = compare(dag, [0, 2, 1, 3, 4], budget_bytes=200)
```

For two custom orders supply baseline IDs with `--order` or the Python keyword `baseline`. Both orders must be complete and topological. An unresolved size stops simulation with a diagnostic. Use `--lifetimes` for partial metadata.

### Reproduced fixture results

| Order | Peak activation bytes | Peak total bytes | First peak step | Steps over 200 bytes |
| --- | ---: | ---: | ---: | --- |
| Original 0 1 2 3 4 | 132 | 260 | 2 | 2, 3 |
| Handwritten 0 2 1 3 4 | 72 | 200 | 2 | None |

The original order holds two 64-byte branch results alongside the 4-byte input at step 2. The alternative reduces the first branch to 4 bytes while the input and first 64-byte result coexist. Both orders keep 128 bytes of weights. The theoretical difference is 60 bytes, or 45.45% of the original activation peak and 23.08% of the original total peak.

These figures describe named tensor payloads only. No model was executed to measure RAM, allocator overhead, operator workspace, latency or numerical agreement.

## Phase 6 · Automatic schedule search

Run in the activated environment from the project root.

```bash
export PYTHONPATH="$PWD/src"
python tests/fixtures/models.py
python -m microfit.graph tests/fixtures/branches.onnx --optimize --budget-bytes 200
python -m microfit.graph tests/fixtures/asymmetric.onnx --optimize --algorithm beam --beam-width 2 --max-candidates 10000 --timeout 5
python -m benchmarks.schedules > benchmarks/schedules.json
python -m pytest -q
```

```python
from microfit.graph.importer import import_model
from microfit.scheduling.optimizer import optimize

report = optimize(import_model("tests/fixtures/branches.onnx").dag, budget_bytes=200)
print(report["recommended_strategy"], report["recommendation"]["order"])
```

Choose `all` (default), `baseline`, `greedy`, `beam` or `exhaustive`. Every comparison includes source order. Default beam width is 4. The exhaustive node limit is 8 (`--max-nodes`). Each search has a 100000-candidate cap by default. The optional timeout is in seconds per search. Use candidate limits without timeouts for reproducible decisions. Timing varies across runs.

### Theoretical peak activation bytes

| Fixture | Source | Greedy | Beam | Exhaustive minimum |
| --- | ---: | ---: | ---: | ---: |
| chain | 32 | 32 | 32 | 32 |
| diamond | 48 | 48 | 48 | 48 |
| split | 32 | 32 | 32 | 32 |
| multi | 48 | 48 | 48 | 48 |
| branches | 132 | 72 | 72 | 72 |
| asymmetric | 72 | 84 | 72 | 72 |

The [benchmark report](benchmarks/schedules.json) records fixture hashes, settings, orders, elapsed search and replay times, and budget outcomes. On branches, both heuristics reached the six-order minimum. Total theoretical payload fell from 260 to 200 bytes, satisfying the 200-byte budget. On asymmetric, greedy materialized a 16-byte side result too early. The recommendation retained source order. These synthetic results do not establish RAM savings, numerical agreement or inference speed.

## Phase 7 · Controlled execution and verification

Use the activated Python 3.12 environment. Install the updated pins for ONNX Runtime CPU.

```bash
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python tests/fixtures/models.py
python -m microfit.graph tests/fixtures/branches.onnx --execute --order 0 2 1 3 4 --seed 0
python -m microfit.graph tests/fixtures/branches.onnx --verify --trials 100 --seed 0
python -m benchmarks.verification > benchmarks/verification.json
python -m pytest -q
```

The Python API accepts caller-supplied NumPy arrays via `microfit.execution.engine.execute(imported_model, feeds, order)`. Omit the order for source order. The CLI generates shape- and dtype-matched inputs with NumPy default_rng, sampling floats uniformly from [-2, 2), signed integers from -2 through 2, unsigned integers from 0 through 4 and booleans from both values. Models requiring constrained data such as explicit Split sizes should use initializer sizes or caller-provided valid feeds.

Verification compares original and recommended execution separately with ONNX Runtime and with each other. Names, shapes and dtypes must match. Integers and booleans require exact values. Nonfinite outputs fail. Floating-point differences must satisfy abs(error) <= atol + rtol * abs(reference). Fixed (atol, rtol) values are (0.01, 0.01) for float16, (0.00002, 0.00001) for float32 and (1e-12, 1e-12) for float64. These allow different rounding in short matrix reductions and an absolute floor near zero. Only float32 was exercised by the six fixture trials. A nonzero error at a zero reference makes maximum relative error undefined (null). Exact numeric equality does not compare byte representations.

The [verification report](benchmarks/verification.json) includes the first trace for each schedule, counts of matching traces, input and model digests, maximum errors across trials and failure details. Timestamps vary. All six models passed 100 trials each on seed 0. Maximum absolute and relative errors against the reference were 6.104e-5 and 1.922e-6. All 1,200 controlled traces agreed with simulation. Only branches changed order. Its observed peak activation payload decreased from 132 to 72 bytes and total store payload from 260 to 200 bytes. These are live array payloads. No physical RAM or inference speed improvement was measured.

## Phase 8 · Pretrained classifiers

See [BENCHMARKS.md](BENCHMARKS.md) for the measured results, source revisions, verification protocol and limitations. The original eight operators are now joined by the seven classifier operators documented there.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src"
python -m benchmarks.pretrained --download
python -m microfit.graph benchmarks/models/squeezenet1_1_Opset18.onnx --benchmark --warmups 2 --repeats 5 --beam-width 4 --seed 0 --budget-bytes 12582912
python -m pytest -q
```

Run without --download to benchmark the three local files again. The suite verifies checksums before importing and replaces the JSON and CSV results. The single-model CLI accepts a trusted local model and prints JSON. Omit --budget-bytes for an unbudgeted single-model run.

## Phase 8.1 · Scheduling effectiveness

See [the investigation](EFFECTIVENESS.md) for the bound, unsuccessful results and selection criteria. After installation, run from MicroFit.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
python -m benchmarks.effectiveness --download
python -m microfit.graph benchmarks/models/mobilenetv2_050_Opset18.onnx --optimize --algorithm investigate
python -m pytest -q
```

Omit --download when files are already present. The suite verifies checksums, runs five models and writes effectiveness.json and effectiveness.csv under benchmarks. The CLI supports individual defer, release, branch and critical policies. The investigate option includes the baseline, existing greedy and beam strategies and four new policies. The study additionally runs width 16. The default optimization behavior remains unchanged.

## Phase 8.2 · Adaptive memory policies

With dependencies installed, run from the project root. The first benchmark command also acquires the pinned models if missing. Skip it if the five exports are present.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.effectiveness --download
python -m benchmarks.adaptive
python -m microfit.graph benchmarks/models/squeezenet1_1_Opset18.onnx --adaptive --tile-rows 8 --repeats 3
python -m pytest -q
```

The CLI prints the selected order, policy, candidate verification and peak events as JSON. Reuse a calibrated policy on the same static model and input signature with the Python API.

```python
from microfit.execution.adaptive import Policy
from microfit.execution.engine import execute, seeded_inputs
from microfit.graph.importer import import_model
from microfit.validation.adaptive import adaptive
import numpy as np

path = "benchmarks/models/squeezenet1_1_Opset18.onnx"
plan = adaptive(path, rows=8, repeats=3)
model = import_model(path)
feeds = seeded_inputs(model, np.random.default_rng(0))
outputs, trace = execute(model, feeds, plan["selected_order"],
                         policy=Policy(**plan["selected_policy"]))
```

See [adaptive results](ADAPTIVE.md) for safety conditions, workspace, latency and limitations. The existing --simulate command still uses separate allocations and cannot predict destructive or streamed execution.

## Phase 8.3 · Validated performance profiles

Run the commands below after installation. If the pinned files are missing, run `python -m benchmarks.effectiveness --download` first. The complete study creates 40 short-lived worker processes sequentially and can take several minutes.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m benchmarks.final
python -m benchmarks.final_report
python -m microfit.graph benchmarks/models/mobilenetv2_050_Opset18.onnx --profile balanced --warmups 2 --repeats 5 --blocks 2 --tile-rows 8 > profile.json
python -m pytest -q
```

Select `performance-first`, `balanced` or `memory-first`. All three decisions are available after one calibration. The CLI marks the requested choice. For future calls reuse the calibrated order and policy on the exact same model and input signature. Recalibrate for different host conditions. This example reads an existing benchmark without rerunning calibration.

```python
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from microfit.execution.adaptive import Policy
from microfit.execution.engine import execute, seeded_inputs
from microfit.graph.importer import import_model

study = json.loads(Path("benchmarks/final.json").read_text())[0]
path = Path("benchmarks/models") / study["model"]
assert sha256(path.read_bytes()).hexdigest() == study["sha256"]
candidate = study["candidates"][study["profiles"]["balanced"]]
model = import_model(path)
feeds = seeded_inputs(model, np.random.default_rng(0))
outputs, trace = execute(model, feeds, candidate["order"], policy=Policy(**candidate["policy"]))
```

[Final results and caveats](FINAL_BENCHMARKS.md) · [Full worker data](benchmarks/final.json) · [Candidate comparison](benchmarks/final.csv)

### Rechecking the same five models

The archived [first calibration](FIRST_BENCHMARKS.md) supplies fixed choices for a second evaluation. Running `python -m benchmarks.final` replaces the latest measurements, preserving benchmarks/first.json and benchmarks/first.csv. Run `python -m benchmarks.final_report` after the complete sweep to validate the records and regenerate [the report](FINAL_BENCHMARKS.md), [comparison CSV](benchmarks/repeatability.csv) and [comparison JSON](benchmarks/repeatability.json).

The frozen-choice comparison uses the original policy and the latest run's baseline for each model. Positive change means higher usage or longer duration. The main CSV columns ending in saved_pct use the reverse sign. Compare within each run because changing system load affects absolute timing.
