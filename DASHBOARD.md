# MicroFit local dashboard

Run from the MicroFit directory on Linux. Tested with Python 3.12 and Node 24. This workspace already contains the models and the built dashboard.

For the final release start with [Live demo](DEMO_GUIDE.md). It inspects locally installed models and waits for a fresh measured run. See [deployment](DEPLOYMENT.md) for offline and container options.

## Rebuild and launch

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src"
python tests/fixtures/models.py
python -m benchmarks.prepare_demos
(cd web && npm ci && npm run build)
python -m uvicorn microfit.api.app:app --host 127.0.0.1 --port 8765
```

Open [MicroFit](http://127.0.0.1:8765) or [the API explorer](http://127.0.0.1:8765/docs). Run one server worker. Stop it with Ctrl+C. The preparation command verifies cached weights and downloads missing files from the pinned manifests in benchmarks. For offline use, copy those five files into benchmarks/models first. The historical lab and stored replays can be viewed without the weights. Regenerate replays with `OPENBLAS_NUM_THREADS=1 python -m benchmarks.replays` against matching model checksums and final.json.

## Walkthrough

1. The workspace opens a **recorded** Memory First plan. Model selection loads the corresponding replay or inspects a new file. Upload a single ONNX file or choose Branching demo for a short live run.
2. Set 200 B for Branching demo. Simulate original order to see theoretical tensor peaks without reuse. Choose Memory First and run optimisation. Watch the worker test policy candidates. Cancel stops the worker group. Existing completed results keep their own profile and source label.
3. On the branching fixture the verified schedule reduces live activation payload from 132 B to 72 B. Peak accounted storage drops from 260 B to 200 B. Budget edits update the displayed comparison immediately. Run again to apply them to selection and export a new plan.
4. Click the timeline or a graph node, switch order, play recorded events and inspect releases and ownership transfers. The two traces align by step index. Different operations can occur at the same index. The first step represents input storage and the last represents output handoff. Graph columns represent dependency depth. Drag the canvas, scroll, zoom or centre the selected node.
5. Export the displayed plan, graph or report locally. The benchmark lab reads the five historical Phase 8.3 comparisons, including ties, with JSON and CSV downloads. Live runs do not replace historical measurements.

## Measurement boundaries

Live optimisation delegates to the existing profile validator. Each policy gets a fresh CPU process, identical seeded inputs, one warm-up and three timed passes. Recorded timings retain the Phase 8.3 protocol. Performance First ranks measured median latency, Memory First ranks peak accounted storage, and Balanced sums baseline-normalised storage and latency. Only verified candidates without regression in tracked activation, unique buffers or accounted peak qualify. If the chosen profile exceeds budget and a qualifying plan fits, the worker prefers Memory First among fitting candidates. Otherwise the result shows an exceeded estimate. A baseline choice is a valid result. Profile rankings can vary with CPU load.

Controlled replay checks both schedules against ONNX Runtime and validates storage and peak agreement before releasing a plan. Numerical tolerances come from the existing verifier. Timings exclude the extra replay. The profile search tests scheduling, transfers and tiled policies. Streaming remains outside this candidate set. Technique counts describe actual events and cannot establish independent savings.

Activation includes live non-weight tensors. Named payload includes weights. Unique buffers count shared backing storage once. Accounted storage adds explicit workspace at each step before taking the peak. Linux process high-water RSS also reflects model loading, runtime libraries, allocation and other effects. Temporary native allocations may escape explicit tracking. Budget fit is an estimate only. No embedded hardware compatibility is certified.

## API and security boundary

GET /api/health reports the configured upload and job limits. Simultaneous identical optimisation requests share a job ID. Cancelling that ID stops the shared job. Use same-origin requests with X-MicroFit set to 1 for POST and DELETE. Send JSON with Content-Length for job submissions. Use a raw binary body for uploads. Example requests follow.

```bash
base=http://127.0.0.1:8765/api
curl "$base/models"
curl -H 'X-MicroFit: 1' -H 'Content-Type: application/octet-stream' --data-binary @tests/fixtures/branches.onnx "$base/upload"
curl -H 'X-MicroFit: 1' -H 'Content-Type: application/json' -d '{"model":"branches","action":"optimize","profile":"memory-first","budget":200}' "$base/jobs"
```

| Route under /api | Contract |
|---|---|
| POST /upload | Return a model ID and an asynchronous inspection job. Static validation does not guarantee executable operator attributes. |
| POST /jobs | Use a catalogue or upload ID as model. Actions include inspect, simulate, verify and optimize. Simulation accepts an optional operation ID order. Budgets use integer bytes. |
| GET /jobs/{id} | Poll queued, running, error, cancelled or done with progress and message. Percentages mark work stages, independent of elapsed time. |
| DELETE /jobs/{id} | Cancel pending or running work. |
| GET /jobs/{id}/result | Fetch the action result. Standalone verify checks schedule-only execution for three trials. Optimise includes adaptive verification. |
| GET /jobs/{id}/graph or /plan | Download an available artifact. |
| GET /replays/{model}, /benchmarks/json or /benchmarks/csv | Read verified recorded data. |

This is a single-user loopback service. Keep it private. No authentication or OS container boundary is supplied. Only process models from trusted sources. Worker processes inherit the user's filesystem and network rights. Resource limits and separate processes reduce exposure to malformed files without containing native library exploits.

Uploads have random identifiers and private temporary storage. External tensor references are rejected before path-based model loading. The dashboard requires static, self-contained standard opset 18 models with supported operations. Limits include 100 MiB per file, 1,000 nodes, 2,000 initializers, 256 MiB per tensor, 4 GiB address space per worker, 180 CPU seconds per process and 360 seconds per active job. The service keeps at most 12 uploads and 32 recent jobs, admits eight pending or active jobs and executes one at a time. Uploads time out after 120 seconds. Failed or cancelled inspections discard their uploaded file. Graceful shutdown removes temporary storage.

## Regression checks

With the server running, use a second terminal from the project directory.

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD/src" OPENBLAS_NUM_THREADS=1
python -m pytest -q
(cd web && CHROMIUM=/usr/bin/chromium npm test)
```

The browser check requires local Chromium. It covers recorded models, profile comparison, playback, graph inspection, themes, cancellation, invalid upload, simulation, fresh optimisation, plan download and mobile width. Run it against an idle service.

## Phase 9 live integration results

[Machine-readable checks](benchmarks/dashboard_validation.json) capture fresh Balanced runs using the default 10 MiB estimate. All original and selected outputs passed ONNX Runtime checks. These jobs ran on a shared development CPU during other work. Use the isolated Phase 8.3 study for latency comparisons.

| Model | Selected policy | Original activation bytes | Selected activation bytes | Reduction |
|---|---|---:|---:|---:|
| SqueezeNet 1.1 | Pooled | 6,308,352 | 3,928,576 | 37.72% |
| SqueezeNet 1.0 | Selective | 9,124,608 | 5,971,968 | 34.55% |
| MobileNetV2 0.5 | Baseline | 4,816,904 | 4,816,904 | 0% |
| GoogLeNet | Selective | 6,422,528 | 4,014,080 | 37.50% |
| Inception v3 | Selective | 11,063,808 | 8,297,856 | 25.00% |

MobileNetV2 retained its original schedule under the measured Balanced ranking. The recorded dashboard opens on Memory First, which may choose a different candidate. The reductions above apply only to tracked activation payload.
