"""Single-job process. Only the server supplies paths and task names."""
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import onnx
from google.protobuf.message import DecodeError

from microfit.graph.importer import import_model
from microfit.graph.builder import graph_json
from microfit.memory.simulator import simulate
from microfit.validation.profiles import calibrate, choose
from microfit.validation.benchmark import rss


def progress(percent, message):
    print(json.dumps(dict(progress=percent, message=message)), flush=True)


def reject_external(message):
    if isinstance(message, onnx.TensorProto) and (
            message.external_data or message.data_location == onnx.TensorProto.EXTERNAL):
        raise ValueError("External tensors are disabled. Upload one self-contained ONNX file.")
    for field, value in message.ListFields():
        if field.message_type:
            for item in (value if field.is_repeated else [value]):
                reject_external(item)


def inspect(path):
    # Parse bytes without following any external paths, before checker or Runtime.
    try:
        raw = onnx.load_model_from_string(path.read_bytes())
    except DecodeError:
        raise ValueError("Invalid ONNX file. Could not decode the model.") from None
    reject_external(raw)
    if len(raw.graph.node) > 1000 or len(raw.graph.initializer) > 2000:
        raise ValueError("Dashboard limit exceeded (1,000 operations or 2,000 weights).")
    if sum(len(op.input) + len(op.output) for op in raw.graph.node) > 20000:
        raise ValueError("Dashboard limit exceeded (20,000 tensor slots).")
    del raw
    model = import_model(path)
    for name, t in model.graph.tensors.items():
        if t.nbytes is None:
            raise ValueError(f"Dynamic shape for {name}. Export static input dimensions.")
        if t.nbytes > 256*1024**2:
            raise ValueError("Single tensor exceeds the 256 MiB dashboard limit.")
    if not model.graph.outputs:
        raise ValueError("The model has no outputs.")
    return model


def describe(path, model):
    with path.open("rb") as stream:
        checksum = file_digest(stream, "sha256").hexdigest()
    return dict(graph=json.loads(graph_json(model.dag)), size=path.stat().st_size,
                sha256=checksum, compatible=True)


def replay(model, report, profile, budget):
    import onnxruntime as ort
    from microfit.execution.engine import execute, seeded_inputs
    from microfit.execution.adaptive import Policy
    from microfit.validation.adaptive import check_storage
    from microfit.validation.verify import compare_arrays
    rows = report["candidates"]
    # Prefer a verified, non-regressing choice within the accounted budget.
    fitting = {k: v for k, v in rows.items()
               if v["passed"] and v["peak_accounted_bytes"] <= budget}
    selected = report["profiles"][profile]
    if rows[selected]["peak_accounted_bytes"] > budget and fitting:
        selected = choose(dict(fitting, baseline=rows["baseline"]), "memory-first")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(report["path"]), opts, providers=["CPUExecutionProvider"])
    feeds = seeded_inputs(model, np.random.default_rng(report["seed"]))
    reference = dict(zip((x.name for x in session.get_outputs()), session.run(None, feeds), strict=True))
    runs = {}
    for label, key in (("original", "baseline"), ("optimized", selected)):
        if label == "optimized" and key == "baseline":
            # Identical policy, inputs and order. Display the same measured trace.
            runs[label] = runs["original"]
            continue
        row = rows[key]
        values, actual = execute(model, feeds, row["order"], policy=Policy(**row["policy"]))
        trace = actual["trace"]
        if set(values) != set(reference):
            raise ValueError("Reference output names differ")
        checks = {k: compare_arrays(values[k], ref) for k, ref in reference.items()}
        if (not row["passed"] or not all(c["passed"] for c in checks.values())
                or not check_storage(model, row["order"], trace)
                or any(row[f] != actual[f] for f in ("peak_activation_bytes", "peak_unique_bytes",
                                                      "peak_accounted_bytes", "peak_workspace_bytes"))):
            raise ValueError("Verification or storage check failed. No plan released.")
        del values
        for e in trace:
            e.pop("live")
        runs[label] = dict(row, trace=trace, checks=checks)
    winner = rows[selected]
    plan = dict(sha256=report["sha256"], profile=profile, candidate=selected,
                order=winner["order"], policy=winner["policy"], budget_bytes=budget,
                fits_estimate=winner["peak_accounted_bytes"] <= budget)
    return dict(plan=plan, runs=runs, candidates=rows, verified=True,
                calibration_ms=report["calibration_ms"], selection_ms=report["selection_ms"],
                planning_ms=report["planning_ms"], seed=report["seed"],
                repeats=report["repeats"], blocks=report["blocks"])


def run(path, action, profile, budget, order=None, history=None):
    progress(3, "Validating ONNX and inferring shapes")
    model = inspect(path)
    if action == "inspect":
        return describe(path, model)
    if action == "simulate":
        return simulate(model.dag, order, budget_bytes=budget)
    if action == "verify":
        from microfit.validation.verify import verify
        progress(20, "Checking both orders with ONNX Runtime")
        return verify(path, trials=3)
    data = describe(path, model)
    if history is None:
        progress(8, "Searching dependency-safe orders")
        def mark(name, done, total):
            progress(10 + int(77*done/total), f"Testing {name} · policy {done+1} of {total}")
        history = calibrate(path, model.dag, warmups=1, repeats=3, blocks=1,
                            tile_rows=8, seed=0, progress=mark)
        data["coordinator_peak_rss_bytes"] = rss("VmHWM")
        data["environment"] = {k: history[k] for k in ("platform","python","numpy","threads","warmups")}
        data["policy_trials"] = history["runs"]
        data["source"] = "live"
    else:
        data["source"] = "recorded"
    if history["sha256"] != data["sha256"]:
        raise ValueError("Model checksum differs from the benchmark.")
    progress(90, "Recording traces and checking reference outputs")
    return dict(data, **replay(model, dict(history, path=path), profile, budget))


if __name__ == "__main__":
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (4*1024**3, 4*1024**3))
    resource.setrlimit(resource.RLIMIT_CPU, (180, 185))
    resource.setrlimit(resource.RLIMIT_FSIZE, (32*1024**2, 32*1024**2))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    params = {}
    try:
        params = json.load(sys.stdin)
        params["path"] = Path(params["path"])
        result = run(**params)
        Path("result.json").write_text(json.dumps(result, allow_nan=False))
    except Exception as exc:
        message = str(exc).replace(str(params.get("path", "model.onnx")), "model.onnx").splitlines()
        print(json.dumps({"error": (message[-1][:260] if message else "Unsupported model or execution failure")}))
        sys.exit(1)
