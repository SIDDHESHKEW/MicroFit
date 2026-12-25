"""Independent whole-model CPU oracle and per-trial trace checks."""
from hashlib import sha256
from pathlib import Path
import platform

import numpy as np
import onnxruntime as ort

from microfit.execution.engine import execute, seeded_inputs
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.scheduling.optimizer import optimize

# Absolute and relative thresholds fixed before running the fixtures.
TOLERANCES = {"float16": (1e-2, 1e-2), "float32": (2e-5, 1e-5), "float64": (1e-12, 1e-12)}


def compare_arrays(actual, reference):
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        raise ValueError("Output shape or dtype mismatch")
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("Nonfinite output")
    atol, rtol = TOLERANCES.get(str(reference.dtype), (0, 0))
    # Widen diagnostics only. Preserve integer differences even above 2**53.
    if reference.dtype.kind == "f":
        delta = np.abs(actual.astype(np.float64) - reference.astype(np.float64))
    else:
        delta = np.asarray(abs(actual.astype(object) - reference.astype(object)), dtype=float)
    scale = np.abs(reference.astype(np.float64))
    relative = np.divide(delta, scale, out=np.zeros_like(delta), where=scale != 0)
    undefined = bool(np.any((scale == 0) & (delta != 0)))
    bad = delta > atol + rtol * scale
    return dict(shape=list(reference.shape), dtype=str(reference.dtype),
                exact=bool(np.array_equal(actual, reference)), passed=not bool(np.any(bad)),
                atol=atol, rtol=rtol, max_absolute_error=float(np.max(delta, initial=0)),
                max_relative_error=None if undefined else float(np.max(relative, initial=0)),
                first_mismatch=np.argwhere(bad)[0].tolist() if np.any(bad) else None)


def check_trace(model, observed, predicted):
    rows = observed["trace"]
    if len(rows) != len(predicted["timeline"]):
        return False
    live = {}
    previous = 0
    for row, expected in zip(rows, predicted["timeline"]):
        for key in ("step", "operation_id", "activation_bytes", "total_bytes", "after_release_bytes"):
            if row[key] != expected[key]:
                return False
        op = row["operation_id"]
        if op is not None:
            if row["operator"] != model.graph.operations[op].op_type:
                return False
            if not previous <= row["start_ns"] <= row["finish_ns"]:
                return False
            previous = row["finish_ns"]
        live.update({k: model.graph.tensors[k].nbytes for k in expected["allocated"]})
        if row["live"] != live or row["released"] != sorted(expected["released"]):
            return False
        for name in row["released"]:
            del live[name]
    return all(observed[k] == predicted[k] for k in ("peak_activation_bytes", "peak_total_bytes"))


def verify(path, *, trials=100, seed=0):
    if trials < 1:
        raise ValueError("A positive trial count is required")
    model = import_model(path)
    plans = {"original": list(model.dag),
             "optimized": optimize(model.dag)["recommendation"]["order"]}
    predictions = {k: simulate(model.dag, order) for k, order in plans.items()}
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    names = [v.name for v in session.get_outputs()]
    if names != list(model.graph.outputs):
        raise ValueError("Reference output names differ")
    rng = np.random.default_rng(seed)
    digest = sha256()
    traces, comparisons, failures = {}, {}, []
    matched = dict.fromkeys(plans, 0)
    for trial in range(trials):
        feeds = seeded_inputs(model, rng)
        for array in feeds.values():
            digest.update(array.tobytes())
        values = {"reference": dict(zip(names, session.run(None, feeds), strict=True))}
        for key, order in plans.items():
            values[key], observed = execute(model, feeds, order)
            if set(values[key]) != set(names):
                raise ValueError("Controlled output names differ")
            if check_trace(model, observed, predictions[key]):
                matched[key] += 1
            else:
                failures.append(dict(trial=trial, trace=key))
            if trial == 0:
                traces[key] = observed
        for left, right in (("original", "reference"), ("optimized", "reference"),
                            ("optimized", "original")):
            pair = f"{left}_vs_{right}"
            summary = comparisons.setdefault(pair, {})
            for name in names:
                stats = compare_arrays(values[left][name], values[right][name])
                if not stats["passed"]:
                    failures.append(dict(trial=trial, pair=pair, output=name, details=stats))
                if name not in summary:
                    summary[name] = stats.copy()
                    continue
                total = summary[name]
                for field in ("exact", "passed"):
                    total[field] &= stats[field]
                for field in ("max_absolute_error", "max_relative_error"):
                    both = (total[field], stats[field])
                    total[field] = None if None in both else max(both)
                if total["first_mismatch"] is None:
                    total["first_mismatch"] = stats["first_mismatch"]
    return dict(model=Path(path).name, sha256=sha256(Path(path).read_bytes()).hexdigest(),
                inputs_sha256=digest.hexdigest(), seed=seed, trials=trials, orders=plans,
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 onnxruntime=ort.__version__, provider="CPUExecutionProvider",
                                 system=platform.platform(), threads=1),
                simulated_peaks={k: {field: v[field] for field in ("peak_activation_bytes",
                                 "peak_total_bytes")} for k, v in predictions.items()},
                matched_traces=matched, first_trial=traces, comparisons=comparisons,
                failures=failures, passed=not failures)
