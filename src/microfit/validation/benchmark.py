"""One fresh interpreter per controlled schedule, with a separate ORT oracle."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import onnx

from microfit.execution.engine import execute, seeded_inputs
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.scheduling.optimizer import optimize


def rss(field):
    """Linux per-exec high water mark avoids inherited parent resource maxima."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) * 1024
    except OSError:
        return None


def worker(path, order, seed, warmups, repeats):
    model = import_model(path)
    rng = np.random.default_rng(seed)
    prediction = simulate(model.dag, order)
    setup = rss("VmRSS")
    for _ in range(warmups):
        execute(model, seeded_inputs(model, rng), order)
    times, hashes, traces, outputs = [], [], [], []
    for _ in range(repeats):
        feeds = seeded_inputs(model, rng)
        hashes.append(sha256(b"".join(x.tobytes() for x in feeds.values())).hexdigest())
        start = perf_counter_ns()
        result, observed = execute(model, feeds, order)
        times.append((perf_counter_ns() - start) / 1e6)
        outputs.append(result)
        traces.append(observed)
    high = rss("VmHWM")

    # Keep the reference session outside the measured process-memory window.
    import onnxruntime as ort
    from .verify import check_trace, compare_arrays
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(seed)
    for _ in range(warmups):
        seeded_inputs(model, rng)
    checks = []
    for output in outputs:
        ref = session.run(None, seeded_inputs(model, rng))
        names = [v.name for v in session.get_outputs()]
        if set(names) != set(output):
            raise ValueError("Output names differ")
        checks.append({k: compare_arrays(output[k], arr)
            for k, arr in zip(names, ref, strict=True)})
    return dict(latency_ms=times, median_ms=statistics.median(times), setup_rss_bytes=setup,
                peak_rss_bytes=high, input_hashes=hashes, reference_checks=checks,
                numerical_match=all(v["passed"] for trial in checks for v in trial.values()),
                trace_match=all(check_trace(model, t, prediction) for t in traces),
                tracked_activation_bytes=max(t["peak_activation_bytes"] for t in traces),
                tracked_total_bytes=max(t["peak_total_bytes"] for t in traces),
                observed_order=[s["operation_id"] for s in traces[0]["trace"][1:-1]],
                onnxruntime=ort.__version__)


def benchmark(path, *, budget_bytes=12582912, seed=0, warmups=2, repeats=5, beam_width=4):
    if repeats < 1 or warmups < 0:
        raise ValueError("Expected positive repeats and nonnegative warmups")
    path = Path(path)
    model = import_model(path)
    report = optimize(model.dag, beam_width=beam_width, budget_bytes=budget_bytes, max_nodes=1)
    rows = report["strategies"]
    rows.pop("exhaustive")
    hashes = None
    for row in rows.values():
        if row["order"] is None:
            raise ValueError(f"Search incomplete: {row['status']}")
        args = [str(path.resolve()), row["order"], seed, warmups, repeats]
        process = subprocess.run([sys.executable, "-m", "microfit.validation.benchmark"],
                                 input=json.dumps(args), text=True, capture_output=True,
                                 env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                          MKL_NUM_THREADS="1"))
        if process.returncode:
            raise ValueError(process.stderr)
        row.update(json.loads(process.stdout))
        if hashes is not None and hashes != row["input_hashes"]:
            raise ValueError("Schedules used different inputs")
        hashes = row["input_hashes"]
    report.update(model=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                  operators=dict(Counter(op.op_type for op in model.graph.operations)),
                  inputs={k: model.graph.tensors[k].shape for k in model.graph.inputs},
                  opset=model.graph.opset, seed=seed, warmups=warmups, repeats=repeats,
                  python=platform.python_version(), numpy=np.__version__, onnx=onnx.__version__,
                  system=platform.platform(), passed=all(r["numerical_match"] and r["trace_match"]
                                                        for r in rows.values()))
    report.pop("recommendation")
    return report


if __name__ == "__main__":
    print(json.dumps(worker(*json.load(sys.stdin)), allow_nan=False))
