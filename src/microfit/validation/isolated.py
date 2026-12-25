"""Single-use process. Keep reference sessions and allocation profiling outside RSS."""
from hashlib import sha256
import json
import os
import sys
from time import perf_counter_ns
import tracemalloc

import numpy as np

from microfit.execution.engine import execute, seeded_inputs
from microfit.execution.adaptive import Policy
from microfit.graph.importer import import_model
from .benchmark import rss


def run(path, order, policy, seed, warmups, repeats):
    policy = Policy(**policy)
    start = perf_counter_ns()
    model = import_model(path)
    load_ms = (perf_counter_ns()-start)/1e6
    setup, load_peak = rss("VmRSS"), rss("VmHWM")
    rng = np.random.default_rng(seed)
    times, hashes, outputs, metrics = [], [], [], []
    for i in range(warmups + repeats):
        feed = seeded_inputs(model, rng)
        # Hash contiguous inputs without allocating a duplicate tensor.
        digest = sha256()
        for x in feed.values():
            digest.update(x)
        hashes.append(digest.hexdigest())
        start = perf_counter_ns()
        values, result = execute(model, feed, order, policy=policy)
        elapsed = (perf_counter_ns()-start)/1e6
        if i >= warmups:
            times.append(elapsed)
        outputs.append(values)
        metrics.append({k: v for k, v in result.items() if k.startswith("peak_")})
        del feed, result, values
    peak, end = rss("VmHWM"), rss("VmRSS")

    # Independent diagnostic pass, excluded from timing and RSS windows.
    feed = seeded_inputs(model, np.random.default_rng(seed))
    tracemalloc.start()
    try:
        _, diagnostic = execute(model, feed, order, policy=policy, profile=True)
    finally:
        tracemalloc.stop()
    from .adaptive import check_storage
    from .verify import compare_arrays
    import onnxruntime as ort
    trace_ok = check_storage(model, order, diagnostic["trace"])
    stable = all(all(diagnostic[k] == v for k, v in row.items()) for row in metrics)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])
    names = [v.name for v in session.get_outputs()]
    rng = np.random.default_rng(seed)
    checks = []
    for values in outputs:
        if list(values) != names:
            raise ValueError("Reference outputs differ")
        refs = session.run(None, seeded_inputs(model, rng))
        checks.append({k: compare_arrays(values[k], ref) for k, ref in zip(names, refs, strict=True)})
    return dict(pid=os.getpid(), load_ms=load_ms, setup_rss_bytes=setup,
                load_peak_rss_bytes=load_peak, peak_rss_bytes=peak, end_rss_bytes=end,
                times_ms=times, input_hashes=hashes, trace_match=trace_ok, stable=stable,
                checks=checks, ort=ort.__version__, tiles=sum(e.get("tiles", 0) for e in diagnostic["trace"]),
                passed=stable and trace_ok and all(s["passed"] for trial in checks for s in trial.values()),
                **{k: v for k, v in diagnostic.items() if k.startswith("peak_")})


if __name__ == "__main__":
    print(json.dumps(run(**json.load(sys.stdin)), allow_nan=False))
