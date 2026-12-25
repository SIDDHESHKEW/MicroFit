"""Calibrate supported execution policies against the unchanged source model."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

import numpy as np
import onnxruntime as ort

from microfit.execution.adaptive import Policy
from microfit.execution.engine import execute, seeded_inputs
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.scheduling.optimizer import optimize
from .verify import compare_arrays


def check_storage(model, order, trace):
    """Cross-check the store against original lifetimes, accounting for transfers."""
    logical = simulate(model.dag, order)["timeline"]
    live = {}
    pos = 0
    for event in trace:
        row = logical[pos]
        if row["operation_id"] != event["operation_id"]:
            return False
        live.update({k: model.graph.tensors[k].nbytes for k in row["allocated"]})
        released = set(row["released"])
        if "transferred" in event:
            key = event["transferred"]
            if key not in released:
                return False
            released.remove(key)
            del live[key]
        if "streamed_into" in event:
            pos += 1
            nxt = logical[pos]
            if nxt["operation_id"] != event["streamed_into"] or event["tiles"] < 2:
                return False
            mid, = row["allocated"]
            if mid not in nxt["released"] or mid in released:
                return False
            del live[mid]
            released.update(set(nxt["released"]) - {mid})
            live.update({k: model.graph.tensors[k].nbytes for k in nxt["allocated"]})
        if live != event["live"] or sorted(released) != event["released"]:
            return False
        for key in released:
            del live[key]
        if sum(live.values()) != event["after_release_bytes"]:
            return False
        pos += 1
    return pos == len(logical)


def select(rows):
    """Reject regressions in payload, unique storage or accounted working set."""
    base = rows["baseline"]
    if not base["passed"]:
        raise ValueError("Source order failed verification")
    keys = ("peak_accounted_bytes", "peak_unique_bytes", "peak_activation_bytes")
    eligible = [k for k, v in rows.items() if v["passed"] and all(v[f] <= base[f] for f in keys)]
    return min(eligible, key=lambda k: tuple(rows[k][f] for f in keys))


def adaptive(path, *, seed=0, repeats=3, rows=8):
    if rows < 1 or repeats < 1 or tracemalloc.is_tracing():
        raise ValueError("Use positive rows and repeats in a dedicated untraced process")
    model = import_model(path)
    rng = np.random.default_rng(seed)
    feeds = [seeded_inputs(model, rng) for _ in range(repeats+1)]
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    oracle = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    names = [v.name for v in oracle.get_outputs()]
    if names != list(model.graph.outputs):
        raise ValueError("Output names differ")
    refs = [oracle.run(None, f) for f in feeds]
    start = perf_counter()
    schedules = optimize(model.dag, algorithm="investigate")
    planning_ms = (perf_counter()-start)*1000
    order = schedules["recommendation"]["order"]
    source = list(model.dag)
    plans = {"baseline": (source, Policy())}
    if source != order:
        plans["scheduled"] = (order, Policy())
    plans.update(reuse=(order, Policy(True)), tiled=(order, Policy(True, rows)),
                 streamed=(order, Policy(True, rows, True)),
                 pooled=(order, Policy(True, rows, pool=True)))
    results = {}
    for label, (plan, policy) in plans.items():
        start = perf_counter()
        try:
            tracemalloc.start()
            try:
                output, profile = execute(model, feeds[0], plan, policy=policy, profile=True)
            finally:
                tracemalloc.stop()
            calibration = (perf_counter()-start)*1000
            trace = profile.pop("trace")
            times, checks = [], []
            valid = check_storage(model, plan, trace)
            for i, feed in enumerate(feeds):
                if i:
                    start = perf_counter()
                    output, run = execute(model, feed, plan, policy=policy)
                    times.append((perf_counter()-start)*1000)
                    valid &= check_storage(model, plan, run["trace"])
                    valid &= all(profile[k] == run[k] for k in run if k.startswith("peak_"))
                checks.append({k: compare_arrays(output[k], ref)
                               for k, ref in zip(names, refs[i], strict=True)})
            passed = valid and all(v["passed"] for c in checks for v in c.values())
            results[label] = dict(profile, order=plan, policy=asdict(policy), passed=passed,
                                  trace_match=valid, reference_checks=checks, median_ms=median(times),
                                  times_ms=times, calibration_ms=calibration,
                                  transfers=sum("transferred" in e for e in trace),
                                  streams=sum("streamed_into" in e for e in trace),
                                  tiles=sum(e.get("tiles", 0) for e in trace),
                                  peak_live_event=max(trace, key=lambda e: e["activation_bytes"]),
                                  peak_accounted_event=max(trace, key=lambda e: e["accounted_bytes"]))
        except (ValueError, MemoryError) as exc:
            if label == "baseline":
                raise
            results[label] = dict(passed=False, error=str(exc), policy=asdict(policy))
    winner = select(results)
    return dict(model=Path(path).name, sha256=sha256(Path(path).read_bytes()).hexdigest(),
                seed=seed, repeats=repeats, warmups=1, numpy=np.__version__, ort=ort.__version__,
                input_hashes=[sha256(b"".join(x.tobytes() for x in f.values())).hexdigest()
                              for f in feeds], planning_ms=planning_ms, strategies=results,
                selected=winner, selected_order=results[winner]["order"],
                selected_policy=results[winner]["policy"])
