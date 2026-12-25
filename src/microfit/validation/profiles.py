"""Rank validated candidates using measured latency and named working storage."""
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from time import perf_counter

import numpy as np

from microfit.execution.adaptive import Policy
from microfit.graph.importer import import_model
from microfit.scheduling.optimizer import optimize

PROFILES = ("performance-first", "balanced", "memory-first")


def choose(rows, profile):
    if profile not in PROFILES:
        raise ValueError("Unknown profile")
    base = rows["baseline"]
    if not base["passed"]:
        raise ValueError("Unverified baseline")
    keys = ("peak_activation_bytes", "peak_unique_bytes", "peak_accounted_bytes")
    eligible = {k: v for k, v in rows.items()
                if v["passed"] and all(v[f] <= base[f] for f in keys)}

    def rank(key):
        v = eligible[key]
        latency = v["median_ms"] / max(base["median_ms"], 1e-12)
        memory = v["peak_accounted_bytes"] / max(base["peak_accounted_bytes"], 1)
        payload = v["peak_activation_bytes"]
        if profile == "performance-first":
            return latency, memory, payload
        if profile == "memory-first":
            return memory, payload, latency
        return memory + latency, memory, payload
    return min(eligible, key=rank)


def summarize(samples):
    times = [v for s in samples for v in s["times_ms"]]
    mid = median(times)
    peaks = [s["peak_rss_bytes"] for s in samples]
    row = dict(passed=all(s["passed"] for s in samples), median_ms=mid,
               mad_ms=median(abs(t-mid) for t in times), min_ms=min(times), max_ms=max(times),
               load_ms=median(s["load_ms"] for s in samples),
               peak_rss_bytes=None if None in peaks else median(peaks))
    for field in samples[0]:
        if field.startswith("peak_") and field != "peak_rss_bytes":
            row[field] = max(s[field] for s in samples)
    return row


def validate_profiles(path, *, seed=0, warmups=2, repeats=5, blocks=2, tile_rows=8, progress=None):
    if min(warmups, repeats, blocks, tile_rows) < 1:
        raise ValueError("Positive warmups, repeats, blocks and tile rows required")
    path = Path(path).resolve()
    model = import_model(path)
    return calibrate(path, model.dag, seed=seed, warmups=warmups, repeats=repeats,
                     blocks=blocks, tile_rows=tile_rows, progress=progress)


def calibrate(path, dag, *, seed, warmups, repeats, blocks, tile_rows, progress):
    """Calibrate the already checked DAG. Workers reload the unchanged file."""
    start = perf_counter()
    plan = optimize(dag, algorithm="investigate")["recommendation"]["order"]
    planning_ms = (perf_counter()-start)*1000
    source = list(dag)
    plans = {"baseline": (source, Policy())}
    if plan != source:
        plans["schedule"] = (plan, Policy())
    plans.update(reuse=(plan, Policy(True)), pooled=(plan, Policy(True, tile_rows, pool=True)),
                 selective=(plan, Policy(True, tile_rows, pool=True, selective=True)))
    samples = {k: [] for k in plans}
    common = dict(path=str(path), seed=seed, warmups=warmups, repeats=repeats)
    failures = {}
    hashes = None
    start = perf_counter()
    attempted = 0
    for block in range(blocks):
        for name in (list(plans) if block % 2 == 0 else reversed(plans)):
            if name in failures:
                continue
            order, policy = plans[name]
            config = dict(common, order=order, policy=asdict(policy))
            if progress:
                progress(name, attempted, blocks * len(plans))
            attempted += 1
            child = subprocess.run([sys.executable, "-m", "microfit.validation.isolated"],
                                   input=json.dumps(config), text=True, capture_output=True,
                                   env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                            MKL_NUM_THREADS="1", PYTHONHASHSEED="0"))
            if child.returncode:
                if name == "baseline":
                    raise ValueError(child.stderr)
                failures[name] = child.stderr or f"Worker exited {child.returncode}"
                continue
            result = json.loads(child.stdout)
            if hashes is not None and hashes != result["input_hashes"]:
                raise ValueError("Input mismatch across workers")
            hashes = result["input_hashes"]
            samples[name].append(result)
    calibration_ms = (perf_counter()-start)*1000
    start = perf_counter()
    rows = {name: (dict(passed=False, error=failures[name]) if name in failures else summarize(runs))
            for name, runs in samples.items()}
    for name, row in rows.items():
        row.update(policy=asdict(plans[name][1]), order=plans[name][0])
        if name in failures:
            continue
        for field in ("peak_activation_bytes", "peak_accounted_bytes", "peak_rss_bytes", "median_ms"):
            baseline = rows["baseline"][field]
            row[field+"_saved_pct"] = 100*(baseline-row[field])/baseline if baseline and row[field] is not None else None
    choices = {p: choose(rows, p) for p in PROFILES}
    selection_ms = (perf_counter()-start)*1000
    return dict(model=path.name, sha256=sha256(path.read_bytes()).hexdigest(),
                platform=platform.platform(), numpy=np.__version__, python=platform.python_version(),
                warmups=warmups, repeats=repeats, blocks=blocks, seed=seed, threads=1,
                planning_ms=planning_ms, calibration_ms=calibration_ms, selection_ms=selection_ms,
                profiles=choices, candidates=rows, runs=samples)
