"""Phase 8.1 reproducible scheduling study on unchanged pretrained graphs."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort

from microfit.execution.engine import execute, seeded_inputs
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.scheduling.diagnostics import diagnose
from microfit.scheduling.optimizer import optimize
from microfit.validation.verify import compare_arrays, check_trace

ROOT = Path(__file__).parent


def study(path):
    model = import_model(path)
    dag = model.dag
    report = optimize(dag, algorithm="investigate", budget_bytes=12582912)
    rows = report["strategies"]
    rows["beam16"] = optimize(dag, algorithm="beam", beam_width=16, max_candidates=500000,
                              budget_bytes=12582912)["strategies"]["beam"]
    report["recommended_strategy"] = min(rows, key=lambda k: rows[k]["peak_activation_bytes"])
    report.pop("recommendation")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    oracle = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    names = [item.name for item in oracle.get_outputs()]
    if names != list(model.graph.outputs):
        raise ValueError("Reference output names differ")
    rng = np.random.default_rng(0)
    warmup = seeded_inputs(model, rng)
    trials = [seeded_inputs(model, rng) for _ in range(3)]
    references = [oracle.run(None, feeds) for feeds in trials]
    report.update(model=path.name, operations=len(dag), seed=0, warmups=1, repeats=len(trials),
                  numpy=np.__version__, python=platform.python_version(), ort=ort.__version__,
                  input_hashes=[hashlib.sha256(b"".join(x.tobytes() for x in f.values())).hexdigest()
                                for f in trials])
    for row in rows.values():
        order = row["order"]
        if order is None:
            raise ValueError(row["status"])
        audit = diagnose(dag, order)
        predicted = simulate(dag, order)
        audit["interval_match"] = audit["interval_samples"] == [
            s["activation_bytes"] for s in predicted["timeline"]]
        row.update(audit)
        row["gap_to_bound"] = row["peak_activation_bytes"] - audit["lower_bound_bytes"]
        row["proven_optimal"] = row["gap_to_bound"] == 0 and audit["interval_match"]
        execute(model, warmup, order)
        times, checks, traces = [], [], []
        for feeds, reference in zip(trials, references, strict=True):
            start = perf_counter()
            outputs, observed = execute(model, feeds, order)
            times.append((perf_counter() - start)*1000)
            traces.append(check_trace(model, observed, predicted))
            checks.append({k: compare_arrays(outputs[k], ref)
                           for k, ref in zip(names, reference, strict=True)})
        row.update(latency_ms=times, median_ms=median(times), reference_checks=checks,
                   observed_order=[s["operation_id"] for s in observed["trace"][1:-1]],
                   tracked_activation_bytes=observed["peak_activation_bytes"],
                   tracked_total_bytes=observed["peak_total_bytes"], trace_match=all(traces),
                   numerical_match=all(v["passed"] for c in checks for v in c.values()))
    report["passed"] = all(r["interval_match"] and r["trace_match"] and r["numerical_match"]
                           and r["gap_to_bound"] >= 0 for r in rows.values())
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "models.json").read_text())
    manifest.update(json.loads((ROOT / "additional.json").read_text()))
    reports, table = [], []
    for name, meta in manifest.items():
        if meta.get("screen_only"):
            continue
        path = ROOT / "models" / name
        if args.download and not path.exists():
            with urlopen(meta["source"], timeout=180) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError(name)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(name)
        report = study(path)
        report["source"] = meta
        reports.append(report)
        for strategy, row in report["strategies"].items():
            table.append(dict(model=name, strategy=strategy,
                              **{k: v for k, v in row.items() if not isinstance(v, (list, dict))}))
        print(name, report["passed"], flush=True)
    (ROOT / "effectiveness.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    with (ROOT / "effectiveness.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    return int(not all(r["passed"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
