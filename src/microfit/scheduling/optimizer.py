"""Compare validated schedules with the original ONNX order."""
from math import inf, isfinite
from time import perf_counter

import networkx as nx

from microfit.memory.simulator import LABEL, simulate
from .search import Limits, exhaustive, ready_search

EXPERIMENTAL = ("defer", "release", "branch", "critical")
STRATEGIES = ("baseline", "greedy", "beam", "exhaustive")


def optimize(dag: nx.DiGraph, *, algorithm="all", beam_width=4, max_candidates=100000,
             max_nodes=8, timeout=None, budget_bytes=None) -> dict:
    """Return JSON-compatible measurements and a baseline-safe recommendation."""
    if algorithm not in (*STRATEGIES, *EXPERIMENTAL, "all", "investigate"):
        raise ValueError("Unknown scheduling algorithm")
    for value in (beam_width, max_candidates, max_nodes):
        if type(value) is not int or value < 1:
            raise ValueError("Width and search limits must be positive integers")
    if timeout is not None and (not isfinite(timeout) or timeout < 0):
        raise ValueError("Timeout must be finite and nonnegative")

    results = {}
    methods = STRATEGIES
    if algorithm == "investigate" or algorithm in EXPERIMENTAL:
        methods = ("baseline", "greedy", "beam", *EXPERIMENTAL)
    for name in methods:
        if name != "baseline" and algorithm not in ("all", "investigate", name):
            continue
        start = perf_counter()
        limits = Limits(max_candidates, inf if timeout is None else start + timeout)
        if name == "baseline":
            limits.explored = 1
            order = [op.id for op in dag.graph["metadata"].operations]
        elif name == "exhaustive":
            order = exhaustive(dag, limits, max_nodes)
        else:
            order = ready_search(dag, beam_width if name == "beam" else 1, limits,
                                 name if name in EXPERIMENTAL else "peak")

        row = {"status": limits.status, "explored_candidates": limits.explored,
               "order": order, "proven_optimal": False}
        if order is not None:
            replay = simulate(dag, order, budget_bytes=budget_bytes)
            row["budget_satisfied"] = None if budget_bytes is None else not replay["violations"]
            row["peak_step"] = replay["peak_step"]
            for metric in ("activation", "total"):
                key = f"peak_{metric}_bytes"
                row[key] = replay[key]
                base = results.get("baseline", replay)[key]
                saved = base - replay[key]
                row[f"{metric}_saved_bytes"] = saved
                row[f"{metric}_reduction_percent"] = 100 * saved / base if base else None
        row["elapsed_seconds"] = perf_counter() - start
        results[name] = row

    valid = {k: v for k, v in results.items() if v["order"] is not None}
    winner = min(valid, key=lambda k: valid[k]["peak_activation_bytes"])
    oracle = valid.get("exhaustive")
    if oracle and oracle["status"] == "complete":
        for row in valid.values():
            gap = row["peak_activation_bytes"] - oracle["peak_activation_bytes"]
            row["gap_bytes"] = gap
            row["proven_optimal"] = gap == 0
    return {"metric": LABEL, "budget_bytes": budget_bytes,
            "settings": dict(algorithm=algorithm, beam_width=beam_width,
                             max_candidates=max_candidates, max_nodes=max_nodes, timeout=timeout),
            "strategies": results, "recommended_strategy": winner,
            "recommendation": valid[winner]}
