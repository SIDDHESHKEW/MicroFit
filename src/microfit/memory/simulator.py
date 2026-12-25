"""Theoretical tensor payload replay. No inference or runtime measurements."""
from collections import defaultdict
from collections.abc import Iterable

import networkx as nx

from .lifetime import analyze_lifetimes

LABEL = "Theoretical tensor memory simulation (bytes), not hardware RAM"


def simulate(dag: nx.DiGraph, order: Iterable[int] | None = None, *,
             budget_bytes: int | None = None) -> dict:
    """Replay source order by default. The budget covers total tensor bytes."""
    if budget_bytes is not None and (type(budget_bytes) is not int or budget_bytes < 0):
        raise ValueError("Budget must be a nonnegative integer byte count")
    source = tuple(op.id for op in dag.graph["metadata"].operations)
    report = analyze_lifetimes(dag, source if order is None else order)
    tensors = report.tensors
    unknown = [name for name, t in tensors.items() if t.nbytes is None]
    if unknown:
        raise ValueError("Unknown tensor sizes prevent simulation: " + ", ".join(unknown))

    starts, ends = defaultdict(list), defaultdict(list)
    for name, tensor in tensors.items():
        starts[tensor.allocation_step].append(name)
        if tensor.category != "weight":
            ends[tensor.release_step].append(name)

    current = dict.fromkeys(report.theoretical_bytes_by_category, 0)
    timeline = []
    violations = []
    for step, op_id in enumerate((None, *report.order, None)):
        consumed = []
        if op_id is not None:
            slots = dag.nodes[op_id]["operation"].inputs
            consumed = list(dict.fromkeys(filter(None, slots)))
        allocated = released = 0
        for name in starts[step]:
            tensor = tensors[name]
            current[tensor.category] += tensor.nbytes
            allocated += tensor.nbytes

        # Sample before releasing any last-use inputs or unused outputs.
        during = current.copy()
        total = sum(during.values())
        if budget_bytes is not None and total > budget_bytes:
            violations.append({"step": step, "excess_bytes": total - budget_bytes})
        for name in ends[step]:
            tensor = tensors[name]
            current[tensor.category] -= tensor.nbytes
            released += tensor.nbytes
        timeline.append({
            "step": step, "operation_id": op_id,
            "allocated": starts[step], "consumed": consumed, "released": ends[step],
            "allocated_bytes": allocated, "released_bytes": released,
            "live_bytes_by_category": during,
            "activation_bytes": total - during["weight"], "total_bytes": total,
            "after_release_bytes": total - released,
        })

    peak = max(timeline, key=lambda row: row["total_bytes"])
    return {
        "metric": LABEL, "order": list(report.order), "timeline": timeline,
        "peak_activation_bytes": peak["activation_bytes"],
        "peak_total_bytes": peak["total_bytes"], "peak_step": peak["step"],
        "budget_bytes": budget_bytes, "violations": violations,
    }


def compare(dag: nx.DiGraph, candidate: Iterable[int], *,
            baseline: Iterable[int] | None = None, budget_bytes: int | None = None) -> dict:
    """Positive differences indicate smaller candidate peaks."""
    before = simulate(dag, baseline, budget_bytes=budget_bytes)
    after = simulate(dag, candidate, budget_bytes=budget_bytes)
    differences = {}
    for metric in ("activation", "total"):
        key = f"peak_{metric}_bytes"
        base = before[key]
        delta = base - after[key]
        differences[metric] = {
            "difference_bytes": delta, "absolute_difference_bytes": abs(delta),
            "difference_percent": 100 * delta / base if base else None,
        }
    return {"metric": LABEL, "baseline": before, "candidate": after,
            "peak_differences": differences}
