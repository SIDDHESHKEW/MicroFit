"""Logical tensor requirements for a single validated operation order."""
import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import networkx as nx

from microfit.graph.builder import topological_order, validate_order


@dataclass(frozen=True)
class Lifetime:
    roles: tuple[str, ...]
    category: str
    nbytes: int | None
    producer: int | None
    consumers: tuple[int, ...]
    allocation_step: int
    last_consumption_step: int | None
    release_step: int

    def live_at(self, step: int) -> bool:
        """Inputs remain live while the operation materializes its outputs."""
        return self.allocation_step <= step <= self.release_step


@dataclass(frozen=True)
class LifetimeReport:
    order: tuple[int, ...]
    return_step: int
    tensors: dict[str, Lifetime]
    theoretical_bytes_by_category: dict[str, int | None]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def analyze_lifetimes(dag: nx.DiGraph, order: Iterable[int] | None = None) -> LifetimeReport:
    """Step 0 is entry, operations start at 1, and return follows the last op."""
    plan = topological_order(dag) if order is None else tuple(order)
    validate_order(dag, plan)
    tensors = dag.graph["metadata"].tensors
    remaining = {name: len(t.consumers) for name, t in tensors.items()}
    allocated = {name: 0 for name, t in tensors.items() if t.producer is None}
    last_use = {}
    for step, op_id in enumerate(plan, 1):
        op = dag.nodes[op_id]["operation"]
        for name in filter(None, op.outputs):
            allocated[name] = step
        # One completed consumer per operation, even for Add(x, x).
        for name in dict.fromkeys(filter(None, op.inputs)):
            remaining[name] -= 1
            if remaining[name] == 0:
                last_use[name] = step

    end = len(plan) + 1
    totals = dict.fromkeys(("weight", "input", "intermediate", "output"), 0)
    records = {}
    for name, tensor in tensors.items():
        roles = tensor.roles
        if "initializer" in roles:
            category = "weight"
        elif "input" in roles:
            category = "input"
        else:
            category = "output" if "output" in roles else "intermediate"
        size = tensor.nbytes
        subtotal = totals[category]
        totals[category] = None if size is None or subtotal is None else subtotal + size
        release = end if "output" in roles else last_use.get(name, allocated[name])
        records[name] = Lifetime(roles, category, size, tensor.producer, tensor.consumers,
                                 allocated[name], last_use.get(name), release)
    return LifetimeReport(plan, end, records, totals)
