"""Bounded search over dependency-ready operations."""
from dataclasses import dataclass
from heapq import nsmallest
from time import perf_counter

import networkx as nx

from microfit.memory.simulator import simulate


@dataclass
class Limits:
    maximum: int
    deadline: float
    explored: int = 0
    status: str = "complete"

    def take(self):
        if self.explored >= self.maximum:
            self.status = "candidate_limit"
        elif perf_counter() >= self.deadline:
            self.status = "timeout"
        else:
            self.explored += 1
            return True
        return False


@dataclass
class State:
    order: list
    ready: set
    pending: dict
    remaining: dict
    live: int
    peak: int

    def clone(self):
        return State(self.order.copy(), self.ready.copy(), self.pending.copy(),
                     self.remaining.copy(), self.live, self.peak)


def ready_search(dag, width, limits, policy="peak"):
    """Width one is greedy. Only retained siblings need state copies."""
    graph = dag.graph["metadata"]
    tensors = graph.tensors
    pending = dict(dag.in_degree())
    remaining = {k: len(t.consumers) for k, t in tensors.items()}
    inputs = {op.id: tuple(dict.fromkeys(filter(None, op.inputs))) for op in graph.operations}
    pinned = set(graph.outputs) | set(graph.initializers)
    entry = sum(tensors[k].nbytes for k in graph.inputs)
    live = sum(tensors[k].nbytes for k in graph.inputs if remaining[k] or k in pinned)
    ready = {i for i, count in pending.items() if count == 0}
    frontier = [State([], ready, pending, remaining, live, entry)]

    distance = {}
    if policy == "critical":
        for op in reversed(list(nx.topological_sort(dag))):
            distance[op] = 1 + max((distance[k] for k in dag.successors(op)), default=0)
    constants = {op.id for op in graph.operations if op.op_type == "Constant"}

    def priority(state, op, peak, live, freed):
        if policy == "peak":
            return peak, live
        # Delay independent literals until all nonconstant parents of a user
        # have run. A ranking penalty never removes a dependency-ready node.
        defer = op in constants and not any(
            all(p in constants or p in state.order for p in dag.predecessors(user))
            for user in dag.successors(op))
        if policy == "release":
            return defer, -freed, live, peak
        if policy == "branch":
            follows = bool(state.order) and dag.has_edge(state.order[-1], op)
            return defer, not follows, peak, live
        if policy == "critical":
            return defer, -distance[op], peak, live
        if policy == "defer":
            return defer, peak, live
        raise ValueError(f"Unknown ranking policy {policy}")

    def choices():
        for index, state in enumerate(frontier):
            for op in sorted(state.ready):
                if not limits.take():
                    return
                outputs = dag.nodes[op]["operation"].outputs
                during = state.live + sum(tensors[k].nbytes for k in outputs if k)
                freed = sum(tensors[k].nbytes for k in inputs[op]
                            if k not in pinned and state.remaining[k] == 1)
                unused = sum(tensors[k].nbytes for k in outputs
                             if k and k not in pinned and not state.remaining[k])
                peak, live = max(state.peak, during), during - freed - unused
                yield priority(state, op, peak, live, freed), op, index, peak, live

    for depth in range(len(dag)):
        selected = nsmallest(width, choices())
        if not selected or (limits.status != "complete" and depth + 1 < len(dag)):
            return None
        children = []
        used = set()
        for _, op, index, peak, live in selected:
            parent = frontier[index]
            child = parent.clone() if index in used else parent
            used.add(index)
            children.append((child, op, peak, live))
        # Clone all siblings before mutating any parent.
        frontier = []
        for child, op, peak, live in children:
            child.order.append(op)
            child.ready.remove(op)
            for successor in dag.successors(op):
                child.pending[successor] -= 1
                if not child.pending[successor]:
                    child.ready.add(successor)
            for name in inputs[op]:
                child.remaining[name] -= 1
            child.live, child.peak = live, peak
            frontier.append(child)
    return frontier[0].order


def exhaustive(dag, limits, max_nodes):
    """Use independent full simulator replays as the small-graph oracle."""
    if len(dag) > max_nodes:
        limits.status = "node_limit"
        return None
    best = None
    for order in nx.all_topological_sorts(dag):
        if not limits.take():
            break
        score = simulate(dag, order)["peak_activation_bytes"], order
        if best is None or score < best:
            best = score
    return best[1] if best else None
