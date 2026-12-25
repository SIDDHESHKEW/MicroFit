"""Operation DAG construction and inspection, independent of ONNX parsing."""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import asdict
from typing import TYPE_CHECKING

import networkx as nx

if TYPE_CHECKING:
    from .importer import Graph


def validate_order(dag: nx.DiGraph, order: Iterable[int]) -> None:
    """Require every operation exactly once, after all of its producers."""
    seen = set()
    for op in order:
        if type(op) is not int or op not in dag:
            raise ValueError(f"Unknown operation ID {op!r}")
        if op in seen:
            raise ValueError(f"Duplicate operation {op}")
        for parent in dag.predecessors(op):
            if parent not in seen:
                raise ValueError(f"Operation {parent} must precede {op}")
        seen.add(op)
    if len(seen) != len(dag):
        raise ValueError(f"Missing operations {sorted(set(dag) - seen)}")


def topological_order(dag: nx.DiGraph) -> tuple[int, ...]:
    """Break ties by original operation ID."""
    try:
        return tuple(nx.lexicographical_topological_sort(dag))
    except nx.NetworkXUnfeasible as exc:
        raise ValueError("Cycle in operation dependencies") from exc


def build_graph(graph: Graph) -> nx.DiGraph:
    """Build a structurally frozen DAG from importer records."""
    dag = nx.DiGraph(metadata=graph)
    producers = dict.fromkeys((*graph.inputs, *graph.initializers))
    for op in graph.operations:
        if op.id in dag:
            raise ValueError(f"Duplicate operation {op.id}")
        dag.add_node(op.id, operation=op)
        for name in filter(None, op.outputs):
            if name in producers:
                raise ValueError(f"Duplicate producer for {name}")
            producers[name] = op.id

    if producers.keys() != graph.tensors.keys() or set(graph.outputs) - producers.keys():
        raise ValueError("Tensor definitions disagree with graph metadata")
    consumers = defaultdict(list)
    for op in graph.operations:
        incoming = defaultdict(list)
        for name in dict.fromkeys(filter(None, op.inputs)):
            if name not in producers:
                raise ValueError(f"Missing producer for {name}")
            consumers[name].append(op.id)
            parent = producers[name]
            if parent is not None:
                incoming[parent].append(name)
        for parent, names in incoming.items():
            dag.add_edge(parent, op.id, tensors=tuple(names))

    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError("Cycle in operation dependencies")
    validate_order(dag, dag.nodes)
    for op in graph.operations:
        if tuple(sorted(dag.predecessors(op.id))) != op.dependencies:
            raise ValueError(f"Inconsistent dependencies for operation {op.id}")
    for name, tensor in graph.tensors.items():
        if producers[name] != tensor.producer or tuple(consumers[name]) != tensor.consumers:
            raise ValueError(f"Inconsistent producer or consumers for {name}")
    return nx.freeze(dag)


def graph_json(dag: nx.DiGraph) -> str:
    """Serialize the graph without model weights or NetworkX internals."""
    report = asdict(dag.graph["metadata"])
    for node in report["operations"]:
        node["predecessors"] = sorted(dag.predecessors(node["id"]))
        node["successors"] = sorted(dag.successors(node["id"]))
    report["edges"] = [
        {"source": u, "target": v, "tensors": names}
        for u, v, names in dag.edges(data="tensors")
    ]
    report["topological_order"] = topological_order(dag)
    return json.dumps(report, indent=2)
