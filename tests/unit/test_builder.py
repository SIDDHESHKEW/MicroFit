import json
from dataclasses import replace
from itertools import permutations

import networkx as nx
import onnx
import pytest

from microfit.graph.builder import build_graph, graph_json, topological_order, validate_order
from microfit.graph.importer import import_model
from tests.fixtures.models import examples, make, node


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    directory = tmp_path_factory.mktemp("graphs")
    result = {}
    for name, model in examples():
        path = directory / f"{name}.onnx"
        onnx.save(model, path)
        result[name] = import_model(path)
    return result


@pytest.mark.parametrize("name", ["chain", "diamond", "split", "multi"])
def test_source_dependencies(models, name):
    original = dict(examples())[name].graph
    producers = {t: i for i, op in enumerate(original.node) for t in op.output if t}
    expected = {(producers[t], i, t) for i, op in enumerate(original.node)
                for t in op.input if t in producers}
    dag = build_graph(models[name].graph)
    assert nx.is_directed_acyclic_graph(dag) and nx.is_frozen(dag)
    assert set(dag) == set(range(len(original.node)))
    assert {(u, v, t) for u, v, names in dag.edges(data="tensors") for t in names} == expected
    for i, op in enumerate(original.node):
        record = dag.nodes[i]["operation"]
        assert (record.name, record.op_type) == (op.name, op.op_type)
        assert record.inputs == tuple(op.input)
        assert record.outputs == tuple(op.output)
    validate_order(dag, topological_order(dag))


def test_all_diamond_orders(models):
    dag = models["diamond"].dag
    assert topological_order(dag) == (0, 1, 2, 3)
    assert set(dag.successors(0)) == set(dag.predecessors(3)) == {1, 2}
    assert dag[0][1]["tensors"] == ("a",)
    for order in permutations(dag):
        if order in [(0, 1, 2, 3), (0, 2, 1, 3)]:
            validate_order(dag, iter(order))
        else:
            with pytest.raises(ValueError, match="must precede"):
                validate_order(dag, order)


@pytest.mark.parametrize("order,reason", [([0], "Missing"), ([0, 0], "Duplicate"),
                                         ([0, 2], "Unknown"), ([False, 1], "Unknown")])
def test_invalid_orders(models, order, reason):
    with pytest.raises(ValueError, match=reason):
        validate_order(models["chain"].dag, order)


def test_multi_export(models):
    report = json.loads(graph_json(models["multi"].dag))
    assert report["inputs"] == ["x", "other"]
    assert report["outputs"] == ["left", "product"]
    assert report["edges"][1] == {"source": 1, "target": 2, "tensors": ["right", "left"]}
    assert report["tensors"]["left"] == dict(dtype="FLOAT", shape=[1, 2], nbytes=8,
                                            producer=1, consumers=[2], roles=["output"])
    assert report["operations"][1]["predecessors"] == [0]
    assert report["operations"][1]["successors"] == [2]
    assert report["tensors"]["other"]["producer"] is None


def test_cycle_and_inconsistent_metadata(models):
    g = models["chain"].graph
    first, last = g.operations
    with pytest.raises(ValueError, match="Cycle"):
        build_graph(replace(g, operations=(replace(first, inputs=("y", "w")), last)))
    with pytest.raises(ValueError, match="dependencies"):
        build_graph(replace(g, operations=(first, replace(last, dependencies=()))))
    with pytest.raises(ValueError, match="consumers"):
        build_graph(replace(g, tensors={**g.tensors, "z": replace(g.tensors["z"], consumers=())}))


def test_passthrough(tmp_path):
    path = tmp_path / "empty.onnx"
    onnx.save(make([], outputs=("x",)), path)
    dag = import_model(path).dag
    assert topological_order(dag) == ()
    assert json.loads(graph_json(dag))["tensors"]["x"]["roles"] == ["input", "output"]


def test_dynamic_export(tmp_path):
    path = tmp_path / "dynamic.onnx"
    onnx.save(make([node("Identity", ["x"], ["y"])], shape=("N", 2)), path)
    tensor = json.loads(graph_json(import_model(path).dag))["tensors"]["x"]
    assert tensor["shape"] == ["N", 2] and tensor["nbytes"] is None
