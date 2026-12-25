import json

import networkx as nx
import onnx
import pytest

from microfit.graph.importer import import_model
from microfit.memory.lifetime import analyze_lifetimes
from tests.fixtures.models import examples, make, node


@pytest.fixture
def graph(tmp_path):
    def load(model):
        path = tmp_path / "model.onnx"
        onnx.save(dict(examples())[model] if isinstance(model, str) else model, path)
        return import_model(path).dag
    return load


def intervals(report):
    return {k: (v.allocation_step, v.last_consumption_step, v.release_step)
            for k, v in report.tensors.items()}


def test_chain(graph):
    report = analyze_lifetimes(graph("chain"))
    assert intervals(report) == {"x": (0, 1, 1), "w": (0, 1, 1),
                                 "z": (1, 2, 2), "y": (2, None, 3)}
    assert report.theoretical_bytes_by_category == dict(weight=16, input=16,
                                                        intermediate=16, output=16)
    assert report.tensors["w"].category == "weight"
    assert report.tensors["w"].producer is None
    assert {n for n, t in report.tensors.items() if t.live_at(1)} == {"x", "w", "z"}
    assert {n for n, t in report.tensors.items() if t.live_at(2)} == {"z", "y"}


@pytest.mark.parametrize("order,b,c", [([0, 1, 2, 3], 2, 3), ([0, 2, 1, 3], 3, 2)])
def test_diamond(graph, order, b, c):
    report = analyze_lifetimes(graph("diamond"), iter(order))
    assert intervals(report) == {"x": (0, 1, 1), "a": (1, 3, 3),
                                 "b": (b, 4, 4), "c": (c, 4, 4), "y": (4, None, 5)}
    shared = report.tensors["a"]
    assert (shared.producer, shared.consumers) == (0, (1, 2))
    assert shared.live_at(3) and not shared.live_at(4)
    assert {k for k, v in report.tensors.items() if v.live_at(4)} == {"b", "c", "y"}


def test_two_inputs_consumed_output(graph):
    report = analyze_lifetimes(graph("multi"))
    assert intervals(report) == {"x": (0, 1, 1), "other": (0, 1, 1), "sum": (1, 2, 2),
                                 "left": (2, 3, 4), "right": (2, 3, 3),
                                 "product": (3, None, 4)}
    assert report.theoretical_bytes_by_category == dict(weight=0, input=32,
                                                        intermediate=24, output=16)


def test_optional_and_scalar(graph):
    r = analyze_lifetimes(graph("split"))
    assert "" not in r.tensors
    assert r.tensors["limit"].nbytes == 4
    assert intervals(r)["r"] == (1, None, 3)


def test_unused_and_passthrough(graph):
    model = make([node("Identity", ["x"], ["unused"])], outputs=("x",))
    model.graph.input.append(onnx.helper.make_tensor_value_info("extra", onnx.TensorProto.FLOAT, [2]))
    r = analyze_lifetimes(graph(model))
    assert intervals(r) == {"x": (0, 1, 2), "extra": (0, None, 0), "unused": (1, None, 1)}
    assert r.theoretical_bytes_by_category == dict(input=24, output=0, intermediate=16, weight=0)
    assert intervals(analyze_lifetimes(graph(make([], outputs=("x",))), [])) == {"x": (0, None, 1)}


def test_unknown_and_zero_sizes(graph):
    for dim, size in [("N", None), (0, 0)]:
        model = make([node("Identity", ["x"], ["y"])], shape=(dim, 2))
        data = json.loads(analyze_lifetimes(graph(model)).to_json())
        assert data["tensors"]["x"]["nbytes"] == size
        assert data["theoretical_bytes_by_category"] == dict(input=size, output=size,
                                                              weight=0, intermediate=0)


@pytest.mark.parametrize("order", [[], [0, 0], [1, 0], [0, 3]])
def test_bad_order(graph, order):
    with pytest.raises(ValueError):
        analyze_lifetimes(graph("chain"), order)


def test_last_use_moves_with_independent_branch(graph):
    dag = graph(make([node("Identity", ["x"], ["a"]), node("Neg", ["a"], ["b"]),
                      node("Relu", ["a"], ["y"]), node("Neg", ["b"], ["z"])],
                     outputs=("y", "z")))
    for order in nx.all_topological_sorts(dag):
        r = analyze_lifetimes(dag, order)
        assert r.tensors["a"].release_step == 1 + max(order.index(1), order.index(2))
        assert r.tensors["y"].release_step == r.tensors["z"].release_step == 5
