import networkx as nx
import numpy as np
import onnx
import pytest
from onnx import helper as h, TensorProto as T

from microfit.graph.builder import validate_order
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.scheduling.diagnostics import diagnose
from microfit.scheduling.optimizer import optimize, EXPERIMENTAL
from microfit.validation.verify import verify
from tests.fixtures.models import examples, make, node


@pytest.mark.parametrize("name", [name for name, _ in examples()])
def test_witness_and_policies(tmp_path, name):
    path = tmp_path / "model.onnx"
    onnx.save(dict(examples())[name], path)
    dag = import_model(path).dag
    report = optimize(dag, algorithm="investigate")
    baseline = report["strategies"]["baseline"]["peak_activation_bytes"]
    assert report["recommendation"]["peak_activation_bytes"] <= baseline
    bound = diagnose(dag, list(dag))["lower_bound_bytes"]
    for order in nx.all_topological_sorts(dag):
        audit = diagnose(dag, order)
        sim = simulate(dag, order)
        assert audit["lower_bound_bytes"] == bound <= sim["peak_activation_bytes"]
        assert audit["interval_samples"] == [s["activation_bytes"] for s in sim["timeline"]]
    for policy in EXPERIMENTAL:
        row = report["strategies"][policy]
        validate_order(dag, row["order"])
        assert row["order"] == optimize(dag, algorithm=policy)["strategies"][policy]["order"]


def test_defer_literals(tmp_path):
    def literal(name):
        return node("Constant", [], [name], value=h.make_tensor(name, T.FLOAT, [], [2]))
    model = make([node("Relu", ["x"], ["a"]), literal("c"), node("Add", ["a", "c"], ["b"]),
                  literal("d"), node("Add", ["b", "d"], ["y"])])
    path = tmp_path / "constants.onnx"
    onnx.save(model, path)
    rows = optimize(import_model(path).dag, algorithm="investigate")["strategies"]
    assert rows["greedy"]["peak_activation_bytes"] == 40
    assert rows["defer"]["peak_activation_bytes"] == 36


@pytest.mark.parametrize("include", [0, 1])
def test_extra_operators(tmp_path, include):
    graph = h.make_graph([
        node("Gather", ["x", "i"], ["slice"], axis=1),
        node("Unsqueeze", ["slice", "axes"], ["nchw"]),
        node("AveragePool", ["nchw"], ["y"], kernel_shape=[3, 3], pads=[1]*4,
             count_include_pad=include)], "pool",
        [h.make_tensor_value_info("x", T.FLOAT, [1, 2, 4, 4])],
        [h.make_tensor_value_info("y", T.FLOAT, [1, 1, 4, 4])],
        [h.make_tensor("i", T.INT64, [], [1]), h.make_tensor("axes", T.INT64, [1], [-3])])
    path = tmp_path / "pool.onnx"
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9), path)
    assert verify(path, trials=3)["passed"]
