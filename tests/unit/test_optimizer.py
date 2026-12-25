from itertools import permutations

import onnx
import pytest

from microfit.graph.builder import validate_order
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.scheduling.optimizer import optimize
from tests.fixtures.models import examples, make, node


@pytest.fixture
def graph(tmp_path):
    def read(model):
        path = tmp_path / "fixture.onnx"
        onnx.save(dict(examples())[model] if isinstance(model, str) else model, path)
        original = path.read_bytes()
        imported = import_model(path)
        assert path.read_bytes() == original
        return imported.dag
    return read


@pytest.mark.parametrize("name", [name for name, _ in examples()])
def test_independent_optimum(graph, name):
    dag = graph(name)
    legal = [order for order in permutations(dag)
             if all(order.index(a) < order.index(b) for a, b in dag.edges)]
    optimum = min(simulate(dag, order)["peak_activation_bytes"] for order in legal)
    report = optimize(dag, budget_bytes=200)
    rows = report["strategies"]
    assert rows["baseline"]["order"] == list(range(len(dag)))
    assert rows["exhaustive"]["explored_candidates"] == len(legal)
    assert report["recommendation"]["peak_activation_bytes"] == optimum
    assert report["recommendation"]["proven_optimal"]
    repeat = optimize(dag, budget_bytes=200)
    for key, row in rows.items():
        validate_order(dag, row["order"])
        replay = simulate(dag, row["order"])
        assert row["elapsed_seconds"] >= 0
        assert row["peak_total_bytes"] == replay["peak_total_bytes"]
        assert row["budget_satisfied"] == (row["peak_total_bytes"] <= 200)
        assert row["gap_bytes"] == replay["peak_activation_bytes"] - optimum >= 0
        assert row["proven_optimal"] == (row["gap_bytes"] == 0)
        for field in row.keys() - {"elapsed_seconds"}:
            assert row[field] == repeat["strategies"][key][field]


def test_branch_improvement(graph):
    dag = graph("branches")
    rows = optimize(dag, budget_bytes=200)["strategies"]
    assert not rows["baseline"]["budget_satisfied"]
    for method in ("greedy", "beam"):
        assert rows[method]["activation_saved_bytes"] == 60
        assert rows[method]["activation_reduction_percent"] == pytest.approx(100 * 60 / 132)
        assert rows[method]["budget_satisfied"]
        assert rows[method]["gap_bytes"] == 0


def test_greedy_regression_and_beam_width(graph):
    dag = graph("asymmetric")
    report = optimize(dag, algorithm="greedy")
    assert report["strategies"]["greedy"]["peak_activation_bytes"] == 84
    assert report["recommended_strategy"] == "baseline"
    assert not report["recommendation"]["proven_optimal"]
    for width, expected in [(1, 84), (2, 72)]:
        result = optimize(dag, beam_width=width)
        assert result["strategies"]["beam"]["peak_activation_bytes"] == expected
        assert result["recommended_strategy"] == "baseline"


def test_limits(graph):
    dag = graph("branches")
    timed = optimize(dag, timeout=0)
    assert timed["recommended_strategy"] == "baseline"
    for name in ("greedy", "beam", "exhaustive"):
        assert timed["strategies"][name]["status"] == "timeout"
        assert timed["strategies"][name]["order"] is None
    capped = optimize(dag, max_candidates=1)
    for name in ("greedy", "beam", "exhaustive"):
        assert capped["strategies"][name]["status"] == "candidate_limit"
    validate_order(dag, capped["strategies"]["exhaustive"]["order"])
    assert not capped["recommendation"]["proven_optimal"]


def test_long_chain(graph):
    nodes = [node("Identity", ["x" if i == 0 else str(i)], [str(i+1)]) for i in range(300)]
    report = optimize(graph(make(nodes, outputs=("300",))))
    assert report["strategies"]["exhaustive"]["status"] == "node_limit"
    assert report["strategies"]["beam"]["explored_candidates"] == 300
    assert report["recommended_strategy"] == "baseline"


def test_dynamic_and_empty(graph):
    with pytest.raises(ValueError, match="Unknown tensor sizes"):
        optimize(graph(make([], outputs=("x",), shape=("N", 2))))
    row = optimize(graph(make([], outputs=("x",), shape=(0, 2))))["recommendation"]
    assert row["proven_optimal"] and row["activation_reduction_percent"] is None


@pytest.mark.parametrize("settings", [dict(algorithm="other"), dict(beam_width=0),
                                      dict(max_candidates=-1), dict(timeout=float("nan"))])
def test_bad_options(graph, settings):
    with pytest.raises(ValueError):
        optimize(graph("chain"), **settings)
