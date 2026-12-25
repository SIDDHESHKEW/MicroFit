import networkx as nx
import onnx
import pytest

from microfit.graph.importer import import_model
from microfit.memory.simulator import compare, simulate
from tests.fixtures.models import examples, make, node


@pytest.fixture
def graph(tmp_path):
    def load(model):
        path = tmp_path / "sample.onnx"
        onnx.save(dict(examples())[model] if isinstance(model, str) else model, path)
        return import_model(path).dag
    return load


def test_chain(graph):
    result = simulate(graph("chain"))
    rows = result["timeline"]
    assert [r["total_bytes"] for r in rows] == [32, 48, 48, 32]
    assert [r["after_release_bytes"] for r in rows] == [32, 32, 32, 16]
    assert [r["allocated_bytes"] for r in rows] == [32, 16, 16, 0]
    assert [r["released_bytes"] for r in rows] == [0, 16, 16, 16]
    assert rows[1]["consumed"] == ["x", "w"]
    assert rows[1]["released"] == ["x"]
    assert rows[2]["live_bytes_by_category"] == dict(input=0, weight=16, intermediate=16, output=16)
    assert result["peak_step"] == 1


def test_branches(graph):
    result = compare(graph("branches"), iter([0, 2, 1, 3, 4]), budget_bytes=200)
    a, b = result["baseline"], result["candidate"]
    assert a["order"] == list(range(5))
    assert [s["activation_bytes"] for s in a["timeline"]] == [4, 68, 132, 132, 72, 12, 4]
    assert [s["activation_bytes"] for s in b["timeline"]] == [4, 68, 72, 72, 72, 12, 4]
    assert a["violations"] == [{"step": i, "excess_bytes": 60} for i in (2, 3)]
    assert b["violations"] == []
    assert a["peak_step"] == b["peak_step"] == 2
    assert (a["peak_total_bytes"], b["peak_total_bytes"]) == (260, 200)
    for key, base in [("activation", 132), ("total", 260)]:
        diff = result["peak_differences"][key]
        assert diff["difference_bytes"] == diff["absolute_difference_bytes"] == 60
        assert diff["difference_percent"] == pytest.approx(6000 / base)
    reverse = compare(graph("branches"), a["order"], baseline=b["order"])
    assert reverse["peak_differences"]["total"]["difference_percent"] == -30


@pytest.mark.parametrize("name", [name for name, _ in examples()])
def test_independent_intervals(graph, name):
    dag = graph(name)
    g = dag.graph["metadata"]
    for order in nx.all_topological_sorts(dag):
        positions = {op: i for i, op in enumerate(order, 1)}
        end = len(order) + 1
        intervals = {}
        for tensor, meta in g.tensors.items():
            start = positions.get(meta.producer, 0)
            uses = [positions[op.id] for op in g.operations if tensor in op.inputs]
            stop = end if tensor in (*g.outputs, *g.initializers) else max(uses, default=start)
            intervals[tensor] = (start, stop)
        live = set()
        for i, row in enumerate(simulate(dag, order)["timeline"]):
            assert live.issuperset(row["consumed"])
            assert live.isdisjoint(row["allocated"])
            live.update(row["allocated"])
            assert live == {t for t, (a, b) in intervals.items() if a <= i <= b}
            assert row["total_bytes"] == sum(g.tensors[t].nbytes for t in live)
            assert row["activation_bytes"] == sum(g.tensors[t].nbytes for t in live - set(g.initializers))
            live.difference_update(row["released"])
            assert row["after_release_bytes"] == sum(g.tensors[t].nbytes for t in live)
        assert live == set(g.initializers)


@pytest.mark.parametrize("budget", [-1, True, 2.5])
def test_budget_type(graph, budget):
    with pytest.raises(ValueError, match="Budget"):
        simulate(graph("chain"), budget_bytes=budget)


def test_unresolved(graph):
    dag = graph(make([node("Identity", ["x"], ["y"])], shape=("N", 2)))
    with pytest.raises(ValueError, match="Unknown tensor sizes.*x"):
        simulate(dag)


def test_zero_and_passthrough(graph):
    dag = graph(make([], outputs=("x",), shape=(0, 2)))
    result = compare(dag, [], budget_bytes=0)
    assert result["baseline"]["violations"] == []
    assert result["peak_differences"]["activation"]["difference_percent"] is None
    rows = simulate(graph(make([], outputs=("x",))), budget_bytes=0)["timeline"]
    assert [s["total_bytes"] for s in rows] == [16, 16]
    assert rows[-1]["released"] == ["x"]


def test_illegal_order(graph):
    with pytest.raises(ValueError, match="must precede"):
        compare(graph("chain"), [1, 0])
