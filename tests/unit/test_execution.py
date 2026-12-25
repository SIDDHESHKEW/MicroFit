from dataclasses import replace

import numpy as np
import onnx
import pytest

from microfit.execution import engine
from microfit.execution.operators import evaluate, split
from microfit.graph.importer import import_model
from microfit.memory.simulator import simulate
from microfit.validation.verify import check_trace, compare_arrays
from tests.fixtures.models import examples


@pytest.fixture
def load(tmp_path):
    def read(name):
        path = tmp_path / f"{name}.onnx"
        onnx.save(dict(examples())[name], path)
        return import_model(path)
    return read


def test_actual_dispatch(load, monkeypatch):
    model = load("branches")
    weights = {k: v.tobytes() for k, v in model.weights.items()}
    calls = []

    def spy(op, args, attrs):
        calls.append(op.id)
        return evaluate(op, args, attrs)

    monkeypatch.setattr(engine, "evaluate", spy)
    feeds = {"x": np.ones((1, 1), np.float32)}
    order = [0, 2, 1, 3, 4]
    with pytest.raises(ValueError):
        engine.execute(model, feeds, [2, 0, 1, 3, 4])
    assert not calls
    out, observed = engine.execute(model, feeds, order)
    assert calls == order
    np.testing.assert_array_equal(out["y"], [[288]])
    assert weights == {k: v.tobytes() for k, v in model.weights.items()}
    assert observed["peak_activation_bytes"] == 72
    assert observed["trace"][2]["released"] == ["a"]
    assert observed["trace"][3]["released"] == ["x"]


@pytest.mark.parametrize("key,value", [("operation_id", 3), ("released", ["a"]),
                                       ("live", {}), ("finish_ns", -1)])
def test_corrupt_trace(load, key, value):
    model = load("diamond")
    _, report = engine.execute(model, {"x": np.ones((2, 2), np.float32)})
    prediction = simulate(model.dag)
    assert check_trace(model, report, prediction)
    report["trace"][2][key] = value
    assert not check_trace(model, report, prediction)


def test_invalid_inputs(load):
    model = load("chain")
    for feeds in ({}, {"x": np.ones((2, 2))}, {"x": np.ones(2, np.float32)}):
        with pytest.raises(ValueError):
            engine.execute(model, feeds)
    op = replace(model.graph.operations[0], op_type="Unknown")
    with pytest.raises(ValueError, match="Unsupported"):
        evaluate(op, [np.ones(1)], {})


def test_split_and_clip(load):
    x = np.arange(10, dtype=np.float32).reshape(2, 5)
    for sizes, count in [(None, 3), (np.array([2, 2, 1], np.int64), None)]:
        parts = split(x, sizes, -1, 3, count)
        assert [p.shape[1] for p in parts] == [2, 2, 1]
        assert all(not np.shares_memory(x, p) for p in parts)
        np.testing.assert_array_equal(np.concatenate(parts, axis=1), x)
    with pytest.raises(ValueError):
        split(x, np.array([2, 2]), 1, 2, None)
    clip = load("split").graph.operations[1]
    np.testing.assert_array_equal(evaluate(clip, [x], {})[0], x)
    np.testing.assert_array_equal(evaluate(clip, [x, np.float32(4), np.float32(2)], {})[0], x*0+2)


def test_numerical_checks():
    x = np.array([0, 1], np.float32)
    assert compare_arrays(x + np.float32(1e-6), x)["passed"]
    assert not compare_arrays(x + 1, x)["passed"]
    for bad in (x.astype(float), x[:1], x * np.nan):
        with pytest.raises(ValueError):
            compare_arrays(bad, x)
    a = np.array([2**63], np.uint64)
    assert not compare_arrays(a + 1, a)["passed"]
    assert compare_arrays(np.array(True), np.array(True))["exact"]
