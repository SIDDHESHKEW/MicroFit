from copy import deepcopy

import numpy as np
import onnx
import pytest
from onnx import helper as h, TensorProto as T

from microfit.graph.importer import import_model
from microfit.execution.adaptive import Policy, reusable, unique_bytes
from microfit.execution.engine import execute
from microfit.validation.adaptive import adaptive, check_storage, select
from tests.fixtures.models import make, node


@pytest.fixture
def load(tmp_path):
    def read(model):
        path = tmp_path / "test.onnx"
        onnx.save(model, path)
        return import_model(path)
    return read


def test_transfer_and_unique_storage(load):
    m = load(make([node("Identity", ["x"], ["a"]), node("Relu", ["a"], ["y"])]))
    x = np.arange(-2, 2, dtype="f").reshape(2, 2)
    feeds = {"x": x.copy()}
    out, report = execute(m, feeds, policy=Policy(True))
    np.testing.assert_array_equal(feeds["x"], x)
    np.testing.assert_array_equal(out["y"], x.clip(0))
    row = report["trace"][2]
    assert row["transferred"] == "a"
    assert row["live"] == {"y": 16}
    assert row["unique_activation_bytes"] == 16
    assert unique_bytes([x, x[:, :1]]) == 16
    op = m.graph.operations[1]
    own = x.copy()
    assert not reusable(m, op, {"a": own, "other": own[:, 1:]}, {"a": 1})
    own.setflags(write=False)
    assert not reusable(m, op, {"a": own}, {"a": 1})
    bad = deepcopy(report["trace"])
    bad[2]["transferred"] = "x"
    assert not check_storage(m, [0, 1], bad)


@pytest.mark.parametrize("outputs", [("a", "y"), ("y",)])
def test_pin_and_shared(load, outputs):
    m = load(make([node("Identity", ["x"], ["a"]), node("Relu", ["a"], ["b"]),
                   node("Neg", ["a"], ["c"]), node("Add", ["b", "c"], ["y"])], outputs))
    feeds = {"x": np.full((2, 2), -2, dtype="f")}
    for plan in ([0, 1, 2, 3], [0, 2, 1, 3]):
        out, report = execute(m, feeds, plan, policy=Policy(True))
        assert np.all(out["y"] == 2)
        assert any("transferred" in e for e in report["trace"]) == (plan[1] == 2 and "a" not in outputs)
        assert check_storage(m, plan, report["trace"])


def test_weight_and_external_immutable(load):
    w = h.make_tensor("w", T.FLOAT, [2, 2], [-1]*4)
    m = load(make([node("Relu", ["w"], ["a"]), node("Clip", ["x"], ["b"]),
                   node("Add", ["a", "b"], ["y"])], weights=[w]))
    x = np.full((2, 2), -1, dtype="f")
    _, report = execute(m, {"x": x}, policy=Policy(True))
    assert all("transferred" not in e for e in report["trace"])
    assert np.all(x == -1) and np.all(m.weights["w"] == -1)


def classifier(group=1, pinned=False):
    rng = np.random.default_rng(14)
    w = onnx.numpy_helper.from_array(rng.normal(size=(4, 4//group, 3, 3)).astype("f"), "w")
    outputs = ["y", "a"] if pinned else ["y"]
    graph = h.make_graph([node("Conv", ["x", "w"], ["a"], group=group,
                               strides=[2, 1], dilations=[2, 1], pads=[2, 1, 2, 1]),
                          node("Relu", ["a"], ["y"])], "tiles",
                         [h.make_tensor_value_info("x", T.FLOAT, [1, 4, 13, 9])],
                         [h.make_tensor_value_info(k, T.FLOAT, [1, 4, 7, 9]) for k in outputs], [w])
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)


@pytest.mark.parametrize("group", [1, 2, 4])
@pytest.mark.parametrize("pinned", [True, False])
def test_tiled_halos_and_streaming(load, group, pinned):
    model = load(classifier(group, pinned))
    feeds = {"x": np.random.default_rng(1).normal(size=(1, 4, 13, 9)).astype("f")}
    expected, _ = execute(model, feeds)
    out, report = execute(model, feeds, policy=Policy(True, 3, True))
    for k in out:
        np.testing.assert_allclose(out[k], expected[k], atol=2e-5, rtol=1e-5)
    event = report["trace"][1]
    assert event["tiles"] == 3
    assert event["tile_bytes"] == 4*3*9*4
    assert event["workspace_bytes"] >= event["tile_bytes"] + 4*9*11*4
    assert ("streamed_into" in event) != pinned
    assert ("a" in event["live"]) == pinned
    assert check_storage(model, [0, 1], report["trace"])


def test_fallback_and_wrong_order(load):
    row = dict(passed=True, peak_accounted_bytes=5, peak_unique_bytes=5, peak_activation_bytes=4)
    assert select({"baseline": row, "bad": dict(row, passed=False),
                   "tie": row, "regress": dict(row, peak_accounted_bytes=6)}) == "baseline"
    with pytest.raises(ValueError):
        execute(load(classifier()), {}, [1, 0], policy=Policy(True, 2, True))
    with pytest.raises(ValueError):
        Policy(True, 0, True)


def test_reference_tiling(tmp_path):
    path = tmp_path / "tiles.onnx"
    onnx.save(classifier(), path)
    original = path.read_bytes()
    report = adaptive(path, repeats=2, rows=3)
    assert path.read_bytes() == original
    assert all(r["passed"] for r in report["strategies"].values())
    assert report["strategies"]["streamed"]["streams"] == 1


@pytest.mark.parametrize("rows", [1, 3, 8])
def test_padded_pool_negative_values(load, rows):
    model = load(make([node("MaxPool", ["x"], ["y"], kernel_shape=[3, 3],
                            strides=[1, 1], pads=[1, 1, 1, 1])], shape=(1, 2, 11, 7)))
    feeds = {"x": -np.arange(1, 155, dtype="f").reshape(1, 2, 11, 7)}
    expected, _ = execute(model, feeds)
    out, observed = execute(model, feeds, policy=Policy(True, rows, pool=True))
    np.testing.assert_array_equal(out["y"], expected["y"])
    event = observed["trace"][1]
    assert event["tiles"] == (11+rows-1)//rows
    assert event["workspace_bytes"] == 2*((rows+2)*9 + rows*7)*4
