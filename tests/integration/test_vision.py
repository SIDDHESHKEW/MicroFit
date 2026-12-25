import json
import os
import subprocess
import sys

import numpy as np
import onnx
import pytest
from onnx import TensorProto as T, helper as h

from microfit.execution.vision import windows
from microfit.validation.verify import verify


@pytest.mark.parametrize("group", [1, 2, 4])
def test_classifier_operators(tmp_path, group):
    rng = np.random.default_rng(43)

    def tensor(name, shape):
        return onnx.numpy_helper.from_array(rng.uniform(-0.3, 0.3, shape).astype("f"), name)

    nodes = [
        h.make_node("Conv", ["x", "w", "bias"], ["a"], group=group, strides=[2, 1],
                    pads=[1, 0, 1, 1], dilations=[1, 2]),
        h.make_node("MaxPool", ["a"], ["b"], kernel_shape=[2, 2], pads=[0, 0, 1, 1]),
        h.make_node("Concat", ["a", "b"], ["c"], axis=1),
        h.make_node("GlobalAveragePool", ["c"], ["d"]),
        h.make_node("Flatten", ["d"], ["e"], axis=1),
        h.make_node("Constant", [], ["offset"], value=tensor("v", (3,))),
        h.make_node("Gemm", ["e", "fc", "offset"], ["y"], transB=1, alpha=0.5, beta=2.0),
    ]
    graph = h.make_graph(nodes, "vision", [h.make_tensor_value_info("x", T.FLOAT, [2, 4, 8, 9])],
                         [h.make_tensor_value_info("y", T.FLOAT, [2, 3])],
                         [tensor("w", (4, 4//group, 3, 3)), tensor("bias", (4,)), tensor("fc", (3, 8))])
    path = tmp_path / "classifier.onnx"
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9), path)
    assert verify(path, trials=3)["passed"]


@pytest.mark.parametrize("attrs", [{"ceil_mode": 1}, {"auto_pad": b"SAME_UPPER"}])
def test_unsupported_pool(attrs):
    with pytest.raises(ValueError):
        windows(np.ones((1, 1, 4, 4), np.float32), (2, 2), attrs, -np.inf)


def test_benchmark_cli(tmp_path):
    from tests.fixtures.models import examples
    path = tmp_path / "branches.onnx"
    onnx.save(dict(examples())["branches"], path)
    command = [sys.executable, "-m", "microfit.graph", str(path), "--benchmark",
               "--warmups", "1", "--repeats", "2", "--budget-bytes", "200"]
    report = json.loads(subprocess.check_output(command, env=dict(os.environ, PYTHONPATH="src")))
    assert report["passed"]
    rows = report["strategies"]
    assert list(rows) == ["baseline", "greedy", "beam"]
    assert rows["baseline"]["tracked_activation_bytes"] == 132
    assert rows["beam"]["tracked_activation_bytes"] == 72
    assert rows["greedy"]["budget_satisfied"] and not rows["baseline"]["budget_satisfied"]
    for row in rows.values():
        assert row["observed_order"] == row["order"]
        assert row["input_hashes"] == rows["baseline"]["input_hashes"]
        assert len(row["latency_ms"]) == 2 and row["median_ms"] > 0
