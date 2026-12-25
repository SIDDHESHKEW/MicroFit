import json
import os
import subprocess
import sys

import onnx
import pytest

from microfit.validation.verify import verify
from tests.fixtures.models import examples


@pytest.mark.parametrize("name", [key for key, _ in examples()])
def test_reference(tmp_path, name):
    path = tmp_path / f"{name}.onnx"
    onnx.save(dict(examples())[name], path)
    before = path.read_bytes()
    report = verify(path, trials=100)
    assert path.read_bytes() == before
    assert report["passed"] and report["matched_traces"] == dict(original=100, optimized=100)
    assert all(v["exact"] for v in report["comparisons"]["optimized_vs_original"].values())
    if name == "branches":
        assert report["orders"]["original"] != report["orders"]["optimized"]
        assert report["first_trial"]["original"]["peak_activation_bytes"] == 132
        assert report["first_trial"]["optimized"]["peak_activation_bytes"] == 72


def test_cli(tmp_path):
    path = tmp_path / "branches.onnx"
    onnx.save(dict(examples())["branches"], path)
    cmd = [sys.executable, "-m", "microfit.graph", str(path), "--seed", "7"]
    env = dict(os.environ, PYTHONPATH="src")
    run = json.loads(subprocess.check_output(cmd + ["--execute", "--order", "0", "2", "1", "3", "4"], env=env))
    assert run["trace"][2]["operation_id"] == 2
    verified = json.loads(subprocess.check_output(cmd + ["--verify", "--trials", "3"], env=env))
    assert verified["passed"] and verified["trials"] == 3
