import json
import os
import subprocess
import sys

import onnx

from tests.fixtures.models import examples


def test_cli(tmp_path):
    path = tmp_path / "local.onnx"
    command = [sys.executable, "-m", "microfit.graph", str(path)]
    env = dict(os.environ, PYTHONPATH="src")
    bad = subprocess.run(command, capture_output=True, env=env)
    assert bad.returncode == 2 and b"Cannot import" in bad.stderr
    onnx.save(dict(examples())["diamond"], path)
    report = json.loads(subprocess.check_output(command, env=env))
    assert report["operations"][3]["dependencies"] == [1, 2]


def test_graph_cli(tmp_path):
    path = tmp_path / "diamond.onnx"
    onnx.save(dict(examples())["diamond"], path)
    command = [sys.executable, "-m", "microfit.graph", str(path), "--graph", "--order"]
    env = dict(os.environ, PYTHONPATH="src")
    data = json.loads(subprocess.check_output(command + ["0", "2", "1", "3"], env=env))
    assert data["topological_order"] == [0, 1, 2, 3]
    assert data["operations"][0]["successors"] == [1, 2]
    bad = subprocess.run(command + ["0", "2", "3", "1"], capture_output=True, env=env)
    assert bad.returncode == 2 and b"must precede" in bad.stderr and not bad.stdout


def test_lifetime_cli(tmp_path):
    path = tmp_path / "diamond.onnx"
    onnx.save(dict(examples())["diamond"], path)
    command = [sys.executable, "-m", "microfit.graph", str(path), "--lifetimes", "--order"]
    env = dict(os.environ, PYTHONPATH="src")
    data = json.loads(subprocess.check_output(command + ["0", "2", "1", "3"], env=env))
    assert data["order"] == [0, 2, 1, 3]
    assert data["tensors"]["b"]["allocation_step"] == 3
    bad = subprocess.run(command + ["1", "0", "2", "3"], capture_output=True, env=env)
    assert bad.returncode == 2 and not bad.stdout


def test_simulation_cli(tmp_path):
    path = tmp_path / "branches.onnx"
    onnx.save(dict(examples())["branches"], path)
    command = [sys.executable, "-m", "microfit.graph", str(path), "--budget-bytes", "200"]
    env = dict(os.environ, PYTHONPATH="src")
    order = ["0", "2", "1", "3", "4"]
    single = json.loads(subprocess.check_output(command + ["--simulate", "--order", *order], env=env))
    report = json.loads(subprocess.check_output(command + ["--compare", *order], env=env))
    assert single == report["candidate"]
    assert single["peak_activation_bytes"] == 72
    assert report["baseline"]["peak_activation_bytes"] == 132
    assert "Theoretical" in single["metric"]
    bad = subprocess.run(command + ["--compare", "0"], env=env, capture_output=True)
    assert bad.returncode == 2 and not bad.stdout and b"Missing" in bad.stderr


def test_optimizer_cli(tmp_path):
    path = tmp_path / "branches.onnx"
    onnx.save(dict(examples())["branches"], path)
    original = path.read_bytes()
    command = [sys.executable, "-m", "microfit.graph", str(path), "--optimize",
               "--algorithm", "beam", "--beam-width", "2", "--budget-bytes", "200"]
    report = json.loads(subprocess.check_output(command, env=dict(os.environ, PYTHONPATH="src")))
    assert set(report["strategies"]) == {"baseline", "beam"}
    assert report["recommended_strategy"] == "beam"
    assert report["recommendation"]["budget_satisfied"]
    assert not report["recommendation"]["proven_optimal"]
    assert path.read_bytes() == original
