"""Run all deterministic ONNX fixtures from the repository root."""
import hashlib
import json
import platform
from pathlib import Path

import networkx as nx
import onnx

from microfit.graph.importer import import_model
from microfit.scheduling.optimizer import optimize
from tests.fixtures.models import examples


def main():
    reports = {}
    for name, _ in examples():
        path = Path("tests/fixtures") / f"{name}.onnx"
        report = optimize(import_model(path).dag, budget_bytes=200)
        report["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        reports[path.name] = report
    print(json.dumps(dict(python=platform.python_version(), system=platform.platform(),
                          networkx=nx.__version__, onnx=onnx.__version__, models=reports), indent=2))


if __name__ == "__main__":
    main()
