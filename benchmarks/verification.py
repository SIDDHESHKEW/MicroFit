"""Verify every generated fixture with the same seed and 100 trials."""
import json
from pathlib import Path

from microfit.validation.verify import verify
from tests.fixtures.models import examples


if __name__ == "__main__":
    reports = [verify(Path("tests/fixtures") / f"{name}.onnx") for name, _ in examples()]
    print(json.dumps(reports, indent=2, allow_nan=False))
    raise SystemExit(int(not all(r["passed"] for r in reports)))
