"""Download pinned ONNX exports on request and produce JSON and CSV."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from microfit.validation.benchmark import benchmark

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    reports, table = [], []
    for name, meta in json.loads((ROOT / "models.json").read_text()).items():
        path = ROOT / "models" / name
        if args.download and not path.exists():
            path.parent.mkdir(exist_ok=True)
            with urlopen(meta["source"], timeout=120) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                raise ValueError(f"Download checksum mismatch for {name}")
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Checksum mismatch for {name}")
        report = benchmark(path)
        report["source"] = meta
        reports.append(report)
        for strategy, row in report["strategies"].items():
            stats = [s for trial in row["reference_checks"] for s in trial.values()]
            table.append(dict(model=name, strategy=strategy, budget_bytes=report["budget_bytes"],
                              max_absolute_error=max(s["max_absolute_error"] for s in stats),
                              max_relative_error=max((s["max_relative_error"] for s in stats),
                                                     key=lambda x: float("inf") if x is None else x),
                              **{k: v for k, v in row.items() if not isinstance(v, (list, dict))}))
    (ROOT / "pretrained.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    with (ROOT / "pretrained.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    return int(not all(r["passed"] for r in reports))


if __name__ == "__main__":
    raise SystemExit(main())
