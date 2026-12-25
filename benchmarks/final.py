"""Produce isolated, reproducible measurements for the five pinned classifiers."""
import csv
from hashlib import sha256
import json
from pathlib import Path

from microfit.validation.profiles import validate_profiles

ROOT = Path(__file__).parent


def main():
    reports, rows = [], []
    for manifest in ("models.json", "additional.json"):
        for name, meta in json.loads((ROOT / manifest).read_text()).items():
            if meta.get("screen_only"):
                continue
            path = ROOT / "models" / name
            if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(name)
            report = validate_profiles(path)
            reports.append(report)
            print(name, report["profiles"], flush=True)
            for key, v in report["candidates"].items():
                selected = [p for p, candidate in report["profiles"].items() if candidate == key]
                rows.append(dict(model=name, candidate=key, profiles="|".join(selected),
                                 planning_ms=report["planning_ms"], selection_ms=report["selection_ms"],
                                 calibration_ms=report["calibration_ms"],
                                 **{k: value for k, value in v.items() if k not in ("order", "policy")}))
            (ROOT / "final.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
            with (ROOT / "final.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                writer.writeheader()
                writer.writerows(rows)
    return int(not all(row["passed"] for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
