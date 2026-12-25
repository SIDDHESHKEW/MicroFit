"""Run all five pinned exports with identical policy settings."""
import csv
import json
from hashlib import sha256
from pathlib import Path

from microfit.validation.adaptive import adaptive

ROOT = Path(__file__).parent


def main():
    reports, table = [], []
    for manifest in ("models.json", "additional.json"):
        for name, meta in json.loads((ROOT / manifest).read_text()).items():
            if meta.get("screen_only"):
                continue
            path = ROOT / "models" / name
            if sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(name)
            report = adaptive(path)
            reports.append(report)
            for label, r in report["strategies"].items():
                print(name, label, r["passed"], r.get("peak_activation_bytes"),
                      r.get("peak_accounted_bytes"), r.get("error", ""), flush=True)
                table.append(dict(model=name, strategy=label, selected=label == report["selected"],
                                  planning_ms=report["planning_ms"],
                                  **{k: v for k, v in r.items() if not isinstance(v, (dict, list))}))
    (ROOT / "adaptive.json").write_text(json.dumps(reports, indent=2, allow_nan=False))
    with (ROOT / "adaptive.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
        writer.writeheader()
        writer.writerows(table)
    return int(not all(r["passed"] for r in table))


if __name__ == "__main__":
    raise SystemExit(main())
