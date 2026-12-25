"""Exercise the live demo API sequentially and compare it with the pinned study."""
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent


def request(base, path, body=None):
    headers = {"X-MicroFit": "1", "Content-Type": "application/json"}
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(base + "/api/" + path, data, headers), timeout=30) as response:
        return json.load(response)


def validate(base, frozen):
    filename = frozen["model"]
    with (ROOT / "models" / filename).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != frozen["sha256"]:
        raise ValueError("Model digest mismatch")
    job = request(base, "jobs", dict(model=Path(filename).stem, action="optimize",
                                     profile="memory-first", budget=128 * 1024**2))
    path = "jobs/" + job["id"]
    deadline = time.monotonic() + 600
    while job["status"] in ("queued", "running"):
        if time.monotonic() > deadline:
            raise TimeoutError(filename)
        time.sleep(.5)
        job = request(base, path)
    if job["status"] != "done":
        raise RuntimeError(job["message"])
    report = request(base, path + "/result")
    if (not report["verified"] or report["source"] != "live"
            or digest != report["sha256"] or digest != report["plan"]["sha256"]):
        raise ValueError("Unverified report")
    passed = []
    for name, blocks in report["policy_trials"].items():
        if not blocks or not report["candidates"][name]["passed"]:
            raise ValueError(f"Failed policy {name}")
        for block in blocks:
            if not block["stable"] or not block["trace_match"]:
                raise ValueError("Trace mismatch")
            for trial in block["checks"]:
                if not trial or not all(check["passed"] for check in trial.values()):
                    raise ValueError("Numerical mismatch")
                passed.append(max(check["max_absolute_error"] for check in trial.values()))
    for name, run in report["runs"].items():
        events = run.pop("trace")
        if [e["operation_id"] for e in events[1:-1]] != run["order"]:
            raise ValueError("Dispatch mismatch")
        for field in ("activation_bytes", "accounted_bytes", "unique_bytes", "workspace_bytes"):
            if max(e.get(field, 0) for e in events) != run["peak_" + field]:
                raise ValueError("Peak mismatch")
        old = "baseline" if name == "original" else frozen["profiles"]["memory-first"]
        if run["peak_activation_bytes"] != frozen["candidates"][old]["peak_activation_bytes"]:
            raise ValueError("Activation peak differs from pinned measurement")
    report.pop("graph")
    return dict(model=filename, checked_trials=len(passed), max_abs_error=max(passed), **report)


if __name__ == "__main__":
    import sys
    base = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "http://127.0.0.1:8765"
    rows = []
    for entry in json.loads((ROOT / "final.json").read_text()):
        try:
            row = validate(base, entry)
            print(row["model"], row["plan"]["candidate"], row["checked_trials"],
                  row["max_abs_error"], flush=True)
        except Exception as exc:
            row = dict(model=entry["model"], error=str(exc))
            print(row, flush=True)
        rows.append(row)
    (ROOT / "release.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    raise SystemExit(int(len(rows) != 5 or any("error" in r for r in rows)))
