"""Pair pinned historical timings with actual, verified execution traces."""
import json
from pathlib import Path
from microfit.api.worker import run

root = Path(__file__).parent
if __name__ == "__main__":
    out = root / "replays"
    out.mkdir(exist_ok=True)
    for report in json.loads((root / "final.json").read_text()):
        path = root / "models" / report["model"]
        data = run(path, "optimize", "memory-first", 10*1024**2, history=report)
        (out / (path.stem+".json")).write_text(json.dumps(data, allow_nan=False))
        print(path.stem, flush=True)
