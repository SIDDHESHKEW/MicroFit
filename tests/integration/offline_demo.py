"""Run inside the release image with Docker networking disabled. See DEPLOYMENT.md."""
import json
import subprocess
import sys
import time
from urllib.request import Request, urlopen


def fetch(path, data=None):
    req = Request("http://127.0.0.1:8765" + path,
                  data=json.dumps(data).encode() if data is not None else None,
                  headers={"X-MicroFit": "1", "Content-Type": "application/json"})
    with urlopen(req, timeout=20) as response:
        return response.read()


def main():
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "microfit.api.app:app",
                               "--host", "127.0.0.1", "--port", "8765", "--no-access-log"])
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                ready = json.loads(fetch("/api/health"))
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(.5)
        assert ready["dashboard"] and b"MicroFit" in fetch("/")
        models = json.loads(fetch("/api/models"))
        assert len(models) == 6 and all(m["available"] for m in models)
        key = next(m["id"] for m in models if m["name"] == "SqueezeNet 1.1")
        spec = dict(model=key, action="optimize", profile="memory-first", budget=10*1024**2)
        job = json.loads(fetch("/api/jobs", spec))
        path = "/api/jobs/" + job["id"]
        deadline = time.monotonic() + 390
        while job["status"] in ("queued", "running"):
            if time.monotonic() > deadline:
                raise TimeoutError(job)
            time.sleep(.5)
            job = json.loads(fetch(path))
        assert job["status"] == "done", job
        report = json.loads(fetch(path + "/result"))
        assert report["verified"] and report["source"] == "live"
        assert json.loads(fetch(path + "/plan")) == report["plan"]
        print("Offline demo", report["sha256"], report["plan"]["candidate"],
              [run["peak_activation_bytes"] for run in report["runs"].values()])
    finally:
        server.terminate()
        server.wait(timeout=25)


if __name__ == "__main__":
    main()
