"""Single-user dashboard service with short-lived, process-isolated jobs."""
import asyncio
from contextlib import asynccontextmanager, suppress
import json
import os
from pathlib import Path
import re
import shutil
import signal
import sys
import tempfile
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "benchmarks"


def bounded_setting(name, default, maximum):
    value = int(os.getenv(name, str(default)))
    if not 1 <= value <= maximum:
        raise ValueError(f"{name} must be between 1 and {maximum}")
    return value


MAX_UPLOAD = bounded_setting("MICROFIT_UPLOAD_MIB", 100, 100)*1024**2
JOB_SECONDS = bounded_setting("MICROFIT_JOB_SECONDS", 360, 1800)
UPLOAD_SECONDS = 120

MODELS = {
    "squeezenet1_1_Opset18": "SqueezeNet 1.1",
    "squeezenet1_0_Opset18": "SqueezeNet 1.0",
    "mobilenetv2_050_Opset18": "MobileNetV2 0.5",
    "googlenet_Opset18": "GoogLeNet",
    "inception_v3_Opset18_timm": "Inception v3",
    "branches": "Branching demo",
}


class Job(BaseModel, extra="forbid"):
    model: str = Field(max_length=96)
    action: Literal["inspect", "simulate", "verify", "optimize"] = "optimize"
    profile: Literal["performance-first", "balanced", "memory-first"] = "memory-first"
    budget: int = Field(default=10485760, ge=1, le=2**40, strict=True)
    order: list[StrictInt] | None = Field(default=None, max_length=1000)


def stop(proc):
    if proc:
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)


@asynccontextmanager
async def lifespan(app):
    with tempfile.TemporaryDirectory(prefix="microfit-") as directory:
        state = app.state
        state.root = Path(directory)
        state.jobs, state.uploads, state.tasks = {}, {}, {}
        state.pending = {}
        state.slot = asyncio.Semaphore(1)
        state.uploading = False
        yield
        tasks = list(state.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title="MicroFit", lifespan=lifespan)
allowed_hosts = ["127.0.0.1", "localhost", "testserver"]
preview_host = os.getenv("CODEX_PREVIEW_HOST")
for host in (preview_host, os.getenv("MICROFIT_HOST")):
    if host:
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", host):
            raise ValueError("Configure an exact lowercase hostname without scheme or port")
        allowed_hosts.append(host)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)


@app.middleware("http")
async def protect(request, call_next):
    if request.method in ("POST", "DELETE"):
        if request.headers.get("x-microfit") != "1" or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Same-origin client header required"}, 403)
        limit = MAX_UPLOAD if request.url.path == "/api/upload" else 32768
        size = request.headers.get("content-length", "0")
        if len(size) > 12 or not size.isascii() or not size.isdigit() or int(size) > limit:
            return JSONResponse({"detail": "Request exceeds size limit"}, 413)
        if request.url.path == "/api/jobs" and request.method == "POST" and not int(size):
            return JSONResponse({"detail": "Job length required"}, 411)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-MicroFit-Service"] = "dashboard"
    response.headers["Referrer-Policy"] = "no-referrer"
    # Only the authenticated preview origin may be embedded in ChatGPT.
    if preview_host and request.headers.get("host", "").split(":")[0].lower() == preview_host:
        ancestors = "'self' https://chatgpt.com"
    else:
        response.headers["X-Frame-Options"] = "DENY"
        ancestors = "'none'"
    response.headers["Content-Security-Policy"] = (
        f"frame-ancestors {ancestors}; object-src 'none'; base-uri 'none'"
    )
    if request.url.path.startswith("/api/") or request.url.path in ("/", "/index.html"):
        response.headers["Cache-Control"] = "no-store"
    return response


def model_path(key):
    if key == "branches":
        path = ROOT / "tests/fixtures/branches.onnx"
    elif key in MODELS:
        path = BENCH / "models" / (key+".onnx")
    else:
        path = app.state.uploads.get(key)
    if not path or not path.is_file():
        raise HTTPException(404, "Model unavailable. Choose another or upload it again.")
    return path


async def work(key, spec, path):
    state = app.state
    info = state.jobs[key]
    proc = None
    folder = state.root / key
    try:
        async with state.slot, asyncio.timeout(JOB_SECONDS):
            info.update(status="running", message="Starting isolated worker")
            folder.mkdir()
            launch = asyncio.create_task(asyncio.create_subprocess_exec(
                sys.executable, "-m", "microfit.api.worker", cwd=folder, start_new_session=True,
                env=dict(PYTHONPATH=str(ROOT/"src"), HOME=str(folder), TMPDIR=str(folder),
                         PATH=os.defpath, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                         OMP_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1"),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL))
            # An early cancellation must still reap the worker if spawn has started.
            try:
                proc = await asyncio.shield(launch)
            except asyncio.CancelledError:
                proc = await launch
                raise
            proc.stdin.write(json.dumps(dict(path=str(path), **spec.model_dump(exclude={"model"}))).encode())
            await proc.stdin.drain()
            proc.stdin.close()
            async for line in proc.stdout:
                info.update(json.loads(line))
            if await proc.wait() or not (folder/"result.json").exists():
                raise ValueError(info.get("error", "Worker stopped. Check model compatibility and resource limits."))
            info.update(status="done", message="Complete", progress=100)
    except asyncio.CancelledError:
        info.update(status="cancelled", message="Cancelled")
        raise
    except Exception as exc:
        info.update(status="error", message="Time limit reached" if isinstance(exc, TimeoutError)
                    else str(exc)[:300] or "Model processing failed")
    finally:
        if info["status"] != "done":
            stop(proc)
        if proc:
            await proc.wait()
        if info["status"] != "done":
            shutil.rmtree(folder, ignore_errors=True)


def submit(spec):
    state = app.state
    path = model_path(spec.model)
    fingerprint = (spec.model, spec.profile, spec.budget)
    if spec.action == "optimize":
        existing = state.pending.get(fingerprint)
        if existing and state.jobs[existing]["status"] in ("running", "queued"):
            return state.jobs[existing]
    if len(state.tasks) >= 8:
        raise HTTPException(429, "Job queue full. Try again later.")
    if len(state.jobs) >= 32:
        victim = next(k for k in state.jobs if k not in state.tasks)
        del state.jobs[victim]
        shutil.rmtree(state.root / victim, ignore_errors=True)
    key = uuid4().hex
    state.jobs[key] = dict(id=key, model=spec.model, action=spec.action,
                           status="queued", progress=0, message="Queued")
    task = asyncio.create_task(work(key, spec, path))
    state.tasks[key] = task
    if spec.action == "optimize":
        state.pending[fingerprint] = key

    def finished(_):
        state.tasks.pop(key, None)
        if state.pending.get(fingerprint) == key:
            del state.pending[fingerprint]

    task.add_done_callback(finished)
    return state.jobs[key]


@app.get("/api/health")
async def health():
    return {"service": "microfit", "upload_limit": MAX_UPLOAD,
            "job_seconds": JOB_SECONDS, "dashboard": (ROOT/"web/dist/index.html").is_file()}


@app.get("/api/models")
def models():
    return [dict(id=k, name=name, available=(
                ROOT/"tests/fixtures/branches.onnx" if k == "branches" else BENCH/"models"/(k+".onnx")
            ).is_file(), recorded=(BENCH/"replays"/(k+".json")).exists())
            for k, name in MODELS.items()]


@app.get("/api/replays/{key}")
def replay(key: str):
    path = BENCH/"replays"/(key+".json")
    if key not in MODELS or not path.exists():
        raise HTTPException(404, "No saved trace")
    return FileResponse(path)


@app.post("/api/upload", status_code=202)
async def upload(request: Request):
    state = app.state
    if request.headers.get("content-type") != "application/octet-stream":
        raise HTTPException(415, "Send a binary .onnx model")
    if state.uploading or len(state.uploads) >= 12:
        raise HTTPException(429, "Upload capacity reached. Restart the local service to clear uploads.")
    key = uuid4().hex
    path = state.root / (key+".onnx")
    state.uploading = True
    submitted = False
    try:
        async with asyncio.timeout(UPLOAD_SECONDS):
            size = await store_upload(request, path)
        if not size:
            raise HTTPException(400, "Empty model")
        state.uploads[key] = path
        job = submit(Job(model=key, action="inspect"))

        def discard_failed_upload(_):
            if job["status"] != "done":
                state.uploads.pop(key, None)
                path.unlink(missing_ok=True)

        state.tasks[job["id"]].add_done_callback(discard_failed_upload)
        submitted = True
        return job
    except TimeoutError:
        raise HTTPException(408, "Upload timed out") from None
    finally:
        if not submitted:
            state.uploads.pop(key, None)
            path.unlink(missing_ok=True)
        state.uploading = False


async def store_upload(request, path):
    size = 0
    with path.open("xb") as stream:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, f"{MAX_UPLOAD // 1024**2} MiB maximum")
            await asyncio.to_thread(stream.write, chunk)
    return size


@app.post("/api/jobs", status_code=202)
async def start(spec: Job):
    if spec.order is not None and spec.action != "simulate":
        raise HTTPException(422, "Only simulation accepts a custom order")
    return submit(spec)


@app.get("/api/jobs/{key}")
async def status(key: str):
    if key not in app.state.jobs:
        raise HTTPException(404, "Unknown or expired job")
    return app.state.jobs[key]


@app.delete("/api/jobs/{key}")
async def cancel(key: str):
    info = await status(key)
    task = app.state.tasks.get(key)
    if task and not task.done() and info["status"] in ("queued", "running"):
        info.update(status="cancelled", message="Cancelled")
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
    return info


@app.get("/api/jobs/{key}/result")
async def result(key: str):
    if (await status(key))["status"] != "done":
        raise HTTPException(409, "No completed result")
    return FileResponse(app.state.root/key/"result.json", filename="microfit-report.json")


@app.get("/api/jobs/{key}/{part}")
def extract(key: str, part: Literal["plan", "graph"]):
    if app.state.jobs.get(key, {}).get("status") != "done":
        raise HTTPException(404, "Result unavailable")
    data = json.loads((app.state.root/key/"result.json").read_text())
    if part not in data:
        raise HTTPException(404, "This job does not provide that artifact")
    return JSONResponse(data[part], headers={"Content-Disposition": f'attachment; filename="{part}.json"'})


@app.get("/api/benchmarks/{fmt}")
def benchmarks(fmt: Literal["json", "csv"]):
    return FileResponse(BENCH/("final."+fmt), filename="microfit-benchmarks."+fmt)


app.mount("/", StaticFiles(directory=ROOT/"web/dist", html=True, check_dir=False), name="dashboard")
