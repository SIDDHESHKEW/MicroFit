# Deploying MicroFit

## Intended operating environment

Use one trusted operator on Linux x86-64, or a Linux environment such as WSL2 on a Windows laptop. Python 3.12, Node 24 and Chromium were used for development. Node is needed only to compile or test the web UI. The API uses Linux resource limits and process groups. Process RSS uses procfs. A GPU, paid API and embedded board are unnecessary.

The supported architecture is a single FastAPI process serving the compiled React build and a single active job. Each candidate runs sequentially in a fresh interpreter. Keep one Uvicorn worker and one replica because job and upload registries are private to that process. Do not use reload mode. The API has no built-in user accounts, tenancy or hostile-input sandbox.

## Local installation

Use a fresh project copy and run the [quick start](README.md#quick-start) from that directory. For a runtime-only installation, install requirements-runtime.txt instead of the larger development requirements. For a build on another computer, copy web/dist alongside src, tests/fixtures/branches.onnx, benchmarks/models, both model manifests, benchmarks/final.json, benchmarks/final.csv and benchmarks/replays. Keep the repository layout.

After preparation you can disconnect the laptop, start the service and browse locally.

```bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1
python -m uvicorn microfit.api.app:app --app-dir src --host 127.0.0.1 --port 8765 --workers 1 --no-proxy-headers --no-access-log
```

Open [the local demonstration](http://127.0.0.1:8765/#demo) on that laptop. Use `curl -fsS http://127.0.0.1:8765/api/health` to confirm the application identity, dashboard and effective limits. Check /api/models for local availability and recorded data independently. Stop with Ctrl+C. A missing web build requires npm run build in web. Model weights are excluded from source control. Run `python -m benchmarks.prepare_demos` before disconnecting to check all five pinned SHA-256 values. Copy files from a prepared computer if downloads are unavailable. Exact filenames, URLs, versions and licence metadata are in [models.json](benchmarks/models.json) and [additional.json](benchmarks/additional.json). Exclude screen_only entries.

For repeat Python installs on the same platform, cache packages while online with `python -m pip download --only-binary=:all: -r requirements.txt -d /path/to/wheels`. Install in a new environment using `python -m pip install --no-index --find-links /path/to/wheels -r requirements.txt`. Transfer the compiled frontend for offline use. Browser assets are served locally. The optional FastAPI Swagger documentation uses external assets and is outside the offline walkthrough.

## Container build

Use Docker with BuildKit and Compose v2. A single multi-stage Dockerfile builds the React bundle, installs runtime dependencies only in the final image, prepares the branch fixture and checks the model files. Prepare local weights before building to avoid a model download from the build container. The image includes these weights. Keep the image private and review model licences before redistributing.

```bash
cp .env.example .env
docker compose config -q
docker compose build
docker compose up -d --no-build
docker compose ps
curl -fsS http://127.0.0.1:8765/api/health
docker compose logs --tail=30
docker compose down
```

If port 8765 is already in use, set MICROFIT_PORT to another free port and use it in URLs. Stop the native service before comparing timings. The image runs as UID 10001. Compose binds loopback, drops capabilities, enables no-new-privileges and uses a read-only root with a temporary memory-backed directory. A 4 GiB container limit includes child processes and tmpfs usage. The 2,560 MiB tmpfs limit is a ceiling. Rejected or excessive workloads can still exhaust container memory. Restrict uploads further on small hosts.

When a managed network uses a private CA, provide the trusted PEM bundle only during the build, keeping TLS validation enabled. This workspace used the following command.

```bash
docker build --secret id=build_ca,src=/etc/ssl/certs/ca-certificates.crt -t microfit:phase10 .
docker compose up -d --no-build
```

For an offline laptop with Docker, use `docker save -o microfit.tar microfit:phase10`, transfer the image and compose.yaml securely, then use `docker load -i microfit.tar` and `docker compose up -d --no-build --pull never`. Building from source needs dependency access or prepared caches. Running a built image does not need external services.

## Configuration and operational controls

Compose reads .env. Native Uvicorn uses variables exported in the shell. Never commit secrets.

| Variable | Default | Use |
|---|---|---|
| MICROFIT_PORT | 8765 | Compose host port. Native servers use --port. |
| MICROFIT_HOST | empty | Additional exact lowercase hostname for a private authenticated reverse proxy. No wildcard, scheme, path or port. |
| MICROFIT_UPLOAD_MIB | 100 | Binary upload ceiling, integer 1–100 MiB. |
| MICROFIT_JOB_SECONDS | 360 | Active job wall deadline, integer 1–1800 seconds. Queue waiting is excluded. |
| CODEX_PREVIEW_HOST | empty | Exact managed personal preview hostname, set only by the Cloud launcher. Allows the ChatGPT frame ancestor there. |

Validate limits before launch. The application rejects out-of-range settings. Upload streaming has a 120-second deadline. Completed uploads remain private until shutdown. Failed inspections discard the upload. Restarting clears jobs and uploads, so download results first. Keep the server on a dedicated OS account with a private temporary directory. After a crash a native temporary directory can remain. Inspect only the stopped instance's directory before removing it. Containers discard tmpfs on stop.

## Cloud deployment

Use a single private machine behind an authenticated TLS reverse proxy or access-controlled tunnel. Forward the root path and /api paths to the same upstream. Preserve the exact external Host, request bodies, X-MicroFit header, content type, DELETE and POST. Set an upload limit no higher than the service limit and use a body timeout. Do not cache API responses. Block unauthenticated requests at the proxy. Do not expose the upstream port publicly. Keep request logging free of model bodies and sensitive job URLs. No CORS exception, HMR endpoint or Vite dev server is needed.

## Hosted preview diagnosis

The managed HTTP portal for this workspace forwards port 3000. The Cloud launcher binds Uvicorn to 0.0.0.0 on that port, sets CODEX_PREVIEW_HOST and restores the server on wake. An owner must open the preview through a signed-in workspace session. A localhost address on a separate laptop resolves to that laptop.

- **Application check.** The listener was present. With the exact portal Host and forwarded HTTPS scheme, the root, health, model catalogue and SqueezeNet replay returned HTTP 200 on the machine’s non-loopback interface. An unrelated Host returned HTTP 400 with plain text “Invalid host header”. The application marks these routed responses with X-MicroFit-Service. Static files use relative same-origin API paths. Vite performs only the build. Its development host list and proxy cannot cause a response in this configuration.
- **Embedding fix.** The former unconditional X-Frame-Options DENY could block authenticated embedding. On the exact configured preview host, frame-ancestors now permits only self and https://chatgpt.com. Other hosts retain DENY and frame-ancestors 'none'. Request validation and exact host matching remain active. Frame refusal alone does not generate the illustrated 400 page.
- **External boundary.** The reported illustrated “400 Invalid request” asked to reopen the portal. An unauthenticated HTTPS request to the portal returned its own HTTP 401 “Sign in required” with an illustrative asset under /_portals. Neither page is produced by MicroFit. Available local access logs contained no matching illustrated error. The managed launcher discards server stdout and stderr, so no original portal transaction log was available. This identifies a portal access problem, but the cause of the authenticated session failure remains unknown. An authenticated end-to-end pass is unconfirmed.
- **Recovery.** Close the stale portal, sign into the owning workspace and reopen its HTTP preview for port 3000. If it persists, use Cloud Desktop Chromium on port 3000 or the offline laptop. Report the time and portal error to the platform operator without sharing credentials or cookies. Do not disable the host guard or expose the server publicly.
