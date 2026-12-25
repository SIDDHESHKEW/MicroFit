FROM node:24-bookworm-slim AS web
WORKDIR /ui
COPY web/package*.json ./
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export NODE_EXTRA_CA_CERTS=/run/secrets/build_ca; fi; \
    npm ci --no-audit --no-fund
RUN --mount=type=bind,source=web,target=/source \
    cp -R /source/. ./ && npm run build

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
COPY requirements-runtime.txt ./
RUN --mount=type=secret,id=build_ca \
    if [ -f /run/secrets/build_ca ]; then export PIP_CERT=/run/secrets/build_ca; fi; \
    python -m pip install --no-cache-dir -r requirements-runtime.txt && python -m pip check
# One assembly layer also avoids copying the entire Python stack per file on VFS.
RUN --mount=type=bind,target=/source \
    --mount=type=bind,from=web,source=/ui/dist,target=/bundle \
    cp -R /source/src /source/benchmarks /source/tests ./ && \
    mkdir -p web/dist && cp -R /bundle/. web/dist/ && \
    python tests/fixtures/models.py && python -m benchmarks.prepare_demos && \
    chmod -R a+rX src benchmarks tests web
USER 10001:10001
EXPOSE 8765
HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 CMD ["python","-c","import json,urllib.request; assert json.load(urllib.request.urlopen('http://127.0.0.1:8765/api/health',timeout=3))['dashboard']"]
CMD ["python","-m","uvicorn","microfit.api.app:app","--host","0.0.0.0","--port","8765","--workers","1","--no-proxy-headers","--no-access-log"]
