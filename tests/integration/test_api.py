import time

import onnx
from fastapi.testclient import TestClient
import pytest

from microfit.api.app import app, MAX_UPLOAD
from tests.fixtures.models import examples, make, node


@pytest.fixture
def client():
    with TestClient(app, headers={"x-microfit": "1"}) as c:
        yield c


def wait(client, job):
    path = "/api/jobs/" + job["id"]
    for _ in range(1500):
        info = client.get(path).json()
        if info["status"] in ("done", "error", "cancelled"):
            return info
        time.sleep(.1)
    pytest.fail("job did not finish")


def upload(client, model):
    response = client.post("/api/upload", content=model.SerializeToString(),
                           headers={"content-type": "application/octet-stream"})
    assert response.status_code == 202, response.text
    return wait(client, response.json())


def test_catalog(client):
    assert len(client.get("/api/models").json()) == 6
    assert len(client.get("/api/benchmarks/json").json()) == 5
    assert b"peak_rss_bytes" in client.get("/api/benchmarks/csv").content
    assert client.post("/api/jobs", json={"model": "../hidden"}).status_code == 404
    assert client.post("/api/jobs", json={"model": "branches","budget": 0}).status_code == 422


def test_upload_execution(client):
    info = upload(client, dict(examples())["branches"])
    assert info["status"] == "done", info
    graph = client.get(f"/api/jobs/{info['id']}/graph").json()
    assert len(graph["operations"]) == 5
    for action in ["simulate", "verify", "optimize"]:
        job = client.post("/api/jobs", json=dict(model=info["model"], action=action, budget=200)).json()
        result = wait(client, job)
        assert result["status"] == "done", result
        data = client.get(f"/api/jobs/{job['id']}/result").json()
        if action == "simulate":
            assert data["peak_total_bytes"] == 260 and data["violations"]
        elif action == "verify":
            assert data["passed"]
        else:
            assert data["verified"] and data["plan"]["fits_estimate"]
            assert data["runs"]["optimized"]["peak_activation_bytes"] == 72
            assert client.get(f"/api/jobs/{job['id']}/plan").json() == data["plan"]


def test_untrusted_files(client):
    assert client.post("/api/upload", content=b"x", headers={"content-length":str(MAX_UPLOAD+1)}).status_code == 413
    assert client.post("/api/jobs", json={"model":"branches"}, headers={"sec-fetch-site":"cross-site"}).status_code == 403
    model = dict(examples())["chain"]
    tensor = model.graph.initializer[0]
    tensor.data_location = onnx.TensorProto.EXTERNAL
    tensor.external_data.add(key="location",value="../../secret")
    assert "External tensors" in upload(client, model)["message"]
    bad = upload(client, make([node("Sin", ["x"], ["y"])]))
    assert bad["status"] == "error" and "Unsupported" in bad["message"]


def test_cancel(client):
    job = client.post("/api/jobs", json={"model":"branches"}).json()
    assert client.delete("/api/jobs/"+job["id"]).json()["status"] == "cancelled"
    assert client.get("/api/jobs/"+job["id"]+"/result").status_code == 409


def test_replay_provenance_and_traces(client):
    history = {row["model"]: row for row in client.get("/api/benchmarks/json").json()}
    for model in client.get("/api/models").json():
        if model["id"] == "branches":
            continue
        report = client.get("/api/replays/" + model["id"]).json()
        assert report["source"] == "recorded" and report["verified"]
        reference = history[model["id"] + ".onnx"]
        assert report["sha256"] == reference["sha256"]
        assert report["plan"]["candidate"] == reference["profiles"]["memory-first"]
        for run in report["runs"].values():
            assert all(check["passed"] for check in run["checks"].values())
            assert [event["operation_id"] for event in run["trace"][1:-1]] == run["order"]
            for metric in ("activation_bytes", "accounted_bytes", "unique_bytes"):
                assert max(event[metric] for event in run["trace"]) == run["peak_" + metric]


def test_failed_simulation_has_no_plan(client):
    job = client.post("/api/jobs", json={"action": "simulate", "model": "branches",
                                        "order": [4, 3, 2, 1, 0]}).json()
    assert wait(client, job)["status"] == "error"
    assert client.get(f"/api/jobs/{job['id']}/plan").status_code == 404


def test_upload_contract(client):
    assert client.post("/api/upload", content=b"test").status_code == 415
    headers = {"content-type": "application/octet-stream"}
    assert client.post("/api/upload", content=b"", headers=headers).status_code == 400
    assert client.post("/api/jobs", json={"model":"branches", "profile":"fastest"}).status_code == 422
    assert client.post("/api/jobs", json={"model":"branches"}, headers={"X-MicroFit":"0"}).status_code == 403
    assert client.get("/api/models", headers={"host": "untrusted.example"}).status_code == 400


def test_preview_embedding_is_scoped(client, monkeypatch):
    import microfit.api.app as service
    response = client.get("/api/health")
    assert response.json()["service"] == "microfit"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"
    monkeypatch.setattr(service, "preview_host", "testserver")
    response = client.get("/api/health")
    assert "x-frame-options" not in response.headers
    assert "frame-ancestors 'self' https://chatgpt.com;" in response.headers["content-security-policy"]
    assert client.get("/api/models", headers={"host":"localhost"}).headers["x-frame-options"] == "DENY"
    assert client.get("/api/models", headers={"host":"other.testserver"}).status_code == 400


def test_duplicates_queued_cancel_and_cleanup(client):
    spec = dict(model="branches", profile="balanced", budget=128)
    one = client.post("/api/jobs", json=spec).json()
    two = client.post("/api/jobs", json=spec).json()
    assert one["id"] == two["id"]
    queued = client.post("/api/jobs", json=dict(spec, budget=129)).json()
    assert queued["status"] == "queued" and queued["id"] != one["id"]
    for job in (queued, one):
        path = "/api/jobs/" + job["id"]
        assert client.delete(path).json()["status"] == "cancelled"
        assert client.delete(path).json()["status"] == "cancelled"
        assert not (app.state.root/job["id"]).exists()


def test_deadline_releases_slot_and_failed_upload(client, monkeypatch):
    import microfit.api.app as service
    with monkeypatch.context() as patch:
        patch.setattr(service, "JOB_SECONDS", .05)
        result = upload(client, dict(examples())["chain"])
        assert result["status"] == "error" and result["message"] == "Time limit reached"
        assert not app.state.uploads
        assert not list(app.state.root.iterdir())
    result = wait(client, client.post("/api/jobs", json={"action":"inspect","model":"branches"}).json())
    assert result["status"] == "done"


def test_upload_timeout_cleanup_and_shutdown(monkeypatch):
    import asyncio
    import microfit.api.app as service

    async def slow(request, path):
        path.write_bytes(b"partial")
        await asyncio.sleep(10)

    with TestClient(app, headers={"x-microfit":"1"}) as c:
        root = app.state.root
        monkeypatch.setattr(service, "store_upload", slow)
        monkeypatch.setattr(service, "UPLOAD_SECONDS", .02)
        response = c.post("/api/upload", content=b"abc", headers={"content-type":"application/octet-stream"})
        assert response.status_code == 408 and not app.state.uploading
        assert not list(root.iterdir())
    assert not root.exists()


def test_bounded_job_schema_and_upload(client, monkeypatch):
    import microfit.api.app as service
    for extra in ({"order":[True]}, {"order":[1.5]}, {"path":"/tmp/bad"}):
        response = client.post("/api/jobs", json=dict(model="branches", action="simulate", **extra))
        assert response.status_code == 422
    monkeypatch.setattr(service,"MAX_UPLOAD",4)
    response = client.post("/api/upload", content=iter([b"123", b"45"]),
                           headers={"content-type":"application/octet-stream"})
    assert response.status_code == 413
    assert not list(app.state.root.iterdir())


def test_config_limits(monkeypatch):
    from microfit.api.app import bounded_setting
    for invalid in ("0", "-1", "101", "x"):
        monkeypatch.setenv("MICROFIT_TEST", invalid)
        with pytest.raises(ValueError):
            bounded_setting("MICROFIT_TEST", 2, 100)
