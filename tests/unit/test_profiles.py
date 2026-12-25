from types import SimpleNamespace

import numpy as np
import pytest

from microfit.execution.adaptive import Policy, dispatch, unique_bytes
from microfit.execution.vision import vision
from microfit.validation.profiles import PROFILES, choose, summarize


def score(ms, memory, passed=True):
    return dict(passed=passed, median_ms=ms, peak_activation_bytes=memory,
                peak_unique_bytes=memory, peak_accounted_bytes=memory)


def test_profiles_use_measurements():
    rows = dict(baseline=score(100, 100), fast=score(90, 95),
                compromise=score(95, 70), small=score(180, 50))
    assert [choose(rows, profile) for profile in PROFILES] == ["fast", "compromise", "small"]
    rows["small"]["median_ms"] = 80
    assert {choose(rows, p) for p in PROFILES} == {"small"}


def test_fallback():
    rows = dict(baseline=score(100, 100), invalid=score(20, 10, False),
                regression=score(20, 101), equal=score(100, 100))
    assert {choose(rows, p) for p in PROFILES} == {"baseline"}
    rows["baseline"]["passed"] = False
    with pytest.raises(ValueError):
        choose(rows, "balanced")


def test_missing_rss_and_variability():
    samples = [dict(passed=True, times_ms=[2, 4, 6], peak_rss_bytes=None, load_ms=1),
               dict(passed=True, times_ms=[4, 6, 8], peak_rss_bytes=None, load_ms=3)]
    result = summarize(samples)
    assert result["median_ms"] == 5 and result["mad_ms"] == 1
    assert result["peak_rss_bytes"] is None
    assert result["load_ms"] == 2


def test_shared_external_views():
    buf = bytearray(64)
    a = np.frombuffer(buf, "f", count=6)
    b = np.frombuffer(buf, "f", count=4, offset=8)
    assert unique_bytes([a, b, a[1:]]) == len(buf)
    assert unique_bytes([a, b.copy()]) == len(buf)+b.nbytes


def test_noncontiguous_flatten():
    x = np.arange(24, dtype="f").reshape(2, 4, 3).transpose(0, 2, 1)
    y = vision(SimpleNamespace(op_type="Flatten"), [x], {"axis": 1})
    assert not np.shares_memory(x, y)
    np.testing.assert_array_equal(y, x.reshape(2, 12))


@pytest.mark.parametrize("stride,tiles", [(1, 0), (2, 3)])
def test_selective_keeps_strided_tiles(stride, tiles):
    x = np.arange(2*12*12, dtype="f").reshape(1, 2, 12, 12)
    w = np.ones((4, 2, 1, 1), dtype="f")
    op = SimpleNamespace(op_type="Conv", outputs=("out",), id=0)
    model = SimpleNamespace(attributes=[{"strides": [stride, stride]}], graph=SimpleNamespace(
        tensors={"out": SimpleNamespace(shape=(1, 4, 12//stride, 12//stride))}))
    stats = dict(tiles=0, tile_bytes=0, workspace_bytes=0)
    result, _ = dispatch(model, op, None, [x, w], {}, {}, Policy(True, 2, selective=True), stats)
    assert stats["tiles"] == tiles
    np.testing.assert_array_equal(result[0], vision(op, [x, w], model.attributes[0]))


def test_worker_failure_preserves_source(tmp_path, monkeypatch):
    import json
    import onnx
    from microfit.validation import profiles
    from tests.fixtures.models import examples

    path = tmp_path / "test.onnx"
    onnx.save(dict(examples())["chain"], path)

    def worker(*args, **kwargs):
        if json.loads(kwargs["input"])["policy"]["reuse"]:
            return SimpleNamespace(returncode=1, stderr="Unsupported variant")
        result = dict(score(1, 4), times_ms=[1], load_ms=1,
                      peak_rss_bytes=100, input_hashes=["same"])
        return SimpleNamespace(returncode=0, stdout=json.dumps(result))

    monkeypatch.setattr(profiles.subprocess, "run", worker)
    report = profiles.validate_profiles(path)
    assert set(report["profiles"].values()) == {"baseline"}
    assert report["candidates"]["reuse"]["error"] == "Unsupported variant"
