import json
import os
import subprocess
import sys

import onnx

from tests.fixtures.models import examples


def test_isolated_profile_cli(tmp_path):
    path = tmp_path / "chain.onnx"
    onnx.save(dict(examples())["chain"], path)
    command = [sys.executable, "-m", "microfit.graph", str(path), "--profile", "balanced",
               "--blocks", "1", "--warmups", "1", "--repeats", "2"]
    report = json.loads(subprocess.check_output(command, env=dict(os.environ, PYTHONPATH="src")))
    assert report["selected_candidate"] == report["profiles"]["balanced"]
    workers = [samples[0] for samples in report["runs"].values()]
    assert len({r["pid"] for r in workers}) == 4
    for r in workers:
        assert r["passed"] and r["stable"] and r["trace_match"]
        assert len(r["checks"]) == 3 and len(r["times_ms"]) == 2
        assert r["input_hashes"] == workers[0]["input_hashes"]
        if sys.platform.startswith("linux") and r["peak_rss_bytes"] is not None:
            assert r["peak_rss_bytes"] >= r["load_peak_rss_bytes"] > 0
