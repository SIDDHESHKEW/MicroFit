from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.repeatability import compare
from microfit.execution.adaptive import unique_bytes
from microfit.validation.profiles import PROFILES, choose, summarize


def test_nested_memoryview_owner():
    values = np.arange(10, dtype="f")
    view = np.frombuffer(memoryview(values[2:]), dtype="f")
    assert np.shares_memory(values, view)
    assert unique_bytes([values, view, view[1:]]) == values.nbytes
    assert unique_bytes([view]) == values.nbytes


@pytest.fixture
def previous():
    path = Path(__file__).resolve().parents[2] / "benchmarks" / "first.json"
    return json.loads(path.read_text())[:1]


def test_fixed_choices_compared_to_new_baseline(previous):
    current = deepcopy(previous)
    model = current[0]
    name = previous[0]["profiles"]["performance-first"]
    for run in model["runs"][name]:
        run["times_ms"] = [t * 10 for t in run["times_ms"]]
    model["candidates"][name].update(summarize(model["runs"][name]))
    model["profiles"] = {p: choose(model["candidates"], p) for p in PROFILES}
    result = compare(previous, current)[0]
    assert result["original_choice"] == name
    assert result["recalibrated_choice"] != name
    assert result["median_ms_change_pct"] > 0
    assert result["repeat_ms"] == pytest.approx(result["first_ms"] * 10)


@pytest.mark.parametrize("field", ["sha256", "seed", "repeats"])
def test_unmatched_experiments_rejected(previous, field):
    current = deepcopy(previous)
    current[0][field] = None
    with pytest.raises(ValueError, match="Changed run setting"):
        compare(previous, current)


def test_inconsistent_memory_rejected(previous):
    current = deepcopy(previous)
    current[0]["runs"]["baseline"][0]["peak_workspace_bytes"] += 1
    with pytest.raises(ValueError, match="Unstable storage"):
        compare(previous, current)


def test_nested_views_on_byte_buffer():
    data = bytearray(96)
    array = np.frombuffer(data, dtype="f")
    inner = np.frombuffer(memoryview(array[2:]), dtype="f")
    inner_again = np.frombuffer(memoryview(inner[3:]), dtype="f")
    assert unique_bytes([inner_again, array, inner]) == len(data)
    assert unique_bytes([inner_again, inner_again.copy()]) == len(data) + inner_again.nbytes
