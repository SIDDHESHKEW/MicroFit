"""Audit the isolated runs and evaluate frozen first-round choices on fresh data."""
import csv
import json

from microfit.validation.profiles import PROFILES, choose, summarize

FIELDS = ("peak_activation_bytes", "peak_unique_bytes", "peak_workspace_bytes",
          "peak_accounted_bytes", "peak_total_bytes", "peak_unique_activation_bytes")


def audit(model):
    candidates = model["candidates"]
    reference = model["runs"]["baseline"][0]["input_hashes"]
    for key, row in candidates.items():
        samples = model["runs"][key]
        if len(samples) != model["blocks"]:
            raise ValueError("Missing worker")
        for sample in samples:
            if sample["input_hashes"] != reference or not sample["passed"]:
                raise ValueError("Input mismatch or failed worker")
            if any(sample[f] != row[f] for f in FIELDS):
                raise ValueError("Unstable storage counters")
            if sample["peak_rss_bytes"] is not None and sample["peak_rss_bytes"] < sample["load_peak_rss_bytes"]:
                raise ValueError("Invalid process high-water mark")
        for field, value in summarize(samples).items():
            if row[field] != value:
                raise ValueError(f"Inconsistent worker summary for {field}")
    for profile in PROFILES:
        if choose(candidates, profile) != model["profiles"][profile]:
            raise ValueError("Profile attribution mismatch")
    return reference


def compare(first, repeat):
    """Use same-run baseline denominators to avoid mixing run-level load shifts."""
    rows = []
    for prior, current in zip(first, repeat, strict=True):
        for field in ("model", "sha256", "seed", "repeats", "warmups", "blocks", "threads", "numpy", "python"):
            if prior[field] != current[field]:
                raise ValueError(f"Changed run setting {field}")
        if audit(prior) != audit(current):
            raise ValueError("Changed feed hashes")
        if prior["candidates"].keys() != current["candidates"].keys():
            raise ValueError("Different candidate sets")
        for name, old in prior["candidates"].items():
            new = current["candidates"][name]
            if any(old[k] != new[k] for k in (*FIELDS, "policy", "order")):
                raise ValueError(f"Plan or storage mismatch for {name}")
        base = current["candidates"]["baseline"]
        for profile in PROFILES:
            frozen = prior["profiles"][profile]
            tested = current["candidates"][frozen]
            winner = current["profiles"][profile]
            row = dict(model=current["model"], profile=profile, original_choice=frozen,
                       recalibrated_choice=winner, stable_choice=winner == frozen,
                       first_ms=prior["candidates"][frozen]["median_ms"],
                       repeat_ms=tested["median_ms"], repeat_mad_ms=tested["mad_ms"],
                       repeat_baseline_ms=base["median_ms"])
            for field in ("median_ms", "peak_rss_bytes", "peak_activation_bytes", "peak_accounted_bytes"):
                a, b = base[field], tested[field]
                row[field + "_change_pct"] = (100*(b-a)/a if a and b is not None else None)
            rows.append(row)
    return rows


def section(root, models, names):
    old = json.loads((root / "first.json").read_text())
    rows = compare(old, models)
    (root / "repeatability.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    with (root / "repeatability.csv").open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    count = sum(len(r["candidates"]) for r in models)
    stable = sum(r["stable_choice"] for r in rows)
    lines = [
        "## Repeat validation of the original choices", "",
        f"All {count} model and policy pairs reproduced the same schedules, input hashes, "
        "activation peaks, unique buffer peaks and explicit workspace counts. "
        f"Recalibration chose the same policy for {stable} of {len(rows)} profile decisions. "
        "Timing differences can change the winner even when tensor sizes are identical.", "",
        "The table below holds the [first run](FIRST_BENCHMARKS.md) choices fixed. "
        "Each change compares a previously selected policy with baseline in the **repeat run**. "
        "Negative latency means faster. Negative RSS means a smaller process peak. "
        "These are fresh timing observations on the same seeded inputs, not a new accuracy dataset.", "",
        "| Model | Profile | First choice | New choice | Latency change | RSS change |",
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for r in rows:
        label = names[r["model"].split("_Opset")[0]]
        lines.append(f"| {label} | {r['profile']} | {r['original_choice']} | "
                     f"{r['recalibrated_choice']} | {r['median_ms_change_pct']:+.1f}% | "
                     f"{r['peak_rss_bytes_change_pct']:+.4f}% |")
    lines.extend(["", "[Frozen-profile CSV](benchmarks/repeatability.csv) · "
                  "[Frozen-profile JSON](benchmarks/repeatability.json) · "
                  "[First run CSV](benchmarks/first.csv) · [First run JSON](benchmarks/first.json)"])
    return "\n".join(lines)
