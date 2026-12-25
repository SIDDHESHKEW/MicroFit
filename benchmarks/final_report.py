"""Regenerate the dashboard tables from completed isolated runs."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
NAMES = {"mobilenetv2_050": "MobileNetV2 0.5", "squeezenet1_0": "SqueezeNet 1.0",
         "squeezenet1_1": "SqueezeNet 1.1", "googlenet": "GoogLeNet", "inception_v3": "Inception v3"}


def table(columns):
    return ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]


def add(out, *values):
    out.append("| " + " | ".join(map(str, values)) + " |")


def main():
    models = json.loads((ROOT / "final.json").read_text())
    csv_rows = list(csv.DictReader((ROOT / "final.csv").read_text().splitlines()))
    assert len(models) == len(NAMES)
    assert len(csv_rows) == sum(len(m["candidates"]) for m in models)
    payload = table(["Model", "Activation B", "Saved", "Unique store B", "Workspace B", "Store + scratch peak B"])
    physical = table(["Model", "Source peaks MiB", "Chosen peaks MiB", "Median RSS saved", "Load set peak¹"])
    profiles = table(["Model", "Performance First", "Balanced", "Memory First"])
    timing = table(["Model", "Source ms ± MAD", "Chosen ms ± MAD", "Latency change", "Load ms", "Search ms", "Calibration s", "Rank ms"])
    ablation = table(["Model", "Pooled ms", "Selective ms", "Tiles per run", "Accounted B"])
    errors, checks, pids = [], 0, []
    saved, latency, rss = [], [], []
    for model in models:
        label = NAMES[model["model"].split("_Opset")[0]]
        choices = model["profiles"]
        runs, rows = model["runs"], model["candidates"]
        key = choices["memory-first"]
        a, b = rows["baseline"], rows[key]
        for candidate, samples in runs.items():
            assert len(samples) == model["blocks"]
            times = []
            for run in samples:
                pids.append(run["pid"])
                assert run["passed"] and run["trace_match"] and run["stable"]
                assert run["input_hashes"] == runs["baseline"][0]["input_hashes"]
                assert len(run["times_ms"]) == model["repeats"]
                assert len(run["checks"]) == model["warmups"]+model["repeats"]
                times.extend(run["times_ms"])
                for trial in run["checks"]:
                    checks += 1
                    for stat in trial.values():
                        assert stat["passed"]
                        errors.append(stat["max_absolute_error"])
            assert median(times) == rows[candidate]["median_ms"]
        def pair(metric):
            return f"{a[metric]:,} → {b[metric]:,}"
        def peaks(k):
            return " / ".join(f"{s['peak_rss_bytes']/2**20:.3f}" for s in runs[k])
        def loads(k):
            return sum(s["peak_rss_bytes"] == s["load_peak_rss_bytes"] for s in runs[k])
        def latency_cell(row):
            return f"{row['median_ms']:.2f} ± {row['mad_ms']:.2f}"
        saved.append(b["peak_activation_bytes_saved_pct"])
        rss.append(b["peak_rss_bytes_saved_pct"])
        latency.append(-b["median_ms_saved_pct"])
        add(profiles, label, *(choices[p] for p in ("performance-first", "balanced", "memory-first")))
        add(payload, label, pair("peak_activation_bytes"), f"{saved[-1]:.2f}%",
            pair("peak_unique_bytes"), pair("peak_workspace_bytes"), pair("peak_accounted_bytes"))
        add(physical, label, peaks("baseline"), peaks(key), f"{rss[-1]:+.4f}%", f"{loads('baseline')} → {loads(key)}")
        add(timing, label, latency_cell(a), latency_cell(b), f"{latency[-1]:+.1f}%",
            f"{a['load_ms']:.1f} → {b['load_ms']:.1f}", f"{model['planning_ms']:.2f}",
            f"{model['calibration_ms']/1000:.1f}", f"{model['selection_ms']:.3f}")
        add(ablation, label, f"{rows['pooled']['median_ms']:.2f}", f"{rows['selective']['median_ms']:.2f}",
            f"{runs['pooled'][0]['tiles']} → {runs['selective'][0]['tiles']}",
            f"{rows['pooled']['peak_accounted_bytes']:,} → {rows['selective']['peak_accounted_bytes']:,}")
    assert len(set(pids)) == len(pids)
    data = {"physical": physical, "payload": payload, "timing": timing,
            "profiles": profiles, "ablation": ablation}
    text = (ROOT / "final_template.md.in").read_text()
    for field, lines in data.items():
        text = text.replace("{{"+field+"}}", "\n".join(lines))
    summary = (f"Memory First reduced tracked activation peaks by **{min(saved):.2f}–{max(saved):.2f}%**. "
               f"Median process peak RSS savings ranged from **{min(rss):+.4f}% to {max(rss):+.4f}%**. "
               f"Median latency changes ranged from **{min(latency):+.1f}% to {max(latency):+.1f}%**.")
    proof = (f"All {checks} warmup and timed executions across {len(pids)} fresh processes passed the "
             f"reference checks. Maximum absolute output error was {max(errors):.7g}.")
    print(summary, proof)
    load_bound = sum(all(w["load_peak_rss_bytes"] == w["peak_rss_bytes"]
                         for k in {"baseline", m["profiles"]["memory-first"]} for w in m["runs"][k])
                     for m in models)
    faster = sum(m["candidates"]["selective"]["median_ms"] < m["candidates"]["pooled"]["median_ms"]
                 for m in models)
    worst = max(range(len(latency)), key=latency.__getitem__)
    insight = (f"Loading had already reached the final process peak for both source and Memory First "
               f"in both rounds on {load_bound} of {len(models)} models. This limits what activation "
               "savings can change in the end-to-end RSS measurement. "
               f"The largest Memory First latency change was on {NAMES[models[worst]['model'].split('_Opset')[0]]} "
               f"({latency[worst]:+.1f}%). Balanced selected {models[worst]['profiles']['balanced']} there.")
    text = text.replace("{{insight}}", insight).replace("{{faster}}", str(faster))
    text = text.replace("{{summary}}", summary).replace("{{proof}}", proof)
    if (ROOT / "first.json").is_file():
        from benchmarks.repeatability import section
        text += "\n" + section(ROOT, models, NAMES) + "\n"
    (ROOT.parent / "FINAL_BENCHMARKS.md").write_text(text)


if __name__ == "__main__":
    main()
