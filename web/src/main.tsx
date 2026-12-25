import { memo, useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  PanelsTopLeft,
  FlaskConical,
  Moon,
  Sun,
  SlidersHorizontal,
  Box,
  Upload,
  CheckCircle2,
  Zap,
  Scale,
  MemoryStick,
  Play,
  History,
  Download,
  ChevronDown,
  ArrowRight,
  Clock3,
  Layers,
  ShieldCheck,
  ArrowDownRight,
  ArrowUpRight,
  Cpu,
  LoaderCircle,
  FileJson,
  Workflow,
} from "lucide-react";
import {
  Model,
  api,
  Report,
  profiles,
  label,
  save,
  bytes,
  ms,
  pct,
  Row,
} from "./data";
import { Trace } from "./Trace";
import "./style.css";

function Delta({ value }: { value: number }) {
  const I = value > 0 ? ArrowDownRight : value < 0 ? ArrowUpRight : ArrowRight;
  return (
    <span className={"badge " + (value > 0 ? "good" : value < 0 ? "warn" : "")}>
      <I />
      {Math.abs(value).toFixed(2)}%
    </span>
  );
}
const Results = memo(function Results({
  data,
  budget,
}: {
  data: Report;
  budget: number;
}) {
  const { original: a, optimized: b } = data.runs!,
    p = data.plan!;
  const cards = [
    [
      "Peak activation",
      Layers,
      a.peak_activation_bytes,
      b.peak_activation_bytes,
      bytes,
    ],
    [
      "Accounted peak",
      MemoryStick,
      a.peak_accounted_bytes,
      b.peak_accounted_bytes,
      bytes,
    ],
    ["Inference latency", Clock3, a.median_ms, b.median_ms, ms],
  ] as const;
  const checks = Object.values(b.checks);
  const failed = Object.entries(data.candidates ?? {})
    .filter(([, r]) => !r.passed)
    .map(([k]) => k);
  return (
    <>
      <div className="metrics">
        {cards.map(([name, Icon, x, y, fmt]) => (
          <section key={name}>
            <h3>
              <Icon />
              {name}
            </h3>
            <div className="flex items-center gap-2 flex-wrap">
              <strong>{fmt(y)}</strong>
              <Delta value={pct(x, y)} />
            </div>
            <p>
              Original <b>{fmt(x)}</b>
            </p>
          </section>
        ))}
      </div>
      <Trace data={data} budget={budget} />
      <section>
        <h2>
          <Cpu />
          Optimisation breakdown
        </h2>
        <p className="my-3">
          {label(p.profile)} · {label(p.candidate)} · {ms(data.planning_ms)}{" "}
          schedule search · {bytes(p.budget_bytes)} run budget
        </p>
        {data.source === "live" && (
          <p className="cost">
            One-time calibration{" "}
            {data.calibration_ms != null
              ? ms(data.calibration_ms)
              : "unavailable"}{" "}
            · Coordinator peak RSS through calibration{" "}
            {bytes(data.coordinator_peak_rss_bytes ?? null)}. Excludes child
            workers. Inference measurements appear separately below.
          </p>
        )}
        {failed.length > 0 && (
          <p className="error">
            Excluded unsuccessful policies · {failed.join(", ")}
          </p>
        )}
        <div className="breakdown">
          <div>
            <b>Scheduling</b>
            {b.order.filter((v, i) => v !== a.order[i]).length} operations moved
            within dependency limits
          </div>
          <div>
            <b>Buffer reuse</b>
            {b.trace.filter((t) => t.transferred).length} last-use buffers
            transferred
          </div>
          <div>
            <b>Tiling</b>
            {b.trace.filter((t) => t.tiles > 0).length} operations processed in
            row chunks
          </div>
          <div>
            <b>Streaming</b>
            {p.policy.stream ? "Enabled" : "No operators streamed together"}
          </div>
        </div>
        <p>
          Changes reflect the combined plan.{" "}
          {p.candidate === "baseline" ? "The original plan was retained." : ""}{" "}
          {b.median_ms > a.median_ms
            ? "The selected plan took " +
              ms(b.median_ms - a.median_ms) +
              " longer per inference at the median."
            : "Median inference time did not increase."}{" "}
          Timings use {data.blocks * data.repeats} measured passes per policy.
        </p>
        <div className="overflow-auto">
          <table>
            <thead>
              <tr>
                <th>Peak measurement</th>
                <th>Original</th>
                <th>Optimised</th>
              </tr>
            </thead>
            <tbody>
              {(
                [
                  ["Named tensor payload", "peak_total_bytes"],
                  ["Unique buffers", "peak_unique_bytes"],
                  ["Explicit workspace", "peak_workspace_bytes"],
                  ["Accounted storage", "peak_accounted_bytes"],
                  ["Inference worker RSS", "peak_rss_bytes"],
                ] as const
              ).map(([t, k]) => (
                <tr key={t}>
                  <td>{t}</td>
                  <td>{bytes(a[k])}</td>
                  <td>{bytes(b[k])}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>
          Accounted storage includes weights, unique buffers and explicit
          scratch at the same step. RSS includes loading, libraries and
          allocator effects. Neither establishes embedded SRAM requirements.
        </p>
      </section>
      <section>
        <h2>
          <ShieldCheck />
          Numerical verification
        </h2>
        <p className="mt-3">
          {data.verified
            ? "Both schedules passed ONNX Runtime comparison"
            : "Unverified"}{" "}
          · Seed {data.seed}
        </p>
        {checks.map((c, i) => (
          <p key={i}>
            Output {i + 1} · Optimised maximum absolute error{" "}
            {c.max_absolute_error.toExponential(3)} · atol {c.atol} · rtol{" "}
            {c.rtol}
          </p>
        ))}
      </section>
    </>
  );
});
type Benchmark = {
  model: string;
  profiles: Record<string, string>;
  candidates: Record<string, Row>;
};
function Lab({ models }: { models: Model[] }) {
  const [rows, setRows] = useState<Benchmark[]>(),
    [profile, setProfile] = useState(profiles[2]),
    [err, setError] = useState("");
  useEffect(() => {
    api("benchmarks/json")
      .then(setRows)
      .catch((e) => setError(e.message));
  }, []);
  return (
    <>
      <div className="heading row wrap">
        <h1>Benchmark lab</h1>
        <div className="flex gap-2">
          {["json", "csv"].map((f) => (
            <a className="button" key={f} href={"/api/benchmarks/" + f}>
              <Download />
              {f.toUpperCase()}
            </a>
          ))}
        </div>
      </div>
      <section>
        <div className="row wrap">
          <h2>
            <History />
            Historical CPU measurements
          </h2>
          <div className="tabs">
            {profiles.map((p) => (
              <button
                key={p}
                className={profile === p ? "on" : ""}
                onClick={() => setProfile(p)}
              >
                {label(p)}
              </button>
            ))}
          </div>
        </div>
        <p className="mt-4">
          Phase 8.3 · Median latency after warm-up. Savings compare tracked
          activations with the original schedule. Process RSS includes loading.
        </p>
        {err ? (
          <p className="error" role="alert">
            {err}
          </p>
        ) : !rows ? (
          <p role="status">Loading measured results…</p>
        ) : (
          !rows.length && <p>No historical benchmarks available.</p>
        )}
        <div className="overflow-auto">
          <table>
            <thead>
              <tr>
                {[
                  "Model",
                  "Plan",
                  "Original activation",
                  "Plan activation",
                  "Reduction",
                  "Latency",
                  "Process RSS",
                  "ONNX Runtime",
                ].map((h) => (
                  <th key={h}>{h}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows?.map((d) => {
                const key = d.profiles[profile],
                  r = d.candidates[key],
                  base = d.candidates.baseline;
                return (
                  <tr key={d.model}>
                    <td>
                      <b>
                        {models.find((m) => m.id + ".onnx" === d.model)?.name ||
                          d.model}
                      </b>
                    </td>
                    <td>{label(key)}</td>
                    <td>{bytes(base.peak_activation_bytes)}</td>
                    <td>{bytes(r.peak_activation_bytes)}</td>
                    <td>
                      <Delta
                        value={pct(
                          base.peak_activation_bytes,
                          r.peak_activation_bytes,
                        )}
                      />
                    </td>
                    <td>{ms(r.median_ms)}</td>
                    <td>{bytes(r.peak_rss_bytes)}</td>
                    <td>{r.passed ? "Passed" : "Failed"}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </>
  );
}

function Guide({
  data,
  model,
  busy,
  job,
  error,
  profile,
  budget,
}: {
  data?: Report;
  model?: Model;
  busy: boolean;
  job?: Job;
  error: string;
  profile: string;
  budget: number;
}) {
  const runs = data?.runs;
  const verified = data?.source === "live" && data.verified && runs;
  const stale =
    data?.plan &&
    (profile !== data.plan.profile || budget !== data.plan.budget_bytes);
  const stage = busy ? 1 : verified ? 2 : 0;
  return (
    <section className="guide">
      <div>
        <div className="stages">
          {["Inspect", "Run", "Compare"].map((t, i) => (
            <span key={t} aria-current={i === stage ? "step" : undefined}>
              {i + 1} · {t}
            </span>
          ))}
        </div>
        <h2>
          {model?.name} ·{" "}
          {busy
            ? job?.message || "Starting worker"
            : error
              ? "Run interrupted"
              : verified
                ? "ONNX Runtime verified"
                : "Can this model fit?"}
        </h2>
        <p>
          {busy
            ? "Running locally on the CPU. Wait for completed measurements."
            : error
              ? error
              : verified
                ? (stale
                    ? "Settings changed. Run again to update the report. "
                    : "") +
                  (verified.original.peak_activation_bytes ===
                  verified.optimized.peak_activation_bytes
                    ? "No activation savings. "
                    : bytes(
                        verified.original.peak_activation_bytes -
                          verified.optimized.peak_activation_bytes,
                      ) + " less live activation storage. ") +
                  (verified.optimized.peak_accounted_bytes <=
                  data.plan!.budget_bytes
                    ? "Within"
                    : "Over") +
                  " the run’s estimated budget. Compare latency and process RSS below. Hardware fit remains unverified."
                : "Inspect the original graph, set a budget and profile, then run optimisation. This walkthrough uses locally installed weights and fresh CPU measurements."}
        </p>
      </div>
      {verified && !busy && !error ? (
        <button className="button" onClick={() => save(data, "report")}>
          <Download />
          Download report
        </button>
      ) : (
        data &&
        !busy && (
          <button
            className="button"
            onClick={() =>
              document
                .querySelector(".diagram")
                ?.scrollIntoView({ block: "center" })
            }
          >
            <Workflow />
            Inspect graph
          </button>
        )
      )}
    </section>
  );
}

type Job = {
  id: string;
  status: string;
  message: string;
  progress: number;
  model: string;
};
function App() {
  const [simulation, showSimulation] = useState<{
    peak_total_bytes: number;
    peak_activation_bytes: number;
    budget_bytes: number;
    violations: unknown[];
  }>();
  const [demo, setDemo] = useState(location.hash === "#demo");
  const [limit, setLimit] = useState(100 * 1024 ** 2);
  const lock = useRef(false);
  const [ready, setReady] = useState(false);
  const [dark, setDark] = useState(localStorage.theme === "dark"),
    [lab, setLab] = useState(false),
    [models, setModels] = useState<Model[]>([]),
    [model, setModel] = useState<Model>(),
    [data, setData] = useState<Report>(),
    [profile, setProfile] = useState(profiles[2]),
    [amount, setAmount] = useState("10"),
    [unit, setUnit] = useState(1048576),
    [busy, setBusy] = useState(false),
    [job, setJob] = useState<Job>(),
    [err, setError] = useState(""),
    [menu, setMenu] = useState(false);
  const file = useRef<HTMLInputElement>(null),
    budget = Math.round(+amount * unit),
    valid = budget >= 1 && budget <= 2 ** 40;
  async function process(
    m: Model,
    upload?: File,
    action: "open" | "optimize" | "simulate" = "open",
    inspectLive = demo,
  ) {
    if (lock.current) return;
    lock.current = true;
    setBusy(true);
    setError("");
    setJob(undefined);
    setMenu(false);
    if (action === "open") {
      setModel(m);
      setData(undefined);
      showSimulation(undefined);
    }
    try {
      if (m.recorded && !inspectLive && action === "open") {
        setData(await api("replays/" + m.id));
        return;
      }
      let j: Job = upload
        ? await api("upload", "POST", upload)
        : await api("jobs", "POST", {
            model: m.id,
            profile,
            budget: valid ? budget : 10485760,
            action: action === "open" ? "inspect" : action,
          });
      if (upload) setModel({ ...m, id: j.model });
      const path = "jobs/" + j.id;
      while (["running", "queued"].includes(j.status)) {
        const current = j;
        setJob((prev) =>
          prev?.progress === current.progress &&
          prev.message === current.message &&
          prev.status === current.status
            ? prev
            : current,
        );
        await new Promise((r) => setTimeout(r, 350));
        j = await api(path);
      }
      if (j.status !== "done") throw Error(j.message);
      const outcome = await api(path + "/result");
      if (action === "simulate") showSimulation(outcome);
      else setData(outcome);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      lock.current = false;
      setBusy(false);
      setJob(undefined);
    }
  }
  useEffect(() => {
    Promise.all([api("models"), api("health")])
      .then(([list, health]: [Model[], { upload_limit: number }]) => {
        setModels(list);
        setLimit(health.upload_limit);
        const initial = demo
          ? list.find((m) => m.recorded && m.available !== false)
          : list[0];
        if (initial) process(initial);
        else
          setError(
            demo
              ? "No local pretrained model found. Prepare the demo files or use Workspace for recorded results."
              : "No models available. Upload a supported ONNX file.",
          );
      })
      .catch((e) => setError(e.message))
      .finally(() => setReady(true));
  }, []);
  function navigate(index: number) {
    setLab(index === 1);
    if (index === 1) return;
    if ((index === 2) === demo) return;
    const guided = index === 2;
    setDemo(guided);
    history.replaceState(null, "", guided ? "#demo" : location.pathname);
    const next = guided
      ? models.find((m) => m.recorded && m.available !== false)
      : models[0];
    if (next) process(next, undefined, "open", guided);
    else {
      setData(undefined);
      setError("No local model available. See deployment instructions.");
    }
  }
  function load(f?: File) {
    if (!f || busy) return;
    if (!/\.onnx$/i.test(f.name) || !f.size || f.size > limit) {
      setError("Choose a non-empty ONNX file up to " + bytes(limit) + ".");
      return;
    }
    process({ id: "upload", name: f.name, recorded: false }, f);
  }
  const peak = data?.runs?.optimized.peak_accounted_bytes;
  return (
    <div className={dark ? "app dark" : "app"} onClick={() => setMenu(false)}>
      <header>
        <div className="shell flex items-center">
          <div className="brand">
            <svg width="36" height="36" viewBox="0 0 36 36">
              <path
                fill="currentColor"
                d="M1 28V8l6-3 11 11L29 5l6 3v20l-6 3V14L18 25 7 14v17Z"
              />
              <path fill="#78adff" d="M12 24l6 6 6-6v6l-6 6-6-6Z" />
            </svg>
            Micro<span>Fit</span>
          </div>
          <nav>
            {["Workspace", "Benchmark lab", "Live demo"].map((t, i) => (
              <button
                key={t}
                className={(lab ? 1 : demo ? 2 : 0) === i ? "active" : ""}
                disabled={!ready || (busy && i !== 1 && demo !== (i === 2))}
                onClick={() => navigate(i)}
              >
                {i === 2 ? <Play /> : i ? <FlaskConical /> : <PanelsTopLeft />}
                {t}
              </button>
            ))}
          </nav>
          <div className={"status" + (models.length ? "" : " disconnected")}>
            {!ready
              ? "Connecting"
              : models.length
                ? "Engine connected"
                : "Catalogue unavailable"}
          </div>
          <button
            className="theme"
            aria-label="Change theme"
            onClick={() => {
              setDark(!dark);
              localStorage.theme = dark ? "light" : "dark";
            }}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
        </div>
      </header>
      <main className="shell">
        {lab ? (
          <Lab models={models} />
        ) : (
          <>
            <div className="row heading wrap">
              <div className="flex items-center gap-3 flex-wrap">
                <h1>
                  {demo ? "Live demonstration" : "Optimisation workspace"}
                </h1>
                {data?.runs && (
                  <span className="badge">
                    <History />
                    {data.source === "recorded"
                      ? "Recorded run"
                      : "Live result"}{" "}
                    · {label(data.plan!.profile)}
                  </span>
                )}
              </div>
              <div className="relative">
                <button
                  disabled={!data}
                  className="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    setMenu(!menu);
                  }}
                >
                  <Download />
                  Export
                  <ChevronDown />
                </button>
                {menu && (
                  <section className="menu">
                    <button onClick={() => save(data, "report")}>
                      <FileJson />
                      Full report
                    </button>
                    {data?.plan && (
                      <button onClick={() => save(data.plan, "plan")}>
                        <Workflow />
                        Execution plan
                      </button>
                    )}
                    <button onClick={() => save(data?.graph, "graph")}>
                      <Box />
                      Graph JSON
                    </button>
                  </section>
                )}
              </div>
            </div>
            {demo && (
              <Guide
                model={model}
                data={data}
                busy={busy}
                job={job}
                error={err}
                profile={profile}
                budget={budget}
              />
            )}
            <div className="layout">
              <aside>
                <section>
                  <h2>
                    <SlidersHorizontal />
                    Run configuration
                  </h2>
                  <fieldset disabled={busy || !ready}>
                    <label htmlFor="model">Model</label>
                    <div className="field">
                      <Box />
                      <select
                        id="model"
                        value={model?.id || ""}
                        onChange={(e) =>
                          process(models.find((m) => m.id === e.target.value)!)
                        }
                      >
                        {model && !models.some((m) => m.id === model.id) && (
                          <option value={model.id}>{model.name}</option>
                        )}
                        {models
                          .filter(
                            (m) =>
                              !demo || (m.recorded && m.available !== false),
                          )
                          .map((m) => (
                            <option key={m.id} value={m.id}>
                              {m.name}
                              {m.available === false ? " · replay only" : ""}
                            </option>
                          ))}
                      </select>
                      <ChevronDown />
                    </div>
                    {!demo && (
                      <>
                        {" "}
                        <input
                          type="file"
                          accept=".onnx"
                          ref={file}
                          hidden
                          onChange={(e) => {
                            load(e.target.files?.[0]);
                            e.target.value = "";
                          }}
                        />
                        <button
                          className="upload"
                          onClick={() => file.current?.click()}
                          onDragOver={(e) => e.preventDefault()}
                          onDrop={(e) => {
                            e.preventDefault();
                            load(e.dataTransfer.files[0]);
                          }}
                        >
                          <Upload />
                          Upload ONNX model
                        </button>
                      </>
                    )}
                    {model?.available === false && (
                      <p>
                        Only the recorded trace is available. Prepare the local
                        weights to run this model.
                      </p>
                    )}
                    {data && (
                      <>
                        <div className="stats">
                          {[
                            [bytes(data.size), "File size"],
                            [data.graph.operations.length, "Operators"],
                            [Object.keys(data.graph.tensors).length, "Tensors"],
                          ].map(([v, k]) => (
                            <div key={k}>
                              <b>{v}</b>
                              {k}
                            </div>
                          ))}
                        </div>
                        <div className="compat">
                          <CheckCircle2 />{" "}
                          {data.runs
                            ? "Compatible"
                            : "Static inspection passed"}
                        </div>
                      </>
                    )}
                    <hr />
                    <label>Optimisation profile</label>
                    {profiles.map((p, i) => {
                      const Icon = [Zap, Scale, MemoryStick][i];
                      return (
                        <button
                          aria-pressed={profile === p}
                          key={p}
                          className={
                            "choice " + (profile === p ? "selected" : "")
                          }
                          onClick={() => setProfile(p)}
                        >
                          <Icon />
                          <div>
                            {label(p)}
                            <small>
                              {
                                [
                                  "Prioritise inference speed",
                                  "Weigh speed and memory equally",
                                  "Minimise peak storage",
                                ][i]
                              }
                            </small>
                          </div>
                          <i />
                        </button>
                      );
                    })}
                    <label htmlFor="amount">Memory budget</label>
                    <div className="field budget">
                      <input
                        id="amount"
                        value={amount}
                        type="number"
                        min="0"
                        step="any"
                        onChange={(e) => setAmount(e.target.value)}
                      />
                      <select
                        aria-label="Units"
                        value={unit}
                        onChange={(e) => setUnit(+e.target.value)}
                      >
                        <option value={1048576}>MiB</option>
                        <option value={1024}>KiB</option>
                        <option value={1}>B</option>
                      </select>
                    </div>
                    <small
                      className={
                        valid && peak != null && peak <= budget ? "fits" : ""
                      }
                    >
                      {!valid
                        ? "Enter 1 byte to 1 TiB"
                        : peak != null
                          ? (peak <= budget ? "Within" : "Exceeds") +
                            " estimated budget · " +
                            bytes(peak)
                          : "Estimate includes weights and scratch"}
                    </small>
                  </fieldset>
                  {err && (
                    <p className="error" role="alert">
                      {err}
                    </p>
                  )}
                  {busy ? (
                    <div className="loading" role="status">
                      <LoaderCircle className="animate-spin" />
                      {job?.message || "Loading model…"}
                      {job && (
                        <>
                          <progress value={job.progress} max="100" />
                          <button
                            onClick={() =>
                              api("jobs/" + job.id, "DELETE").catch((e) =>
                                setError(e.message),
                              )
                            }
                          >
                            Cancel
                          </button>
                        </>
                      )}
                    </div>
                  ) : (
                    <button
                      className="primary"
                      disabled={!valid || !data || model?.available === false}
                      onClick={() => process(model!, undefined, "optimize")}
                    >
                      <Play />
                      Run optimisation
                    </button>
                  )}
                  {data && (
                    <>
                      <button
                        disabled={busy || !valid || model?.available === false}
                        className="simulate"
                        onClick={() => process(model!, undefined, "simulate")}
                      >
                        <Workflow />
                        Simulate original order
                      </button>
                      {simulation && (
                        <div className="simulation">
                          <b>Theoretical tensor peaks</b>
                          <p>
                            Activation {bytes(simulation.peak_activation_bytes)}{" "}
                            · Total {bytes(simulation.peak_total_bytes)}
                          </p>
                          <p>
                            {simulation.violations.length} steps over{" "}
                            {bytes(simulation.budget_bytes)}. Excludes workspace
                            and reuse.
                          </p>
                          <button
                            onClick={() => save(simulation, "simulation")}
                          >
                            <Download />
                            Simulation JSON
                          </button>
                        </div>
                      )}
                    </>
                  )}
                </section>
              </aside>
              <div
                className="results"
                key={
                  model?.id + (data?.source || "") + (data?.planning_ms || 0)
                }
              >
                {data?.runs ? (
                  <>
                    {busy && (
                      <p role="status">
                        Showing the previous completed run while the worker is
                        active.
                      </p>
                    )}
                    <Results data={data} budget={valid ? budget : 0} />
                  </>
                ) : data ? (
                  <>
                    <section>
                      <h2>
                        <Box />
                        {model?.name}
                      </h2>
                      <p className="mt-2">
                        Inspect the graph below. Run optimisation to measure
                        memory and verify outputs.
                      </p>
                    </section>
                    <Trace data={data} budget={budget} />
                  </>
                ) : (
                  <section role="status">
                    {err || "Reading model metadata…"}
                    {err && !busy && (
                      <button
                        className="button mt-4"
                        onClick={() =>
                          model && models.includes(model)
                            ? process(model)
                            : location.reload()
                        }
                      >
                        Retry
                      </button>
                    )}
                  </section>
                )}
              </div>
            </div>
          </>
        )}
      </main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
