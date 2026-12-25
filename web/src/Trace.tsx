import { memo, useCallback, useState, useEffect, useRef, useMemo } from "react";
import {
  Activity,
  Network,
  Play,
  Pause,
  SkipBack,
  SkipForward,
  Plus,
  Minus,
  Focus,
} from "lucide-react";
import { bytes, Graph, Op, Report, Run } from "./data";

function Chart({
  a,
  b,
  budget,
  step,
  seek,
}: {
  a: Run;
  b: Run;
  budget: number;
  step: number;
  seek: (n: number) => void;
}) {
  const [total, set] = useState(false),
    [hover, setHover] = useState<number>();
  const key = total ? "accounted_bytes" : "activation_bytes";
  const [x, y] = useMemo(
    () => [a, b].map((r) => r.trace.map((e) => e[key])),
    [a, b, key],
  );
  const max = Math.max(...x, ...y, 1),
    cap = Math.max(max, total ? Math.min(max * 1.4, budget) : 0) * 1.1;
  const n = x.length - 1,
    X = (i: number) => (1000 * i) / n,
    Y = (v: number) => 220 - (220 * v) / cap;
  const paths = useMemo(
    () =>
      [x, y].map((v) =>
        v.map((p, i) => (i ? "L" : "M") + X(i) + " " + Y(p)).join(" "),
      ),
    [x, y, cap],
  );
  const point = hover ?? step;
  const unit = max >= 1048576 ? 1048576 : max >= 1024 ? 1024 : 1;
  return (
    <>
      <div className="row wrap">
        <h2>
          <Activity />
          Memory timeline
        </h2>
        <div className="tabs">
          {["Activation", "Accounted"].map((t, i) => (
            <button
              key={t}
              className={total === !!i ? "on" : ""}
              onClick={() => set(!!i)}
            >
              {t}
            </button>
          ))}
        </div>
      </div>
      <div className="legend">
        <span>Original</span>
        <span>Optimised</span>
        {a.passed && b.passed && <b className="verified">✓ ONNX verified</b>}
        {total && (
          <small>
            Budget {bytes(budget)}
            {budget > cap ? " ↑ above scale" : ""}
          </small>
        )}
      </div>
      <div
        className="plot"
        onPointerMove={(e) => {
          const r = e.currentTarget.getBoundingClientRect();
          setHover(
            Math.max(
              0,
              Math.min(n, Math.round((n * (e.clientX - r.left)) / r.width)),
            ),
          );
        }}
        onPointerLeave={() => setHover(undefined)}
        onClick={() => seek(point)}
      >
        {[0, 1, 2, 3, 4].map((i) => (
          <div className="gridline" key={i} style={{ bottom: i * 25 + "%" }}>
            <small>
              {+((i * cap) / (4 * unit)).toFixed(unit === 1 ? 0 : 1)}
              {i === 4
                ? unit === 1
                  ? " B"
                  : unit === 1024
                    ? " KiB"
                    : " MiB"
                : ""}
            </small>
          </div>
        ))}
        {Array.from({ length: Math.min(6, n) + 1 }, (_, i) =>
          Math.round((n * i) / Math.min(6, n)),
        ).map((i) => (
          <small key={i} style={{ left: X(i) / 10 + "%" }}>
            {i}
          </small>
        ))}
        <svg
          viewBox="0 0 1000 220"
          preserveAspectRatio="none"
          width="100%"
          height="100%"
        >
          {paths.map((d, k) => {
            const color = k ? "var(--blue)" : "var(--orange)";
            return (
              <g key={k}>
                <defs>
                  <linearGradient id={"fill" + k} x2="0" y2="1">
                    <stop stopColor={color} stopOpacity=".19" />
                    <stop offset="1" stopColor={color} stopOpacity=".01" />
                  </linearGradient>
                </defs>
                <path d={d + "L1000 220H0Z"} fill={"url(#fill" + k + ")"} />
                <path
                  d={d}
                  fill="none"
                  stroke={color}
                  strokeWidth="2.3"
                  strokeLinejoin="round"
                  vectorEffect="non-scaling-stroke"
                />
              </g>
            );
          })}
          {total && budget <= cap && (
            <path
              d={"M0 " + Y(budget) + "h1000"}
              stroke="var(--ink)"
              strokeDasharray="6 5"
            />
          )}
        </svg>
        {[x, y].map((v, i) => {
          const p = v.indexOf(Math.max(...v));
          return (
            <button
              key={i}
              className="dot"
              title={"Peak " + bytes(v[p]) + " · Step " + p}
              style={{
                background: i ? "var(--blue)" : "var(--orange)",
                left: X(p) / 10 + "%",
                top: Y(v[p]) / 2.2 + "%",
              }}
              onClick={(e) => {
                e.stopPropagation();
                seek(p);
              }}
            />
          );
        })}
        <div className="cursor" style={{ left: X(point) / 10 + "%" }}>
          {hover != null && (
            <div style={point > n / 2 ? { right: 8 } : { left: 8 }}>
              Step {point}
              <br />
              Original {bytes(x[point])}
              <br />
              Optimised {bytes(y[point])}
            </div>
          )}
        </div>
      </div>
    </>
  );
}

// Keep stable geometry and callbacks so playback only repaints changed nodes and incident edges.
const Connection = memo(function Connection({
  edge,
  map,
  active,
}: {
  edge: Graph["edges"][number];
  map: Record<number, [number, number]>;
  active: boolean;
}) {
  const { source: s, target: t, tensors } = edge;
  const [x, y] = map[s],
    [u, v] = map[t];
  return (
    <path
      markerEnd="url(#arrow)"

      d={
        "M" +
        (x + 58) +
        " " +
        y +
        " C" +
        (x + 85) +
        " " +
        y +
        " " +
        (u - 85) +
        " " +
        v +
        " " +
        (u - 58) +
        " " +
        v
      }
      stroke={active ? "var(--blue)" : "var(--line)"}
      strokeWidth="2"
      fill="none"
    >
      <title>{tensors.join(", ")}</title>
    </path>
  );
});
const GraphNode = memo(function GraphNode({
  o,
  point,
  i,
  active,
  past,
  select,
}: {
  o: Op;
  point: [number, number];
  i: number;
  active: boolean;
  past: boolean;
  select: (n: number) => void;
}) {
  const [x, y] = point;
  return (
    <g
      tabIndex={0}
      role="button"
      onKeyDown={(e) => e.key === "Enter" && select(i)}
      onClick={() => select(i)}
      transform={"translate(" + x + "," + y + ")"}
      style={{ cursor: "pointer" }}
    >
      <rect
        x="-58"
        y="-29"
        width="116"
        height="58"
        rx="9"
        fill={active ? "var(--blue)" : past ? "var(--tint)" : "var(--panel)"}
        stroke={active || past ? "var(--blue)" : "var(--line)"}
      />
      <text
        textAnchor="middle"
        fill={active ? "white" : "var(--ink)"}
        y="-4"
        fontSize="12"
        fontWeight="600"
      >
        {o.op_type}
      </text>
      <text
        y="15"
        textAnchor="middle"
        fontSize="11"
        fill={active ? "white" : "var(--muted)"}
      >
        Step {i}
      </text>
      <title>{o.name}</title>
    </g>
  );
});

const Diagram = memo(function Diagram({
  graph,
  run,
  step,
  select,
}: {
  graph: Graph;
  run?: Run;
  step: number;
  select: (n: number) => void;
}) {
  const [zoom, setZoom] = useState(1),
    box = useRef<HTMLDivElement>(null),
    drag = useRef<number[]>([]);
  const order = useMemo(
    () => run?.order ?? graph.operations.map((o) => o.id),
    [run, graph],
  );
  const pos = useMemo(() => {
    const levels: number[] = [],
      counts: number[] = [],
      map: Record<number, [number, number]> = {};
    for (const op of graph.operations) {
      const l = 1 + Math.max(-1, ...op.predecessors.map((i) => levels[i]));
      levels[op.id] = l;
      counts[l] = (counts[l] || 0) + 1;
    }
    const h = Math.max(210, Math.max(0, ...counts) * 86),
      used: number[] = [];
    for (const id of order) {
      const l = levels[id],
        k = used[l] || 0;
      used[l] = k + 1;
      map[id] = [86 + l * 167, h / 2 + (k - (counts[l] - 1) / 2) * 86];
    }
    const steps: number[] = [];
    order.forEach((id, i) => (steps[id] = i + 1));
    return { map, steps, h, w: counts.length * 167 + 6 };
  }, [graph, order]);
  const event = run?.trace[step],
    id = run ? event?.operation_id : order[step - 1],
    op = id != null ? graph.operations[id] : undefined;
  useEffect(() => {
    if (box.current && id != null) {
      const el = box.current,
        [x, y] = pos.map[id];
      el.scrollTo(
        x * zoom - el.clientWidth / 2,
        y * zoom - el.clientHeight / 2,
      );
    }
  }, [id, zoom, pos]);
  return (
    <>
      <div
        className="canvas"
        ref={box}
        onPointerDown={(e) => {
          const el = e.currentTarget;
          drag.current = [e.clientX + el.scrollLeft, e.clientY + el.scrollTop];
          if (e.target === el || e.target instanceof SVGSVGElement)
            el.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (e.buttons && drag.current.length)
            e.currentTarget.scrollTo(
              drag.current[0] - e.clientX,
              drag.current[1] - e.clientY,
            );
        }}
        onPointerUp={() => (drag.current = [])}
      >
        <svg
          width={pos.w * zoom}
          height={pos.h * zoom}
          viewBox={"0 0 " + pos.w + " " + pos.h}
        >
          <defs>
            <marker
              id="arrow"
              orient="auto"
              markerWidth="6"
              markerHeight="6"
              refX="6"
              refY="3"
            >
              <path d="M0 0L6 3L0 6Z" fill="var(--muted)" />
            </marker>
          </defs>
          {graph.edges.map((edge) => (
            <Connection
              key={edge.source + "-" + edge.target}
              edge={edge}
              map={pos.map}
              active={id === edge.source || id === edge.target}
            />
          ))}
          {graph.operations.map((o) => (
            <GraphNode
              key={o.id}
              o={o}
              point={pos.map[o.id]}
              i={pos.steps[o.id]}
              active={id === o.id}
              past={pos.steps[o.id] < step}
              select={select}
            />
          ))}
        </svg>
      </div>
      <div className="tools">
        {[Minus, Focus, Plus].map((I, i) => (
          <button
            key={i}
            title={["Zoom out", "Centre node", "Zoom in"][i]}
            onClick={() => {
              setZoom(
                i === 1 ? 1 : Math.max(0.3, Math.min(2, zoom + (i - 1) * 0.2)),
              );
              if (i === 1 && id != null)
                box.current?.scrollTo(
                  pos.map[id][0] * zoom - box.current.clientWidth / 2,
                  pos.map[id][1] * zoom - box.current.clientHeight / 2,
                );
            }}
          >
            <I />
          </button>
        ))}
      </div>
      {op ? (
        <div className="inspect">
          <strong>
            #{op.id} · {op.name || op.op_type}
          </strong>
          {Object.entries({
            Inputs: op.inputs,
            Outputs: op.outputs,
            Released: event?.released,
            Transferred: event?.transferred ? [event.transferred] : [],
          }).map(([k, v]) => (
            <div key={k}>
              <b>{k}</b>
              {v?.filter(Boolean).map((t, i) => (
                <div key={i}>
                  {t} · {graph.tensors[t]?.dtype} [
                  {graph.tensors[t]?.shape?.join(" × ")}] ·{" "}
                  {bytes(graph.tensors[t]?.nbytes)}
                </div>
              ))}
              {!v?.length && " —"}
            </div>
          ))}
        </div>
      ) : (
        <p>
          {step ? "Output handoff" : "Model inputs"} · Select a node to inspect
        </p>
      )}
    </>
  );
});

export const Trace = memo(function Trace({
  data,
  budget,
}: {
  data: Report;
  budget: number;
}) {
  const [step, setStep] = useState(data.graph.operations.length ? 1 : 0),
    [playing, setPlaying] = useState(false),
    [opt, setOptimised] = useState(true);
  const runs = data.runs,
    run = opt ? runs?.optimized : runs?.original,
    n = run ? run.trace.length - 1 : data.graph.operations.length;
  const seek = useCallback((i: number) => {
    setStep(i);
    setPlaying(false);
  }, []);
  useEffect(() => {
    if (!playing) return;
    if (step >= n) {
      setPlaying(false);
      return;
    }
    const timer = setTimeout(() => setStep(step + 1), 480);
    return () => clearTimeout(timer);
  }, [playing, step, n]);
  return (
    <>
      {runs && (
        <section className="timeline">
          <Chart
            a={runs.original}
            b={runs.optimized}
            budget={budget}
            step={step}
            seek={seek}
          />
          <div className="player">
            <button
              aria-label="Previous"
              disabled={!step}
              onClick={() => seek(step - 1)}
            >
              <SkipBack />
            </button>
            <button
              className="round"
              aria-label="Playback"
              onClick={() => {
                if (step === n) setStep(0);
                setPlaying(!playing);
              }}
            >
              {playing ? <Pause /> : <Play />}
            </button>
            <button
              aria-label="Next"
              disabled={step === n}
              onClick={() => seek(step + 1)}
            >
              <SkipForward />
            </button>
            <input
              type="range"
              aria-label="Trace step"
              value={step}
              onChange={(e) => seek(+e.target.value)}
              min={0}
              max={n}
            />
            <code>
              {step} / {n}
            </code>
            <b>{run?.trace[step]?.operator || (step ? "Handoff" : "Inputs")}</b>
          </div>
        </section>
      )}
      <section className="diagram">
        <div className="row wrap">
          <h2>
            <Network />
            Computational graph
          </h2>
          {runs && (
            <div className="tabs">
              {["Original", "Optimised"].map((t, i) => (
                <button
                  key={t}
                  className={opt === !!i ? "on" : ""}
                  onClick={() => setOptimised(!!i)}
                >
                  {t}
                </button>
              ))}
            </div>
          )}
        </div>
        <Diagram graph={data.graph} run={run} step={step} select={seek} />
      </section>
    </>
  );
});
