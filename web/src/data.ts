export type Model = {
  id: string;
  name: string;
  recorded: boolean;
  available?: boolean;
};
export type Op = {
  id: number;
  name: string;
  op_type: string;
  inputs: string[];
  outputs: string[];
  predecessors: number[];
  successors: number[];
};
export type Graph = {
  operations: Op[];
  edges: { source: number; target: number; tensors: string[] }[];
  tensors: Record<string, { nbytes: number; shape: number[]; dtype: string }>;
};
export type Event = {
  operation_id: number | null;
  operator?: string;
  released: string[];
  transferred?: string;
  tiles: number;
  activation_bytes: number;
  accounted_bytes: number;
};
export type Row = {
  peak_activation_bytes: number;
  peak_unique_bytes: number;
  peak_workspace_bytes: number;
  peak_accounted_bytes: number;
  peak_total_bytes: number;
  peak_rss_bytes: number | null;
  median_ms: number;
  mad_ms: number;
  passed: boolean;
};
export type Run = Row & {
  trace: Event[];
  order: number[];
  checks: Record<
    string,
    { passed: boolean; max_absolute_error: number; atol: number; rtol: number }
  >;
};
export type Report = {
  graph: Graph;
  size: number;
  source?: string;
  verified?: boolean;
  plan?: {
    candidate: string;
    profile: string;
    budget_bytes: number;
    policy: { stream: boolean };
  };
  runs?: { original: Run; optimized: Run };
  seed: number;
  planning_ms: number;
  coordinator_peak_rss_bytes?: number | null;
  calibration_ms?: number;
  candidates?: Record<string, { passed: boolean }>;
  repeats: number;
  blocks: number;
};
export const profiles = ["performance-first", "balanced", "memory-first"];
export const label = (p: string) =>
  p
    .split("-")
    .map((s) => s[0].toUpperCase() + s.slice(1))
    .join(" ");
export const bytes = (n: number | null) =>
  n == null
    ? "Unavailable"
    : n < 1024
      ? n + " B"
      : n < 1048576
        ? (n / 1024).toFixed(2) + " KiB"
        : (n / 1048576).toFixed(2) + " MiB";
export const ms = (n: number) => n.toFixed(n < 1 ? 3 : 2) + " ms";
export const pct = (a: number, b: number) => (a ? ((a - b) * 100) / a : 0);
export async function api(url: string, method = "GET", body?: File | object) {
  const res = await fetch("/api/" + url, {
    method,
    headers: {
      "X-MicroFit": "1",
      "Content-Type":
        body instanceof File ? "application/octet-stream" : "application/json",
    },
    body: body instanceof File ? body : JSON.stringify(body),
  });
  if (!res.headers.get("content-type")?.includes("application/json"))
    throw Error(
      "Unexpected server response (HTTP " +
        res.status +
        "). Check the preview session or reopen the local dashboard.",
    );
  const data = await res.json();
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : "Invalid request. Check model and budget.",
    );
  return data;
}
export function save(data: unknown, name: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
  );
  link.download = "microfit-" + name + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
