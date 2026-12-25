# MicroFit architecture

The Python library runs locally. FastAPI delegates work to isolated processes. React and TypeScript render verified reports. Scheduling remains inside the library.

## Data flow and module boundaries

Under `src/microfit/`, data moves from graph import to planning, simulation, controlled execution and validation. Keep model data read-only. Pass plain records between modules.

1. **graph** checks the original model with ONNX, runs shape inference on a copy and builds a NetworkX dependency DAG. Use original node indices as IDs because names can be empty or repeated. Retain ordered input and output slots, including omitted optional slots. Index each named tensor by producer, distinct consumers, shape, dtype and role. Keep slot multiplicity separately. Reject missing producers, duplicate definitions, cycles and unsupported semantics. Check source order before using it as baseline.
2. **memory** takes graph metadata and an ordered list of IDs. Return per-step allocations, releases, live bytes and peak using the accounting contract below. No runtime calls.
3. **scheduling** proposes a permutation of all IDs. Check coverage, uniqueness and producer precedence before replay. Store baseline and candidate separately, including rejected candidates and reasons.
4. **execution** consumes a validated plan, model and NumPy feeds. Return named final arrays and observed events. Keep the simulator independent of runtime storage.
5. **validation** checks plan, events, byte accounting and outputs independently. Join results by model digest, input digest and plan ID. Preserve individual verdicts even when one fails.

## Accounting and search

Count logical tensor payload bytes as the product of dimensions times element width. Scalars have one element. Start with feed tensors live, excluding immutable initializers. Reject overridable initializers initially. Treat outputs of executed nodes as activations, including Constant results. Pin graph outputs through return, including any feed also returned. Count each tensor name once regardless of repeated input slots.

At each step add all materialized outputs while inputs remain live, sample the peak, then decrement each distinct consumed tensor's outstanding consumer count once. Release unpinned values at zero, including unused results immediately after production. Drop unused unpinned feeds after the initial sample. Assume fresh output storage without reuse or aliasing. Exclude weights, workspaces, caches, copies internal to kernels and allocator overhead.

Start with Kahn's ready set. For each ready node estimate the larger of peak so far and current live bytes plus its output bytes. Minimize that value, then projected live bytes after releases, then source index. Update only affected dependency and consumer counts. Replay the completed order and keep the baseline on ties or regressions. This heuristic has no optimality guarantee.

## Controlled inference

Use an unchanged whole-model ONNX Runtime CPU session as the numerical reference. A serialized node order cannot guarantee runtime order, even with sequential execution enabled.

The Phase 7 backend dispatches one synchronous NumPy call per validated operation. Original read-only initializer arrays and ordered optional slots pass directly to operators. Split uses the original axis, explicit lengths or num_outputs. Identity and Split materialize independent arrays. The importer preserves node attributes by source ID. All controlled feeds and results require concrete shapes and original dtypes.

The store counts distinct consumers independently from simulation. It samples actual array nbytes with inputs and results coexisting, then releases each expired name. Weights remain resident. Outputs remain pinned through handoff. The caller can still own input and output arrays. Trace rows retain only metadata. The accounting boundary excludes NumPy temporaries, Python references, allocator behavior, native workspaces and physical RAM.

## Independent checks

- **Execution order.** Validate the permutation before dispatch. Record monotonic timestamps around each successful NumPy call. Verify nonoverlap, actual IDs and types against the validated schedule. Tests also intercept dispatch and corrupt recorded events. ONNX Runtime runs only the independent whole-model CPU reference with graph optimizations disabled and both thread counts set to one.
- **Memory.** Hand-check small fixtures and independently reconstruct inclusive producer-to-last-use intervals from graph edges and order. Compare every peak sample with simulator replay. Separately sum observed array nbytes in the live table before release and check released names against expected lifetimes. This measures logical payload. For process memory, run each order in fresh processes with identical session setup and record peak RSS, setup footprint and repeated timings separately. RSS includes unrelated allocations.
- **Numerics.** Feed identical stored inputs to the whole model and both controlled runs. Require identical output names, shapes and dtypes. Compare integers and booleans exactly. For floats predeclare dtype-specific absolute and relative tolerances and check absolute error against atol + rtol × absolute reference. Fail unexpected nonfinite values. Record maximum errors and failing indices per output. Never tune thresholds after seeing results.

Store model and external weight hashes, input generation recipe and hashes, seed, versions, OS, CPU, provider, thread settings, tolerances, plans, traces and verdicts with each experiment. Report baseline minus candidate bytes and percentages only for a positive baseline. Withhold improvement claims if required checks fail.

## Phase 2 interface

See the [importer guide](README.md). ImportedModel separates JSON-compatible graph metadata from a frozen dependency DAG and read-only NumPy weights. Unknown byte counts remain unavailable for static planning.

## Phase 3 graph contract

The importer delegates NetworkX construction to `graph.builder.build_graph`. It indexes all operation outputs before connecting inputs, checks acyclicity and source order, and cross-checks edges with imported dependency and tensor records. The frozen DiGraph stores the Graph record under `dag.graph["metadata"]`. Treat attribute dictionaries as read-only.

Each node carries its Operation record. Each producer-consumer pair shares one edge listing distinct tensor names in consumer slot order. Repeated slots stay in Operation.inputs. Inputs and initializers have no producing operation. Output tensors may still have consumers. Resolve names through Graph.tensors for roles, payload sizes, shapes and types.

Topological sorting chooses the lowest available ID. Order validation checks membership, uniqueness, precedence and coverage in linear time. JSON export preserves the importer metadata and adds adjacency and a canonical order. See the [CLI examples](README.md).

## Phase 4 lifetime contract

The lifetime module accepts an importer DAG and validates the requested order before analysis. Producer and consumer IDs retain source numbering. Consumer IDs remain in source order even when consumption steps change. Each distinct consuming operation decrements a reference count once after all its outputs have been allocated. Empty optional slots are skipped. Zero remaining consumers marks final use. Intervals include both endpoints and assume separate storage without aliasing or reuse.

Entry is step 0. Unconsumed tensors have null last consumption and can be released after allocation unless pinned. Outputs stay through handoff at step N + 1, even if consumed internally. Release means the earliest point this invocation can drop its reference. The model still owns weights and callers may retain feeds and returned values. Weight release never implies deallocation of persistent storage.

For disjoint theoretical byte totals, classify each name by the first applicable category in this order — initializer weight, external input, output, intermediate. All original roles remain visible. A returned input counts once under inputs and remains pinned. Unknown shapes permit lifetime analysis but prevent a numeric subtotal for the affected category. No peak simulation or runtime measurement is performed.

## Phase 5 simulation contract

The simulator passes original ONNX IDs or the supplied order to lifetime analysis. It groups allocation and release events by step and maintains four running byte counters. Weights enter at step 0 and remain resident beyond handoff, regardless of their final logical use. Other tensors follow inclusive lifetime intervals. Entry and handoff have null operation IDs. Each row lists distinct consumed names, allocations and releases. Allocation and release bytes describe logical changes within the accounting boundary.

The during-operation sample includes allocations before any releases. Activation bytes sum inputs, intermediates and outputs. Total bytes add weights. The first maximal sample determines both peak steps because weights are constant. After-release bytes include persistent weights. The budget applies to each during-step total including entry and handoff. Equality is allowed. Violations retain the step and excess bytes without truncating replay.

Both API calls return JSON-compatible dictionaries. Comparison reports baseline minus candidate, its absolute magnitude and the signed percentage relative to the baseline. A zero denominator yields null. Unknown sizes fail before any timeline is emitted. Tests independently derive intervals from operation slots for every legal order of each fixture. See the [example](README.md) for the accounting boundary and reproducible commands.

## Phase 6 scheduling implementation

The optimizer validates source order and concrete sizes by simulating the baseline first. It accepts an importer DAG and never edits the model. Search uses activation bytes because resident initializer bytes are constant across schedules. The budget is a feasibility check on total accounted bytes. A missing budget yields null.

Greedy and beam share a frontier of prefixes. Each state holds a ready set, pending predecessor counts, remaining distinct consumers, current bytes and historical peak. Expand only ready operations. Score by projected peak before release, then live bytes after release, operation ID and parent rank. Pin outputs, ignore initializer payload in scoring, and release unused results immediately after sampling. Keep the best K extensions across all parents. Width one implements greedy. Only retained siblings need independent state copies.

Counts represent scored prefix extensions for heuristics, complete orders for exhaustive search and one source replay for baseline. Exhaustive search enumerates legal orders through NetworkX and scores each with the lifetime-based simulator. Every returned order passes full simulator validation. Only completed enumeration proves optimality for this graph and accounting model. Equal peaks inherit that proof. Without it, results remain best found. The first minimum wins, with source order first. Signed reductions compare each strategy with source order.

Candidate and wall time limits are checked between expansions or enumeration trials. The timeout is cooperative and excludes mandatory final replay. A stopped search returns its best complete result if available, otherwise a null order and reason. Oversized graphs skip enumeration. No partial prefix is recommended. Elapsed seconds include strategy setup, search and final validation, excluding ONNX import. Search timing measures host computation alone.

## Phase 8 benchmark isolation

The benchmark coordinator imports an unchanged model, times search and simulation and sends each complete schedule to a separate Python interpreter. Each worker reloads the local model and simulates its order. It generates identical inputs from a fixed random stream, executes warmups and records wall time around the instrumented NumPy executor. It saves the process high-water mark before importing the ONNX Runtime reference. The reference regenerates feeds from the same stream and verifies every timed output. The coordinator checks per-trial input hashes across workers. Missing Linux process counters produce null values.

The vision kernels implement explicit NCHW sliding windows with grouped matrix multiplication or depthwise contraction. Column buffers and pooling temporaries are outside the named tensor store. Physical process measurements include setup and tracing. Model provenance, supported variants and the interpretation of latency and RSS are documented in [BENCHMARKS.md](BENCHMARKS.md).

## Phase 8.1 · Diagnostic bounds and optional ranking policies

For each operation, the diagnostic includes all its outputs, plus tensors from entry or strict ancestors that are pinned or consumed by this operation or its descendants. Each such tensor is necessarily live during dispatch. Immutable initializers are excluded. The maximum over these sums and initial feeds is a lower bound on the activation peak. A separate interval scan sums bytes from production through the last consumer or return. These offline checks trade extra graph traversals for auditability. The study certifies equality with the bound separately from the optimizer's exhaustive-search proof.

The optional policies retain dependency readiness and replay validation. Defer penalizes Constant nodes until at least one user's nonconstant predecessors have run. Among equal deferral priorities, defer uses the previous greedy score, release maximizes freed bytes then minimizes remaining live bytes, branch prefers a successor of the prior operation, and critical prefers the longest remaining path in nodes. Branch and critical break ties with the greedy score. IDs resolve equal rankings. These are preferences only. Every completed order is replayed and baseline remains first on ties.

## Phase 8.2 · Adaptive controlled execution

The Phase 8.1 lower bound applies to separate full tensors. The adaptive backend changes the storage contract while preserving operator identity, weights, attributes and dtype. Original execution and simulation stay available without a policy. The new planner compares original order with the scheduling engine's recommended order, then evaluates storage policies on the recommended order. It does not globally search the cross product of storage policies and orders.

### Safety and feasibility

1. Destructive pointwise execution is the first choice for a last-use activation. Only Relu and Clip write via NumPy out. The input must have a producer, be unpinned, have one remaining distinct consumer and appear in one slot. Require a writable C-contiguous full allocation owned by NumPy, with no potential overlap with any other stored tensor. Feeds and initializers are excluded. The consumed input name leaves the store as its allocation transfers to the result. A failed guard keeps ordinary evaluation.
2. For Conv, independent output rows need only a slice of the input plus kernel halo. For rows [a,b), the unpadded input interval is [a × stride − top, (b − 1) × stride − top + (kernel height − 1) × dilation + 1). Clip this to the input and locally restore missing padding. Keep the full channel reduction and original dtype. The final destination is allocated once. Scratch includes the local padded slab, packed columns when materialized and the tile result. The same interval logic supports padded floor-mode MaxPool with negative-infinity borders. Fully padded tiles are rejected. Small outputs use ordinary execution.
3. Streaming requires an adjacent Conv → Relu with one internal, unpinned edge and no other consumer. Each completed convolution tile passes through ReLU before being copied to its final rows. No full preactivation allocation exists. The event carries both source IDs. This is a tile pipeline, not a reordered ONNX graph. Clip and other multi-input consumers are excluded from streaming.

### Calibration and verification

A separate allocation-profile pass uses process-global tracemalloc in a dedicated untraced process. Timed repetitions disable it. Before ranking a candidate, compare all outputs to the unmodified whole-model CPU reference and check the observed tensor store at every event against simulator lifetimes adjusted for ownership transfers and streamed edges. For a streamed pair, the accounting envelope retains the convolution inputs alongside the final destination and tile scratch. For an in-place operation only the surviving name counts after its atomic transfer.

Reject regressions in peak live activation payload, unique backing bytes and simultaneous accounted bytes relative to baseline. Rank by simultaneous accounted bytes, unique backing bytes, then activation payload. Stable ties keep the earlier simpler plan. A failed baseline aborts calibration. A failed candidate cannot win. See [the benchmark notes](ADAPTIVE.md) for accounting boundaries.

## Phase 8.3 · Isolated calibration

The coordinator validates a source model and requests the Phase 8.1 scheduler recommendation. The candidate set contains source order with ordinary allocations, scheduled order alone if different, last-use reuse, tiled convolution and padded pooling with reuse, and a selective version of that tiled policy. The latter skips tiling contiguous 1×1, stride-one convolutions without padding. Their packed input already shares storage and output stripes would incur unnecessary allocation and copying. This changes dispatch only. Non-unit strides and padding remain eligible for tiling. Streaming remains available separately through the Phase 8.2 API.

Each worker initializes in a new process with fixed thread limits. It records loading time, current and high-water RSS, repeated instrumented dispatch latencies and payload peaks. The measurement window closes before the extra allocation-tracing pass and before creating a reference session. That pass checks adjusted simulator lifetimes. All measured executions must match its peak counters, including workspace. Every warmup and timed output is checked against unchanged CPU ONNX Runtime. The coordinator checks identical generated-input hashes and aggregates raw observations. Linux uses VmHWM from /proc/self/status. Missing platform counters propagate as null.

Candidate eligibility requires successful numerical and storage checks plus no regression against source for live activation bytes, unique backing bytes or simultaneous accounted bytes. Performance First minimizes median latency. Memory First minimizes simultaneous accounted bytes, then activation peak, then latency. Balanced minimizes the sum of latency and accounted bytes, each divided by the corresponding source value. The baseline remains eligible and wins complete ties. RSS is reported independently and is not a guaranteed constraint. If the source reference fails, calibration cannot certify a plan.

Runtime metadata, worker settings, raw samples and selected orders are saved for review. The CLI exposes the three profiles independently of the previous adaptive and simulation commands. See [final validation](FINAL_BENCHMARKS.md).

### Independent repeat validation

The repeat audit reconstructs each worker aggregate and profile selection from the measured samples. It checks the model digest, input hashes, workload settings, orders, policy configuration and storage counters across two runs. It compares each first-run decision with a baseline measured in the second run and records the fresh calibration decision alongside it. Unmatched settings or discrepant counters fail the comparison. Two executions of the same protocol provide evidence about timing variability on the tested host. The feeds are identical across runs, so this is not independent sampling of model inputs.

## Phase 9 application

The [local dashboard](DASHBOARD.md) uses a same-origin FastAPI server and React client. An in-memory queue launches one isolated process group per active job. The worker validates self-contained input, reuses the importer and DAG, and delegates simulation, verification and profile calibration to their respective modules. Progress comes from worker events. Cancellation terminates the group including nested policy subprocesses. Only completed artifacts are downloadable.

The client links graph nodes by stable operation IDs and traces by execution step. Recorded replays bind historical measurements to checksum-matched execution traces. Live measurements remain separate. See the guide for metric definitions, limits and the local security boundary.

## Phase 10 release path

The compiled frontend and API share a single origin. Live demo requests static inspection before any run. Recorded workspaces use the checksum-linked archive. In-flight requests with the same model ID, profile and budget share an optimisation job and cancellation fate. The frontend also locks submission while awaiting a response. It memoises geometry, order indices, stable nodes, edges and chart paths. Playback updates the current operation and its dependencies.

The coordinator reuses the validated DAG. Sequential policy workers isolate timing and process measurements. A baseline selection uses one measured trace for both display columns. Parent RSS is sampled before final verification, outside inference worker measurements. Exports keep trial checks and measurement provenance. See [release report](FINAL_REPORT.md) and [deployment](DEPLOYMENT.md).
