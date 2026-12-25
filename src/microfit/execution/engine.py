"""Synchronous CPU dispatch with independent live array accounting."""
from time import perf_counter_ns

import tracemalloc

import numpy as np
import onnx

from microfit.graph.builder import validate_order
from .operators import evaluate
from .adaptive import dispatch, unique_bytes

LABEL = "Live tensor store payload bytes, excluding physical RAM and temporary allocations"


def dtype_of(tensor):
    return onnx.helper.tensor_dtype_to_np_dtype(onnx.TensorProto.DataType.Value(tensor.dtype))


def seeded_inputs(model, rng):
    feeds = {}
    for name in model.graph.inputs:
        tensor = model.graph.tensors[name]
        if tensor.nbytes is None:
            raise ValueError(f"Unresolved input shape for {name}")
        dtype = dtype_of(tensor)
        if dtype.kind == "f":
            feeds[name] = rng.uniform(-2, 2, tensor.shape).astype(dtype)
        else:
            low, high = {"b": (0, 2), "u": (0, 5), "i": (-2, 3)}[dtype.kind]
            feeds[name] = rng.integers(low, high, tensor.shape, dtype=dtype)
    return feeds


def execute(model, feeds, order=None, *, policy=None, profile=False):
    """Return named arrays and a trace without storing intermediate arrays."""
    if profile and (policy is None or not tracemalloc.is_tracing()):
        raise ValueError("Use an explicit policy and dedicated tracemalloc session")
    graph = model.graph
    plan = tuple(range(len(graph.operations))) if order is None else tuple(order)
    validate_order(model.dag, plan)
    if set(feeds) != set(graph.inputs):
        raise ValueError("Feed names must match model inputs")
    store = {**model.weights, **feeds}
    remaining = {k: len(t.consumers) for k, t in graph.tensors.items()}
    pinned = set(graph.outputs) | set(model.weights)
    trace = []

    def check(name):
        t = graph.tensors[name]
        x = store[name]
        if not isinstance(x, np.ndarray) or x.shape != t.shape or x.dtype != dtype_of(t):
            raise ValueError(f"Unexpected shape or dtype for {name}, expected {t.shape} {t.dtype}")

    def sample(event, releases):
        sizes = {k: v.nbytes for k, v in store.items()}
        event.update(live=sizes, total_bytes=sum(sizes.values()),
                     activation_bytes=sum(n for k, n in sizes.items() if k not in model.weights),
                     released=sorted(releases))
        if policy is not None:
            event["unique_bytes"] = unique_bytes(store.values())
            event["unique_activation_bytes"] = unique_bytes(
                v for k, v in store.items() if k not in model.weights)
            event["accounted_bytes"] = event["unique_bytes"] + event.get("workspace_bytes", 0)
        for name in releases:
            del store[name]
        event["after_release_bytes"] = sum(v.nbytes for v in store.values())
        if profile:
            event["after_unique_bytes"] = unique_bytes(store.values())
        trace.append(event)

    for name in store:
        check(name)
    sample({"step": 0, "operation_id": None},
           {k for k in feeds if not remaining[k] and k not in pinned})
    pos = 0
    while pos < len(plan):
        index = plan[pos]
        op = graph.operations[index]
        args = [store[k] if k else None for k in op.inputs]
        attrs = model.attributes[index]
        event = dict(step=pos + 1, operation_id=op.id, operator=op.op_type)
        if profile:
            tracemalloc.reset_peak()
            before = tracemalloc.get_traced_memory()[0]
        start = perf_counter_ns()
        if policy is None:
            results, last = evaluate(op, args, attrs), op
        else:
            event.update(tiles=0, tile_bytes=0, workspace_bytes=0)
            nxt = graph.operations[plan[pos+1]] if pos+1 < len(plan) else None
            results, last = dispatch(model, op, nxt, args, store, remaining, policy, event)
        finish = perf_counter_ns()
        if profile:
            current, high = tracemalloc.get_traced_memory()
            event["traced_transient_bytes"] = max(0, high - max(before, current))
            event["traced_increment_bytes"] = max(0, high - before)
        event.update(start_ns=start, finish_ns=finish)
        if last is not op:
            event["streamed_into"] = last.id
            remaining[op.outputs[0]] -= 1
            pos += 1
        store.update(zip(last.outputs, results, strict=True))
        del args, results
        for name in last.outputs:
            check(name)
        consumed = set(filter(None, op.inputs))
        for name in consumed:
            remaining[name] -= 1
        releases = {k for k in consumed.union(last.outputs) if not remaining[k] and k not in pinned}
        if "transferred" in event:
            # Ownership moved during the ufunc. Never count stale input contents.
            key = event["transferred"]
            releases.remove(key)
            del store[key]
        sample(event, releases)
        pos += 1
    outputs = {k: store[k] for k in graph.outputs}
    sample({"step": len(plan) + 1, "operation_id": None}, set(outputs) - set(model.weights))
    report = dict(metric=LABEL, trace=trace,
                         peak_activation_bytes=max(s["activation_bytes"] for s in trace),
                         peak_total_bytes=max(s["total_bytes"] for s in trace))
    if policy is not None:
        for field in ("unique_bytes", "unique_activation_bytes", "workspace_bytes", "accounted_bytes"):
            report["peak_" + field] = max(s.get(field, 0) for s in trace)
        if profile:
            report["peak_traced_transient_bytes"] = max(s.get("traced_transient_bytes", 0) for s in trace)
            report["peak_with_traced_bytes"] = max(
                [trace[0]["unique_bytes"]] + [
                    max(s["accounted_bytes"], prev["after_unique_bytes"] + s["traced_increment_bytes"])
                    for prev, s in zip(trace, trace[1:-1])])
    return outputs, report
