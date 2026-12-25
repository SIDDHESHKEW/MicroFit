"""Necessary peak bounds under inclusive lifetimes and no buffer aliasing."""
import networkx as nx


def diagnose(dag, order):
    graph = dag.graph["metadata"]
    activations = {k: t for k, t in graph.tensors.items() if k not in graph.initializers}
    positions = {op: i for i, op in enumerate(order, 1)}
    intervals = {}
    for name, t in activations.items():
        start = positions.get(t.producer, 0)
        stop = (len(order)+1 if name in graph.outputs else
                max((positions[c] for c in t.consumers), default=start))
        intervals[name] = start, stop
    samples = [sum(activations[k].nbytes for k, (a, b) in intervals.items() if a <= step <= b)
               for step in range(len(order)+2)]
    peak_step = samples.index(max(samples))
    ready = {i for i, n in dag.in_degree() if not n}
    pending = dict(dag.in_degree())
    counts, nonconstant = [], []
    bound = sum(activations[k].nbytes for k in graph.inputs)
    witness = dict(operation=None, tensors=list(graph.inputs))
    for op in order:
        counts.append(len(ready))
        nonconstant.append(sum(graph.operations[i].op_type != "Constant" for i in ready))
        ready.remove(op)
        for child in dag.successors(op):
            pending[child] -= 1
            if pending[child] == 0:
                ready.add(child)
        # These tensors must have been produced and cannot have expired yet,
        # regardless of where incomparable operations move.
        ancestors = nx.ancestors(dag, op)
        future = nx.descendants(dag, op) | {op}
        forced = [k for k, t in activations.items()
                  if t.producer == op or
                  ((t.producer is None or t.producer in ancestors) and
                   (k in graph.outputs or not future.isdisjoint(t.consumers)))]
        size = sum(activations[k].nbytes for k in forced)
        if size > bound:
            bound = size
            witness = dict(operation=op, tensors=forced)
    live = {k: activations[k].nbytes for k, (a, b) in intervals.items() if a <= peak_step <= b}
    return dict(lower_bound_bytes=bound, witness=witness, peak_step=peak_step,
                peak_operation=([None] + list(order) + [None])[peak_step],
                peak_live=live, choice_steps=sum(v > 1 for v in counts),
                nonconstant_choice_steps=sum(v > 1 for v in nonconstant),
                max_ready=max(counts, default=0), ready_at_peak=([0]+counts+[0])[peak_step],
                interval_samples=samples)
