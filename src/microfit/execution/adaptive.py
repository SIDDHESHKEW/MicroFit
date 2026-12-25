"""Optional destructive unary execution and bounded Conv row streaming."""
from dataclasses import dataclass
import numpy as np

from .operators import evaluate
from .vision import conv, vision


@dataclass(frozen=True)
class Policy:
    reuse: bool = False
    rows: int = 0
    stream: bool = False
    pool: bool = False
    selective: bool = False

    def __post_init__(self):
        if type(self.rows) is not int or self.rows < 0 or ((self.stream or self.pool) and not self.rows):
            raise ValueError("Streaming needs positive integer tile rows")


def owner(x):
    while isinstance(x.base, np.ndarray):
        x = x.base
    return x


def unique_bytes(arrays):
    roots = {}
    for x in arrays:
        root = owner(x)
        base = root.base
        # frombuffer(memoryview(view)) may point back into another ndarray
        # chain. Walk alternating wrappers until the real allocation is found.
        while isinstance(base, memoryview):
            base = base.obj
            if isinstance(base, np.ndarray):
                root = owner(base)
                base = root.base
        if isinstance(base, (bytes, bytearray)):
            root = base
        roots[id(root)] = root.nbytes if isinstance(root, np.ndarray) else len(root)
    return sum(roots.values())


def reusable(model, op, store, remaining):
    if op.op_type not in ("Relu", "Clip"):
        return False
    name = op.inputs[0]
    t = model.graph.tensors[name]
    if (t.producer is None or "output" in t.roles or remaining[name] != 1
            or op.inputs.count(name) != 1):
        return False
    x = store[name]
    root = owner(x)
    if not (root.flags.owndata and x.flags.writeable and x.flags.c_contiguous
            and root.nbytes == x.nbytes):
        return False
    return not any(np.may_share_memory(x, v) for k, v in store.items() if k != name)


def apply_unary(op, args):
    x = args[0]
    if op.op_type == "Relu":
        np.maximum(x, x.dtype.type(0), out=x)
    elif op.op_type == "Clip":
        lo, hi = (args[1:] + [None, None])[:2]
        if any(v is not None and v.ndim for v in (lo, hi)):
            raise ValueError("Clip bounds must be scalars")
        np.clip(x, lo, hi, out=x)
    else:
        raise ValueError("Unsafe destructive operation")
    return x


def streamable(model, op, nxt):
    if op.op_type != "Conv" or nxt is None or nxt.op_type != "Relu":
        return False
    name = op.outputs[0]
    tensor = model.graph.tensors[name]
    return (nxt.inputs == (name,) and tensor.consumers == (nxt.id,)
            and "output" not in tensor.roles)


def tiled(args, attrs, shape, rows, activation, stats, pool_op=None):
    """Partition output rows, taking only the input halo needed for each tile."""
    x = args[0]
    sy = attrs.get("strides", (1, 1))[0]
    dy = attrs.get("dilations", (1, 1))[0]
    top, left, _, right = attrs.get("pads", (0, 0, 0, 0))
    height = attrs["kernel_shape"][0] if pool_op else args[1].shape[2]
    extent = (height - 1) * dy + 1
    dest = np.empty(shape, dtype=x.dtype)
    for start in range(0, shape[2], rows):
        stop = min(start + rows, shape[2])
        lo = start * sy - top
        hi = (stop - 1) * sy - top + extent
        if hi <= 0 or lo >= x.shape[2]:
            raise ValueError("Fully padded tile unsupported")
        slab = x[:, :, max(0, lo):min(x.shape[2], hi), :]
        pads = [max(0, -lo), left, max(0, hi-x.shape[2]), right]
        scratch = {}
        if pool_op is not None:
            part = vision(pool_op, [slab], dict(attrs, pads=pads))
            scratch["workspace_bytes"] = (x.shape[0]*x.shape[1]*(hi-lo)
                                          * (x.shape[3]+left+right)*x.itemsize if any(pads) else 0)
        else:
            part = conv([slab, *args[1:]], dict(attrs, pads=pads), scratch)
        if part.shape != dest[:, :, start:stop].shape:
            raise ValueError("Tile shape mismatch")
        if activation is not None:
            apply_unary(activation, [part])
        dest[:, :, start:stop] = part
        stats["tiles"] += 1
        stats["tile_bytes"] = max(stats["tile_bytes"], part.nbytes)
        stats["workspace_bytes"] = max(stats["workspace_bytes"],
                                       scratch["workspace_bytes"] + part.nbytes)
        del part
    return dest


def dispatch(model, op, nxt, args, store, remaining, policy, stats):
    attrs = model.attributes[op.id]
    if policy.reuse and reusable(model, op, store, remaining):
        stats["transferred"] = op.inputs[0]
        return (apply_unary(op, args),), op
    if op.op_type in ("MaxPool", "AveragePool"):
        x = args[0]
        top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
        if op.op_type == "MaxPool" and policy.pool and any((top, left, bottom, right)):
            shape = model.graph.tensors[op.outputs[0]].shape
            if shape[2] > policy.rows:
                return (tiled(args, attrs, shape, policy.rows, None, stats, op),), op
        padded = (x.shape[2]+top+bottom) * (x.shape[3]+left+right) * x.itemsize
        if any((top, left, bottom, right)):
            stats["workspace_bytes"] = padded*x.shape[0]*x.shape[1]
        if op.op_type == "AveragePool" and not attrs.get("count_include_pad", 0):
            # Include mask, reduction numerator and broadcast denominator.
            shape = model.graph.tensors[op.outputs[0]].shape
            stats["workspace_bytes"] += (padded + x.shape[2]*x.shape[3]*x.itemsize
                                         + (int(np.prod(shape)) + shape[2]*shape[3])*x.itemsize)
    if op.op_type == "Constant" and "value" in attrs:
        # Protobuf decoding can allocate an additional literal before the copy.
        stats["workspace_bytes"] = model.graph.tensors[op.outputs[0]].nbytes
    if op.op_type == "Gemm":
        stats["workspace_bytes"] = model.graph.tensors[op.outputs[0]].nbytes
        if len(args) == 3 and args[2] is not None:
            stats["workspace_bytes"] = max(stats["workspace_bytes"], args[2].nbytes)
    if op.op_type == "Conv" and policy.rows:
        shape = model.graph.tensors[op.outputs[0]].shape
        # Pointwise, stride-one columns are views for contiguous input.
        pointwise = (policy.selective and args[0].flags.c_contiguous
                     and args[1].shape[2:] == (1, 1)
                     and not any(attrs.get("pads", ()))
                     and tuple(attrs.get("strides", (1, 1))) == (1, 1))
        if shape[2] > policy.rows and not pointwise:
            activation = nxt if policy.stream and streamable(model, op, nxt) else None
            result = tiled(args, attrs, shape, policy.rows, activation, stats)
            return (result,), activation or op
    if op.op_type == "Conv":
        return (conv(args, attrs, stats),), op
    return evaluate(op, args, attrs), op
