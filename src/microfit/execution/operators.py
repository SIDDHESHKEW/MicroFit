"""NumPy implementations for the importer's standard opset 18 subset."""
import numpy as np
from .vision import VISION, vision


def split(x, sizes, axis, count, num_outputs):
    if not -x.ndim <= axis < x.ndim:
        raise ValueError("Invalid Split axis")
    length = x.shape[axis]
    if sizes is None:
        if num_outputs != count:
            raise ValueError("Split requires matching num_outputs or explicit sizes")
        width = (length + count - 1) // count
        lengths = [width] * (count - 1) + [length - width * (count - 1)]
    else:
        if num_outputs is not None or sizes.ndim != 1 or sizes.dtype != np.int64:
            raise ValueError("Invalid Split sizes or competing num_outputs")
        lengths = sizes.tolist()
    if len(lengths) != count or min(lengths) < 0 or sum(lengths) != length:
        raise ValueError("Split sizes do not partition axis")
    return tuple(part.copy() for part in np.split(x, np.cumsum(lengths[:-1]), axis=axis))


def evaluate(op, args, attrs):
    if op.op_type in VISION:
        return (vision(op, args, attrs),)
    x = args[0]
    match op.op_type:
        case "Split":
            sizes = args[1] if len(args) > 1 else None
            return split(x, sizes, attrs.get("axis", 0), len(op.outputs), attrs.get("num_outputs"))
        case "Clip":
            low, high = (args[1:] + [None, None])[:2]
            if any(v is not None and v.ndim for v in (low, high)):
                raise ValueError("Clip bounds must be scalar tensors")
            result = np.clip(x, low, high)
        case "Add":
            result = np.add(x, args[1])
        case "Mul":
            result = np.multiply(x, args[1])
        case "MatMul":
            result = np.matmul(x, args[1])
        case "Relu":
            result = np.maximum(x, x.dtype.type(0))
        case "Neg":
            result = np.negative(x)
        case "Identity":
            result = x.copy()
        case _:
            raise ValueError(f"Unsupported operator {op.op_type}")
    return (np.asarray(result),)
