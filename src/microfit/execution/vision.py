"""Static opset-18 image classifier kernels. Reject unimplemented variants."""
from math import prod

import numpy as np
from onnx import numpy_helper

VISION = {"Gather", "Unsqueeze", "AveragePool", "Conv", "MaxPool", "Concat", "GlobalAveragePool", "Flatten", "Gemm", "Constant"}


def windows(x, kernel, attrs, fill):
    if (x.ndim != 4 or x.dtype != np.float32 or attrs.get("auto_pad", b"NOTSET") != b"NOTSET"
            or attrs.get("ceil_mode", 0) or attrs.get("storage_order", 0)):
        raise ValueError("Expected NCHW float32, explicit padding and floor mode")
    top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
    sy, sx = attrs.get("strides", (1, 1))
    dy, dx = attrs.get("dilations", (1, 1))
    h, w = kernel
    if any((top, left, bottom, right)):
        x = np.pad(x, ((0, 0), (0, 0), (top, bottom), (left, right)), constant_values=fill)
    extent = (1 + (h - 1) * dy, 1 + (w - 1) * dx)
    patches = np.lib.stride_tricks.sliding_window_view(x, extent, axis=(2, 3))
    return patches[:, :, ::sy, ::sx, ::dy, ::dx]


def conv(args, attrs, stats=None):
    x, weights = args[:2]
    group = attrs.get("group", 1)
    out, channels, kh, kw = weights.shape
    if (group < 1 or out % group or x.shape[1] != channels * group
            or tuple(attrs.get("kernel_shape", (kh, kw))) != (kh, kw)):
        raise ValueError("Invalid convolution groups or kernel")
    patches = windows(x, (kh, kw), attrs, 0)
    n, _, h, w = patches.shape[:4]
    if stats is not None:
        top, left, bottom, right = attrs.get("pads", (0, 0, 0, 0))
        padded = (x.shape[0] * x.shape[1] * (x.shape[2]+top+bottom)
                  * (x.shape[3]+left+right) * x.itemsize)
        stats["workspace_bytes"] = padded if any((top, left, bottom, right)) else 0
    if channels == 1 and group == out:
        result = np.einsum("ncyxij,cij->ncyx", patches, weights[:, 0])
    else:
        columns = patches.transpose(0, 1, 4, 5, 2, 3).reshape(n, group, channels*kh*kw, h*w)
        if stats is not None and not np.shares_memory(columns, patches):
            stats["workspace_bytes"] += columns.nbytes
        filters = weights.reshape(group, out//group, -1)
        if stats is not None and not np.shares_memory(filters, weights):
            stats["workspace_bytes"] += filters.nbytes
        result = (filters @ columns).reshape(n, out, h, w)
    if len(args) == 3 and args[2] is not None:
        result += args[2].reshape(1, out, 1, 1)
    return result


def vision(op, args, attrs):
    if op.op_type == "Constant":
        if set(attrs) != {"value"}:
            raise ValueError("Only tensor-valued Constant supported")
        return numpy_helper.to_array(attrs["value"]).copy()
    x = args[0]
    match op.op_type:
        case "Gather":
            return np.take(x, args[1], axis=attrs.get("axis", 0))
        case "Unsqueeze":
            return np.expand_dims(x, axis=tuple(args[1].tolist())).copy()
        case "AveragePool":
            kernel = attrs["kernel_shape"]
            patches = windows(x, kernel, attrs, 0)
            if attrs.get("count_include_pad", 0):
                return patches.mean(axis=(-2, -1))
            mask = windows(np.ones_like(x[:1, :1]), kernel, attrs, 0)
            return patches.sum(axis=(-2, -1)) / mask.sum(axis=(-2, -1))
        case "Conv":
            return conv(args, attrs)
        case "MaxPool":
            if len(op.outputs) != 1:
                raise ValueError("MaxPool indices unsupported")
            return windows(x, attrs["kernel_shape"], attrs, -np.inf).max(axis=(-2, -1))
        case "GlobalAveragePool":
            return x.mean(axis=tuple(range(2, x.ndim)), keepdims=True)
        case "Flatten":
            axis = attrs.get("axis", 1)
            if not -x.ndim <= axis <= x.ndim:
                raise ValueError("Invalid Flatten axis")
            return x.copy(order="C").reshape(prod(x.shape[:axis]), prod(x.shape[axis:]))
        case "Concat":
            return np.concatenate(args, axis=attrs["axis"])
        case "Gemm":
            a = x.T if attrs.get("transA") else x
            b = args[1].T if attrs.get("transB") else args[1]
            y = (a @ b) * attrs.get("alpha", 1.0)
            if len(args) == 3 and args[2] is not None:
                y += args[2] * attrs.get("beta", 1.0)
            return y
    raise ValueError(f"Unsupported operator {op.op_type}")
