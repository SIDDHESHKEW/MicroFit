"""Read-only inspection of trusted local ONNX graphs."""
from dataclasses import dataclass
from math import prod
from pathlib import Path

import networkx as nx
import numpy as np
import onnx
from google.protobuf.message import DecodeError
from onnx import TensorProto as T

from microfit.execution.vision import VISION
from .builder import build_graph

Shape = tuple[int | str | None, ...] | None
OPERATORS = VISION | {"Add", "Mul", "Relu", "MatMul", "Identity", "Split", "Clip", "Neg"}
TYPES = {T.FLOAT, T.FLOAT16, T.DOUBLE, T.INT8, T.UINT8, T.INT16, T.UINT16,
         T.INT32, T.UINT32, T.INT64, T.UINT64, T.BOOL}


class ModelError(ValueError):
    """Invalid file or unsupported graph."""


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: Shape
    nbytes: int | None
    producer: int | None
    consumers: tuple[int, ...]
    roles: tuple[str, ...]


@dataclass(frozen=True)
class Operation:
    id: int
    name: str
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    dependencies: tuple[int, ...]


@dataclass(frozen=True)
class Graph:
    name: str
    ir_version: int
    opset: int
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    initializers: tuple[str, ...]
    operations: tuple[Operation, ...]
    tensors: dict[str, Tensor]


@dataclass(frozen=True)
class ImportedModel:
    graph: Graph
    dag: nx.DiGraph
    weights: dict[str, np.ndarray]
    attributes: tuple[dict, ...] = ()


def tensor_size(dtype: int, shape: Shape) -> int | None:
    if dtype not in TYPES:
        raise ModelError(f"Unsupported tensor type {T.DataType.Name(dtype)}")
    if shape is not None and any(isinstance(d, int) and d < 0 for d in shape):
        raise ModelError(f"Negative dimension in {shape}")
    if shape is None or any(not isinstance(d, int) for d in shape):
        return None
    return prod(shape) * onnx.helper.tensor_dtype_to_np_dtype(dtype).itemsize


def _metadata(value):
    if not value.type.HasField("tensor_type"):
        raise ModelError(f"Expected dense tensor {value.name}")
    tensor = value.type.tensor_type
    shape = None
    if tensor.HasField("shape"):
        shape = tuple(d.dim_value if d.HasField("dim_value") else d.dim_param or None
                      for d in tensor.shape.dim)
    return tensor.elem_type, shape


def _validate_scope(model):
    if model.functions or model.training_info or model.graph.sparse_initializer:
        raise ModelError("Unsupported functions, training graphs or sparse weights")
    if [(v.domain, v.version) for v in model.opset_import] != [("", 18)]:
        raise ModelError("Supported opset is standard ONNX 18 only")
    for i, node in enumerate(model.graph.node):
        if node.domain or node.op_type not in OPERATORS:
            raise ModelError(f"Unsupported operator at node {i}: {node.op_type}")


def _extract(model) -> ImportedModel:
    g = model.graph
    inputs = tuple(v.name for v in g.input)
    outputs = tuple(v.name for v in g.output)
    specs = {v.name: _metadata(v) for v in (*g.input, *g.value_info, *g.output)}
    weights = {}
    for w in g.initializer:
        if w.name in inputs:
            raise ModelError(f"Overridable initializer {w.name}")
        specs[w.name] = w.data_type, tuple(w.dims)
        array = onnx.numpy_helper.to_array(w)
        array.setflags(write=False)
        weights[w.name] = array

    producers = dict.fromkeys((*inputs, *weights))
    consumers = {name: [] for name in producers}
    operations = []
    for i, node in enumerate(g.node):
        dependencies = set()
        for name in dict.fromkeys(filter(None, node.input)):
            if name not in producers:
                raise ModelError(f"Missing prior producer for {name}")
            consumers[name].append(i)
            if producers[name] is not None:
                dependencies.add(producers[name])
        for name in filter(None, node.output):
            if name in producers:
                raise ModelError(f"Duplicate definition of {name}")
            producers[name] = i
            consumers[name] = []
        operations.append(Operation(i, node.name, node.op_type, tuple(node.input),
                                    tuple(node.output), tuple(sorted(dependencies))))

    tensors = {}
    groups = {"input": set(inputs), "output": set(outputs), "initializer": weights}
    for name, producer in producers.items():
        if name not in specs:
            raise ModelError(f"No inferred tensor type for {name}")
        dtype, shape = specs[name]
        roles = tuple(role for role, names in groups.items() if name in names)
        tensors[name] = Tensor(T.DataType.Name(dtype), shape, tensor_size(dtype, shape),
                               producer, tuple(consumers[name]), roles or ("intermediate",))
    graph = Graph(g.name, model.ir_version, 18, inputs, outputs, tuple(weights),
                  tuple(operations), tensors)
    attributes = tuple({a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
                       for node in g.node)
    return ImportedModel(graph, build_graph(graph), weights, attributes)


def import_model(path: str | Path) -> ImportedModel:
    """Preserve symbolic dimensions for inspection. Unknown sizes stay None."""
    path = Path(path)
    if path.suffix.lower() != ".onnx":
        raise ModelError("Expected a local .onnx file")
    try:
        model = onnx.load(path)
        onnx.checker.check_model(model)
        _validate_scope(model)
        inferred = onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)
        return _extract(inferred)
    except ModelError:
        raise
    except (OSError, ValueError, RuntimeError, onnx.checker.ValidationError,
            onnx.shape_inference.InferenceError, DecodeError) as exc:
        raise ModelError(f"Cannot import {path}: {exc}") from exc
