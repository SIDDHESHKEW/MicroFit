"""Run directly to regenerate the tiny local ONNX examples."""
from pathlib import Path

import onnx
from onnx import TensorProto as T, helper as h

node = h.make_node


def make(nodes, outputs=("y",), shape=(2, 2), weights=()):
    def value(name):
        return h.make_tensor_value_info(name, T.FLOAT, list(shape))

    graph = h.make_graph(nodes, "fixture", [value("x")],
                         [value(name) for name in outputs], list(weights))
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=9)


def examples():
    weight = h.make_tensor("w", T.FLOAT, [2, 2], [1, 2, 3, 4])
    yield "chain", make([node("MatMul", ["x", "w"], ["z"], name="project"),
                         node("Relu", ["z"], ["y"])], weights=[weight])
    yield "diamond", make([node("Identity", ["x"], ["a"]),
                           node("Add", ["a", "a"], ["b"]),
                           node("Neg", ["a"], ["c"]),
                           node("Mul", ["b", "c"], ["y"])])
    split = make([node("Split", ["x"], ["l", "r"], num_outputs=2),
                         node("Clip", ["l", "", "limit"], ["y"])],
                        ("r", "y"), (1, 2),
                        [h.make_tensor("limit", T.FLOAT, [], [1])])
    split.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    yield "split", split

    multi = make([node("Add", ["x", "other"], ["sum"]),
                  node("Split", ["sum"], ["left", "right"], num_outputs=2),
                  node("Mul", ["right", "left"], ["product"])],
                 outputs=("left", "product"), shape=(1, 2))
    multi.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 2
    multi.graph.input.append(h.make_tensor_value_info("other", T.FLOAT, [2, 2]))
    yield "multi", multi

    # Expand a scalar-shaped matrix on two branches, then reduce each to 1x1.
    wide = h.make_tensor("wide", T.FLOAT, [1, 16], list(range(1, 17)))
    column = h.make_tensor("column", T.FLOAT, [16, 1], [1] * 16)
    yield "branches", make([
        node("MatMul", ["x", "wide"], ["a"]),
        node("Add", ["x", "wide"], ["b"]),
        node("MatMul", ["a", "column"], ["left"]),
        node("MatMul", ["b", "column"], ["right"]),
        node("Add", ["left", "right"], ["y"]),
    ], shape=(1, 1), weights=[wide, column])


    narrow = h.make_tensor("narrow", T.FLOAT, [1, 4], [1, 2, 3, 4])
    trap = make([
        node("MatMul", ["x", "wide"], ["expanded"]),
        node("MatMul", ["expanded", "column"], ["small"]),
        node("Add", ["x", "narrow"], ["side"]),
        node("Add", ["small", "side"], ["y"]),
    ], shape=(1, 1), weights=[wide, column, narrow])
    trap.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 4
    yield "asymmetric", trap


if __name__ == "__main__":
    for name, model in examples():
        onnx.save(model, Path(__file__).with_name(name + ".onnx"))
