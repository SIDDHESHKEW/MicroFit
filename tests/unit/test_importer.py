import numpy as np
import onnx
import pytest
from onnx import TensorProto as T

from microfit.graph.importer import ModelError, import_model, tensor_size
from tests.fixtures.models import examples, make, node


@pytest.fixture
def load(tmp_path):
    def read(model):
        path = tmp_path / "test.onnx"
        onnx.save(model, path)
        original = path.read_bytes()
        result = import_model(path)
        assert path.read_bytes() == original
        return result
    return read


def test_chain(load):
    model = load(dict(examples())["chain"])
    g = model.graph
    assert (g.inputs, g.outputs, g.initializers) == (("x",), ("y",), ("w",))
    assert [(n.name, n.op_type) for n in g.operations] == [("project", "MatMul"), ("", "Relu")]
    assert g.operations[1].dependencies == (0,)
    assert g.tensors["z"].shape == (2, 2)
    assert g.tensors["z"].roles == ("intermediate",)
    assert g.tensors["w"].roles == ("initializer",)
    assert g.tensors["w"].dtype == "FLOAT"
    assert g.tensors["w"].nbytes == model.weights["w"].nbytes == 16
    np.testing.assert_array_equal(model.weights["w"], [[1, 2], [3, 4]])
    assert not model.weights["w"].flags.writeable


def test_diamond(load):
    m = load(dict(examples())["diamond"])
    assert set(m.dag.edges) == {(0, 1), (0, 2), (1, 3), (2, 3)}
    assert m.graph.operations[1].inputs == ("a", "a")
    assert m.graph.tensors["a"].consumers == (1, 2)
    assert m.graph.tensors["a"].producer == 0
    assert m.graph.operations[3].dependencies == (1, 2)


def test_split(load):
    g = load(dict(examples())["split"]).graph
    assert g.operations[0].outputs == ("l", "r")
    assert g.operations[1].inputs == ("l", "", "limit")
    assert "" not in g.tensors
    assert g.outputs == ("r", "y")
    assert g.tensors["l"].nbytes == 8
    assert g.tensors["limit"].nbytes == 4


def test_dynamic(load):
    g = load(make([node("Identity", ["x"], ["y"])], shape=("N", None))).graph
    assert g.tensors["x"].shape == ("N", None)
    assert g.tensors["y"].nbytes is None


@pytest.mark.parametrize("dtype,shape,size", [
    (T.DOUBLE, (), 8), (T.FLOAT16, (2, 3), 12), (T.INT64, (0, 4), 0),
    (T.INT8, None, None), (T.BOOL, (None,), None), (T.FLOAT, ("N",), None)])
def test_size(dtype, shape, size):
    assert tensor_size(dtype, shape) == size


@pytest.mark.parametrize("op,source,reason", [
    ("Identity", "missing", "Cannot import"),
    ("Sin", "x", "Unsupported operator")])
def test_reject(load, op, source, reason):
    with pytest.raises(ModelError, match=reason):
        load(make([node(op, [source], ["y"])]))


def test_bad_files(tmp_path):
    path = tmp_path / "broken.onnx"
    with pytest.raises(ModelError):
        import_model(path)
    path.write_bytes(b"invalid")
    with pytest.raises(ModelError):
        import_model(path)


def test_invalid_dimension():
    with pytest.raises(ModelError, match="Negative"):
        tensor_size(T.FLOAT, (-1, 4))


def test_opset(load):
    model = dict(examples())["chain"]
    model.opset_import[0].version = 17
    with pytest.raises(ModelError, match="opset"):
        load(model)
