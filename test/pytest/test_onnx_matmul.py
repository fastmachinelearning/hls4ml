from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model

from hls4ml.converters import convert_from_onnx_model
from hls4ml.utils.config import config_from_onnx_model

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('shape', [(4,), (5, 4), (2, 3, 4)])
@pytest.mark.parametrize('op_type,per_position', [(None, False), ('Add', False), ('Add', True), ('Mul', False)])
def test_onnx_matmul_constant(test_case_id, backend, io_type, shape, op_type, per_position):
    """MatMul by a constant acts on the last axis, also when followed by a constant Add or Mul."""
    rng = np.random.default_rng(0)
    out_shape = (*shape[:-1], 3)
    weight = (rng.integers(-32, 32, (shape[-1], 3)) / 32).astype(np.float32)
    constant = (rng.integers(-32, 32, out_shape if per_position else (3,)) / 32).astype(np.float32)

    nodes = [helper.make_node('MatMul', ['global_in', 'W'], ['product' if op_type else 'global_out'], name='matmul')]
    initializers = [numpy_helper.from_array(weight, 'W')]
    if op_type:
        nodes.append(helper.make_node(op_type, ['product', 'C'], ['global_out'], name='constant_op'))
        initializers.append(numpy_helper.from_array(constant, 'C'))
    graph = helper.make_graph(
        nodes,
        'MatMulGraph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, *shape])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, *out_shape])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7
    model = cleanup_model(ModelWrapper(model))

    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<32,12>', backend=backend)
    hls_model = convert_from_onnx_model(
        model, output_dir=str(test_root_path / test_case_id), hls_config=config, backend=backend, io_type=io_type
    )
    hls_model.compile()

    data = (rng.integers(-32, 32, (1, *shape)) / 32).astype(np.float32)
    expected = data @ weight
    if op_type:
        expected = expected + constant if op_type == 'Add' else expected * constant

    np.testing.assert_array_equal(hls_model.predict(data).reshape(expected.shape), expected)
