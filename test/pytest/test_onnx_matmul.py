from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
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


def _check_model(nodes, initializers, in_shape, out_shape, output_dir, backend, io_type):
    graph = helper.make_graph(
        nodes,
        'ConstantGraph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, *in_shape])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, *out_shape])],
        [numpy_helper.from_array(value, name) for name, value in initializers.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7
    model = cleanup_model(ModelWrapper(model))
    data = (np.random.default_rng(1).integers(-32, 32, (1, *in_shape)) / 32).astype(np.float32)
    expected = execute_onnx(model, {'global_in': data})['global_out']

    model = cleanup_model(model.transform(ConvertToChannelsLastAndClean()))
    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<32,12>', backend=backend)
    hls_model = convert_from_onnx_model(model, output_dir=output_dir, hls_config=config, backend=backend, io_type=io_type)
    hls_model.compile()

    np.testing.assert_array_equal(hls_model.predict(data).reshape(expected.shape), expected)


def _make_conv(inputs, out):
    return helper.make_node(
        'Conv',
        inputs,
        [out],
        name='conv',
        kernel_shape=[3, 3],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        group=1,
    )


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('op_type', ['Mul', 'Div', 'Add'])
@pytest.mark.parametrize('layer', ['MatMul', 'Conv'])
def test_onnx_scalar_before_layer(test_case_id, backend, io_type, op_type, layer):
    if backend == 'Catapult' and io_type == 'io_stream' and layer == 'Conv':
        pytest.skip('Catapult does not support Transpose with io_stream')
    rng = np.random.default_rng(0)
    in_shape, out_shape, w_shape = ((4,), (3,), (4, 3)) if layer == 'MatMul' else ((2, 5, 6), (3, 3, 4), (3, 2, 3, 3))
    initializers = {
        'W': (rng.integers(-32, 32, w_shape) / 32).astype(np.float32),
        'C': np.array(0.25 if op_type == 'Mul' else 4, dtype=np.float32),
    }
    nodes = [helper.make_node(op_type, ['global_in', 'C'], ['scaled'], name='scalar_op')]
    if layer == 'MatMul':
        nodes.append(helper.make_node('MatMul', ['scaled', 'W'], ['global_out'], name='matmul'))
    else:
        nodes.append(_make_conv(['scaled', 'W', 'B'], 'global_out'))
        initializers['B'] = np.array([0.5, -2.25, 3.0], dtype=np.float32)

    _check_model(nodes, initializers, in_shape, out_shape, str(test_root_path / test_case_id), backend, io_type)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('op_type', ['Add', 'Sub', 'Mul', 'Div'])
@pytest.mark.parametrize('layer,constant_shape', [('MatMul', (1, 1)), ('MatMul', (1, 3)), ('Conv', (1, 3, 1, 1))])
def test_onnx_constant_with_batch_dimension(test_case_id, backend, io_type, op_type, layer, constant_shape):
    if backend == 'Catapult' and io_type == 'io_stream' and layer == 'Conv':
        pytest.skip('Catapult does not support Transpose with io_stream')
    rng = np.random.default_rng(0)
    in_shape, out_shape, w_shape = ((4,), (3,), (4, 3)) if layer == 'MatMul' else ((2, 5, 6), (3, 3, 4), (3, 2, 3, 3))
    initializers = {
        'W': (rng.integers(-32, 32, w_shape) / 32).astype(np.float32),
        'C': np.resize(np.array([0.5, 2, -4], dtype=np.float32), constant_shape),
    }
    if layer == 'MatMul':
        nodes = [helper.make_node('MatMul', ['global_in', 'W'], ['product'], name='matmul')]
    else:
        nodes = [_make_conv(['global_in', 'W'], 'product')]
    nodes.append(helper.make_node(op_type, ['product', 'C'], ['global_out'], name='constant_op'))

    _check_model(nodes, initializers, in_shape, out_shape, str(test_root_path / test_case_id), backend, io_type)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('bias_first', [False, True])
def test_onnx_add_with_equal_scales(test_case_id, backend, io_type, bias_first):
    """Only one of the two branches has a bias, which has to survive when the scale moves below the Add."""
    initializers = {
        'S': np.array(-1, dtype=np.float32),
        'C': np.array([0.5, -2.25, 3, 0.125], dtype=np.float32),
    }
    nodes = [
        helper.make_node('Mul', ['global_in', 'S'], ['scaled'], name='mul'),
        helper.make_node('Sub', ['C', 'global_in'], ['shifted'], name='sub'),
        helper.make_node('Add', ['shifted', 'scaled'] if bias_first else ['scaled', 'shifted'], ['global_out'], name='add'),
    ]

    _check_model(nodes, initializers, (4,), (4,), str(test_root_path / test_case_id), backend, io_type)
