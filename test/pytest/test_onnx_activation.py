from pathlib import Path

import numpy as np
import pytest
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model

from hls4ml.converters import convert_from_onnx_model
from hls4ml.utils.config import config_from_onnx_model

test_root_path = Path(__file__).parent


def _make_activation_onnx(op_type, **attrs):
    input_tensor = helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, 8])
    output_tensor = helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, 8])
    node = helper.make_node(op_type, name='act', inputs=['global_in'], outputs=['global_out'], **attrs)
    graph = helper.make_graph([node], 'ActivationGraph', [input_tensor], [output_tensor])
    return helper.make_model(graph)


def _elu(x, alpha):
    return np.where(x > 0, x, alpha * np.expm1(np.minimum(x, 0)))


def _leaky_relu(x, alpha):
    return np.where(x >= 0, x, alpha * x)


def _thresholded_relu(x, alpha):
    return np.where(x > alpha, x, 0.0)


@pytest.mark.parametrize(
    'op_type,attrs,reference,alpha',
    [
        ('Elu', {}, _elu, 1.0),
        ('Elu', {'alpha': 0.5}, _elu, 0.5),
        ('LeakyRelu', {}, _leaky_relu, 0.01),
        ('LeakyRelu', {'alpha': 0.25}, _leaky_relu, 0.25),
        ('ThresholdedRelu', {}, _thresholded_relu, 1.0),
        ('ThresholdedRelu', {'alpha': 0.5}, _thresholded_relu, 0.5),
    ],
)
def test_onnx_activation_alpha(test_case_id, op_type, attrs, reference, alpha):
    model = _make_activation_onnx(op_type, **attrs)
    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<32,16>')
    hls_model = convert_from_onnx_model(model, output_dir=str(test_root_path / test_case_id), hls_config=config)
    hls_model.compile()

    data = np.arange(-3.0, 3.0, 0.25).reshape(-1, 8).astype(np.float32) + 0.125
    pred = hls_model.predict(data)

    np.testing.assert_allclose(pred.reshape(data.shape), reference(data, alpha), rtol=0, atol=0.02)


# Lookup-table errors are below 0.004 for these inputs, while incorrect normalization groups can cause errors above 0.3.
_SOFTMAX_ATOL = 0.01


def _make_softmax_onnx(opset, shape, **attrs):
    input_tensor = helper.make_tensor_value_info('global_in', TensorProto.FLOAT, shape)
    output_tensor = helper.make_tensor_value_info('global_out', TensorProto.FLOAT, shape)
    node = helper.make_node('Softmax', name='softmax', inputs=['global_in'], outputs=['global_out'], **attrs)
    graph = helper.make_graph([node], 'SoftmaxGraph', [input_tensor], [output_tensor])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', opset)])
    model.ir_version = 7
    return model


def _softmax_reference(x, opset, axis=None):
    """Softmax as defined by ONNX: up to opset 12 the input is coerced to 2D at the axis, then only the axis is used."""
    if opset < 13:
        axis = 1 if axis is None else axis
        axis = axis if axis >= 0 else axis + x.ndim
        flat = x.reshape(int(np.prod(x.shape[:axis])), -1)
        flat = np.exp(flat - flat.max(axis=1, keepdims=True))
        return (flat / flat.sum(axis=1, keepdims=True)).reshape(x.shape)
    axis = -1 if axis is None else axis
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def _softmax_input(shape):
    # Multiples of 2**-10 are exact in the 16-bit fixed point input type
    return (np.round(np.random.default_rng(0).uniform(-2, 2, size=shape) * 2**10) / 2**10).astype(np.float32)


def _convert_softmax(model, output_dir, io_type):
    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<16,6>')
    return convert_from_onnx_model(model, output_dir=output_dir, hls_config=config, io_type=io_type)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'opset,shape,axis',
    [
        (13, [1, 8], None),
        (11, [1, 8], None),
        (13, [1, 4, 8], None),
        (13, [1, 4, 8], -1),
        (11, [1, 4, 8], 2),
        (11, [1, 4, 8], -1),
        (9, [1, 3, 2, 8], 3),
        (11, [1, 1, 8], None),  # The block from axis 1 onwards is only the last dimension.
        (11, [1, 4, 1, 8], 2),
    ],
)
def test_onnx_softmax_last_axis(test_case_id, io_type, opset, shape, axis):
    attrs = {} if axis is None else {'axis': axis}
    model = _make_softmax_onnx(opset, shape, **attrs)
    hls_model = _convert_softmax(model, str(test_root_path / test_case_id), io_type)
    hls_model.compile()

    data = _softmax_input(shape)
    pred = hls_model.predict(data).reshape(shape)

    np.testing.assert_allclose(pred, _softmax_reference(data, opset, axis), rtol=0, atol=_SOFTMAX_ATOL)


@pytest.mark.parametrize(
    'opset,shape,axis',
    [
        (13, [1, 4, 8], 1),  # only axis 1 is normalized, which leaves 8 values interleaved
        (11, [1, 4, 8], None),  # the default axis is 1 and the whole 4x8 block is normalized
        (11, [1, 4, 8], 1),
    ],
)
def test_onnx_softmax_not_last_axis(test_case_id, opset, shape, axis):
    attrs = {} if axis is None else {'axis': axis}
    model = _make_softmax_onnx(opset, shape, **attrs)

    # io_parallel can normalize any slice of the input
    hls_model = _convert_softmax(model, str(test_root_path / test_case_id), 'io_parallel')
    hls_model.compile()
    data = _softmax_input(shape)
    pred = hls_model.predict(data).reshape(shape)
    np.testing.assert_allclose(pred, _softmax_reference(data, opset, axis), rtol=0, atol=_SOFTMAX_ATOL)

    # io_stream can only normalize the last dimension, so it has to refuse the model instead of changing the function
    with pytest.raises(ValueError, match='io_stream only supports softmax along the last axis'):
        _convert_softmax(model, str(test_root_path / f'{test_case_id}_stream'), 'io_stream')


@pytest.mark.parametrize('opset', [9, 13])
def test_onnx_softmax_batch_axis_is_rejected(test_case_id, opset):
    model = _make_softmax_onnx(opset, [1, 4, 8], axis=0)
    with pytest.raises(RuntimeError, match='batch dimension'):
        _convert_softmax(model, str(test_root_path / test_case_id), 'io_parallel')


@pytest.mark.parametrize('axis', [1, 2])
def test_onnx_legacy_softmax_channels_last(test_case_id, axis):
    shape = (1, 2, 3, 4)
    model = _make_softmax_onnx(11, shape, axis=axis)
    config = config_from_onnx_model(model, granularity='name', backend='Vivado', default_precision='fixed<24,8>')
    config['Model'].update(ChannelsLastConversion='full', TransposeOutputs=False)
    hls_model = convert_from_onnx_model(model, output_dir=str(test_root_path / test_case_id), hls_config=config)
    hls_model.compile()

    data = np.linspace(-1, 1, num=np.prod(shape), dtype=np.float32).reshape(shape)
    expected = np.moveaxis(_softmax_reference(data, 11, axis), 1, -1)
    pred = hls_model.predict(data).reshape(expected.shape)
    np.testing.assert_allclose(pred, expected, rtol=0, atol=0.01)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'batch,shape,slope_shape',
    [
        (1, (8,), (1,)),
        (1, (8,), (8,)),
        (1, (3, 4), (3, 1)),
        (1, (2, 3, 4), (2, 1, 1)),
        ('N', (2, 3, 4), (2, 1, 1)),
    ],
)
def test_onnx_prelu(test_case_id, backend, io_type, batch, shape, slope_shape):
    slope = (np.arange(1, np.prod(slope_shape) + 1) / 16).reshape(slope_shape).astype(np.float32)
    node = helper.make_node('PRelu', name='act', inputs=['global_in', 'slope'], outputs=['global_out'])
    graph = helper.make_graph(
        [node],
        'PReluGraph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [batch, *shape])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [batch, *shape])],
        [numpy_helper.from_array(slope, 'slope')],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7
    model = cleanup_model(ModelWrapper(model))
    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<32,12>', backend=backend)
    hls_model = convert_from_onnx_model(
        model, output_dir=str(test_root_path / test_case_id), hls_config=config, backend=backend, io_type=io_type
    )
    hls_model.compile()

    data = (np.random.default_rng(0).integers(-32, 32, (4, *shape)) / 32).astype(np.float32)
    expected = np.where(data < 0, slope * data, data)

    np.testing.assert_array_equal(hls_model.predict(data).reshape(expected.shape), expected)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_onnx_prelu_shared_slope(test_case_id, io_type):
    slope = np.array([0.5, 0.25, 0.125, 0.75], dtype=np.float32)
    graph = helper.make_graph(
        [
            helper.make_node('PRelu', name='act1', inputs=['global_in', 'slope'], outputs=['hidden']),
            helper.make_node('PRelu', name='act2', inputs=['hidden', 'slope'], outputs=['global_out']),
        ],
        'PReluGraph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, 4])],
        [numpy_helper.from_array(slope, 'slope')],
        # QONNX infers the shapes too, but gives each node its own copy of the slope
        value_info=[
            helper.make_tensor_value_info('hidden', TensorProto.FLOAT, [1, 4]),
            helper.make_tensor_value_info('slope', TensorProto.FLOAT, [4]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7
    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<32,12>', backend='Vitis')
    hls_model = convert_from_onnx_model(
        model, output_dir=str(test_root_path / test_case_id), hls_config=config, backend='Vitis', io_type=io_type
    )
    assert all(len(layer.inputs) == 1 for layer in hls_model.get_layers() if layer.class_name == 'PReLU')
    assert not any(layer.class_name == 'Constant' for layer in hls_model.get_layers())
    hls_model.compile()

    data = (np.random.default_rng(0).integers(-32, 32, (4, 4)) / 32).astype(np.float32)
    expected = np.where(data < 0, slope * slope * data, data)

    np.testing.assert_array_equal(hls_model.predict(data).reshape(expected.shape), expected)
