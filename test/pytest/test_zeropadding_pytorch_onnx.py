from pathlib import Path

import numpy as np
import pytest
import torch.nn as nn
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.core.onnx_exec import execute_onnx
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.util.cleanup import cleanup_model

from hls4ml.converters import convert_from_onnx_model, convert_from_pytorch_model
from hls4ml.utils.config import config_from_onnx_model, config_from_pytorch_model

test_root_path = Path(__file__).parent


def _make_constantpad_onnx_1d():
    input_tensor = helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, 2, 4])
    output_tensor = helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, 2, 9])
    pads_tensor = helper.make_tensor_value_info('pads', TensorProto.INT64, [6])
    value_tensor = helper.make_tensor_value_info('value', TensorProto.FLOAT, [])

    # Pads = [N_before, C_before, W_before, N_after, C_after, W_after]
    pads = [0, 0, 2, 0, 0, 3]

    pads_initializer = helper.make_tensor(name='pads', data_type=TensorProto.INT64, dims=[6], vals=pads)
    value_initializer = helper.make_tensor(name='value', data_type=TensorProto.FLOAT, dims=[], vals=[0.0])

    pad_node = helper.make_node(
        'Pad', name='const_pad', inputs=['global_in', 'pads', 'value'], outputs=['global_out'], mode='constant'
    )

    graph = helper.make_graph(
        nodes=[pad_node],
        name='Pad1DGraph',
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[pads_initializer, value_initializer],
        value_info=[pads_tensor, value_tensor],
    )

    model = helper.make_model(graph)

    return model


def test_constantpad_1d(test_case_id):
    class Pad1DModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad = nn.ConstantPad1d((2, 3), 0)  # pad 2 left, 3 right

        def forward(self, x):
            return self.pad(x)

    model = Pad1DModel()
    model.eval()
    config_pytorch = config_from_pytorch_model(model, (2, 4), channels_last_conversion='off')
    output_base = test_root_path / test_case_id
    hls_model_pytorch = convert_from_pytorch_model(model, output_dir=str(output_base / 'pytorch'), hls_config=config_pytorch)

    hls_model_pytorch.compile()

    pad1d_onnx = _make_constantpad_onnx_1d()

    config_onnx = config_from_onnx_model(pad1d_onnx)
    hls_model_onnx = convert_from_onnx_model(pad1d_onnx, output_dir=str(output_base / 'onnx'), hls_config=config_onnx)

    hls_model_onnx.compile()

    input_data = np.random.randn(10, 2, 4)
    pred_pytorch = hls_model_pytorch.predict(input_data)
    pred_onnx = hls_model_onnx.predict(input_data)

    np.testing.assert_allclose(pred_pytorch, pred_onnx, rtol=0, atol=1e-5)


def _make_constantpad_onnx_2d():
    input_tensor = helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, 2, 3, 4])
    output_tensor = helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, 2, 10, 7])
    pads_tensor = helper.make_tensor_value_info('pads', TensorProto.INT64, [8])
    value_tensor = helper.make_tensor_value_info('value', TensorProto.FLOAT, [])

    # Pads = [N_before, C_before, H_before, W_before, N_after, C_after, H_after, W_after]
    pads = [0, 0, 3, 1, 0, 0, 4, 2]

    pads_initializer = helper.make_tensor(name='pads', data_type=TensorProto.INT64, dims=[8], vals=pads)
    value_initializer = helper.make_tensor(name='value', data_type=TensorProto.FLOAT, dims=[], vals=[0.0])

    pad_node = helper.make_node(
        'Pad', name='const_pad', inputs=['global_in', 'pads', 'value'], outputs=['global_out'], mode='constant'
    )

    graph = helper.make_graph(
        nodes=[pad_node],
        name='Pad2DGraph',
        inputs=[input_tensor],
        outputs=[output_tensor],
        initializer=[pads_initializer, value_initializer],
        value_info=[pads_tensor, value_tensor],
    )

    model = helper.make_model(graph)

    return model


def test_constantpad_2d(test_case_id):
    class Pad2DModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.pad = nn.ConstantPad2d((1, 2, 3, 4), 0)  # left, right, top, bottom

        def forward(self, x):
            return self.pad(x)

    model = Pad2DModel()
    model.eval()
    config_pytorch = config_from_pytorch_model(model, (2, 3, 4), channels_last_conversion='off')
    output_base = test_root_path / test_case_id
    hls_model_pytorch = convert_from_pytorch_model(model, output_dir=str(output_base / 'pytorch'), hls_config=config_pytorch)

    hls_model_pytorch.compile()

    pad2d_onnx = _make_constantpad_onnx_2d()

    config_onnx = config_from_onnx_model(pad2d_onnx)
    hls_model_onnx = convert_from_onnx_model(pad2d_onnx, output_dir=str(output_base / 'onnx'), hls_config=config_onnx)

    hls_model_onnx.compile()

    input_data = np.random.randn(10, 2, 3, 4)
    pred_pytorch = hls_model_pytorch.predict(input_data)
    pred_onnx = hls_model_onnx.predict(input_data)

    np.testing.assert_allclose(pred_pytorch, pred_onnx, rtol=0, atol=1e-5)


def _make_pad_conv_onnx(pads, pad_first):
    shape = (2, 5, 6)
    rng = np.random.default_rng(0)
    weight = (rng.integers(-32, 32, (2, 2, 3, 3)) / 32).astype(np.float32)
    padded = [s + pads[i + 1] + pads[i + 5] for i, s in enumerate(shape)]
    out_shape = [2 if pad_first else padded[0], padded[1] - 2, padded[2] - 2]

    conv_io, pad_io = [('padded', 'global_out'), ('global_in', 'padded')]
    if not pad_first:
        conv_io, pad_io = [('global_in', 'conv_out'), ('conv_out', 'global_out')]
    conv = helper.make_node(
        'Conv',
        [conv_io[0], 'W'],
        [conv_io[1]],
        name='conv',
        kernel_shape=[3, 3],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 1],
        group=1,
    )
    pad = helper.make_node('Pad', [pad_io[0], 'pads'], [pad_io[1]], name='pad', mode='constant')
    graph = helper.make_graph(
        [pad, conv] if pad_first else [conv, pad],
        'PadConvGraph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, *shape])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, *out_shape])],
        [numpy_helper.from_array(weight, 'W'), numpy_helper.from_array(np.array(pads, dtype=np.int64), 'pads')],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7
    return cleanup_model(ModelWrapper(model))


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('pad_first', [True, False])
@pytest.mark.parametrize('pads', [[0, 0, 1, 2, 0, 0, 0, 3], [0, 0, 1, 0, 0, 0, 2, 0], [0, 0, 0, 1, 0, 0, 0, 2]])
def test_onnx_pad_with_conv(test_case_id, backend, pad_first, pads):
    """The Pad stays channels-first when QONNX converts the Conv to channels-last."""
    model = _make_pad_conv_onnx(pads, pad_first)
    data = (np.random.default_rng(1).integers(-32, 32, (1, 2, 5, 6)) / 32).astype(np.float32)
    expected = execute_onnx(model, {'global_in': data})['global_out']

    model = cleanup_model(model.transform(ConvertToChannelsLastAndClean()))
    config = config_from_onnx_model(model, granularity='name', default_precision='fixed<32,12>', backend=backend)
    hls_model = convert_from_onnx_model(
        model, output_dir=str(test_root_path / test_case_id), hls_config=config, backend=backend, io_type='io_parallel'
    )
    hls_model.compile()

    np.testing.assert_array_equal(hls_model.predict(data).reshape(expected.shape), expected)


def test_onnx_pad_channels_rejected(test_case_id):
    model = _make_pad_conv_onnx([0, 1, 1, 1, 0, 0, 1, 1], pad_first=False)
    model = cleanup_model(model.transform(ConvertToChannelsLastAndClean()))
    with pytest.raises(RuntimeError, match='batch or channel dimension'):
        config = config_from_onnx_model(model, backend='Vitis')
        convert_from_onnx_model(
            model, output_dir=str(test_root_path / test_case_id), hls_config=config, backend='Vitis', io_type='io_parallel'
        )
