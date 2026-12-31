from pathlib import Path

import numpy as np
import pytest
import qonnx.core.onnx_exec as oxe
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.util.cleanup import cleanup_model
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.models import Sequential

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('input_shape', [(6, 6, 2), (8, 5, 2), (5, 8, 2)])
def test_winograd_conv2d(test_case_id, input_shape):
    """The Winograd kernel must give the same result for square and non-square outputs."""
    model = Sequential()
    model.add(Conv2D(3, (3, 3), padding='same', input_shape=input_shape))
    model.compile()

    X = np.random.rand(20, *input_shape)
    y_keras = model.predict(X)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', default_precision='fixed<16,6>')
    config['Model']['ConvImplementation'] = 'winograd'
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend='Altera', io_type='io_parallel'
    )
    conv = list(hls_model.get_layers())[1]
    assert conv.get_attr('_winograd_transformation_applied')

    hls_model.compile()
    y_hls = hls_model.predict(X).reshape(y_keras.shape)
    np.testing.assert_allclose(y_hls, y_keras, rtol=0, atol=0.05)


def test_combination_conv2d_uneven_padding(test_case_id):
    """With uneven padding the weights are not transformed for Winograd, so 'combination' must use im2col."""
    rng = np.random.default_rng(0)
    weight = rng.uniform(-1, 1, (3, 2, 3, 3)).astype(np.float32)
    bias = rng.uniform(-1, 1, 3).astype(np.float32)
    # pads: top, left, bottom, right
    conv = helper.make_node(
        'Conv',
        ['inp', 'W', 'B'],
        ['out'],
        name='conv',
        kernel_shape=[3, 3],
        pads=[0, 0, 1, 1],
        strides=[1, 1],
        dilations=[1, 1],
        group=1,
    )
    graph = helper.make_graph(
        [conv],
        'UnevenPaddingConv',
        [helper.make_tensor_value_info('inp', TensorProto.FLOAT, [1, 2, 6, 6])],
        [helper.make_tensor_value_info('out', TensorProto.FLOAT, [1, 3, 5, 5])],
        initializer=[numpy_helper.from_array(weight, 'W'), numpy_helper.from_array(bias, 'B')],
    )
    model = cleanup_model(ModelWrapper(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])))
    model = cleanup_model(model.transform(ConvertToChannelsLastAndClean()))

    X = rng.uniform(-1, 1, model.get_tensor_shape(model.graph.input[0].name)).astype(np.float32)
    y_onnx = oxe.execute_onnx(model, {model.graph.input[0].name: X})[model.graph.output[0].name]

    config = hls4ml.utils.config_from_onnx_model(
        model, granularity='name', backend='Altera', default_precision='fixed<16,6>'
    )
    config['Model']['ConvImplementation'] = 'combination'
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, hls_config=config, output_dir=output_dir, backend='Altera', io_type='io_parallel'
    )
    conv = next(layer for layer in hls_model.get_layers() if layer.class_name == 'Conv2D')
    assert not conv.get_attr('_winograd_transformation_applied', False)

    hls_model.compile()
    y_hls = hls_model.predict(X).reshape(y_onnx.shape)
    np.testing.assert_allclose(y_hls, y_onnx, rtol=0, atol=0.05)
