from pathlib import Path

import numpy as np
import pytest
from tensorflow.keras.layers import BatchNormalization, DepthwiseConv1D, DepthwiseConv2D, Input
from tensorflow.keras.models import Model, Sequential

import hls4ml

test_root_path = Path(__file__).parent

in_shape = 16
atol = 5e-3


@pytest.fixture(scope='module')
def data():
    np.random.seed(0)
    X = np.random.rand(100, in_shape)
    return X


@pytest.fixture(scope='module')
def model(request):
    model = Sequential()
    model.add(BatchNormalization(input_shape=(in_shape,), center=request.param, scale=request.param))
    model.compile()
    return model


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera'])
@pytest.mark.parametrize('model', [True, False], indirect=True)
def test_batchnorm(test_case_id, model, data, backend, io_type):
    default_precision = 'fixed<32, 1>'

    config = hls4ml.utils.config_from_keras_model(
        model, default_precision=default_precision, granularity='name', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, backend=backend, hls_config=config, io_type=io_type, output_dir=output_dir
    )
    hls_model.compile()

    # Predict
    y_keras = np.squeeze(model.predict(data))
    y_hls = hls_model.predict(data)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=atol, verbose=True)


@pytest.mark.parametrize('layer', [DepthwiseConv1D, DepthwiseConv2D])
def test_batchnorm_after_depthwise(test_case_id, layer):
    """A batch normalization after a depthwise convolution, which hls4ml folds into the convolution."""

    input_shape = (8, 3) if layer is DepthwiseConv1D else (8, 8, 3)
    model = Sequential([layer(3, input_shape=input_shape), BatchNormalization()])
    rng = np.random.default_rng(0)
    model.layers[0].set_weights([rng.uniform(-1, 1, w.shape) for w in model.layers[0].get_weights()])
    model.layers[1].set_weights(
        [rng.uniform(0.5, 1.5, 3), rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3), rng.uniform(0.5, 1.5, 3)]
    )

    config = hls4ml.utils.config_from_keras_model(
        model, default_precision='fixed<24,8>', granularity='name', backend='Vitis'
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, backend='Vitis', hls_config=config, output_dir=output_dir)
    hls_model.compile()
    assert 'BatchNormalization' not in [node.class_name for node in hls_model.graph.values()]

    X = rng.uniform(-1, 1, (100, *input_shape))
    y_keras = model.predict(X)
    y_hls = hls_model.predict(X).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=1e-3)


def test_batchnorm_rejects_non_channel_axis(test_case_id):
    """Normalization along an axis other than the channel axis was silently misparsed."""
    model = Sequential()
    model.add(BatchNormalization(axis=1, input_shape=(8, 4)))
    model.compile()

    with pytest.raises(NotImplementedError, match='axis'):
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vivado'
        )


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera'])
def test_fused_batchnorm_model_output(test_case_id, backend):
    """Two consecutive batch normalizations are fused into one, which must not remove the first when it is also a
    model output."""
    inp = Input((4,))
    x = BatchNormalization(name='bn1')(inp)
    model = Model(inp, [x, BatchNormalization(name='bn2')(x)])
    rng = np.random.default_rng(0)
    for layer in model.layers[1:]:
        layer.set_weights([rng.uniform(0.5, 2, 4), rng.uniform(-1, 1, 4), rng.uniform(-1, 1, 4), rng.uniform(0.5, 2, 4)])

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    # Only a batch normalization without a result type is fused into the next one
    config['LayerName']['bn1']['Precision']['result'] = 'auto'
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, backend=backend, hls_config=config, output_dir=output_dir)
    hls_model.compile()

    X = rng.uniform(-2, 2, (100, 4))
    for y_keras, y_hls in zip(model.predict(X), hls_model.predict(X)):
        np.testing.assert_allclose(y_keras, y_hls.reshape(y_keras.shape), rtol=0, atol=atol)
