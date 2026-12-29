from pathlib import Path

import numpy as np
import pytest
from tensorflow.keras.layers import AveragePooling1D, AveragePooling2D, MaxPooling1D, MaxPooling2D
from tensorflow.keras.models import Sequential

import hls4ml

test_root_path = Path(__file__).parent

atol = 5e-3


# XLS tests are slow due to big IR size, we reduce dimensions to make it faster.
def in_shape(backend):
    if backend == 'XLS':
        return 17
    return 124


def in_filt(backend):
    if backend == 'XLS':
        return 3
    return 5


def input_shape_1d(backend):
    return (in_shape(backend), in_filt(backend))


@pytest.fixture()
def data_1d(backend):
    return np.random.rand(100, *input_shape_1d(backend))


@pytest.fixture()
def keras_model_1d(request, backend):
    model_type = request.param['model_type']
    pads = request.param['padding']
    strides = request.param.get('strides', None)
    input_shape = input_shape_1d(backend)
    model = Sequential()
    if model_type == 'avg':
        model.add(AveragePooling1D(pool_size=3, input_shape=input_shape, padding=pads, strides=strides))
    elif model_type == 'max':
        model.add(MaxPooling1D(pool_size=3, input_shape=input_shape, padding=pads))
    model.compile()
    return model, model_type, pads, strides


@pytest.mark.parametrize('backend', ['Vitis', 'Vivado', 'Catapult', 'Altera', 'XLS'])
@pytest.mark.parametrize(
    'keras_model_1d',
    [
        {'model_type': 'max', 'padding': 'valid', 'strides': None},
        {'model_type': 'max', 'padding': 'same', 'strides': None},
        {'model_type': 'avg', 'padding': 'valid', 'strides': None},
        {'model_type': 'avg', 'padding': 'same', 'strides': None},
        {'model_type': 'max', 'padding': 'same', 'strides': 4},
        {'model_type': 'avg', 'padding': 'valid', 'strides': 1},
    ],
    ids=[
        'model_type-max-padding-valid',
        'model_type-max-padding-same',
        'model_type-avg-padding-valid',
        'model_type-avg-padding-same',
        'model_type-max-padding-same-strides-4',
        'model_type-avg-padding-valid-strides-1',
    ],
    indirect=True,
)
@pytest.mark.parametrize('io_type', ['io_parallel'])
def test_pool1d(test_case_id, backend, keras_model_1d, data_1d, io_type):
    model, model_type, padding, strides = keras_model_1d

    config = hls4ml.utils.config_from_keras_model(
        model, default_precision='ap_fixed<32,9>', granularity='name', backend=backend
    )

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        io_type=io_type,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
    )
    hls_model.compile()

    y_keras = model.predict(data_1d)
    y_hls = hls_model.predict(data_1d).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=atol, verbose=True)


@pytest.mark.parametrize('backend', ['Vitis', 'Vivado', 'Catapult', 'Altera'])
@pytest.mark.parametrize(
    'keras_model_1d',
    [
        {'model_type': 'max', 'padding': 'valid'},
        {'model_type': 'avg', 'padding': 'valid'},
    ],
    ids=[
        'model_type-max-padding-valid',
        'model_type-avg-padding-valid',
    ],
    indirect=True,
)
@pytest.mark.parametrize('io_type', ['io_stream'])
def test_pool1d_stream(test_case_id, backend, keras_model_1d, data_1d, io_type):
    model, model_type, padding, _ = keras_model_1d

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<32,9>', granularity='name')

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        io_type=io_type,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
    )
    hls_model.compile()

    y_keras = model.predict(data_1d)
    y_hls = hls_model.predict(data_1d).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=atol, verbose=True)


def input_shape_2d(backend):
    return (in_shape(backend), in_shape(backend), in_filt(backend))


@pytest.fixture()
def data_2d(backend):
    return np.random.rand(100, *input_shape_2d(backend))


@pytest.fixture()
def keras_model_2d(request, backend):
    model_type = request.param['model_type']
    pads = request.param['padding']
    strides = request.param.get('strides', None)
    input_shape = input_shape_2d(backend)
    model = Sequential()
    if model_type == 'avg':
        model.add(AveragePooling2D(input_shape=input_shape, padding=pads, strides=strides))
    elif model_type == 'max':
        model.add(MaxPooling2D(input_shape=input_shape, padding=pads, strides=strides))
    model.compile()
    return model, model_type, pads, strides


@pytest.mark.parametrize('backend', ['Vitis', 'Vivado', 'Catapult', 'Altera', 'XLS'])
@pytest.mark.parametrize(
    'keras_model_2d',
    [
        {'model_type': 'max', 'padding': 'valid', 'strides': None},
        {'model_type': 'max', 'padding': 'same', 'strides': None},
        {'model_type': 'avg', 'padding': 'valid', 'strides': None},
        {'model_type': 'avg', 'padding': 'same', 'strides': None},
        {'model_type': 'max', 'padding': 'same', 'strides': (4, 2)},
        {'model_type': 'avg', 'padding': 'valid', 'strides': (1, 3)},
    ],
    ids=[
        'model_type-max-padding-valid',
        'model_type-max-padding-same',
        'model_type-avg-padding-valid',
        'model_type-avg-padding-same',
        'model_type-max-padding-same-strides-4',
        'model_type-avg-padding-valid-strides-1',
    ],
    indirect=True,
)
@pytest.mark.parametrize('io_type', ['io_parallel'])
def test_pool2d(test_case_id, backend, keras_model_2d, data_2d, io_type):
    model, model_type, padding, strides = keras_model_2d

    config = hls4ml.utils.config_from_keras_model(
        model, default_precision='ap_fixed<32,9>', granularity='name', backend=backend
    )

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        io_type=io_type,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
    )
    hls_model.compile()

    y_keras = model.predict(data_2d)
    y_hls = hls_model.predict(data_2d).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=atol, verbose=True)


@pytest.mark.parametrize('backend', ['Vitis', 'Vivado', 'Catapult', 'Altera'])
@pytest.mark.parametrize(
    'keras_model_2d',
    [
        {'model_type': 'max', 'padding': 'valid'},
        {'model_type': 'avg', 'padding': 'valid'},
    ],
    ids=[
        'model_type-max-padding-valid',
        'model_type-avg-padding-valid',
    ],
    indirect=True,
)
@pytest.mark.parametrize('io_type', ['io_stream'])
def test_pool2d_stream(test_case_id, backend, keras_model_2d, data_2d, io_type):
    model, model_type, padding, _ = keras_model_2d

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<32,9>', granularity='name')

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        io_type=io_type,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
    )
    hls_model.compile()

    y_keras = model.predict(data_2d)
    y_hls = hls_model.predict(data_2d).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=atol, verbose=True)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'precision, granularity, low, high',
    [
        ('fixed<16,6>', 'name', 20, 31),
        ('fixed<16,6>', 'name', -31, -20),
        ('fixed<16,6>', 'model', 25, 31),
        ('ufixed<8,4>', 'name', 8, 15),
        ('fixed<8,4,RND,SAT>', 'name', 5, 7),
    ],
    ids=['signed', 'signed-negative', 'signed-model', 'unsigned', 'signed-rnd-sat'],
)
@pytest.mark.parametrize(
    'layer, input_shape',
    [(AveragePooling1D, (12, 2)), (AveragePooling2D, (6, 6, 2))],
    ids=['1d', '2d'],
)
def test_catapult_average_pool_sum_width(test_case_id, layer, input_shape, precision, granularity, low, high, io_type):
    """The sum over the pooling window does not fit in the input type, only the average does."""
    model = Sequential([layer(pool_size=3, input_shape=input_shape)])
    # Multiples of 1/4 are exact in all the tested types
    data = np.random.default_rng(0).integers(4 * low, 4 * high + 1, size=(10, *input_shape)).astype(np.float32) / 4

    config = hls4ml.utils.config_from_keras_model(
        model, default_precision=precision, granularity=granularity, backend='Catapult'
    )
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        io_type=io_type,
        output_dir=str(test_root_path / test_case_id),
        backend='Catapult',
    )
    hls_model.compile()

    y_keras = model.predict(data)
    y_hls = hls_model.predict(data).reshape(y_keras.shape)
    lsb = 2.0**-4 if '<8,4' in precision else 2.0**-10
    np.testing.assert_allclose(y_hls, y_keras, rtol=0, atol=1.01 * lsb)


def test_vitis_pooling2d_stream_line_buffer_depth(tmp_path):
    """Regression for the Vitis 2025.1 2x2 pooling line-buffer synthesis workaround."""
    model = Sequential([MaxPooling2D(pool_size=2, input_shape=(8, 8, 1))])
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vitis')
    output_dir = tmp_path / 'pooling2d_vitis'
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        io_type='io_stream',
        backend='Vitis',
        output_dir=str(output_dir),
    )
    hls_model.write()

    header = (output_dir / 'firmware' / 'nnet_utils' / 'nnet_pooling_stream.h').read_text()
    # The function argument and the actual static buffer must use the same bound.
    # A single-row declaration is the synthesis trigger reported in issue #1592.
    assert header.count('line_buffer[MAX(CONFIG_T::pool_height - 1, 2)]') == 2
