import math
import warnings
from pathlib import Path

import numpy as np
import pytest
from tensorflow.keras.layers import (
    AveragePooling1D,
    AveragePooling2D,
    BatchNormalization,
    Conv1D,
    Conv2D,
    Dense,
    Flatten,
    ReLU,
    SeparableConv1D,
    SeparableConv2D,
    Softmax,
)
from tensorflow.keras.models import Sequential

import hls4ml
import hls4ml.model.layers
from hls4ml.model.optimizer.passes.infer_precision import _get_precision_from_constant
from hls4ml.model.types import RoundingMode, SaturationMode

test_root_path = Path(__file__).parent


# XLS tests are slow due to big IR size, we reduce dimensions to make it faster.
def in_height(backend):
    if backend == 'XLS':
        return 8
    return 10


def in_width(backend):
    if backend == 'XLS':
        return 8
    return 12


def in_feat(backend):
    if backend == 'XLS':
        return 2
    return 4


def input_shape_1d(backend):
    return (in_feat(backend),)


def input_shape_2d(backend):
    return in_width(backend), in_feat(backend)


def input_shape_3d(backend):
    return in_height(backend), in_width(backend), in_feat(backend)


@pytest.fixture()
def data_1d(backend):
    X = np.random.rand(100, *input_shape_1d(backend))
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    return X


@pytest.fixture()
def data_2d(backend):
    X = np.random.rand(100, *input_shape_2d(backend))
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    return X


@pytest.fixture()
def data_3d(backend):
    X = np.random.rand(100, *input_shape_3d(backend))
    return X


@pytest.fixture()
def keras_model_dense(backend):
    model = Sequential()
    model.add(Dense(8, activation='relu', input_shape=input_shape_1d(backend), name='first_layer'))
    model.add(BatchNormalization(name='first_bn'))
    model.add(Dense(6, activation='relu', name='middle_layer'))
    model.add(BatchNormalization(name='middle_bn'))
    model.add(Dense(4, activation='relu', name='last_layer'))
    model.compile()
    return model


@pytest.fixture()
def keras_model_conv1d(backend):
    model = Sequential()
    model.add(Conv1D(8, kernel_size=3, activation='linear', name='first_layer', input_shape=input_shape_2d(backend)))
    model.add(AveragePooling1D(pool_size=2, name='first_pool'))
    model.add(ReLU(name='first_act'))
    model.add(Conv1D(4, kernel_size=2, activation='relu', name='middle_layer'))
    model.add(Conv1D(4, kernel_size=1, activation='relu', name='last_layer'))  # Will become PointwiseConv1D
    model.add(Flatten())
    model.add(Dense(4, activation='relu'))
    model.compile()
    return model


@pytest.fixture()
def keras_model_conv2d(backend):
    model = Sequential()
    model.add(Conv2D(8, kernel_size=(3, 3), activation='linear', name='first_layer', input_shape=input_shape_3d(backend)))
    model.add(AveragePooling2D(pool_size=(2, 2), name='first_pool'))
    model.add(ReLU(name='first_act'))
    model.add(Conv2D(4, kernel_size=(3, 3), activation='relu', name='middle_layer'))
    model.add(Conv2D(4, kernel_size=(1, 1), activation='relu', name='last_layer'))  # Will become PointwiseConv2D
    model.add(Flatten())
    model.add(Dense(4, activation='relu'))
    model.compile()
    return model


@pytest.fixture()
def keras_model_sepconv1d(backend):
    model = Sequential()
    model.add(
        SeparableConv1D(8, kernel_size=3, activation='linear', name='first_layer', input_shape=input_shape_2d(backend))
    )
    model.add(AveragePooling1D(pool_size=2, name='first_pool'))
    model.add(ReLU(name='first_act'))
    model.add(Conv1D(4, kernel_size=2, activation='relu', name='middle_layer'))
    model.add(Conv1D(4, kernel_size=1, activation='relu', name='last_layer'))  # Will become PointwiseConv1D
    model.add(Flatten())
    model.add(Dense(4, activation='relu'))
    model.compile()
    return model


@pytest.fixture()
def keras_model_sepconv2d(backend):
    model = Sequential()
    model.add(
        SeparableConv2D(8, kernel_size=(3, 3), activation='linear', name='first_layer', input_shape=input_shape_3d(backend))
    )
    model.add(AveragePooling2D(pool_size=(2, 2), name='first_pool'))
    model.add(ReLU(name='first_act'))
    model.add(Conv2D(4, kernel_size=(3, 3), activation='relu', name='middle_layer'))
    model.add(Conv2D(4, kernel_size=(1, 1), activation='relu', name='last_layer'))  # Will become PointwiseConv2D
    model.add(Flatten())
    model.add(Dense(4, activation='relu'))
    model.compile()
    return model


@pytest.mark.parametrize('io_type', ['io_stream', 'io_parallel'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'XLS'])
@pytest.mark.parametrize('model_type', ['conv1d', 'conv2d'])
def test_auto_precision_conv(
    test_case_id, keras_model_conv1d, keras_model_conv2d, data_2d, data_3d, model_type, io_type, backend
):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    if model_type == 'conv1d':
        model = keras_model_conv1d
        data = data_2d
    else:
        model = keras_model_conv2d
        data = data_3d

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<16,6>', granularity='model')
    config['LayerName'] = {
        # Infer all types of these layers
        'first_layer': {
            'Precision': 'auto',
        },
        'first_pool': {
            'Precision': 'auto',
        },
        # Infer only a few specific types for these layers
        'middle_layer': {
            'Precision': {
                'accum': 'auto',
                'weight': 'auto',
            },
        },
        'last_layer': {
            'Precision': {
                'result': 'auto',
            },
        },
    }

    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, io_type=io_type, output_dir=odir, backend=backend
    )

    # Compile will fail if there are still UnspecifiedPrecisionTypes in the model
    hls_model.compile()

    # Predict
    y_keras = model.predict(data).flatten()
    y_hls = hls_model.predict(data).flatten()
    np.testing.assert_allclose(y_keras, y_hls, rtol=2e-2, atol=5e-2, verbose=True)


@pytest.mark.parametrize('io_type', ['io_stream'])  # Until we implement SeparableConv1D/2D for io_parallel
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('model_type', ['sepconv1d', 'sepconv2d'])
def test_auto_precision_sepconv(
    test_case_id, keras_model_sepconv1d, keras_model_sepconv2d, data_2d, data_3d, model_type, io_type, backend
):
    if model_type == 'sepconv1d':
        model = keras_model_sepconv1d
        data = data_2d
    else:
        model = keras_model_sepconv2d
        data = data_3d

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<16,6>', granularity='model')
    config['LayerName'] = {
        # Infer all types of these layers
        'first_layer': {
            'Precision': 'auto',
        },
        'first_pool': {
            'Precision': 'auto',
        },
        # Infer only a few specific types for these layers
        'middle_layer': {
            'Precision': {
                'accum': 'auto',
                'weight': 'auto',
            },
        },
        'last_layer': {
            'Precision': {
                'result': 'auto',
            },
        },
    }
    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, io_type=io_type, output_dir=odir, backend=backend
    )

    # Compile will fail if there are still UnspecifiedPrecisionTypes in the model
    hls_model.compile()

    # Predict
    y_keras = model.predict(data).flatten()
    y_hls = hls_model.predict(data).flatten()
    np.testing.assert_allclose(y_keras, y_hls, rtol=2e-2, atol=5e-2, verbose=True)


@pytest.mark.parametrize('io_type', ['io_stream', 'io_parallel'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'XLS'])
def test_auto_precision_dense(test_case_id, keras_model_dense, data_1d, io_type, backend):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    model = keras_model_dense
    data = data_1d

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<16,6>', granularity='model')
    config['LayerName'] = {
        # Infer all types of these layers
        'first_layer': {
            'Precision': 'auto',
        },
        'first_bn': {
            'Precision': 'auto',
        },
        # Infer only a few specific types for these layers
        'middle_layer': {
            'Precision': {
                'accum': 'auto',
                'weight': 'auto',
            },
        },
        'last_layer': {
            'Precision': {
                'result': 'auto',
            },
        },
    }
    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, io_type=io_type, output_dir=odir, backend=backend
    )

    # Compile will fail if there are still UnspecifiedPrecisionTypes in the model
    hls_model.compile()

    # Predict
    y_keras = model.predict(data).flatten()
    y_hls = hls_model.predict(data).flatten()
    np.testing.assert_allclose(y_keras, y_hls, rtol=2e-2, atol=5e-2, verbose=True)


def test_auto_precision_weight_rounding(test_case_id):
    """Weights that fall back to the default precision should round and saturate."""
    model = Sequential()
    model.add(Dense(2, input_shape=(1,), name='first_layer'))
    model.compile()
    lsb = 2**-10
    model.get_layer('first_layer').set_weights([np.array([[0.75 * lsb, 40.0]]), np.zeros(2)])

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<16,6>', granularity='model')
    config['LayerName'] = {'first_layer': {'Precision': {'weight': 'auto', 'bias': 'auto'}}}
    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=odir, backend='Vivado')

    layer = hls_model.graph['first_layer']
    for type_name in ('weight_t', 'bias_t'):
        precision = layer.types[type_name].precision
        assert (precision.width, precision.integer, precision.signed) == (16, 6, True)
        assert precision.rounding_mode == RoundingMode.RND_CONV
        assert precision.saturation_mode == SaturationMode.SAT
    assert layer.get_output_variable().type.precision.rounding_mode == RoundingMode.TRN

    hls_model.compile()
    y_hls = hls_model.predict(np.ones((1, 1))).flatten()
    np.testing.assert_array_equal(y_hls, [lsb, 32 - lsb])


@pytest.mark.parametrize('width_warn, expect_warning', [(32, True), (64, False)])
def test_auto_precision_width_warning(test_case_id, width_warn, expect_warning):
    """A warning is issued when an inferred precision is wider than precision_width_warning."""
    model = Sequential()
    model.add(Dense(8, input_shape=(16,), name='first_layer'))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, default_precision='ap_fixed<16,6>', granularity='name', backend='Vivado', precision_width_warning=width_warn
    )
    config['LayerName']['first_layer']['Precision']['weight'] = 'ap_fixed<16,6>'
    config['LayerName']['first_layer']['Precision']['bias'] = 'ap_fixed<16,6>'
    odir = str(test_root_path / test_case_id)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=odir, backend='Vivado')
    width_warnings = [w for w in record if f'wider than {width_warn} bits' in str(w.message)]

    assert hls_model.graph['first_layer'].types['accum_t'].precision.width > 32
    assert bool(width_warnings) == expect_warning
    if expect_warning:
        assert any('accum_t of first_layer' in str(w.message) for w in width_warnings)


@pytest.mark.parametrize(
    'val, expected_width',
    [
        (0, 1),
        (-1024, 1),
        (1024, 1),
        (0.03125, 1),
        (-0.03125, 1),
        (1.25, 3),
        (-1.25, 4),
        (1.1, 8),
        (-1.1, 9),
    ],
)
def test_precision_from_constant_unit(val, expected_width):
    """Test determining precision needed for a constant."""
    max_width = 8
    fp = _get_precision_from_constant(val, max_width)

    assert fp.min <= val <= fp.max
    assert fp.width == expected_width
    assert fp.signed == (val < 0)

    quantum = 2.0**-fp.fractional
    if expected_width < max_width:
        assert val % quantum == 0


@pytest.mark.parametrize('n_in', [4, 8, 16])
@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
def test_auto_precision_softmax(test_case_id, n_in, backend):
    """Test that auto accumulator precision is correctly inferred for softmax layers."""
    model = Sequential()
    model.add(Softmax(input_shape=(n_in,)))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, backend=backend, granularity='name')

    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=odir, backend=backend)

    # Find the Softmax layer and verify accum_t precision
    softmax_layer = next((layer for layer in hls_model.get_layers() if isinstance(layer, hls4ml.model.layers.Softmax)), None)
    assert softmax_layer is not None, 'No Softmax layer found in converted model'

    accum_t = softmax_layer.types['accum_t'].precision
    exp_table_t = softmax_layer.types['exp_table_t'].precision

    ceillog = math.ceil(math.log2(n_in))
    expected_width = exp_table_t.width + ceillog
    expected_integer = exp_table_t.integer + ceillog
    expected_signed = exp_table_t.signed

    assert accum_t.width == expected_width, f'Expected accum_t width {expected_width}, got {accum_t.width} (n_in={n_in})'
    assert accum_t.integer == expected_integer, (
        f'Expected accum_t integer {expected_integer}, got {accum_t.integer} (n_in={n_in})'
    )
    assert accum_t.signed == expected_signed, (
        f'Expected accum_t signed={expected_signed}, got {accum_t.signed} (n_in={n_in})'
    )
