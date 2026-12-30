"""Test that reshape is properly handled by optimizers."""

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

import hls4ml

test_root_path = Path(__file__).parent


def randX(batch_size, N):
    return np.random.rand(batch_size, N)


@pytest.fixture(scope='module')
def randX_20_10():
    return randX(20, 10)


@pytest.mark.parametrize('backend', ['Vivado', 'Catapult', 'Altera', 'XLS'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_reshape_parallel(test_case_id, randX_20_10, backend, io_type):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.Input(shape=(10,)),
            tf.keras.layers.Dense(10 * 3),
            tf.keras.layers.Reshape((10, 3)),
            tf.keras.layers.ReLU(),
        ]
    )
    model.compile(optimizer='adam', loss='mse')
    config = hls4ml.utils.config_from_keras_model(model, default_precision='fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()

    X = randX_20_10
    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    # check that the values are close
    np.testing.assert_allclose(y_qkeras.ravel(), y_hls4ml.ravel(), atol=0.02)


def _reshape_model(kind):
    inp = tf.keras.layers.Input(shape=(4, 4, 2))
    if kind == 'only_flatten':
        return tf.keras.Model(inp, tf.keras.layers.Flatten()(inp))

    x = tf.keras.layers.Conv2D(3, 2, activation='relu')(inp)
    if kind == 'last_layer':
        outputs = [x, tf.keras.layers.Flatten()(x)]
    elif kind == 'two_reshapes':
        outputs = [tf.keras.layers.Flatten()(x), tf.keras.layers.Reshape((3, 9))(x)]
    elif kind == 'used_later':
        flat = tf.keras.layers.Flatten()(x)
        outputs = [x, flat, tf.keras.layers.Dense(2)(flat)]
    elif kind == 'chain_used_later':
        flat = tf.keras.layers.Flatten()(tf.keras.layers.Reshape((9, 3))(x))
        outputs = [flat, tf.keras.layers.Dense(2)(flat)]
    return tf.keras.Model(inp, outputs)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera', 'XLS'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('kind', ['last_layer', 'two_reshapes', 'used_later', 'chain_used_later', 'only_flatten'])
def test_reshape_as_output(test_case_id, kind, backend, io_type):
    """A reshape can be a model output when its input is a model input or output too."""
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    model = _reshape_model(kind)
    config = hls4ml.utils.config_from_keras_model(model, default_precision='fixed<32,16>', backend=backend)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), io_type=io_type, backend=backend
    )
    hls_model.compile()

    X = np.random.rand(20, 4, 4, 2)
    y_keras = model.predict(X)
    y_hls4ml = hls_model.predict(X)
    if kind == 'only_flatten':
        y_keras, y_hls4ml = [y_keras], [y_hls4ml]

    assert len(y_hls4ml) == len(y_keras)
    for y_hls, y_ref in zip(y_hls4ml, y_keras):
        np.testing.assert_allclose(y_hls.reshape(y_ref.shape), y_ref, rtol=0, atol=5e-3)
