from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Add, Average, Concatenate, Dot, Input, Maximum, Minimum, Multiply, Subtract

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('merge_layer', [Add, Average, Maximum, Minimum, Multiply, Subtract])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'Catapult', 'XLS'])
@pytest.mark.parametrize('swap_inputs', [True, False])
def test_merge(test_case_id, merge_layer, io_type, backend, swap_inputs):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    input_shape = (10, 10, 3)

    in1 = Input(shape=input_shape, name='inp1')
    in2 = Input(shape=input_shape, name='inp2')
    if swap_inputs:
        out = merge_layer()([in2, in1])
    else:
        out = merge_layer()([in1, in2])

    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)
    model.compile()

    output_dir = str(test_root_path / test_case_id)

    config = {'Model': {'Precision': 'fixed<32,16>', 'ReuseFactor': 1}, 'LayerName': {'inp2': {'Precision': 'fixed<32,15>'}}}

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape)
    X_input2 = np.random.rand(100, *input_shape)

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('axes', [1])
@pytest.mark.parametrize('io_type', ['io_parallel'])  # No io_stream implementation yet
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'XLS'])
def test_dot(test_case_id, axes, io_type, backend):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    # Only 1D implemented
    input_shape = (10,)

    in1 = Input(shape=input_shape)
    in2 = Input(shape=input_shape)
    out = Dot(axes=axes)([in1, in2])

    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape)
    X_input2 = np.random.rand(100, *input_shape)

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'XLS'])
def test_dot_auto_accum(test_case_id, backend):
    """A config made with the backend sets both result and accum of Dot to 'auto', and inference only accepted result."""
    input_shape = (10,)

    in1 = Input(shape=input_shape)
    in2 = Input(shape=input_shape)
    out = Dot(axes=1)([in1, in2])

    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='ap_fixed<32,16>'
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape)
    X_input2 = np.random.rand(100, *input_shape)

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('merge_layer', [Add, Average, Maximum, Minimum, Multiply, Subtract])
@pytest.mark.parametrize(
    'input_shape1, input_shape2',
    [
        ((2, 2, 3), (2, 2, 1)),
        ((2, 1, 3), (2, 2, 3)),
        ((2, 2, 3), (2, 1, 1)),
        ((1, 1, 3), (2, 2, 3)),
        ((2, 2, 3), (3,)),
        ((1, 3), (4, 3)),
    ],
)
@pytest.mark.parametrize('backend', ['Catapult', 'Altera'])
def test_merge_broadcast(test_case_id, merge_layer, input_shape1, input_shape2, backend):
    in1 = Input(shape=input_shape1)
    in2 = Input(shape=input_shape2)
    model = tf.keras.models.Model(inputs=[in1, in2], outputs=merge_layer()([in1, in2]))

    config = hls4ml.utils.config_from_keras_model(model, default_precision='fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type='io_parallel', backend=backend
    )
    hls_model.compile()

    # Multiples of 1/8 keep every result exact
    rng = np.random.default_rng(0)
    X_input1 = rng.integers(-64, 64, (20, *input_shape1)) / 8
    X_input2 = rng.integers(-64, 64, (20, *input_shape2)) / 8

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_array_equal(hls_prediction, keras_prediction)


@pytest.mark.parametrize('input_shape2', [(2, 2, 1), (1, 1, 3)])
def test_merge_broadcast_stream_rejected(test_case_id, input_shape2):
    in1 = Input(shape=(2, 2, 3))
    in2 = Input(shape=input_shape2)
    model = tf.keras.models.Model(inputs=[in1, in2], outputs=Add()([in1, in2]))

    config = hls4ml.utils.config_from_keras_model(model, default_precision='fixed<32,16>')
    with pytest.raises(NotImplementedError, match='broadcasting inputs'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), io_type='io_stream', backend='Altera'
        )


@pytest.mark.parametrize('input_shape1, input_shape2', [((10,), (8,)), ((4,), (5,))])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'Catapult', 'XLS'])
def test_concatenate1d(test_case_id, io_type, backend, input_shape1, input_shape2):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    in1 = Input(shape=input_shape1)
    in2 = Input(shape=input_shape2)
    out = Concatenate()([in1, in2])

    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape1)
    X_input2 = np.random.rand(100, *input_shape2)

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('axis', [1, 2])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'Catapult', 'XLS'])
def test_concatenate2d(test_case_id, axis, io_type, backend):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    input_shape1 = [10, 3]
    input_shape2 = [10, 4]

    input_shape1.insert(axis - 1, input_shape1.pop(1))
    input_shape2.insert(axis - 1, input_shape2.pop(1))

    in1 = Input(shape=input_shape1)
    in2 = Input(shape=input_shape2)
    out = Concatenate(axis=axis)([in1, in2])

    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape1)
    X_input2 = np.random.rand(100, *input_shape2)

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


@pytest.mark.parametrize('axis', [1, 2, 3])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'Catapult', 'XLS'])
def test_concatenate3d(test_case_id, axis, io_type, backend):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')

    input_shape1 = [10, 10, 3]
    input_shape2 = [10, 10, 4]

    input_shape1.insert(axis - 1, input_shape1.pop(2))
    input_shape2.insert(axis - 1, input_shape2.pop(2))

    in1 = Input(shape=input_shape1)
    in2 = Input(shape=input_shape2)
    out = Concatenate(axis=axis)([in1, in2])

    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, default_precision='ap_fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, io_type=io_type, backend=backend
    )
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape1)
    X_input2 = np.random.rand(100, *input_shape2)

    keras_prediction = model.predict([X_input1, X_input2])
    hls_prediction = hls_model.predict([X_input1, X_input2]).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=0.001)


def test_dot_rejects_normalize(test_case_id):
    """Dot(normalize=True) (cosine similarity) was silently computed as a plain dot product."""
    input_shape = (16,)
    in1 = Input(shape=input_shape)
    in2 = Input(shape=input_shape)
    out = Dot(axes=1, normalize=True)([in1, in2])
    model = tf.keras.models.Model(inputs=[in1, in2], outputs=out)

    with pytest.raises(NotImplementedError, match='normalize'):
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vivado'
        )
