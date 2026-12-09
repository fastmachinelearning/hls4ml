import ctypes
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Activation, Conv1D, Dense, Input

import hls4ml
import hls4ml.model.profiling

test_root_path = Path(__file__).parent


@pytest.mark.parametrize(
    'backend, io_type',
    [
        ('Vivado', 'io_parallel'),
        ('Vitis', 'io_parallel'),
        ('Catapult', 'io_parallel'),
        ('Altera', 'io_parallel'),
        ('Altera', 'io_stream'),
    ],
)
@pytest.mark.parametrize('activation', ['relu', None])
def test_trace(test_case_id, backend, io_type, activation):
    """Test the tracing feature with a simple Keras model."""
    inputs = Input(shape=(1,))
    x = Dense(
        2,
        name='Dense',
        activation=activation,
        use_bias=True,
        kernel_initializer=tf.keras.initializers.RandomUniform(minval=1, maxval=10),
        bias_initializer='zeros',
        kernel_regularizer=None,
        bias_regularizer=None,
        activity_regularizer=None,
        kernel_constraint=None,
        bias_constraint=None,
    )(inputs)
    outputs = Activation(activation='elu', name='Activation')(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='mse')

    X_input = np.random.rand(100, 1)

    keras_prediction = model.predict(X_input)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    for layer in config['LayerName'].keys():
        config['LayerName'][layer]['Trace'] = True

    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )

    hls_model.compile()
    hls4ml_pred, hls4ml_trace = hls_model.trace(X_input)
    keras_trace = hls4ml.model.profiling.get_ymodel_keras(model, X_input)
    assert keras_trace.keys() == hls4ml_trace.keys()
    for key in hls4ml_trace.keys():
        np.testing.assert_allclose(hls4ml_trace[key], keras_trace[key], rtol=1e-2, atol=0.01)
    np.testing.assert_allclose(hls4ml_pred, keras_prediction, rtol=1e-2, atol=0.01)

    # The library stays compiled with tracing after trace(), so check that predict() still works without recompiling
    for _ in range(2):
        np.testing.assert_array_equal(hls_model.predict(X_input), hls4ml_pred)


@pytest.mark.parametrize('backend', ['Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_trace_conv1d(test_case_id, backend, io_type):
    """Test tracing of multi-dimensional layer outputs, which are split over several transfers in io_stream."""
    inputs = Input(shape=(8, 2))
    x = Conv1D(4, 3, name='Conv1D', activation='relu')(inputs)
    outputs = Activation(activation='elu', name='Activation')(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer='adam', loss='mse')

    X_input = np.random.rand(20, 8, 2)

    keras_prediction = model.predict(X_input)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    for layer in config['LayerName'].keys():
        config['LayerName'][layer]['Trace'] = True

    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )

    hls_model.compile()
    hls4ml_pred, hls4ml_trace = hls_model.trace(X_input)
    keras_trace = hls4ml.model.profiling.get_ymodel_keras(model, X_input)
    assert keras_trace.keys() == hls4ml_trace.keys()
    for key in hls4ml_trace.keys():
        np.testing.assert_allclose(hls4ml_trace[key], keras_trace[key], rtol=1e-2, atol=0.01)
    np.testing.assert_allclose(hls4ml_pred.reshape(keras_prediction.shape), keras_prediction, rtol=1e-2, atol=0.01)

    for _ in range(2):
        np.testing.assert_array_equal(hls_model.predict(X_input), hls4ml_pred)


@pytest.mark.parametrize('trace_output', [True, False])
def test_trace_define_altera(test_case_id, trace_output):
    """HLS4ML_TRACE is only defined for the Altera library build when the project contains trace code."""
    inputs = Input(shape=(4,))
    outputs = Dense(2, name='Dense')(inputs)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    for layer in config['LayerName'].keys():
        config['LayerName'][layer]['Trace'] = True

    output_dir = test_root_path / test_case_id

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(output_dir), backend='Altera'
    )
    hls_model.config.trace_output = trace_output
    hls_model.write()

    cmake = (output_dir / 'CMakeLists.txt').read_text()
    assert ('-DHLS4ML_TRACE' in cmake) == trace_output


def test_trace_missing_pipe_altera(test_case_id):
    """In io_stream, a traced layer whose task sequence does not use its output pipe raises an error instead of hanging."""
    inputs = Input(shape=(4,))
    outputs = Dense(2, name='Dense')(inputs)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['Dense']['Trace'] = True

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera', io_type='io_stream'
    )
    hls_model.config.trace_output = True
    hls_model.write()

    layer = hls_model.graph['Dense']
    pipe_name = layer.get_output_variable().pipe_name
    layer.set_attr('task_sequence_cpp', layer.get_attr('task_sequence_cpp').replace(pipe_name, 'OtherPipe'))
    with pytest.raises(RuntimeError, match='Cannot trace layer Dense'):
        hls_model.write()


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
def test_trace_cleanup(test_case_id, monkeypatch, backend):
    """The trace storage is freed when trace() fails."""
    inputs = Input(shape=(4,))
    outputs = Dense(2, name='Dense')(inputs)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    config['LayerName']['Dense']['Trace'] = True

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend
    )

    def failing_function(*args):
        assert trace_enabled().value
        raise RuntimeError('Failed in the top function')

    def trace_enabled():
        # nnet::trace_enabled
        return ctypes.c_bool.in_dll(hls_model._top_function_lib, '_ZN4nnet13trace_enabledE')

    monkeypatch.setattr(hls_model, '_get_top_function', lambda x: (failing_function, ctypes.c_float))
    with pytest.raises(RuntimeError, match='Failed in the top function'):
        hls_model.trace(np.random.rand(10, 4).astype(np.float32))
    assert not trace_enabled().value
