import math
import warnings
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from synthesis_helpers import run_synthesis_test
from tensorflow.keras.layers import (
    ELU,
    Activation,
    AveragePooling1D,
    AveragePooling2D,
    Conv1D,
    Conv2D,
    Dense,
    DepthwiseConv1D,
    DepthwiseConv2D,
    LeakyReLU,
    MaxPooling1D,
    MaxPooling2D,
    PReLU,
    ReLU,
)

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'XLS'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_dense(test_case_id, backend, io_type, synthesis_config):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    model = tf.keras.models.Sequential()
    model.add(
        Dense(
            2,
            input_shape=(1,),
            name='Dense',
            use_bias=True,
            kernel_initializer=tf.keras.initializers.RandomUniform(minval=1, maxval=10),
            bias_initializer='zeros',
            kernel_regularizer=None,
            bias_regularizer=None,
            activity_regularizer=None,
            kernel_constraint=None,
            bias_constraint=None,
        )
    )
    model.add(Activation(activation='elu', name='Activation'))
    model.compile(optimizer='adam', loss='mse')

    X_input = np.random.rand(100, 1)

    keras_prediction = model.predict(X_input)

    config = hls4ml.utils.config_from_keras_model(model)
    output_dir = str(test_root_path / test_case_id)
    baseline_file_name = f'{test_case_id}.json'

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )

    hls_model.compile()

    hls_prediction = hls_model.predict(X_input)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=1e-2, atol=0.01)

    assert len(model.layers) + 1 == len(hls_model.get_layers())
    assert list(hls_model.get_layers())[0].attributes['class_name'] == 'InputLayer'
    assert list(hls_model.get_layers())[1].attributes['class_name'] == model.layers[0]._name
    assert list(hls_model.get_layers())[2].attributes['class_name'] == 'ELU'
    assert list(hls_model.get_layers())[0].attributes['input_shape'] == list(model.layers[0].input_shape[1:])
    assert list(hls_model.get_layers())[1].attributes['n_in'] == model.layers[0].input_shape[1:][0]
    assert list(hls_model.get_layers())[1].attributes['n_out'] == model.layers[0].output_shape[1:][0]
    assert list(hls_model.get_layers())[2].attributes['activation'] == str(model.layers[1].activation).split()[1]
    assert list(hls_model.get_layers())[1].attributes['activation'] == str(model.layers[0].activation).split()[1]

    run_synthesis_test(config=synthesis_config, hls_model=hls_model, baseline_file_name=baseline_file_name, backend=backend)


# TODO: add ThresholdedReLU test when it can be made to pass
# https://github.com/fastmachinelearning/hls4ml/issues/376
@pytest.mark.parametrize(
    'activation_function',
    [
        Activation(activation='relu', name='relu'),
        LeakyReLU(alpha=1.0),
        ELU(alpha=1.0),
        PReLU(
            alpha_initializer='zeros',
        ),
        Activation(activation='sigmoid', name='sigmoid'),
    ],
    ids=['relu', 'leaky_relu', 'elu', 'prelu', 'sigmoid'],
)
# ThresholdedReLU(theta=1.0)])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'XLS'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_activations(test_case_id, activation_function, backend, io_type, synthesis_config):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    model = tf.keras.models.Sequential()
    model.add(Dense(64, input_shape=(1,), name='Dense', kernel_initializer='lecun_uniform', kernel_regularizer=None))
    model.add(activation_function)

    model.compile(optimizer='adam', loss='mse')
    X_input = np.random.rand(100, 1)
    keras_prediction = model.predict(X_input)
    config = hls4ml.utils.config_from_keras_model(model)
    output_dir = str(test_root_path / test_case_id)
    baseline_file_name = f'{test_case_id}.json'

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()
    hls_prediction = hls_model.predict(X_input)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=1e-2, atol=0.01)

    assert len(model.layers) + 1 == len(hls_model.get_layers())

    assert list(hls_model.get_layers())[2].attributes['class_name'] == activation_function.__class__.__name__

    run_synthesis_test(config=synthesis_config, hls_model=hls_model, baseline_file_name=baseline_file_name, backend=backend)


padds_options = ['same', 'valid']


@pytest.mark.parametrize('padds', padds_options)
@pytest.mark.parametrize(
    'backend,strategy',
    [
        ('Vivado', 'Resource'),
        ('Vivado', 'Latency'),
        ('Vitis', 'Resource'),
        ('Vitis', 'Latency'),
        ('Altera', 'Resource'),
        ('XLS', 'Latency'),
    ],
)
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_conv1d(test_case_id, padds, backend, strategy, io_type, synthesis_config):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    if backend == 'XLS':
        # XLS tests are slow due to big IR size, we reduce dimensions to make it faster.
        input_shape = (10, 32, 4)
        filters = 8
    else:
        input_shape = (10, 128, 4)
        filters = 32
    model = tf.keras.models.Sequential()
    model.add(
        Conv1D(
            filters=filters,
            kernel_size=3,
            strides=1,
            padding=padds,
            activation='relu',
            input_shape=input_shape[1:],
            kernel_initializer='normal',
            use_bias=False,
            data_format='channels_last',
        )
    )
    model.add(Activation(activation='relu'))
    model.compile(optimizer='adam', loss='mse')

    X_input = np.random.rand(*input_shape)
    keras_prediction = model.predict(X_input)

    config = hls4ml.utils.config_from_keras_model(model)
    config['Model']['Strategy'] = strategy
    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()
    hls_prediction = hls_model.predict(X_input).reshape(keras_prediction.shape)

    # 5e-2 might be too high
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=5e-2)

    off = 0
    # Vitis/Vivado adds a padding layer after the input in the io_stream case
    if backend in ['Vitis', 'Vivado'] and io_type == 'io_stream' and padds == 'same':
        off = 1
    assert len(model.layers) + 2 + off == len(hls_model.get_layers())
    assert list(hls_model.get_layers())[1 + off].attributes['name'] == model.layers[0]._name
    assert list(hls_model.get_layers())[1 + off].attributes['class_name'] == 'Conv1D'
    assert list(hls_model.get_layers())[1 + off].attributes['activation'] == str(model.layers[0].activation).split()[1]
    assert list(hls_model.get_layers())[1].attributes['in_width'] == model.layers[0]._batch_input_shape[1]
    assert list(hls_model.get_layers())[1 + off].attributes['filt_width'] == model.layers[0].kernel_size[0]
    assert list(hls_model.get_layers())[1 + off].attributes['n_chan'] == model.layers[0].input_shape[2]
    assert list(hls_model.get_layers())[1 + off].attributes['n_filt'] == model.layers[0].filters
    assert list(hls_model.get_layers())[1 + off].attributes['stride_width'] == model.layers[0].strides[0]
    assert list(hls_model.get_layers())[1 + off].attributes['data_format'] == model.layers[0].data_format
    assert list(hls_model.get_layers())[1 + off].attributes['out_width'] == list(model.layers[0].output_shape)[1]

    out_width = math.ceil(float(model.layers[0]._batch_input_shape[2]) / float(model.layers[0].strides[0]))
    pad_along_width = max(
        (out_width - 1) * model.layers[0].strides[0]
        + model.layers[0].kernel_size[0]
        - model.layers[0]._batch_input_shape[2],
        0,
    )
    pad_left = pad_along_width // 2
    pad_right = pad_along_width - pad_left

    if model.layers[0].padding == 'same':
        assert list(hls_model.get_layers())[1].attributes['pad_left'] == pad_left
        assert list(hls_model.get_layers())[1].attributes['pad_right'] == pad_right
    elif model.layers[0].padding == 'valid':
        assert list(hls_model.get_layers())[1 + off].attributes['pad_left'] == 0
        assert list(hls_model.get_layers())[1 + off].attributes['pad_right'] == 0


chans_options = ['channels_last']
padds_options = ['same', 'valid']


@pytest.mark.parametrize('chans', chans_options)
@pytest.mark.parametrize('padds', padds_options)
@pytest.mark.parametrize(
    'backend,strategy',
    [
        ('Vivado', 'Resource'),
        ('Vivado', 'Latency'),
        ('Vitis', 'Resource'),
        ('Vitis', 'Latency'),
        ('Altera', 'Resource'),
        ('XLS', 'Latency'),
    ],
)
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_conv2d(test_case_id, chans, padds, backend, strategy, io_type, synthesis_config):
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    if backend == 'XLS':
        # XLS tests are slow due to big IR size, we reduce dimensions to make it faster.
        input_shape = (12, 12, 3)
        filters = 6
    else:
        input_shape = (28, 28, 3)
        filters = 32
    model = tf.keras.models.Sequential()
    model.add(
        Conv2D(
            filters=filters,
            kernel_size=(4, 4),
            strides=(4, 4),
            padding=padds,
            input_shape=input_shape,
            kernel_initializer='normal',
            use_bias=False,
            data_format=chans,
        )
    )
    model.compile(optimizer='adam', loss='mse')

    X_input = np.random.rand(100, *input_shape)
    keras_prediction = model.predict(X_input)

    config = hls4ml.utils.config_from_keras_model(model)
    config['Model']['Strategy'] = strategy
    output_dir = str(test_root_path / test_case_id)
    baseline_file_name = f'{test_case_id}.json'

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()
    hls_prediction = hls_model.predict(X_input).reshape(keras_prediction.shape)

    # A high tolerance, simply to verify correct functionality
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=5e-2)

    assert len(model.layers) + 1 == len(hls_model.get_layers())
    assert list(hls_model.get_layers())[1].attributes['name'] == model.layers[0]._name
    assert list(hls_model.get_layers())[1].attributes['class_name'] == 'Conv2D'
    assert list(hls_model.get_layers())[1].attributes['activation'] == str(model.layers[0].activation).split()[1]
    assert list(hls_model.get_layers())[1].attributes['filt_width'] == model.layers[0].kernel_size[1]
    assert list(hls_model.get_layers())[1].attributes['filt_height'] == model.layers[0].kernel_size[0]
    assert list(hls_model.get_layers())[1].attributes['n_filt'] == model.layers[0].filters
    assert list(hls_model.get_layers())[1].attributes['stride_width'] == model.layers[0].strides[1]
    assert list(hls_model.get_layers())[1].attributes['stride_height'] == model.layers[0].strides[0]
    assert list(hls_model.get_layers())[1].attributes['data_format'] == model.layers[0].data_format

    if model.layers[0].data_format == 'channels_first':
        assert list(hls_model.get_layers())[1].attributes['n_chan'] == model.layers[0]._batch_input_shape[1]
        assert list(hls_model.get_layers())[1].attributes['in_height'] == model.layers[0]._batch_input_shape[2]
        assert list(hls_model.get_layers())[1].attributes['in_width'] == model.layers[0]._batch_input_shape[3]
        assert list(hls_model.get_layers())[1].attributes['out_height'] == model.layers[0].output_shape[2]
        assert list(hls_model.get_layers())[1].attributes['out_width'] == model.layers[0].output_shape[3]
    elif model.layers[0].data_format == 'channels_last':
        assert list(hls_model.get_layers())[1].attributes['n_chan'] == model.layers[0]._batch_input_shape[3]
        assert list(hls_model.get_layers())[1].attributes['in_height'] == model.layers[0]._batch_input_shape[1]
        assert list(hls_model.get_layers())[1].attributes['in_width'] == model.layers[0]._batch_input_shape[2]
        assert list(hls_model.get_layers())[1].attributes['out_height'] == model.layers[0].output_shape[1]
        assert list(hls_model.get_layers())[1].attributes['out_width'] == model.layers[0].output_shape[2]

    if model.layers[0].padding == 'same':
        if model.layers[0].data_format == 'channels_first':
            out_height = model.layers[0].output_shape[2]
            out_width = model.layers[0].output_shape[3]
            pad_along_height = max(
                (out_height - 1) * model.layers[0].strides[0]
                + model.layers[0].kernel_size[0]
                - model.layers[0]._batch_input_shape[2],
                0,
            )
            pad_along_width = max(
                (out_width - 1) * model.layers[0].strides[1]
                + model.layers[0].kernel_size[1]
                - model.layers[0]._batch_input_shape[3],
                0,
            )
        elif model.layers[0].data_format == 'channels_last':
            out_height = model.layers[0].output_shape[1]
            out_width = model.layers[0].output_shape[2]
            pad_along_height = max(
                (out_height - 1) * model.layers[0].strides[0]
                + model.layers[0].kernel_size[0]
                - model.layers[0]._batch_input_shape[1],
                0,
            )
            pad_along_width = max(
                (out_width - 1) * model.layers[0].strides[1]
                + model.layers[0].kernel_size[1]
                - model.layers[0]._batch_input_shape[2],
                0,
            )
        pad_top = pad_along_height // 2
        pad_bottom = pad_along_height - pad_top
        pad_left = pad_along_width // 2
        pad_right = pad_along_width - pad_left
        assert list(hls_model.get_layers())[1].attributes['pad_top'] == pad_top
        assert list(hls_model.get_layers())[1].attributes['pad_bottom'] == pad_bottom
        assert list(hls_model.get_layers())[1].attributes['pad_left'] == pad_left
        assert list(hls_model.get_layers())[1].attributes['pad_right'] == pad_right
    elif model.layers[0].padding == 'valid':
        assert list(hls_model.get_layers())[1].attributes['pad_top'] == 0
        assert list(hls_model.get_layers())[1].attributes['pad_bottom'] == 0
        assert list(hls_model.get_layers())[1].attributes['pad_left'] == 0
        assert list(hls_model.get_layers())[1].attributes['pad_right'] == 0

    if backend == 'Vitis' and strategy == 'Resource' and io_type == 'io_parallel' and padds == 'same':
        run_synthesis_test(
            config=synthesis_config,
            hls_model=hls_model,
            baseline_file_name=baseline_file_name,
            backend=backend,
        )


@pytest.mark.parametrize('conv, input_shape, reuse_factor, max_rf', [(Conv1D, (8, 1), 6, 3), (Conv2D, (6, 6, 1), 18, 9)])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_conv_resource_reuse_factor_io_parallel(test_case_id, conv, input_shape, reuse_factor, max_rf, backend):
    """
    The io_parallel Resource kernels of convolutions support a reuse factor up to the kernel size times the number of
    input channels, so a larger one is replaced by the closest valid one, see #1669.
    """
    model = tf.keras.models.Sequential()
    model.add(conv(2, 3, input_shape=input_shape, name='conv'))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', default_precision='ap_fixed<24,12>')
    config['LayerName']['conv']['Strategy'] = 'Resource'
    config['LayerName']['conv']['ReuseFactor'] = reuse_factor
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type='io_parallel'
    )
    assert hls_model.graph['conv'].get_attr('reuse_factor') == max_rf

    hls_model.compile()
    X = np.random.uniform(-1, 1, (20, *input_shape))
    keras_prediction = model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=1e-2)


# Currently only Vivado and Vitis is supported for io_stream.
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_stream'])
def test_depthwise2d(test_case_id, backend, io_type, synthesis_config):
    """
    Test proper handling of DepthwiseConv2D
    """
    X = np.random.rand(10, 32, 32, 3)
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = tf.keras.models.Sequential()
    model.add(DepthwiseConv2D(kernel_size=(3, 3), input_shape=(32, 32, 3)))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<32,12>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    baseline_file_name = f'{test_case_id}.json'

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=1e-2, atol=0.01)

    run_synthesis_test(config=synthesis_config, hls_model=hls_model, baseline_file_name=baseline_file_name, backend=backend)


# Currently only Vivado and Vitis is supported for io_stream.
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_stream'])
def test_depthwise1d(test_case_id, backend, io_type, synthesis_config):
    """
    Test proper handling of DepthwiseConv1D.
    """
    X = np.random.rand(10, 32, 3)
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = tf.keras.models.Sequential()
    model.add(DepthwiseConv1D(kernel_size=3, input_shape=(32, 3)))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    baseline_file_name = f'{test_case_id}.json'

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=1e-2, atol=0.01)

    run_synthesis_test(config=synthesis_config, hls_model=hls_model, baseline_file_name=baseline_file_name, backend=backend)


pooling_layers = [MaxPooling1D, MaxPooling2D, AveragePooling1D, AveragePooling2D]


@pytest.mark.parametrize(
    'pooling', pooling_layers, ids=['MaxPooling1D', 'MaxPooling2D', 'AveragePooling1D', 'AveragePooling2D']
)
@pytest.mark.parametrize('padds', padds_options)
@pytest.mark.parametrize('chans', chans_options)
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'XLS'])
def test_pooling(test_case_id, pooling, padds, chans, backend, synthesis_config):
    assert '1D' in pooling.__name__ or '2D' in pooling.__name__

    input_shape = (18, 15, 3) if '2D' in pooling.__name__ else (121, 3)
    X_input = np.random.rand(100, *input_shape)

    keras_model = tf.keras.models.Sequential()
    keras_model.add(pooling(padding=padds, input_shape=input_shape))
    keras_model.compile()

    hls_cfg = hls4ml.utils.config_from_keras_model(keras_model)
    output_dir = str(test_root_path / test_case_id)
    baseline_file_name = f'{test_case_id}.json'

    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_cfg, output_dir=output_dir, backend=backend
    )
    hls_model.compile()

    # Verify accuracy
    keras_prediction = keras_model.predict(X_input)
    hls_prediction = hls_model.predict(X_input).reshape(keras_prediction.shape)
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=3e-2)

    # Verify correct parsing of layer
    hls_pool = list(hls_model.get_layers())[-1]
    ker_pool = keras_model.layers[-1]
    if '2D' in pooling.__name__:
        assert hls_pool.attributes['name'] == ker_pool._name
        assert hls_pool.attributes['class_name'][-2] == str(2)
        assert hls_pool.attributes['stride_height'] == ker_pool.strides[0]
        assert hls_pool.attributes['stride_width'] == ker_pool.strides[1]
        assert hls_pool.attributes['pool_height'] == ker_pool.pool_size[1]
        assert hls_pool.attributes['pool_width'] == ker_pool.pool_size[0]

        if hls_pool.attributes['data_format'] == 'channels_last':
            assert hls_pool.attributes['in_height'] == ker_pool.input_shape[1]
            assert hls_pool.attributes['in_width'] == ker_pool.input_shape[2]
            assert hls_pool.attributes['n_filt'] == ker_pool.input_shape[3]
        elif hls_pool.attributes['data_format'] == 'channels_first':
            assert hls_pool.attributes['in_height'] == ker_pool.input_shape[2]
            assert hls_pool.attributes['in_width'] == ker_pool.input_shape[3]
            assert hls_pool.attributes['n_filt'] == ker_pool.input_shape[1]

        if ker_pool.padding == 'same':
            # Height
            in_height = ker_pool.input_shape[1]
            if ker_pool.data_format == 'channels_first':
                in_height = ker_pool.input_shape[2]
            out_height = int(math.ceil(float(in_height) / float(ker_pool.strides[0])))
            assert out_height == hls_pool.attributes['out_height']
            if in_height % ker_pool.strides[0] == 0:
                pad_along_height = max(ker_pool.pool_size[1] - ker_pool.strides[0], 0)
            else:
                pad_along_height = max(ker_pool.pool_size[1] - (in_height % ker_pool.strides[0]), 0)
            pad_top = pad_along_height // 2
            pad_bottom = pad_along_height - pad_top
            assert pad_bottom == hls_pool.attributes['pad_bottom']
            assert pad_top == hls_pool.attributes['pad_top']

            # Width
            in_width = ker_pool.input_shape[2]
            if ker_pool.data_format == 'channels_first':
                in_height = keras_model.layers[1].input_shape[-1]
            out_width = int(math.ceil(float(in_width) / float(ker_pool.strides[1])))
            assert out_width == hls_pool.attributes['out_width']
            if in_width % ker_pool.strides[1] == 0:
                pad_along_width = max(ker_pool.pool_size[0] - ker_pool.strides[1], 0)
            else:
                pad_along_width = max(ker_pool.pool_size[0] - (in_width % ker_pool.strides[1]), 0)
            pad_left = pad_along_width // 2
            pad_right = pad_along_width - pad_left
            assert pad_left == hls_pool.attributes['pad_left']
            assert pad_right == hls_pool.attributes['pad_right']

        elif ker_pool.padding == 'valid':
            if hls_pool.attributes['data_format'] == 'channels_first':
                in_height = ker_pool.input_shape[2]
                in_width = ker_pool.input_shape[3]
            elif hls_pool.attributes['data_format'] == 'channels_last':
                in_height = ker_pool.input_shape[1]
                in_width = ker_pool.input_shape[2]

            out_width = int(math.ceil(float(in_width - ker_pool.pool_size[0] + 1) / float(ker_pool.strides[1])))
            out_height = int(math.ceil(float(in_height - ker_pool.pool_size[1] + 1) / float(ker_pool.strides[0])))

            assert hls_pool.attributes['out_height'] == out_height
            assert hls_pool.attributes['out_width'] == out_width
            assert hls_pool.attributes['pad_top'] == 0
            assert hls_pool.attributes['pad_bottom'] == 0
            assert hls_pool.attributes['pad_left'] == 0
            assert hls_pool.attributes['pad_right'] == 0

    elif '1D' in pooling.__name__:
        assert hls_pool.attributes['name'] == ker_pool._name
        assert hls_pool.attributes['class_name'][-2] == str(1)
        assert hls_pool.attributes['n_in'] == ker_pool.input_shape[1]
        assert hls_pool.attributes['n_filt'] == ker_pool.input_shape[2]
        assert hls_pool.attributes['pool_width'] == ker_pool.pool_size[0]
        assert hls_pool.attributes['stride_width'] == ker_pool.strides[0]

        out_same = math.ceil(float(ker_pool.input_shape[1]) / float(ker_pool.strides[0]))
        out_valid = math.ceil(float(ker_pool.input_shape[1] - ker_pool.pool_size[0] + 1) / ker_pool.strides[0])

        if ker_pool.padding == 'same':
            assert hls_pool.attributes['n_out'] == out_same
            if ker_pool.input_shape[1] % ker_pool.strides[0] == 0:
                pad_along_width = max(ker_pool.pool_size[0] - ker_pool.strides[0], 0)
            else:
                pad_along_width = max(ker_pool.pool_size[0] - (ker_pool.input_shape[1] % ker_pool.strides[0]), 0)
            assert hls_pool.attributes['pad_left'] == pad_along_width // 2
            assert hls_pool.attributes['pad_right'] == pad_along_width - pad_along_width // 2

        elif ker_pool.padding == 'valid':
            assert hls_pool.attributes['n_out'] == out_valid
            assert hls_pool.attributes['pad_left'] == 0
            assert hls_pool.attributes['pad_right'] == 0

    run_synthesis_test(config=synthesis_config, hls_model=hls_model, baseline_file_name=baseline_file_name, backend=backend)


def test_relu_negative_slope_threshold(test_case_id):
    """ReLU layer options previously silently dropped: negative_slope maps to LeakyReLU,
    threshold to ThresholdedReLU. Checked numerically against Keras."""
    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.Input((8,)),
            Dense(8, kernel_initializer='lecun_uniform'),
            ReLU(negative_slope=0.25),
            Dense(8, kernel_initializer='lecun_uniform'),
            ReLU(threshold=0.5),
        ]
    )
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<32,16>', backend='Vivado'
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend='Vivado')

    activations = [str(layer.get_attr('activation', '')).lower() for layer in hls_model.get_layers()]
    assert 'leakyrelu' in activations and 'thresholdedrelu' in activations

    hls_model.compile()
    X = (np.random.rand(50, 8) * 4 - 2).astype('float32')
    keras_prediction = model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0.0, atol=1e-2)


@pytest.mark.parametrize('dim', ['1d', '2d'])
def test_grouped_depthwise_conv(test_case_id, dim):
    """A depthwise-shaped grouped conv (groups == in_channels == filters) is routed to
    DepthwiseConv. Checked numerically against Keras."""
    if dim == '1d':
        model = tf.keras.models.Sequential([tf.keras.layers.Input((16, 4)), Conv1D(4, 3, groups=4)])
        X = np.random.rand(20, 16, 4).astype('float32')
    else:
        model = tf.keras.models.Sequential([tf.keras.layers.Input((16, 16, 4)), Conv2D(4, 3, groups=4)])
        X = np.random.rand(20, 16, 16, 4).astype('float32')

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<32,16>', backend='Vivado'
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend='Vivado')
    assert f'DepthwiseConv{dim.upper()}' in [layer.class_name for layer in hls_model.get_layers()]

    hls_model.compile()
    keras_prediction = model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)
    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0.0, atol=1e-2)


def test_relu_max_value_layer_structure(test_case_id):
    """ReLU(max_value) through the full v2 parser gives a single ClippedReLU layer; the dispatcher must not
    split the 'activation' key into a duplicate Activation layer."""
    model = tf.keras.models.Sequential()
    model.add(Dense(4, input_shape=(4,)))
    model.add(ReLU(max_value=6.0))

    config = hls4ml.utils.config_from_keras_model(model, granularity='name')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend='Vivado')

    layers = list(hls_model.get_layers())
    assert [layer.attributes['class_name'] for layer in layers] == ['InputLayer', 'Dense', 'ClippedReLU']
    assert layers[-1].attributes['activation'] == 'clippedrelu'
    assert layers[-1].attributes['activ_param'] == 6.0


def test_keras2_frontend_deprecation_warning(test_case_id):
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with pytest.warns(FutureWarning, match='Keras 2 frontend is deprecated'):
        hls4ml.converters.convert_from_keras_model(model, backend='Vitis', output_dir=str(test_root_path / test_case_id))


@pytest.mark.parametrize('backend', ['Vivado', 'VivadoAccelerator', 'Vitis'])
def test_vivado_backend_deprecation_warning(test_case_id, backend):
    """Vivado and VivadoAccelerator warn, Vitis, which is also derived from the Vivado backend, does not."""
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        hls4ml.converters.convert_from_keras_model(model, backend=backend, output_dir=str(test_root_path / test_case_id))
    backend_warnings = [
        str(w.message) for w in caught if w.category is FutureWarning and 'backend is deprecated' in str(w.message)
    ]
    if backend == 'Vitis':
        assert not backend_warnings
    else:
        assert backend_warnings and all(m.startswith(f'The {backend} backend is deprecated') for m in backend_warnings)


def test_default_backend_is_vitis(test_case_id):
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        hls_model = hls4ml.converters.convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id))
    assert hls_model.config.get_config_value('Backend') == 'Vitis'
    assert not [w for w in caught if 'Vivado backend is deprecated' in str(w.message)]
