from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import ELU, Activation, Input, LeakyReLU, PReLU, ReLU, ThresholdedReLU
from tensorflow.keras.models import Model

import hls4ml

test_root_path = Path(__file__).parent

# Variable 'name' is simply used as an identifier for the activation


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera', 'XLS'])
@pytest.mark.parametrize('shape, io_type', [((8,), 'io_parallel'), ((8,), 'io_stream'), ((8, 8, 3), 'io_stream')])
@pytest.mark.parametrize(
    'activation, name',
    [
        (ReLU(), 'relu'),
        (LeakyReLU(alpha=1.5), 'leaky_relu'),
        (Activation('leaky_relu'), 'leaky_relu_act'),
        (ThresholdedReLU(theta=0.75), 'threshold_relu'),
        (ELU(alpha=1.25), 'elu'),
        (Activation('selu'), 'selu'),
        # Tensorflow exception of multi-dimensional PReLU (8, 8, 3)
        (PReLU(alpha_initializer=tf.initializers.constant(0.25)), 'prelu'),
        (Activation('softplus'), 'softplus'),
        (Activation('softsign'), 'softsign'),
        (Activation(activation='tanh'), 'tanh'),
        (Activation('sigmoid'), 'sigmoid'),
        # Theano and Tensorflow might have different definitions for hard sigmoid
        # Result is likely to be different when |x| > 1 (see TF/Theano docs)
        (Activation('hard_sigmoid'), 'hard_sigmoid'),
    ],
    ids=[
        'relu',
        'leaky_relu',
        'leaky_relu_act',
        'threshold_relu',
        'elu',
        'selu',
        'prelu',
        'softplus',
        'softsign',
        'tanh',
        'sigmoid',
        'hard_sigmoid',
    ],
)
def test_activations(test_case_id, backend, activation, name, shape, io_type):
    if name == 'prelu' and shape == (8, 8, 3):
        return
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    # Subtract 0.5 to include negative values
    X = np.random.rand(1000, *shape) - 0.5
    if backend == 'Altera' and name in ('tanh', 'sigmoid', 'softsign'):
        # At the exact endpoint the computed index is table_size, one past the last entry.
        limit = 4 if name == 'tanh' else 8
        X[0].flat[:2] = [-limit, limit]

    input = Input(shape=shape)
    activation = activation(input)
    keras_model = Model(inputs=input, outputs=activation)

    hls_config = hls4ml.utils.config_from_keras_model(keras_model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)

    # XLS uses a custom algorithm for determining lookup table boundaries,
    # so we need to increase the table size for some activations
    # (note that other backends use a hardcoded range [-8; 8]).
    # See hls4ml/backends/xls/passes/build_tables.py
    if backend == 'XLS' and name == 'selu':
        for layer_cfg in hls_config['LayerName'].values():
            if 'TableSize' in layer_cfg:
                layer_cfg['TableSize'] = 2048

    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_config, io_type=io_type, output_dir=output_dir, backend=backend
    )
    hls_model.compile()

    keras_prediction = keras_model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize('precision', ['fixed<16,6>', 'fixed<24,10>'])
@pytest.mark.parametrize('activation', ['softsign', 'softplus'])
def test_activation_table_wide_input(test_case_id, activation, precision):
    # The XLS lookup tables of these functions must stay accurate with a wide input type, up to its ends
    rng = np.random.default_rng(0)
    x_max = 2.0 ** (int(precision.split(',')[1].rstrip('>')) - 1)
    X = np.concatenate([rng.uniform(-16, 16, (1000, 8)), rng.uniform(-x_max, x_max, (100, 8))])

    input = Input(shape=(8,))
    keras_model = Model(inputs=input, outputs=Activation(activation)(input))

    hls_config = hls4ml.utils.config_from_keras_model(
        keras_model, granularity='name', default_precision=precision, backend='XLS'
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_config, output_dir=output_dir, backend='XLS'
    )
    hls_model.compile()

    keras_prediction = keras_model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=4e-2)


@pytest.mark.parametrize(
    'activation, precision, result',
    [
        ('tanh', 'fixed<16,6>', None),
        ('tanh', 'fixed<24,10>', None),
        ('sigmoid', 'fixed<24,10>', None),
        ('tanh', 'fixed<16,6>', 'fixed<8,1>'),
        ('sigmoid', 'fixed<24,10>', 'fixed<8,1>'),
        ('softplus', 'fixed<16,4>', None),
    ],
)
def test_activation_table_saturation(test_case_id, activation, precision, result):
    # Within the input range, these functions saturate, at 1 or at the largest value the output type holds
    in_width, in_integer = (int(n) for n in precision[6:-1].split(','))
    out_width, out_integer = (int(n) for n in (result or precision)[6:-1].split(','))
    out_step = 2.0 ** (out_integer - out_width)
    x_max = 2.0 ** (in_integer - 1) - 2.0 ** (in_integer - in_width)
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.uniform(-4, 4, (1000, 8)), rng.uniform(-x_max, x_max, (100, 8)), np.full((1, 8), x_max)])

    input = Input(shape=(8,))
    keras_model = Model(inputs=input, outputs=Activation(activation, name='act')(input))

    hls_config = hls4ml.utils.config_from_keras_model(
        keras_model, granularity='name', default_precision=precision, backend='XLS'
    )
    if result is not None:
        hls_config['LayerName']['act']['Precision']['result'] = result
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_config, output_dir=output_dir, backend='XLS'
    )
    hls_model.compile()

    keras_prediction = np.minimum(keras_model.predict(X), 2.0 ** (out_integer - 1) - out_step)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=1e-2 + out_step)


def test_selu_wide_type(test_case_id):
    # The precision of the SELU scale on XLS grows with the input type
    X = np.random.default_rng(0).uniform(-64, 64, (1000, 8))

    input = Input(shape=(8,))
    keras_model = Model(inputs=input, outputs=Activation('selu', name='act')(input))

    hls_config = hls4ml.utils.config_from_keras_model(
        keras_model, granularity='name', default_precision='fixed<32,16>', backend='XLS'
    )
    # As in test_activations, the table for negative inputs needs more entries on XLS
    hls_config['LayerName']['act']['TableSize'] = 2048
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_config, output_dir=output_dir, backend='XLS'
    )
    hls_model.compile()

    keras_prediction = keras_model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, keras_prediction, rtol=0, atol=2e-2)


@pytest.mark.parametrize('activation', ['softsign', 'softplus'])
def test_activation_table_integer_output(test_case_id, activation):
    # An integer output type truncates every entry of the XLS lookup tables of these functions to 0
    X = np.random.default_rng(0).uniform(-16, 16, (1000, 8))

    input = Input(shape=(8,))
    keras_model = Model(inputs=input, outputs=Activation(activation, name='act')(input))

    hls_config = hls4ml.utils.config_from_keras_model(
        keras_model, granularity='name', default_precision='fixed<16,6>', backend='XLS'
    )
    hls_config['LayerName']['act']['Precision']['result'] = 'fixed<8,8>'
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_config, output_dir=output_dir, backend='XLS'
    )
    hls_model.compile()

    keras_prediction = keras_model.predict(X)
    hls_prediction = hls_model.predict(X).reshape(keras_prediction.shape)

    np.testing.assert_allclose(hls_prediction, np.floor(keras_prediction), rtol=0, atol=1)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_hard_tanh(test_case_id, backend, io_type):
    """A hard_tanh HardActivation as the PyTorch PQuant frontend creates it, which is clip(x, -1, 1)."""
    layers = [
        {'class_name': 'InputLayer', 'name': 'input_1', 'input_shape': [8]},
        {
            'class_name': 'HardActivation',
            'name': 'hard_tanh',
            'inputs': ['input_1'],
            'activation': 'hard_tanh',
            'slope': 0.5,
            'shift': 0.5,
        },
    ]
    config = {
        'Backend': backend,
        'IOType': io_type,
        'OutputDir': str(test_root_path / test_case_id),
        'ProjectName': 'myproject',
        'HLSConfig': {'Model': {'Precision': 'fixed<16,6>', 'ReuseFactor': 1}},
    }
    hls_model = hls4ml.model.ModelGraph.from_layer_list(config, layers)
    hls_model.compile()

    X = np.linspace(-3, 3, 64).reshape(8, 8)
    hls_prediction = hls_model.predict(X).reshape(X.shape)

    np.testing.assert_allclose(hls_prediction, np.clip(X, -1, 1), rtol=0, atol=0.01)
