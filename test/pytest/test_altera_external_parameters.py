from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Conv1D, Dense, Flatten

import hls4ml

test_root_path = Path(__file__).parent


def make_model(seed):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Dense(8, input_shape=(16,), activation='relu', bias_initializer='random_uniform', name='dense1'))
    model.add(Dense(4, bias_initializer='random_uniform', name='dense2'))
    return model


def make_model_with_weights(model_kernels, model_biases):
    """A model with the kernels of one model and the biases of another."""
    model = make_model(0)
    for layer in ['dense1', 'dense2']:
        kernel = model_kernels.get_layer(layer).get_weights()[0]
        bias = model_biases.get_layer(layer).get_weights()[1]
        model.get_layer(layer).set_weights([kernel, bias])
    return model


def convert(model, output_dir, io_type, roles, parameter_banks=1):
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<16,6>', backend='Altera'
    )
    for layer in ['dense1', 'dense2']:
        config['LayerName'][layer]['ExternalParameters'] = roles
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        backend='Altera',
        io_type=io_type,
        parameter_banks=parameter_banks,
    )
    hls_model.compile()
    return hls_model


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('parameter_banks', [1, 2])
@pytest.mark.parametrize('roles', [['weight', 'bias'], ['weight']])
def test_external_parameters(test_case_id, io_type, parameter_banks, roles):
    """Loading the parameters of another model must give exactly the predictions of a model converted with those
    parameters as constants, and other banks must keep their parameters."""
    output_dir = test_root_path / test_case_id
    X = np.random.default_rng(0).uniform(-2, 2, (20, 16))
    model_a = make_model(1)
    model_b = make_model(2)
    hls_a = convert(model_a, str(output_dir / 'constant_a'), io_type, [])
    hls_b = convert(model_b, str(output_dir / 'constant_b'), io_type, [])
    if 'bias' in roles:
        hls_loaded = hls_b
    else:
        model_loaded = make_model_with_weights(model_b, model_a)
        hls_loaded = convert(model_loaded, str(output_dir / 'constant_loaded'), io_type, [])
        assert not np.array_equal(hls_loaded.predict(X), hls_b.predict(X))
    hls_external = convert(model_a, str(output_dir / 'external'), io_type, roles, parameter_banks)
    backend = hls4ml.backends.get_backend('Altera')

    y_a = hls_a.predict(X)
    y_loaded = hls_loaded.predict(X)
    assert not np.array_equal(y_a, y_loaded)

    np.testing.assert_array_equal(hls_external.predict(X), y_a)

    last_bank = parameter_banks - 1
    backend.load_parameters(hls_external, hls_b, bank=last_bank)
    backend.select_bank(hls_external, last_bank)
    np.testing.assert_array_equal(hls_external.predict(X), y_loaded)

    if parameter_banks > 1:
        backend.select_bank(hls_external, 0)
        np.testing.assert_array_equal(hls_external.predict(X), y_a)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_constant_parameters_unchanged(test_case_id, io_type):
    """Without external parameters, none of their machinery may appear in the generated project."""
    output_dir = test_root_path / test_case_id
    model = make_model(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(output_dir), backend='Altera', io_type=io_type
    )
    hls_model.write()

    for path in (output_dir / 'src').glob('**/*'):
        if path.is_file() and path.name != 'nnet_external_parameters.h':
            text = path.read_text()
            for marker in ['external_parameter', 'device_global', 'mode_load_parameters', 'ParameterLoadPipe']:
                assert marker not in text, f'{marker} found in {path}'
    assert '-std=c++20' not in (output_dir / 'CMakeLists.txt').read_text()


def test_external_unsupported_layer(test_case_id):
    model = tf.keras.models.Sequential()
    model.add(Conv1D(4, 3, input_shape=(16, 2), name='conv'))
    model.add(Flatten())
    model.add(Dense(4, name='dense'))
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['conv']['ExternalParameters'] = ['weight']
    with pytest.raises(Exception, match='only supported for Dense'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )


def test_external_unknown_role(test_case_id):
    model = make_model(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['dense1']['ExternalParameters'] = ['weights']
    with pytest.raises(Exception, match=r"names \['weights'\]"):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )


def test_external_and_bram_factor(test_case_id):
    model = make_model(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['Model']['BramFactor'] = 0
    config['LayerName']['dense1']['ExternalParameters'] = ['weight']
    with pytest.raises(Exception, match='BramFactor'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )
