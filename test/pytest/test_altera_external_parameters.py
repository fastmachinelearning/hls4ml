from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import GRU, BatchNormalization, Conv1D, Conv2D, Dense, DepthwiseConv2D, Input, SimpleRNN

import hls4ml

test_root_path = Path(__file__).parent


def make_dense(seed):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input((16,)))
    model.add(Dense(8, activation='relu', bias_initializer='random_uniform', name='dense1'))
    model.add(Dense(4, bias_initializer='random_uniform', name='dense2'))
    return model


def make_conv1d(seed):
    """The second layer is 1x1, which becomes a pointwise convolution in io_parallel."""
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input((12, 2)))
    model.add(Conv1D(4, 3, activation='relu', bias_initializer='random_uniform', name='conv1'))
    model.add(Conv1D(2, 1, bias_initializer='random_uniform', name='conv2'))
    return model


def make_conv2d(seed):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input((6, 6, 2)))
    model.add(Conv2D(4, (3, 3), activation='relu', bias_initializer='random_uniform', name='conv1'))
    model.add(Conv2D(2, (1, 1), bias_initializer='random_uniform', name='conv2'))
    return model


def make_depthwise2d(seed):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input((6, 6, 2)))
    model.add(DepthwiseConv2D((3, 3), bias_initializer='random_uniform', name='depthwise'))
    return model


def make_gru(seed):
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input((5, 3)))
    model.add(GRU(4, bias_initializer='random_uniform', name='gru'))
    model.add(Dense(2, bias_initializer='random_uniform', name='dense'))
    return model


def make_batchnorm(seed, random=True):
    """A Dense layer followed by a batch normalization, which is fused into the Dense layer unless it is external.
    Without random parameters the batch normalization does nothing (epsilon=0 makes its scale exactly 1)."""
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input((6,)))
    model.add(Dense(4, bias_initializer='random_uniform', name='dense'))
    if random:
        model.add(
            BatchNormalization(
                beta_initializer='random_uniform',
                gamma_initializer=tf.keras.initializers.RandomUniform(0.5, 1.5),
                moving_mean_initializer='random_uniform',
                moving_variance_initializer=tf.keras.initializers.RandomUniform(0.5, 1.5),
                name='bn',
            )
        )
    else:
        model.add(BatchNormalization(epsilon=0, name='bn'))
    return model


dense_roles = ['weight', 'bias']
gru_roles = ['weight', 'recurrent_weight', 'bias', 'recurrent_bias']

# The model builder, and the layers whose parameters are made external with all their parameter roles
models = {
    'dense': (make_dense, {'dense1': dense_roles, 'dense2': dense_roles}),
    'conv1d': (make_conv1d, {'conv1': dense_roles, 'conv2': dense_roles}),
    'conv2d': (make_conv2d, {'conv1': dense_roles, 'conv2': dense_roles}),
    'depthwise2d': (make_depthwise2d, {'depthwise': dense_roles}),
    'gru': (make_gru, {'gru': gru_roles, 'dense': dense_roles}),
    'dense_bn_fused': (make_batchnorm, {'dense': dense_roles}),
    'batchnorm': (make_batchnorm, {'dense': dense_roles, 'bn': ['scale', 'bias']}),
}

# Where only the kernels are loaded, the result is not that of any Keras model: a fused batch normalization is part of
# the kernel, and the scale of a batch normalization combines gamma and the variance
kernel_only_models = ['dense', 'conv1d', 'conv2d', 'depthwise2d', 'gru']


def make_model_with_kernels(name, model_kernels, model_rest):
    """A model with the kernels of one model and all other parameters of another."""
    make, layers = models[name]
    model = make(0)
    for layer in layers:
        weights = model_rest.get_layer(layer).get_weights()
        weights[0] = model_kernels.get_layer(layer).get_weights()[0]
        model.get_layer(layer).set_weights(weights)
    return model


def convert(name, model, output_dir, io_type, external=None, parameter_banks=1):
    """Converts with no external parameters, all parameters external (external='all') or only the kernels
    (external='weight')."""
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<16,6>', backend='Altera'
    )
    if external:
        for layer, roles in models[name][1].items():
            config['LayerName'][layer]['ExternalParameters'] = roles if external == 'all' else [external]
    if name == 'batchnorm':
        # An external batch normalization is not fused, so neither may the one of the constant reference
        config['LayerName']['dense']['Precision']['result'] = 'fixed<16,6>'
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


# Depthwise convolutions are not implemented for io_stream in the Altera backend
model_io_types = [
    (name, io_type)
    for name in models
    for io_type in ['io_parallel', 'io_stream']
    if not (name == 'depthwise2d' and io_type == 'io_stream')
]


@pytest.mark.parametrize('name, io_type', model_io_types)
def test_external_parameters(test_case_id, name, io_type):
    """Loading the parameters of another model into the second bank must give exactly the predictions of a model
    converted with those parameters as constants, and the first bank must keep its parameters. Where the result is that
    of a Keras model, also with only the kernels external."""
    output_dir = test_root_path / test_case_id
    make = models[name][0]
    model_a = make(1)
    model_b = make(2)
    X = np.random.default_rng(0).uniform(-2, 2, (20, *model_a.input_shape[1:]))

    hls_a = convert(name, model_a, str(output_dir / 'constant_a'), io_type)
    hls_b = convert(name, model_b, str(output_dir / 'constant_b'), io_type)
    y_a = hls_a.predict(X)
    backend = hls4ml.backends.get_backend('Altera')

    for external in ['all', 'weight'] if name in kernel_only_models else ['all']:
        if external == 'all':
            hls_loaded = hls_b
        else:
            model_loaded = make_model_with_kernels(name, model_b, model_a)
            hls_loaded = convert(name, model_loaded, str(output_dir / 'constant_loaded'), io_type)
            assert not np.array_equal(hls_loaded.predict(X), hls_b.predict(X))
        hls_external = convert(name, model_a, str(output_dir / f'external_{external}'), io_type, external, 2)
        if name == 'dense_bn_fused':
            assert 'bn' not in hls_external.graph
        if name == 'batchnorm':
            assert 'bn' in hls_external.graph

        y_loaded = hls_loaded.predict(X)
        assert not np.array_equal(y_a, y_loaded)

        np.testing.assert_array_equal(hls_external.predict(X), y_a)

        backend.load_parameters(hls_external, hls_b, bank=1)
        np.testing.assert_array_equal(hls_external.predict(X), y_a)
        backend.select_bank(hls_external, 1)
        np.testing.assert_array_equal(hls_external.predict(X), y_loaded)
        backend.select_bank(hls_external, 0)
        np.testing.assert_array_equal(hls_external.predict(X), y_a)


@pytest.mark.parametrize('name, io_type', model_io_types)
def test_constant_parameters_unchanged(test_case_id, name, io_type):
    """Without external parameters, none of their machinery may appear in the generated project."""
    output_dir = test_root_path / test_case_id
    model = models[name][0](1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(output_dir), backend='Altera', io_type=io_type
    )
    hls_model.write()

    # nnet_causal_einsum.h keeps the attention KV cache in a device_global, unrelated to external parameters
    skip = {'nnet_external_parameters.h', 'nnet_causal_einsum.h'}
    for path in (output_dir / 'src').glob('**/*'):
        if path.is_file() and path.name not in skip:
            text = path.read_text()
            for marker in ['external_parameter', 'device_global', 'mode_load_parameters', 'ParameterLoadPipe']:
                assert marker not in text, f'{marker} found in {path}'
    assert '-std=c++20' not in (output_dir / 'CMakeLists.txt').read_text()


@pytest.mark.parametrize('precision', ['fixed<4,2>', 'fixed<1,1>'])
def test_reload_own_parameters(test_case_id, precision):
    """Loading the parameters of the converted model itself must not change its predictions, also at a precision where
    the values written to the weight headers differ from the unrounded values, or where the C++ type is wider than the
    precision (one-bit fixed-point types are emitted with two bits)."""
    model = make_dense(1)
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<16,6>', backend='Altera'
    )
    for layer in ['dense1', 'dense2']:
        config['LayerName'][layer]['ExternalParameters'] = ['weight', 'bias']
        config['LayerName'][layer]['Precision']['weight'] = precision
        config['LayerName'][layer]['Precision']['bias'] = precision
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
    )
    hls_model.compile()
    X = np.random.default_rng(0).uniform(-2, 2, (20, 16))
    y = hls_model.predict(X)

    hls4ml.backends.get_backend('Altera').load_parameters(hls_model, hls_model)
    np.testing.assert_array_equal(hls_model.predict(X), y)


def make_multidimensional_dense(seed, input_shape):
    """A Dense layer over a tensor of more than one dimension, which hls4ml replaces with a convolution."""
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.models.Sequential()
    model.add(Input(input_shape))
    model.add(Dense(4, bias_initializer='random_uniform', name='dense'))
    return model


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('input_shape', [(4, 8), (2, 3, 8)])
def test_external_multidimensional_dense(test_case_id, input_shape, io_type):
    """External parameters chosen for the Dense layer type must stay external when a Dense layer is replaced with a
    convolution."""
    output_dir = test_root_path / test_case_id
    model_a = make_multidimensional_dense(1, input_shape)
    model_b = make_multidimensional_dense(2, input_shape)
    hls_models = {}
    for name, model, external in [('external', model_a, True), ('constant_b', model_b, False)]:
        config = hls4ml.utils.config_from_keras_model(
            model, granularity='type', default_precision='fixed<16,6>', backend='Altera'
        )
        if external:
            config['LayerType']['Dense']['ExternalParameters'] = ['weight', 'bias']
        hls_models[name] = hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(output_dir / name), backend='Altera', io_type=io_type
        )
        hls_models[name].compile()
    hls_external = hls_models['external']
    assert hls_external.graph['dense'].get_attr('external_parameters') == ['weight', 'bias']

    X = np.random.default_rng(0).uniform(-2, 2, (20, *input_shape))
    hls4ml.backends.get_backend('Altera').load_parameters(hls_external, hls_models['constant_b'])
    np.testing.assert_array_equal(hls_external.predict(X), hls_models['constant_b'].predict(X))


def test_external_multidimensional_dense_with_conv(test_case_id):
    """The generated configuration of a convolution in the model must not override the setting of the Dense type."""
    model = tf.keras.models.Sequential([Input((8, 3)), Conv1D(4, 3, name='conv'), Dense(2, name='dense')])
    config = hls4ml.utils.config_from_keras_model(model, granularity='type', backend='Altera')
    config['LayerType']['Dense']['ExternalParameters'] = ['weight']
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
    )
    external = [w.name for w in hls_model.get_weight_variables() if w.storage == 'external']
    assert external == [hls_model.graph['dense'].weights['weight'].name]


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_external_batchnorm_that_does_nothing(test_case_id, io_type):
    """A batch normalization that does nothing is removed, unless its parameters are external."""
    output_dir = test_root_path / test_case_id
    model_a = make_batchnorm(1, random=False)
    model_b = make_batchnorm(2)
    X = np.random.default_rng(0).uniform(-2, 2, (20, 6))
    hls_b = convert('batchnorm', model_b, str(output_dir / 'constant_b'), io_type)
    hls_external = convert('batchnorm', model_a, str(output_dir / 'external'), io_type, 'all')
    assert 'bn' in hls_external.graph

    hls4ml.backends.get_backend('Altera').load_parameters(hls_external, hls_b)
    np.testing.assert_array_equal(hls_external.predict(X), hls_b.predict(X))


def test_external_batchnorm_not_fused(test_case_id):
    """A batch normalization that could be fused into the layer before it stays separate if it is external."""
    model = make_batchnorm(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['bn']['ExternalParameters'] = ['scale', 'bias']
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
    )
    assert 'bn' in hls_model.graph


@pytest.mark.parametrize('external', [None, ['weight'], ('weight',)], ids=['none', 'list', 'tuple'])
@pytest.mark.parametrize('granularity', ['name', 'type'])
def test_link_existing_project(test_case_id, granularity, external):
    """The configuration written to the project can be read back."""
    output_dir = str(test_root_path / test_case_id)
    model = make_dense(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity=granularity, backend='Altera')
    layer_config = config['LayerName']['dense1'] if granularity == 'name' else config['LayerType']['Dense']
    if external:
        layer_config['ExternalParameters'] = external
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend='Altera')
    hls_model.write()
    linked_model = hls4ml.converters.link_existing_project(output_dir)
    if external:
        section = linked_model.config.config['HLSConfig']['LayerName' if granularity == 'name' else 'LayerType']
        assert section['dense1' if granularity == 'name' else 'Dense']['ExternalParameters'] == ['weight']


@pytest.mark.parametrize('name', ['dense', 'gru', 'batchnorm'])
def test_save_load_model(test_case_id, name):
    """External parameters of a saved model are still external when it is loaded."""
    output_dir = test_root_path / test_case_id
    model_a = models[name][0](1)
    hls_external = convert(name, model_a, str(output_dir / 'external'), 'io_parallel', external='all', parameter_banks=2)
    hls_b = convert(name, models[name][0](2), str(output_dir / 'constant_b'), 'io_parallel')

    hls_external.save(output_dir / 'model.fml')
    hls_loaded = hls4ml.converters.load_saved_model(output_dir / 'model.fml')
    hls_loaded.config.config['OutputDir'] = str(output_dir / 'loaded')
    hls_loaded.compile()

    X = np.random.default_rng(0).uniform(-2, 2, (20, *model_a.input_shape[1:]))
    y_a = hls_external.predict(X)
    np.testing.assert_array_equal(hls_loaded.predict(X), y_a)

    backend = hls4ml.backends.get_backend('Altera')
    backend.load_parameters(hls_loaded, hls_b, bank=1)
    np.testing.assert_array_equal(hls_loaded.predict(X), y_a)
    backend.select_bank(hls_loaded, 1)
    np.testing.assert_array_equal(hls_loaded.predict(X), hls_b.predict(X))


def test_external_unsupported_layer(test_case_id):
    model = tf.keras.models.Sequential()
    model.add(Input((5, 3)))
    model.add(SimpleRNN(4, name='rnn'))
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['rnn']['ExternalParameters'] = ['weight']
    with pytest.raises(Exception, match='only supported for'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )


def test_external_bias_with_infer_no_bias(test_case_id, monkeypatch):
    """The inferred types leave room for an external bias, even if it is zero at conversion."""
    monkeypatch.setattr(hls4ml.model.optimizer.get_optimizer('infer_precision_types'), 'infer_no_bias', True)
    output_dir = test_root_path / test_case_id
    hls_models = {}
    for name, bias in [('external', 0), ('constant_b', 7)]:
        model = tf.keras.models.Sequential([Input((2,), name='inp'), Dense(1, name='dense')])
        model.layers[-1].set_weights([np.full((2, 1), 0.5), np.full(1, bias)])
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
        config['LayerName']['inp']['Precision']['result'] = 'fixed<8,1>'
        config['LayerName']['dense']['Precision'].update(weight='fixed<8,1>', bias='fixed<8,4>')
        if name == 'external':
            config['LayerName']['dense']['ExternalParameters'] = ['bias']
        hls_models[name] = hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(output_dir / name), backend='Altera'
        )
    hls_external = hls_models['external']
    hls_external.compile()

    X = np.array([[0.5, 0.25], [-0.5, -0.75]])
    np.testing.assert_array_equal(hls_external.predict(X).flatten(), [0.375, -0.625])
    hls4ml.backends.get_backend('Altera').load_parameters(hls_external, hls_models['constant_b'])
    np.testing.assert_array_equal(hls_external.predict(X).flatten(), [7.375, 6.375])


@pytest.mark.parametrize('n_in, fits', [(512, True), (513, False)])
def test_external_too_many_values(test_case_id, n_in, fits):
    """The compiler limits the number of values. With a reuse factor of 513, padding doubles the number of weights."""
    model = tf.keras.models.Sequential([Input((n_in,)), Dense(64, name='dense')])
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['dense'].update(ExternalParameters=['weight'], ReuseFactor=n_in)
    with nullcontext() if fits else pytest.raises(Exception, match='at most 65535 values, but w2 of dense has 65536'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )


def test_external_unknown_role(test_case_id):
    model = make_dense(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['dense1']['ExternalParameters'] = ['weights']
    with pytest.raises(Exception, match=r"names \['weights'\]"):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )


def test_external_and_bram_factor(test_case_id):
    model = make_dense(1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['Model']['BramFactor'] = 0
    config['LayerName']['dense1']['ExternalParameters'] = ['weight']
    with pytest.raises(Exception, match='BramFactor'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera'
        )
