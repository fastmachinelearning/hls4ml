from pathlib import Path

import keras
import numpy as np
import pytest
import qkeras
from keras.layers import BatchNormalization, Dense, Input

import hls4ml

test_root_path = Path(__file__).parent


class TernaryDense(Dense):
    """A Dense layer with ternary weights and bias, which hls4ml recognizes by its class name and quantizes itself."""

    def call(self, inputs):
        def ternary(x):
            return keras.ops.where(x > 0.5, 1.0, keras.ops.where(x <= -0.5, -1.0, 0.0))

        return keras.ops.matmul(inputs, ternary(self.kernel)) + ternary(self.bias)


def make_ternary(seed):
    """A ternary Dense layer between batch normalizations with binary activations, into which hls4ml can move its bias.
    The seed sets the parameters of the Dense layer; those of the batch normalizations are always the same."""
    model = keras.models.Sequential()
    model.add(Input((16,)))
    model.add(BatchNormalization(name='bn1'))
    model.add(qkeras.QActivation(qkeras.binary(), name='act1'))
    model.add(TernaryDense(8, name='dense'))
    model.add(BatchNormalization(name='bn2'))
    model.add(qkeras.QActivation(qkeras.binary(), name='act2'))
    rng_bn = np.random.default_rng(0)
    for layer in model.layers:
        if isinstance(layer, BatchNormalization):
            n = layer.get_weights()[0].shape[0]
            layer.set_weights(
                [
                    rng_bn.uniform(0.5, 1.5, n),
                    rng_bn.uniform(-1, 1, n),
                    rng_bn.uniform(-1, 1, n),
                    rng_bn.uniform(0.5, 1.5, n),
                ]
            )
    rng = np.random.default_rng(seed)
    dense = model.get_layer('dense')
    dense.set_weights([rng.uniform(-1, 1, w.shape) for w in dense.get_weights()])
    return model


def test_external_bias_of_ternary_dense(test_case_id):
    """The bias of a ternary Dense layer between batch normalizations with binary activations is otherwise moved into the
    thresholds of the next one, where it could not be loaded."""
    output_dir = test_root_path / test_case_id
    model_a = make_ternary(1)
    model_b = make_ternary(2)
    hls_models = []
    for name, model in [('a', model_a), ('b', model_b)]:
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
        config['LayerName']['dense']['ExternalParameters'] = ['weight', 'bias']
        hls_models.append(
            hls4ml.converters.convert_from_keras_model(
                model, hls_config=config, output_dir=str(output_dir / name), backend='Altera'
            )
        )
    hls_a, hls_b = hls_models
    hls_a.compile()

    # Inputs on a grid of 1/16, which the default precision holds exactly; the binary output stores -1 as 0
    X = np.round(np.random.default_rng(0).uniform(-1, 1, (100, 16)) * 16) / 16
    y_a = model_a.predict(X)
    y_b = model_b.predict(X)
    assert not np.array_equal(y_a, y_b)
    np.testing.assert_array_equal(2 * hls_a.predict(X).reshape(y_a.shape) - 1, y_a)

    hls4ml.backends.get_backend('Altera').load_parameters(hls_a, hls_b)
    np.testing.assert_array_equal(2 * hls_a.predict(X).reshape(y_b.shape) - 1, y_b)


def make_qkeras_alpha(seed, layer, alpha, kernel_seed=None):
    """A QKeras layer with an alpha, whose bias and scale hls4ml moves to an ApplyAlpha layer. The kernel can come
    from another seed."""
    keras.utils.set_random_seed(seed)
    quantizers = {
        'kernel_quantizer': qkeras.quantized_bits(4, 0, alpha=alpha),
        'bias_quantizer': qkeras.quantized_bits(8, 3),
        'bias_initializer': 'random_uniform',
    }
    if layer == 'QDense':
        input_shape = (16,)
        q_layer = qkeras.QDense(8, name='layer', **quantizers)
    else:
        input_shape = (6, 6, 3)
        q_layer = qkeras.QConv2D(4, (3, 3), name='layer', **quantizers)
    model = keras.models.Sequential([Input(input_shape), q_layer])
    if kernel_seed is not None:
        kernel = make_qkeras_alpha(kernel_seed, layer, alpha).get_layer('layer').get_weights()[0]
        model.get_layer('layer').set_weights([kernel, model.get_layer('layer').get_weights()[1]])
    return model


@pytest.mark.parametrize('external', ['all', 'weight'])
@pytest.mark.parametrize('layer', ['QDense', 'QConv2D'])
@pytest.mark.parametrize('alpha', ['auto', 'auto_po2'])
def test_external_with_qkeras_alpha(test_case_id, alpha, layer, external):
    """A QKeras alpha moves the bias and the scale of the weights to an ApplyAlpha layer, from which they must be
    loaded too."""
    output_dir = test_root_path / test_case_id
    model_a = make_qkeras_alpha(1, layer, alpha)
    model_b = make_qkeras_alpha(2, layer, alpha)
    model_loaded = model_b if external == 'all' else make_qkeras_alpha(1, layer, alpha, kernel_seed=2)

    def convert_qkeras(model, name, roles=None):
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
        if roles:
            config['LayerName']['layer']['ExternalParameters'] = roles
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(output_dir / name), backend='Altera'
        )
        hls_model.compile()
        return hls_model

    hls_a = convert_qkeras(model_a, 'constant_a')
    hls_b = convert_qkeras(model_b, 'constant_b')
    hls_loaded = convert_qkeras(model_loaded, 'constant_loaded')
    hls_external = convert_qkeras(model_a, 'external', ['weight', 'bias'] if external == 'all' else ['weight'])
    alpha_layer = hls_external.graph['layer_alpha']
    assert alpha_layer.get_attr('external_parameters') == (['scale', 'bias'] if external == 'all' else ['scale'])
    assert hls_b.graph['layer_alpha'].get_weights('bias').type.precision == alpha_layer.get_weights('bias').type.precision

    X = np.random.default_rng(0).uniform(-2, 2, (20, *model_a.input_shape[1:]))
    y_a = hls_a.predict(X)
    y_loaded = hls_loaded.predict(X)
    assert not np.array_equal(y_a, y_loaded)
    np.testing.assert_array_equal(hls_external.predict(X), y_a)

    hls4ml.backends.get_backend('Altera').load_parameters(hls_external, hls_b)
    np.testing.assert_array_equal(hls_external.predict(X), y_loaded)


@pytest.mark.parametrize('external', ['all', 'weight'])
@pytest.mark.parametrize('layer', ['QDense', 'QConv2D', 'QConv2DBatchnorm'])
def test_external_po2(test_case_id, layer, external):
    """The types of external power-of-two parameters, and those inferred from them, must hold every value of the
    quantizer, not only the values at conversion."""
    output_dir = test_root_path / test_case_id

    def convert_po2(name, scale, roles=None):
        kwargs = {'kernel_quantizer': qkeras.quantized_po2(5), 'bias_quantizer': qkeras.quantized_po2(5), 'name': 'layer'}
        if layer == 'QDense':
            input_shape, q_layer = (8,), qkeras.QDense(4, **kwargs)
        else:
            input_shape, q_layer = (5, 5, 3), getattr(qkeras, layer)(4, (3, 3), **kwargs)
        model = keras.models.Sequential([Input(input_shape), q_layer])
        rng = np.random.default_rng(1)
        # Powers of two: scale or scale / 2, of either sign
        scales = [scale, scale if external == 'all' else 0.5]
        for w, s in zip([q_layer.kernel, q_layer.bias], scales):
            w.assign(s / rng.choice([1, 2], w.shape) * rng.choice([-1, 1], w.shape))
        if layer == 'QConv2DBatchnorm':
            # A batch normalization that does nothing
            q_layer.batchnorm.moving_variance.assign(np.full(4, 1 - q_layer.batchnorm.epsilon))
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
        if roles:
            config['LayerName']['layer']['ExternalParameters'] = roles
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(output_dir / name), backend='Altera'
        )
        hls_model.compile()
        return model, hls_model

    keras_a, hls_external = convert_po2('external', 0.5, ['weight', 'bias'] if external == 'all' else ['weight'])
    keras_b, hls_b = convert_po2('constant_b', 128)

    # Multiples of 1/16, exact in the input type
    X = np.random.default_rng(0).integers(-496, 497, (20, *keras_a.input_shape[1:])) / 16
    y_a = keras_a.predict(X)
    y_b = keras_b.predict(X)
    np.testing.assert_array_equal(hls_external.predict(X).reshape(y_a.shape), y_a)

    hls4ml.backends.get_backend('Altera').load_parameters(hls_external, hls_b)
    np.testing.assert_array_equal(hls_external.predict(X).reshape(y_b.shape), y_b)


def test_load_po2_out_of_range(test_case_id):
    """Loading a power of two whose exponent does not fit in the type of the external parameter is an error."""
    hls_models = []
    for bits, value in [(3, 1), (5, 128)]:
        layer = qkeras.QDense(4, kernel_quantizer=qkeras.quantized_po2(bits), use_bias=False, name='dense')
        model = keras.models.Sequential([Input((8,)), layer])
        layer.set_weights([np.full((8, 4), value)])
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
        config['LayerName']['dense']['ExternalParameters'] = ['weight']
        hls_models.append(
            hls4ml.converters.convert_from_keras_model(
                model, hls_config=config, output_dir=str(test_root_path / f'{test_case_id}_{bits}'), backend='Altera'
            )
        )
        hls_models[-1].write()
    with pytest.raises(Exception, match='do not fit'):
        hls4ml.backends.get_backend('Altera').load_parameters(*hls_models)


def test_external_with_bit_exact(test_case_id):
    """Bit-exact precision analysis narrows the parameter types to the values at conversion, so it is rejected."""
    model = keras.models.Sequential()
    model.add(Input((8,)))
    model.add(qkeras.QActivation(qkeras.quantized_bits(8, 2, alpha=1)))
    model.add(qkeras.QDense(4, kernel_quantizer=qkeras.quantized_bits(6, 1, alpha=1), name='dense'))
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['dense']['ExternalParameters'] = ['weight']
    with pytest.raises(Exception, match='cannot be used with BitExact'):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Altera', bit_exact=True
        )
