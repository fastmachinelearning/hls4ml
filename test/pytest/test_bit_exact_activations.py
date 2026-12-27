from pathlib import Path

import keras
import numpy as np
import pytest

if keras.__version__ < '3.0.0':
    pytest.skip('This test requires keras 3.0.0 or higher', allow_module_level=True)

from hgq.config import QuantizerConfig, QuantizerConfigScope
from hgq.layers import QDense
from hgq.quantizer import Quantizer
from hgq.utils import trace_minmax
from keras.layers import Activation, PReLU, ReLU

from hls4ml.converters import convert_from_keras_model

test_root_path = Path(__file__).parent

activations = {
    'sigmoid': lambda: Activation('sigmoid'),
    'tanh': lambda: Activation('tanh'),
    'softplus': lambda: Activation('softplus'),
    'softsign': lambda: Activation('softsign'),
    'selu': lambda: Activation('selu'),
    'clippedrelu': lambda: ReLU(max_value=0.5 + 2**-8),
    'prelu': lambda: PReLU(alpha_initializer=keras.initializers.Constant(0.25)),
}

# Small inputs, inputs that fill the range of their type, and larger inputs
kernel_initializers = {
    'small': keras.initializers.RandomUniform(-0.02, 0.02),
    'identity': keras.initializers.Identity(),
    'large': keras.initializers.RandomUniform(-0.25, 0.25),
}


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('activation', activations)
def test_bit_exact_activation(test_case_id, activation, io_type, backend):
    """The inferred output type must hold the whole output range, also when the input is known to be small."""
    if activation == 'selu' and io_type == 'io_stream':
        pytest.skip('The io_stream selu kernel casts its slope to the input type, which overflows for small inputs')

    keras.utils.set_random_seed(0)
    with QuantizerConfigScope(place='all', default_q_type='kif', overflow_mode='WRAP', f0=6):
        inp = keras.Input((3, 8))
        outputs = []
        for initializer in kernel_initializers.values():
            outputs.append(activations[activation]()(QDense(4, kernel_initializer=initializer)(inp)))
        model = keras.Model(inp, outputs)

    data = np.random.default_rng(0).uniform(-1.95, 1.95, (1000, 3, 8)).astype(np.float32)
    r_keras = trace_minmax(model, data, return_results=True)

    model_hls = convert_from_keras_model(
        model, output_dir=str(test_root_path / test_case_id), backend=backend, io_type=io_type
    )
    model_hls.compile()
    r_hls = model_hls.predict(data)

    for y_hls, y_keras, out_var in zip(r_hls, r_keras, model_hls.get_output_variables(), strict=True):
        # The tables hold ap_fixed<18,8> values, and have at most as many steps per unit of the input
        np.testing.assert_allclose(y_hls.reshape(y_keras.shape), y_keras, rtol=0, atol=2.5 * 2**-10)
        if activation != 'prelu':  # Without a rule of its own, it gets 127 integer bits
            assert out_var.type.precision.integer < 8


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('activation', ['softplus', 'selu'])
def test_bit_exact_wide_input(test_case_id, activation, backend):
    """A 16-bit input gives a table of 65536 entries, which a signed 16-bit index can't address."""
    kwargs = {'k0': True, 'f0': 12, 'overflow_mode': 'WRAP', 'heterogeneous_axis': ()}
    inp = keras.Input((8, 8))
    x = Quantizer(QuantizerConfig('kif', 'datalane', i0=3, **kwargs))(inp)
    x = activations[activation]()(x)
    # Altera can't read back a type wider than 128 bits
    out = Quantizer(QuantizerConfig('kif', 'datalane', i0=4, **kwargs))(x)
    model = keras.Model(inp, out)

    data = np.linspace(-7.9, 7.9, 6400, dtype=np.float32).reshape(-1, 8, 8)
    y_keras = model.predict(data, verbose=0)

    model_hls = convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id), backend=backend)
    model_hls.compile()
    y_hls = model_hls.predict(data).reshape(y_keras.shape)

    np.testing.assert_allclose(y_hls, y_keras, rtol=0, atol=2.5 * 2**-10)
