from pathlib import Path

import keras
import pytest

if keras.__version__ < '3.0.0':
    pytest.skip('This test requires keras 3.0.0 or higher', allow_module_level=True)
import numpy as np
from hgq.config import QuantizerConfig, QuantizerConfigScope
from hgq.layers import QDense
from hgq.quantizer import Quantizer
from hgq.utils import trace_minmax

from hls4ml.backends.fpga.passes.hgq_proxy_model import generate_mask_fn
from hls4ml.converters import convert_from_keras_model
from hls4ml.converters.keras_v3.hgq2._base import extract_fixed_quantizer_config

test_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('heterogeneous', [False, True])
@pytest.mark.parametrize('overflow_mode', ['SAT', 'WRAP'])
@pytest.mark.parametrize('signed', [False, True])
def test_hgq2_1bit_activation(test_case_id, signed, overflow_mode, heterogeneous, backend):
    """1-bit activation quantizers must round and saturate/wrap exactly, also where ac_fixed needs two bits."""
    keras.utils.set_random_seed(0)
    k = int(signed)
    conf = QuantizerConfig(
        'kif', 'datalane', k0=k, i0=1 - k, f0=0, round_mode='RND', overflow_mode=overflow_mode, trainable=False
    )
    inp = keras.layers.Input((8,))
    with QuantizerConfigScope(f0=4, i0=3):
        x = QDense(8, name='dense')(inp)
    quantizer = Quantizer(conf, name='q')
    model = keras.Model(inp, quantizer(x))
    if heterogeneous:
        # Every other channel gets three fractional bits, the rest stay 1-bit
        f = next(w for w in quantizer.weights if w.path.endswith('/f'))
        f.assign(np.array([0, 3] * 4, dtype=np.float32).reshape(f.shape))

    data = np.random.default_rng(0).uniform(-3, 3, (1000, 8)).astype(np.float32)
    r_keras = trace_minmax(model, data, return_results=True)

    model_hls = convert_from_keras_model(
        model,
        output_dir=str(test_path / test_case_id),
        backend=backend,
        io_type='io_parallel',
        hls_config={'Model': {'Precision': 'fixed<1,0>', 'ReuseFactor': 1}},
    )
    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)
    np.testing.assert_array_equal(r_hls, r_keras)


def test_hgq2_dead_channels_stay_zero():
    """A channel trained to a negative total bitwidth is constant zero, not an invalid or 1-bit type."""
    q = Quantizer(QuantizerConfig('kif', 'weight', heterogeneous_axis=(0,)))
    x = keras.ops.arange(8.0, dtype='float32')
    q.build(x.shape)
    q(x)
    i_var, f_var, _ = q.quantizer.weights
    i_var.assign(np.array([1, 1, 1, -2, 1, 1, 1, 1], dtype=np.float32))
    f_var.assign(np.array([3, 3, 3, -4, 3, 3, 3, 3], dtype=np.float32))

    with pytest.warns(UserWarning, match='total bitwidth < 0'):
        conf = extract_fixed_quantizer_config(q, keras.Input(shape=(8,)), is_input=True)
    k, b, i = (np.ravel(a) for a in conf['mask_kbi'])
    assert b[3] == 0 and i[3] == 0
    assert (b >= 0).all()

    mask_fn = generate_mask_fn('mask', (8,), *(a.reshape(1, 8) for a in (k, b, i)), 'RND', 'SAT', 'vivado')
    assert 'out[3] = 0;' in mask_fn


def _dead_quantizer_model():
    """A QDense whose homogeneous input quantizer is trained to a negative total bitwidth."""
    keras.utils.set_random_seed(0)
    conf = QuantizerConfig('kif', 'datalane', k0=0, i0=1, f0=3, round_mode='RND', overflow_mode='SAT', trainable=False)
    inp = keras.layers.Input((8,))
    dense = QDense(4, iq_conf=conf, bias_initializer='ones', name='dense')
    model = keras.Model(inp, dense(inp))
    for name, value in (('i', -2), ('f', -4)):
        var = next(w for w in dense.iq.quantizer.weights if w.path.endswith(f'/{name}'))
        var.assign(np.full(var.shape, value, dtype=np.float32))
    return model


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
def test_hgq2_dead_quantizer_outputs_zero(test_case_id, backend):
    """A homogeneous quantizer trained to a negative total bitwidth outputs zero, which no fused type can carry."""
    model = _dead_quantizer_model()
    data = np.random.default_rng(0).uniform(0, 1, (200, 8)).astype(np.float32)
    r_keras = np.asarray(model(data))

    with pytest.warns(UserWarning, match='total bitwidth < 0'):
        model_hls = convert_from_keras_model(
            model, output_dir=str(test_path / test_case_id), backend=backend, io_type='io_parallel'
        )
    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)
    np.testing.assert_array_equal(r_hls, r_keras)


@pytest.mark.parametrize(
    'backend, io_type, reason',
    [
        ('Vivado', 'io_stream', r'Vivado\.FixedPointQuantizer\.io_type'),
        ('Vitis', 'io_stream', r'Vitis\.FixedPointQuantizer\.io_type'),
        ('Altera', 'io_stream', r'dense_iq: the quantizer has total bitwidth <= 0 everywhere'),
        ('Catapult', 'io_parallel', r'Catapult\.FixedPointQuantizer, the layer is not supported'),
        ('Catapult', 'io_stream', r'Catapult\.FixedPointQuantizer, the layer is not supported'),
    ],
)
def test_hgq2_dead_quantizer_refused(test_case_id, backend, io_type, reason):
    """Where the kept quantizer has no implementation, conversion is refused instead of fusing it into a nonzero type."""
    model = _dead_quantizer_model()
    with pytest.warns(UserWarning, match='total bitwidth < 0'), pytest.raises(NotImplementedError, match=reason):
        convert_from_keras_model(model, output_dir=str(test_path / test_case_id), backend=backend, io_type=io_type)
