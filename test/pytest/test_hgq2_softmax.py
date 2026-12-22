from pathlib import Path

import keras
import pytest

if keras.__version__ < '3.0.0':
    pytest.skip('This test requires keras 3.0.0 or higher', allow_module_level=True)
import numpy as np
from hgq.config import QuantizerConfig, QuantizerConfigScope
from hgq.layers import QSoftmax
from hgq.utils import trace_minmax

from hls4ml.converters import convert_from_keras_model

test_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
def test_hgq2_softmax_large_tables(test_case_id, backend):
    """Bit-exact tables larger than TableSize must be kept at full size to stay bit-exact."""
    with QuantizerConfigScope(f0=9, i0=4):
        conf = QuantizerConfig('kif', 'datalane', f0=9, i0=4)
        inp = keras.layers.Input((8,))
        out = QSoftmax(stable=True, exp_iq_conf=conf, inv_iq_conf=conf, enable_iq=True, enable_oq=True, name='smax')(inp)
        model = keras.Model(inp, out)

    data = (np.random.default_rng(0).standard_normal((1000, 8)) * 3).astype(np.float32)
    r_keras = trace_minmax(model, data, return_results=True)

    with pytest.warns(UserWarning, match='exceed TableSize'):
        model_hls = convert_from_keras_model(
            model,
            output_dir=str(test_path / test_case_id),
            backend=backend,
            io_type='io_parallel',
            hls_config={'Model': {'Precision': 'fixed<1,0>', 'ReuseFactor': 1}},
        )
    assert model_hls.graph['smax'].get_attr('exp_table_size') > 1024

    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)
    np.testing.assert_array_equal(r_hls, r_keras)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('stable', [True, False])
def test_hgq2_softmax_signed_wrap(test_case_id, backend, stable):
    """Without trace_minmax the table input quantizers stay signed, and an overflowing sum or normalized
    input wraps into their negative range. The emitted types must keep the sign bit to wrap the same way."""
    keras.utils.set_random_seed(0)
    inp = keras.layers.Input((8,))
    out = QSoftmax(stable=stable, enable_iq=True, name='smax')(inp)
    model = keras.Model(inp, out)

    # On the input quantizer's grid, and wide enough to overflow the default table input quantizers
    data = np.round(np.random.default_rng(0).uniform(-4, 4, (2000, 8)) * 64) / 64
    data = np.clip(data, -4, 4 - 1 / 64).astype(np.float32)
    r_keras = np.asarray(model(data))

    model_hls = convert_from_keras_model(
        model, output_dir=str(test_path / test_case_id), backend=backend, io_type='io_parallel'
    )
    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)
    np.testing.assert_array_equal(r_hls, r_keras)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
def test_hgq2_softmax_wrapped_input_overflows_exp(test_case_id, backend):
    """With many integer bits, a wrapped normalized input is negative enough that its exp overflows float to inf.
    The table entry must saturate as HGQ's does."""
    keras.utils.set_random_seed(0)
    iq_conf = QuantizerConfig('kif', 'datalane', k0=1, i0=10, f0=2, round_mode='RND', overflow_mode='SAT')
    exp_iq_conf = QuantizerConfig('kif', 'table', k0=1, i0=9, f0=2, round_mode='RND', overflow_mode='WRAP')
    inp = keras.layers.Input((8,))
    out = QSoftmax(stable=True, enable_iq=True, iq_conf=iq_conf, exp_iq_conf=exp_iq_conf, name='smax')(inp)
    model = keras.Model(inp, out)

    data = np.round(np.random.default_rng(0).uniform(-500, 500, (2000, 8)) * 4) / 4
    data = data.astype(np.float32)
    r_keras = np.asarray(model(data))

    model_hls = convert_from_keras_model(
        model, output_dir=str(test_path / test_case_id), backend=backend, io_type='io_parallel'
    )
    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)
    np.testing.assert_array_equal(r_hls, r_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('parallelization_factor', [-1, 1, 3])
@pytest.mark.parametrize('axis', [-1, 1])
def test_hgq2_softmax_multidim_parallelization(test_case_id, backend, parallelization_factor, axis):
    """Multidimensional softmax must stay bit-exact when fewer slices than all are computed in parallel."""
    with QuantizerConfigScope(f0=6, i0=3):
        inp = keras.layers.Input((6, 5))
        out = QSoftmax(
            axis=axis,
            stable=True,
            enable_iq=True,
            enable_oq=True,
            parallelization_factor=parallelization_factor,
            name='smax',
        )(inp)
        model = keras.Model(inp, out)

    data = (np.random.default_rng(0).standard_normal((1000, 6, 5)) * 3).astype(np.float32)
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
