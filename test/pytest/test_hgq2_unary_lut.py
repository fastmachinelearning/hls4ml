from pathlib import Path

import keras
import pytest

if keras.__version__ < '3.0.0':
    pytest.skip('This test requires keras 3.0.0 or higher', allow_module_level=True)
import numpy as np
from hgq.config import QuantizerConfig
from hgq.layers import QDense
from hgq.layers.activation import QUnaryFunctionLUT
from hgq.utils import trace_minmax

from hls4ml.converters import convert_from_keras_model

test_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('oq_modes', [('RND_CONV', 'SAT'), ('TRN', 'WRAP')])
@pytest.mark.parametrize('shape', [(8,), (4, 8), (2, 3, 8)], ids=['rank2', 'rank3', 'rank4'])
def test_hgq2_unary_lut(test_case_id, shape, oq_modes, backend):
    """The table of a QUnaryFunctionLUT must be bit-exact for inputs of any rank."""
    keras.utils.set_random_seed(0)
    round_mode, overflow_mode = oq_modes
    oq_conf = QuantizerConfig('kbi', 'table', b0=8, i0=1, round_mode=round_mode, overflow_mode=overflow_mode)
    inp = keras.Input(shape)
    x = QDense(8)(inp)
    out = QUnaryFunctionLUT(keras.ops.tanh, oq_conf=oq_conf, allow_heterogeneous_table=False)(x)
    model = keras.Model(inp, out)

    data = np.random.default_rng(0).uniform(-2, 2, (1000,) + shape).astype(np.float32)
    r_keras = trace_minmax(model, data, return_results=True)

    model_hls = convert_from_keras_model(
        model, output_dir=str(test_path / test_case_id), backend=backend, io_type='io_parallel'
    )
    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)
    np.testing.assert_array_equal(r_hls, r_keras)


def test_hgq2_unary_lut_stream(test_case_id, synthesis_config):
    """The io_stream kernel passed the raw bits of the input to the index function, which Vitis HLS does not compile."""
    iq_conf = QuantizerConfig('kif', 'datalane', k0=True, i0=1, f0=4, heterogeneous_axis=())
    oq_conf = QuantizerConfig('kif', 'datalane', k0=True, i0=1, f0=6, heterogeneous_axis=())
    inp = keras.Input((8,))
    out = QUnaryFunctionLUT(
        keras.ops.tanh, iq_conf=iq_conf, oq_conf=oq_conf, allow_heterogeneous_input=False, allow_heterogeneous_table=False
    )(inp)
    model = keras.Model(inp, out)

    data = np.random.default_rng(0).uniform(-2, 2, (1000, 8)).astype(np.float32)
    r_keras = model.predict(data, verbose=0)

    model_hls = convert_from_keras_model(
        model, output_dir=str(test_path / test_case_id), backend='Vitis', io_type='io_stream'
    )
    model_hls.compile()
    np.testing.assert_array_equal(model_hls.predict(data).reshape(r_keras.shape), r_keras)

    if synthesis_config['run_synthesis']:
        report = model_hls.build(**synthesis_config['build_args']['Vitis'])
        assert 'CSynthesisReport' in report
