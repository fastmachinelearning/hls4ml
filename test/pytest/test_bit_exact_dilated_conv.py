"""Test bit_exact precision propagation and distributed arithmetic with a dilated Conv1D."""

from pathlib import Path

import keras
import numpy as np
import pytest

from hls4ml.converters import convert_from_keras_model

try:
    from hgq.config import QuantizerConfigScope
    from hgq.layers import QConv1D
    from hgq.utils import trace_minmax
except ImportError:
    pytest.skip('HGQ2 is not installed', allow_module_level=True)

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('dilation, padding', [(3, 'same'), (2, 'valid')])
@pytest.mark.parametrize('strategy', ['latency', 'distributed_arithmetic'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_bit_exact_dilated_conv1d(test_case_id, backend, strategy, dilation, padding):
    # io_stream carries one type per tensor, so the data quantizers have to be homogeneous
    with (
        QuantizerConfigScope(f0=4, i0=4),
        QuantizerConfigScope(place='datalane', f0=4, i0=4, homogeneous_axis=None, heterogeneous_axis=()),
    ):
        inp = keras.Input((16, 2))
        x = QConv1D(3, 1)(inp)
        out = QConv1D(3, 3, padding=padding, dilation_rate=dilation)(x)
        model = keras.Model(inp, out)

    data = np.random.default_rng(0).standard_normal((500, 16, 2)).astype(np.float32)
    r_keras = trace_minmax(model, data, return_results=True)

    hls_config = {'Model': {'Precision': 'ap_fixed<1,0>', 'ReuseFactor': 1, 'Strategy': strategy}}
    output_dir = str(test_root_path / test_case_id)
    hls_model = convert_from_keras_model(
        model, backend=backend, output_dir=output_dir, hls_config=hls_config, io_type='io_stream'
    )
    hls_model.compile()

    np.testing.assert_array_equal(hls_model.predict(data).reshape(r_keras.shape), r_keras)
