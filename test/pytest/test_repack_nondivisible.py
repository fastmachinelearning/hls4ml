from pathlib import Path

import keras
import numpy as np
import pytest

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vitis', 'Vivado', 'Catapult', 'Altera'])
@pytest.mark.parametrize(
    'input_shape, target_shape',
    [
        ((4, 6), (3, 8)),
        ((3, 8), (4, 6)),
        ((10, 3), (6, 5)),
        ((6, 5), (10, 3)),
        ((32, 6), (24, 8)),
        ((24, 8), (32, 6)),
        ((4, 6), (2, 12)),
        ((2, 12), (4, 6)),
        ((4, 6), (2, 2, 6)),
    ],
    ids=[
        'widen_6_to_8',
        'narrow_8_to_6',
        'widen_3_to_5',
        'narrow_5_to_3',
        'widen_6_to_8_long',
        'narrow_8_to_6_long',
        'widen_divisible',
        'narrow_divisible',
        'equal_width',
    ],
)
def test_repack_nondivisible(backend, input_shape, target_shape, test_case_id):
    inp = keras.Input(input_shape)
    model = keras.Model(inp, keras.layers.ReLU()(keras.layers.Reshape(target_shape)(inp)))
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='fixed<16,6>'
    )
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend=backend, io_type='io_stream', output_dir=str(test_root_path / test_case_id)
    )
    hls_model.compile()

    # Multiples of 2^-10 are exact in fixed<16,6>.
    x = np.random.default_rng(0).integers(0, 1024, (5, *input_shape)).astype(np.float32) / 1024
    expected = model.predict(x, verbose=0)
    np.testing.assert_array_equal(hls_model.predict(x).reshape(expected.shape), expected)
