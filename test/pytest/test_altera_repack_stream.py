from pathlib import Path

import keras
import numpy as np
import pytest

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize(
    'input_shape, target_shape',
    [((2, 2, 3), (12,)), ((3, 3, 4), (36,)), ((2, 2, 24), (96,)), ((12,), (4, 3))],
    ids=['widen_3', 'widen_4', 'widen_24', 'narrow_3'],
)
def test_repack_stream_widths(test_case_id, input_shape, target_shape, synthesis_config):
    """Packing a stream into wider data missed the requested II if the input width was not a power of two. That only shows
    in hardware builds, which need RUN_SYNTHESIS=true."""
    inp = keras.Input(input_shape)
    model = keras.Model(inp, keras.layers.ReLU()(keras.layers.Reshape(target_shape)(inp)))

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend='Altera', default_precision='fixed<16,6>'
    )
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(test_root_path / test_case_id),
        backend='Altera',
        io_type='io_stream',
    )
    hls_model.compile()

    # Multiples of 2^-10 are exact in fixed<16,6>
    x = np.random.default_rng(0).integers(-(2**14), 2**14, (20, *input_shape)).astype(np.float32) / 2**10
    y_keras = model.predict(x, verbose=0)
    np.testing.assert_array_equal(hls_model.predict(x).reshape(y_keras.shape), y_keras)

    if synthesis_config['run_synthesis']:
        report = hls_model.build(**synthesis_config['build_args']['Altera'])
        assert 'HLS' in report['report']
