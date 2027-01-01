from pathlib import Path

import keras
import numpy as np
import pytest

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_hardened_dot_constant_weights(test_case_id, io_type, synthesis_config):
    """The integer hardened-dot pass of the Altera HLS compiler can stop on an assertion (HardenedDot.cpp) when the
    weights are constants. It only runs in hardware builds, and whether it fails depends on the values of the weights."""
    if not synthesis_config['run_synthesis']:
        pytest.skip('The emulation build does not run the hardened-dot pass, set RUN_SYNTHESIS=true')

    model = keras.Sequential([keras.layers.Input((16,)), keras.layers.Dense(8), keras.layers.ReLU(), keras.layers.Dense(4)])
    rng = np.random.default_rng(0)
    model.set_weights([rng.uniform(-1, 1, w.shape) if w.ndim == 2 else np.zeros(w.shape) for w in model.get_weights()])

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend='Altera', default_precision='fixed<16,6>', default_reuse_factor=1
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend='Altera', io_type=io_type
    )
    hls_model.write()
    report = hls_model.build(**synthesis_config['build_args']['Altera'])
    assert 'HLS' in report['report']
