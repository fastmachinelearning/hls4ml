from pathlib import Path

import keras
import numpy as np
import pytest

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('reuse_factor', [12, 60])
def test_dense_padded_weights(test_case_id, reuse_factor, io_type):
    """Large weights are padded if the reuse factor is not a power of two, and their type must have the padded size."""
    model = keras.Sequential([keras.layers.Input((60,)), keras.layers.Dense(48, name='dense')])

    X = np.random.default_rng(0).uniform(-1, 1, (100, 60)).astype(np.float32)
    y_keras = model.predict(X)

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend='Altera', default_precision='fixed<16,6>', default_reuse_factor=reuse_factor
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend='Altera', io_type=io_type
    )
    dense = hls_model.graph['dense']
    weight = dense.weights['weight']
    assert dense.get_attr('rfpad') > 0
    assert weight.data.size > 60 * 48
    assert weight.type.n_elem == weight.data.size

    hls_model.compile()
    y_hls = hls_model.predict(X).reshape(y_keras.shape)
    np.testing.assert_allclose(y_hls, y_keras, rtol=0, atol=0.02)
