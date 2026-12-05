from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import hls4ml

test_root_path = Path(__file__).parent

# The Altera sigmoid and tanh lookup tables cover |x| in [0, MAX_VALUE) with MAX_VALUE = 8 and 4.
# An input of exactly +-MAX_VALUE gives index = table_size, one past the end of the table,
# unless it is clamped to the last entry like every larger input.


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('activation, max_value', [(nn.Sigmoid(), 8.0), (nn.Tanh(), 4.0)], ids=['sigmoid', 'tanh'])
def test_activation_at_table_boundary(test_case_id, activation, max_value, io_type):
    backend = 'Altera'
    model = nn.Sequential(activation).eval()

    X = np.array([[max_value, -max_value, max_value - 0.5, -(max_value - 0.5)]] * 4, dtype=np.float64)

    config = hls4ml.utils.config_from_pytorch_model(
        model, (None, X.shape[1]), default_precision='fixed<16,6>', backend=backend
    )
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend, io_type=io_type
    )
    hls_model.compile()

    with torch.no_grad():
        expected = model(torch.from_numpy(X)).numpy()
    predicted = hls_model.predict(X).reshape(expected.shape)

    np.testing.assert_allclose(predicted, expected, rtol=0, atol=2e-2)
