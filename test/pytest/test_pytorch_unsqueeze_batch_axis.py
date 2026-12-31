from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from hls4ml.converters import convert_from_pytorch_model
from hls4ml.utils.config import config_from_pytorch_model

test_root_path = Path(__file__).parent


class Unsqueeze0(nn.Module):
    def forward(self, x):
        return torch.relu(x.unsqueeze(0))


class GRUStep(nn.Module):
    """One recurrent step with the hidden state as an input, passed to nn.GRU as h.unsqueeze(0)."""

    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(6, 8, batch_first=True)

    def forward(self, x, h):
        out, _ = self.gru(x.unsqueeze(1), h.unsqueeze(0))
        return out.squeeze(1)


def _quantize(t, bits=8):
    return torch.round(t * 2**bits) * 2**-bits


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_unsqueeze_dim0_of_batched_tensor(test_case_id, backend, io_type):
    model = Unsqueeze0().eval()
    config = config_from_pytorch_model(
        model, (None, 5), channels_last_conversion='off', default_precision='fixed<32,16>', backend=backend
    )
    hls_model = convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend, io_type=io_type
    )
    reshape = next(layer for layer in hls_model.get_layers() if 'unsqueeze' in layer.name)
    assert list(reshape.get_attr('target_shape')) == [1, 5]

    hls_model.compile()
    x = _quantize(torch.randn(10, 5))
    expected = torch.relu(x).numpy()
    predicted = hls_model.predict(x.numpy().astype(np.float64)).reshape(expected.shape)
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-2)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_gru_initial_state_from_unsqueeze(test_case_id, backend):
    model = GRUStep().eval()
    config = config_from_pytorch_model(
        model, [(None, 6), (None, 8)], channels_last_conversion='off', default_precision='fixed<32,16>', backend=backend
    )
    hls_model = convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend, io_type='io_parallel'
    )
    hls_model.compile()

    x = _quantize(torch.randn(10, 6))
    h = _quantize(torch.rand(10, 8) * 2 - 1)
    with torch.no_grad():
        expected = model(x, h).numpy()
    predicted = hls_model.predict([x.numpy().astype(np.float64), h.numpy().astype(np.float64)]).reshape(expected.shape)
    np.testing.assert_allclose(predicted, expected, rtol=0, atol=2e-2)
