from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from hls4ml.converters import convert_from_pytorch_model
from hls4ml.utils.config import config_from_pytorch_model

test_root_path = Path(__file__).parent

# Only Vivado is covered for now; the other backends share the same frontend and writer code.
BACKENDS = ['Vivado']


class TwoHeads(nn.Module):
    """Returns the output of an intermediate layer together with the final output."""

    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(6, 8)
        self.act = nn.ReLU()
        self.head = nn.Linear(8, 3)

    def forward(self, x):
        h = self.act(self.hidden(x))
        return self.head(h), h


class SingleOutput(nn.Module):
    def __init__(self):
        super().__init__()
        self.dense = nn.Linear(4, 3)

    def forward(self, x):
        return self.dense(x)


def _quantize(t, bits=8):
    return torch.round(t * 2**bits) * 2**-bits


def _convert(model, input_shape, output_dir, backend):
    config = config_from_pytorch_model(model, input_shape, default_precision='fixed<32,16>', backend=backend)
    return convert_from_pytorch_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type='io_parallel'
    )


@pytest.mark.parametrize('backend', BACKENDS)
def test_tuple_return_gives_multiple_outputs(test_case_id, backend):
    model = TwoHeads().eval()
    hls_model = _convert(model, (None, 6), str(test_root_path / test_case_id), backend)

    outputs = hls_model.get_output_variables()
    assert [out.shape for out in outputs] == [[3], [8]]  # head output, then the intermediate activation
    assert outputs[0].name != outputs[1].name


@pytest.mark.parametrize('backend', BACKENDS)
def test_single_output_unchanged(test_case_id, backend):
    model = SingleOutput().eval()
    hls_model = _convert(model, (None, 4), str(test_root_path / test_case_id), backend)

    assert len(hls_model.get_output_variables()) == 1


@pytest.mark.parametrize('backend', BACKENDS)
def test_multi_output_predict(test_case_id, backend):
    model = TwoHeads().eval()
    hls_model = _convert(model, (None, 6), str(test_root_path / test_case_id), backend)
    hls_model.compile()

    x = _quantize(torch.randn(20, 6))
    with torch.no_grad():
        expected = [t.numpy() for t in model(x)]
    predicted = hls_model.predict(x.numpy().astype(np.float64))

    assert len(predicted) == len(expected)
    for hls_out, torch_out in zip(predicted, expected):
        np.testing.assert_allclose(hls_out.reshape(torch_out.shape), torch_out, rtol=0, atol=5e-2)
