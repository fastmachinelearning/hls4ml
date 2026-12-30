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


class NestedTuple(nn.Module):
    """Nested return structure: the outputs are flattened in return order."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(4, 2)
        self.c = nn.Linear(4, 5)

    def forward(self, x):
        return self.a(x), (self.b(x), self.c(x))


class DictReturn(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(4, 2)

    def forward(self, x):
        return {'first': self.b(x), 'second': self.a(x)}


class UnusedLayer(nn.Module):
    """A layer whose result is discarded is not a model output."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Linear(4, 2)
        self.a = nn.Linear(4, 3)

    def forward(self, x):
        _ = self.unused(x)
        return self.a(x)


class ReturnBeforeLastLayer(nn.Module):
    """The returned tensor feeds a later layer whose result is discarded."""

    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(3, 2)

    def forward(self, x):
        h = self.a(x)
        _ = self.b(h)
        return h


class ReturnedTwice(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)
        self.b = nn.Linear(3, 2)

    def forward(self, x):
        h = self.a(x)
        return h, self.b(h), h


class ReturnsInput(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 3)

    def forward(self, x):
        return self.a(x), x


class FeatureMapAndFlatten(nn.Module):
    """Returns a feature map and its flattened copy, which is a reshape of a tensor that is already an output."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 3, 2)

    def forward(self, x):
        h = self.conv(x)
        return h, torch.flatten(h, 1)


def _quantize(t, bits=8):
    return torch.round(t * 2**bits) * 2**-bits


def _convert(model, input_shape, output_dir, backend, io_type='io_parallel'):
    config = config_from_pytorch_model(model, input_shape, default_precision='fixed<32,16>', backend=backend)
    return convert_from_pytorch_model(model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type)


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


@pytest.mark.parametrize(
    'model_cls, expected_outputs',
    [
        (NestedTuple, ['a', 'b', 'c']),
        (DictReturn, ['b', 'a']),
        (UnusedLayer, ['a']),
        (ReturnBeforeLastLayer, ['a']),
        (ReturnedTwice, ['a', 'b']),
    ],
)
@pytest.mark.parametrize('backend', BACKENDS)
def test_outputs_follow_return_value(test_case_id, backend, model_cls, expected_outputs):
    model = model_cls().eval()
    hls_model = _convert(model, (None, 4), str(test_root_path / test_case_id), backend)

    assert hls_model.outputs == expected_outputs


@pytest.mark.parametrize('backend', BACKENDS)
def test_returning_input_raises(test_case_id, backend):
    model = ReturnsInput().eval()
    with pytest.raises(Exception, match='is a model input'):
        _convert(model, (None, 4), str(test_root_path / test_case_id), backend)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('model_cls, input_shape', [(TwoHeads, (6,)), (FeatureMapAndFlatten, (2, 4, 4))])
def test_multi_output_predict(test_case_id, backend, io_type, model_cls, input_shape):
    # In both models a returned tensor also feeds the next layer, so io_stream needs a cloned stream (CloneOutput)
    model = model_cls().eval()
    hls_model = _convert(model, (None, *input_shape), str(test_root_path / test_case_id), backend, io_type=io_type)
    hls_model.compile()

    x = _quantize(torch.randn(20, *input_shape))
    with torch.no_grad():
        expected = [t.numpy() for t in model(x)]
    predicted = hls_model.predict(x.numpy().astype(np.float64))

    assert len(predicted) == len(expected)
    for hls_out, torch_out in zip(predicted, expected):
        np.testing.assert_allclose(hls_out.reshape(torch_out.shape), torch_out, rtol=0, atol=5e-2)
