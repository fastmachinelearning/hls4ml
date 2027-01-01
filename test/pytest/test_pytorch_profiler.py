from pathlib import Path

import numpy as np
import pytest

import hls4ml
from hls4ml.model.profiling import activations_torch, compare, get_ymodel_torch, numerical

try:
    import torch
    import torch.nn as nn

    __torch_profiling_enabled__ = True
except ImportError:
    __torch_profiling_enabled__ = False


class SubClassModel(torch.nn.Module):
    def __init__(self, layers) -> None:
        super().__init__()
        for idx, layer in enumerate(layers):
            setattr(self, f'layer_{idx}', layer)


class ModuleListModel(torch.nn.Module):
    def __init__(self, layers) -> None:
        super().__init__()
        self.layer = torch.nn.ModuleList(layers)


class NestedSequentialModel(torch.nn.Module):
    def __init__(self, layers) -> None:
        super().__init__()
        self.model = torch.nn.Sequential(*layers)


def count_bars_in_figure(fig):
    count = 0
    for ax in fig.get_axes():
        count += len(ax.patches)
    return count


# Reusable parameter list
test_layers = [
    (4, [nn.Linear(10, 20), nn.Linear(20, 5)]),
    (3, [nn.Linear(10, 20), nn.BatchNorm1d(20)]),
    (6, [nn.Linear(10, 20), nn.Linear(20, 5), nn.Conv1d(3, 16, kernel_size=3)]),
    (6, [nn.Linear(15, 30), nn.Linear(30, 15), nn.Conv2d(1, 32, kernel_size=3)]),
    (6, [nn.RNN(64, 128), nn.Linear(128, 10)]),
    (6, [nn.LSTM(64, 128), nn.Linear(128, 10)]),
    (6, [nn.GRU(64, 128), nn.Linear(128, 10)]),
]


@pytest.mark.parametrize('layers', test_layers)
def test_sequential_model(layers):
    if __torch_profiling_enabled__:
        param_count, layers = layers
        model = torch.nn.Sequential(*layers)
        wp, _, _, _ = numerical(model)
        assert count_bars_in_figure(wp) == param_count


@pytest.mark.parametrize('layers', test_layers)
def test_subclass_model(layers):
    if __torch_profiling_enabled__:
        param_count, layers = layers
        model = SubClassModel(layers)
        wp, _, _, _ = numerical(model)
        assert count_bars_in_figure(wp) == param_count


@pytest.mark.parametrize('layers', test_layers)
def test_modulelist_model(layers):
    if __torch_profiling_enabled__:
        param_count, layers = layers
        model = ModuleListModel(layers)
        wp, _, _, _ = numerical(model)
        assert count_bars_in_figure(wp) == param_count


@pytest.mark.parametrize('layers', test_layers)
def test_nested_model(layers):
    if __torch_profiling_enabled__:
        param_count, layers = layers
        model = NestedSequentialModel(layers)
        wp, _, _, _ = numerical(model)
        assert count_bars_in_figure(wp) == param_count


test_root_path = Path(__file__).parent


class FunctionalReluModel(torch.nn.Module):
    """Not a Sequential: the ReLU is a function call in forward()."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc2(torch.nn.functional.relu(self.fc1(x)))


class ConvModel(torch.nn.Module):
    def __init__(self, out_channels=3) -> None:
        super().__init__()
        self.conv = nn.Conv2d(2, out_channels, kernel_size=3)
        self.fc = nn.Linear(out_channels * 4 * 4, 5)

    def forward(self, x):
        return self.fc(torch.flatten(torch.nn.functional.relu(self.conv(x)), 1))


def test_activations_torch_uses_layer_names():
    model = FunctionalReluModel().eval()
    X = np.random.rand(10, 4).astype(np.float32)
    data = activations_torch(model, X, fmt='summary')
    assert [d['weight'] for d in data] == ['x', 'fc1', 'relu', 'fc2']
    np.testing.assert_allclose(data[0]['med'], np.median(np.abs(X[X != 0])))


def test_numerical_profiles_activations_of_subclass_model():
    model = FunctionalReluModel().eval()
    X = np.random.rand(10, 4).astype(np.float32)
    _, _, ap, _ = numerical(model=model, X=X)
    assert ap is not None


# With 4 output channels the conv output is 4x4x4, so its channels-first and channels-last shapes are equal
@pytest.mark.parametrize('out_channels', [3, 4])
@pytest.mark.parametrize('channels_last_conversion', ['full', 'internal'])
def test_compare_pytorch_model(channels_last_conversion, out_channels):
    model = ConvModel(out_channels).eval()
    X = np.random.rand(5, 2, 6, 6).astype(np.float32)
    config = hls4ml.utils.config_from_pytorch_model(
        model,
        input_shape=(2, 6, 6),
        granularity='name',
        backend='Vitis',
        default_precision='ap_fixed<32,12>',
        channels_last_conversion=channels_last_conversion,
    )
    for layer in config['LayerName']:
        config['LayerName'][layer]['Trace'] = True
    output_dir = str(test_root_path / f'hls4mlprj_pytorch_compare_{channels_last_conversion}_{out_channels}')
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, backend='Vitis', output_dir=output_dir
    )
    hls_model.compile()

    X_hls = X if channels_last_conversion == 'full' else np.ascontiguousarray(np.moveaxis(X, 1, -1))
    _, trace = hls_model.trace(X_hls)
    assert set(trace) <= set(get_ymodel_torch(model, X))

    fig = compare(model, hls_model, X, plot_type='norm_diff')
    labels = [label.get_text() for label in fig.axes[0].get_xticklabels()]
    diffs = [bar.get_height() for bar in fig.axes[0].patches]
    assert sorted(labels) == sorted(trace)
    assert max(diffs) < 1e-3


class InplaceReluModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(4, 8)
        self.act = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(8, 3)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


def test_get_ymodel_torch_inplace_op():
    """An in-place op must not overwrite the recorded output of the layer before it."""
    model = InplaceReluModel().eval()
    X = np.random.rand(10, 4).astype(np.float32) * 2 - 1
    ymodel = get_ymodel_torch(model, X)
    expected = model.fc1(torch.tensor(X)).detach().numpy()
    np.testing.assert_allclose(ymodel['fc1'], expected, rtol=1e-6)
    assert (ymodel['fc1'] < 0).any()


class BatchNormDropoutModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 6)
        self.bn = nn.BatchNorm1d(6)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        return self.dropout(self.bn(self.fc(x)))


def test_get_ymodel_torch_dict_input_and_train_mode():
    model = BatchNormDropoutModel()
    model.train()
    model.bn.eval()  # e.g. a frozen BatchNorm inside a model that is otherwise training
    running_mean = model.bn.running_mean.clone()
    X = np.random.rand(10, 4).astype(np.float32)
    first = get_ymodel_torch(model, {'x': X})
    second = get_ymodel_torch(model, X)
    assert model.training and model.dropout.training
    assert not model.bn.training
    assert torch.equal(model.bn.running_mean, running_mean)
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])
