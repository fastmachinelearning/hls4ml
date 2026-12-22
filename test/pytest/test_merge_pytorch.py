from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

import hls4ml
from hls4ml.utils.transpose_utils import to_native_layout, to_source_layout

test_root_path = Path(__file__).parent


class MergeModule(nn.Module):
    def __init__(self, merge_op):
        super().__init__()
        self.op = getattr(torch, merge_op)

    def forward(self, x, y):
        return self.op(x, y)


class ConcatModule(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, y):
        # In this test the shape will be (batch, 3, 10, 10), but since we test with channels_last data format, this
        # will be equivalent to the Keras default of concatenation along the last axis (axis=-1)
        return torch.cat([x, y], dim=1)


@pytest.mark.parametrize('merge_op', ['cat', 'add', 'mul', 'sub', 'minimum', 'maximum'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_merge(test_case_id, merge_op, io_type, backend):
    input_shape = (3, 10, 10)

    if merge_op == 'cat':  # Meow!
        model = ConcatModule()
    else:
        model = MergeModule(merge_op)
    model.eval()

    config = hls4ml.utils.config_from_pytorch_model(
        model,
        [input_shape, input_shape],
        default_precision='ap_fixed<32,16>',
        channels_last_conversion='internal',
        transpose_outputs=False,
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        io_type=io_type,
        backend=backend,
    )
    hls_model.compile()

    X_input1 = np.random.rand(100, *input_shape)
    X_input2 = np.random.rand(100, *input_shape)

    # With native layouts, the stored order of inputs and outputs is reported by get_io_layouts()
    layouts = hls_model.get_io_layouts()
    X_input1_native = to_native_layout(X_input1, layouts['inputs'][0]['perm'])
    X_input2_native = to_native_layout(X_input2, layouts['inputs'][1]['perm'])

    pytorch_prediction = model(torch.Tensor(X_input1), torch.Tensor(X_input2)).detach().numpy()
    hls_prediction = hls_model.predict([X_input1_native, X_input2_native])

    output = layouts['outputs'][0]
    hls_prediction = to_source_layout(hls_prediction.reshape(-1, *output['stored_shape']), output['perm'])

    np.testing.assert_allclose(hls_prediction, pytorch_prediction, rtol=0, atol=0.001)


# ---------------------------------------------------------------------------- #
# Scalar operands, positional concatenation dimension, and rejects of merges
# hls4ml cannot represent.
# ---------------------------------------------------------------------------- #


class ScalarMergeModel(nn.Module):
    """Applies an elementwise operation with a scalar operand, in either position."""

    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, x):
        return self.function(x)


scalar_merge_ops = {
    'add': lambda x: x + 2.5,
    'sub': lambda x: x - 2.5,
    'rsub': lambda x: 2.5 - x,  # the scalar in the first position used to replace the wrong argument
    'mul': lambda x: x * 0.5,
}


@pytest.mark.parametrize('merge_op', scalar_merge_ops.keys())
def test_merge_scalar_operand(test_case_id, merge_op):
    model = ScalarMergeModel(scalar_merge_ops[merge_op])
    model.eval()

    config = hls4ml.utils.config_from_pytorch_model(model, (8,), default_precision='ap_fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=output_dir, io_type='io_parallel', backend='Vivado'
    )
    hls_model.compile()

    X_input = np.round(np.random.rand(10, 8) * 2**10) * 2**-10
    pytorch_prediction = model(torch.Tensor(X_input)).detach().numpy()
    hls_prediction = hls_model.predict(X_input)

    np.testing.assert_allclose(hls_prediction, pytorch_prediction, rtol=0, atol=0.001)


class ConcatPositionalDimModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        return torch.cat([x, y], self.dim)  # the positional dim used to be ignored, defaulting to the batch axis


@pytest.mark.parametrize('dim', [1, -1])
def test_concat_positional_dim(test_case_id, dim):
    model = ConcatPositionalDimModel(dim)
    model.eval()

    config = hls4ml.utils.config_from_pytorch_model(model, [(8,), (8,)], default_precision='ap_fixed<32,16>')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=output_dir, io_type='io_parallel', backend='Vivado'
    )
    hls_model.compile()

    X_input1 = np.round(np.random.rand(10, 8) * 2**10) * 2**-10
    X_input2 = np.round(np.random.rand(10, 8) * 2**10) * 2**-10
    pytorch_prediction = model(torch.Tensor(X_input1), torch.Tensor(X_input2)).detach().numpy()
    hls_prediction = hls_model.predict([X_input1, X_input2])

    np.testing.assert_allclose(hls_prediction, pytorch_prediction, rtol=0, atol=0.001)


def test_concat_batch_dim_rejected(test_case_id):
    class ConcatBatchModel(nn.Module):
        def forward(self, x, y):
            return torch.cat([x, y], 0)

    model = ConcatBatchModel()
    model.eval()

    output_dir = str(test_root_path / test_case_id)
    with pytest.raises(NotImplementedError, match='batch dimension'):
        # config_from_pytorch_model traces the model too, so the reject can fire already there
        config = hls4ml.utils.config_from_pytorch_model(model, [(8,), (8,)])
        hls4ml.converters.convert_from_pytorch_model(
            model, hls_config=config, output_dir=output_dir, io_type='io_parallel', backend='Vivado'
        )


def test_merge_broadcast_rejected(test_case_id):
    class BroadcastMergeModel(nn.Module):
        def forward(self, x, y):
            return x + y

    model = BroadcastMergeModel()
    model.eval()

    output_dir = str(test_root_path / test_case_id)
    with pytest.raises(NotImplementedError, match='broadcasting'):
        # config_from_pytorch_model traces the model too, so the reject can fire already there
        config = hls4ml.utils.config_from_pytorch_model(model, [(2, 6), (6,)])
        hls4ml.converters.convert_from_pytorch_model(
            model, hls_config=config, output_dir=output_dir, io_type='io_parallel', backend='Vivado'
        )


class AlphaModel(nn.Module):
    def __init__(self, merge_op, alpha, as_method):
        super().__init__()
        self.merge_op = merge_op
        self.alpha = alpha
        self.as_method = as_method

    def forward(self, x, y):
        if self.as_method:
            return getattr(x, self.merge_op)(y, alpha=self.alpha)
        return getattr(torch, self.merge_op)(x, y, alpha=self.alpha)


@pytest.mark.parametrize('as_method', [False, True])
@pytest.mark.parametrize('merge_op', ['add', 'sub'])
def test_merge_alpha_rejected(test_case_id, merge_op, as_method):
    """torch.add and torch.sub scale the second operand by alpha, which the merge layers cannot do."""
    model = AlphaModel(merge_op, 2, as_method).eval()

    with pytest.raises(NotImplementedError, match='alpha'):
        config = hls4ml.utils.config_from_pytorch_model(model, [(4,), (4,)], granularity='name', backend='Vivado')
        hls4ml.converters.convert_from_pytorch_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), io_type='io_parallel', backend='Vivado'
        )


@pytest.mark.parametrize('merge_op', ['add', 'sub'])
def test_merge_default_alpha(test_case_id, merge_op):
    """Passing the default alpha explicitly has no effect."""
    model = AlphaModel(merge_op, 1, False).eval()

    config = hls4ml.utils.config_from_pytorch_model(
        model, [(4,), (4,)], granularity='name', backend='Vivado', default_precision='ap_fixed<32,16>'
    )
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), io_type='io_parallel', backend='Vivado'
    )
    hls_model.compile()

    X = np.random.rand(20, 4).astype(np.float32)
    Y = np.random.rand(20, 4).astype(np.float32)
    pytorch_prediction = model(torch.Tensor(X), torch.Tensor(Y)).detach().numpy()
    hls_prediction = hls_model.predict([X, Y]).reshape(pytorch_prediction.shape)
    np.testing.assert_allclose(hls_prediction, pytorch_prediction, rtol=0, atol=1e-3)


class RepeatedOperandModel(nn.Module):
    def __init__(self, merge_op):
        super().__init__()
        self.linear = nn.Linear(6, 4)
        self.merge_op = merge_op

    def forward(self, x):
        y = self.linear(x)
        if self.merge_op == 'mul':
            return y * y
        if self.merge_op == 'add':
            return torch.add(input=y, other=y)
        return torch.cat([y, y], dim=1)


@pytest.mark.parametrize('merge_op', ['mul', 'add', 'cat'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_merge_repeated_operand(test_case_id, merge_op, io_type, backend):
    """The same tensor used as both operands has to reach the layer twice."""
    model = RepeatedOperandModel(merge_op).eval()

    config = hls4ml.utils.config_from_pytorch_model(
        model, (6,), granularity='name', backend=backend, default_precision='ap_fixed<32,16>'
    )
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), io_type=io_type, backend=backend
    )
    hls_model.compile()

    X = np.random.rand(20, 6).astype(np.float32)
    pytorch_prediction = model(torch.Tensor(X)).detach().numpy()
    hls_prediction = hls_model.predict(X).reshape(pytorch_prediction.shape)
    np.testing.assert_allclose(hls_prediction, pytorch_prediction, rtol=0, atol=1e-3)
