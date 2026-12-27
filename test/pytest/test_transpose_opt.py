import numpy as np
import pytest

import hls4ml
from hls4ml.model.graph import ModelGraph
from hls4ml.model.optimizer.passes.transpose_opt import RemoveSingleChannelTranspose


def _make_config(output_dir, io_type='io_parallel', backend='Vitis', flows=None):
    cfg = hls4ml.utils.config.create_config(backend=backend)
    cfg['IOType'] = io_type
    cfg['OutputDir'] = str(output_dir)
    cfg['HLSConfig'] = {'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1}}
    if flows is not None:
        cfg['HLSConfig']['Flows'] = flows
    return cfg


def _transpose_names(model):
    return [layer.name for layer in model.get_layers() if layer.class_name == 'Transpose']


@pytest.mark.parametrize(
    'input_shape, perm',
    [
        ([1, 4, 6], [0, 2, 1]),
        ([1, 4, 6], [2, 1, 0]),
        ([1, 4, 6], [1, 0, 2]),
        ([1, 8], [0, 1]),
        ([1, 4, 6], [0, 1, 2]),
        ([1, 2, 3, 4], [0, 1, 3, 2]),
    ],
)
def test_preserves_non_rotation_transpose(tmp_path, test_case_id, input_shape, perm):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': input_shape},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': perm},
        {'class_name': 'Activation', 'name': 'act', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    expected_out_shape = [input_shape[axis] for axis in perm]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id), layer_list, ['inp'], ['act'])

    assert _transpose_names(model) == ['tr']
    assert model.graph['inp'].get_output_variable().shape == input_shape
    assert model.graph['act'].get_output_variable().shape == expected_out_shape

    model.compile()
    x = np.arange(1, int(np.prod(input_shape)) + 1, dtype=np.float32).reshape(1, *input_shape)
    expected = np.maximum(np.transpose(x, (0, *(axis + 1 for axis in perm))), 0).flatten()
    actual = model.predict(x).flatten()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)


@pytest.mark.parametrize(
    'input_shape, perm, expected_shape',
    [
        ([1, 8], [1, 0], [8, 1]),
        ([1, 8], [-1, 0], [8, 1]),
        ([1, 4, 6], [1, 2, 0], [4, 6, 1]),
        ([1, 4, 6], [-2, -1, 0], [4, 6, 1]),
        ([1, 2, 3, 4], [1, 2, 3, 0], [2, 3, 4, 1]),
    ],
)
def test_removes_single_channel_rotation(tmp_path, test_case_id, input_shape, perm, expected_shape):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': input_shape},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': perm},
        {'class_name': 'Activation', 'name': 'act', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id), layer_list, ['inp'], ['act'])

    assert _transpose_names(model) == []
    assert model.graph['inp'].get_output_variable().shape == expected_shape
    assert model.graph['act'].get_output_variable().shape == expected_shape

    model.compile()
    x = np.arange(1, int(np.prod(input_shape)) + 1, dtype=np.float32).reshape(1, *input_shape)
    ndim = len(input_shape)
    norm_perm = [axis + ndim if axis < 0 else axis for axis in perm]
    expected = np.maximum(np.transpose(x, (0, *(axis + 1 for axis in norm_perm))), 0).flatten()
    actual = model.predict(x).flatten()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)


def test_preserves_single_channel_rotation_in_io_stream(tmp_path, test_case_id):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1, 4, 6]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [1, 2, 0]},
        {'class_name': 'Activation', 'name': 'act', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    model = ModelGraph.from_layer_list(
        _make_config(tmp_path / test_case_id, io_type='io_stream'), layer_list, ['inp'], ['act']
    )

    assert _transpose_names(model) == ['tr']
    assert model.graph['inp'].get_output_variable().shape == [1, 4, 6]
    assert model.graph['act'].get_output_variable().shape == [4, 6, 1]


def test_1d_transpose_not_matched_by_single_channel_pass(tmp_path, test_case_id):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [0]},
        {'class_name': 'Activation', 'name': 'act', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id, flows=[]), layer_list, ['inp'], ['act'])

    assert not RemoveSingleChannelTranspose().match(model.graph['tr'])


def test_preserves_transpose_with_multiple_input_consumers(tmp_path, test_case_id):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1, 4, 6]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [1, 2, 0]},
        {'class_name': 'Activation', 'name': 'act_tr', 'inputs': ['tr'], 'activation': 'relu'},
        {'class_name': 'Activation', 'name': 'act_direct', 'inputs': ['inp'], 'activation': 'relu'},
    ]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id), layer_list, ['inp'], ['act_tr', 'act_direct'])

    assert _transpose_names(model) == ['tr']
    assert model.graph['inp'].get_output_variable().shape == [1, 4, 6]
    assert model.graph['act_tr'].get_output_variable().shape == [4, 6, 1]
    assert model.graph['act_direct'].get_output_variable().shape == [1, 4, 6]

    model.compile()
    x = np.arange(1, 25, dtype=np.float32).reshape(1, 1, 4, 6)
    y_tr, y_direct = model.predict(x)
    np.testing.assert_allclose(y_tr.flatten(), np.transpose(x, (0, 2, 3, 1)).flatten(), rtol=0, atol=1e-4)
    np.testing.assert_allclose(y_direct.flatten(), x.flatten(), rtol=0, atol=1e-4)


def test_preserves_transpose_when_transpose_is_model_output(tmp_path, test_case_id):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1, 4, 6]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [1, 2, 0]},
    ]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id), layer_list, ['inp'], ['tr'])

    assert _transpose_names(model) == ['tr']
    assert model.outputs == ['tr']
    assert model.graph['inp'].get_output_variable().shape == [1, 4, 6]

    model.compile()
    x = np.arange(1, 25, dtype=np.float32).reshape(1, 1, 4, 6)
    actual = model.predict(x).flatten()
    np.testing.assert_allclose(actual, np.transpose(x, (0, 2, 3, 1)).flatten(), rtol=0, atol=1e-4)


def test_preserves_transpose_when_input_is_model_output(tmp_path, test_case_id):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1, 4, 6]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [1, 2, 0]},
        {'class_name': 'Activation', 'name': 'act', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id), layer_list, ['inp'], ['inp', 'act'])

    assert _transpose_names(model) == ['tr']
    assert model.graph['inp'].get_output_variable().shape == [1, 4, 6]
    assert model.graph['act'].get_output_variable().shape == [4, 6, 1]


def test_removes_single_channel_rotation_with_fanout_after_transpose(tmp_path, test_case_id):
    layer_list = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1, 4, 6]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [1, 2, 0]},
        {'class_name': 'Activation', 'name': 'act0', 'inputs': ['tr'], 'activation': 'relu'},
        {'class_name': 'Activation', 'name': 'act1', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    model = ModelGraph.from_layer_list(_make_config(tmp_path / test_case_id), layer_list, ['inp'], ['act0', 'act1'])

    assert _transpose_names(model) == []
    assert model.graph['inp'].get_output_variable().shape == [4, 6, 1]
    assert model.graph['act0'].get_output_variable().shape == [4, 6, 1]
    assert model.graph['act1'].get_output_variable().shape == [4, 6, 1]


def test_preserves_transpose_for_non_input_and_multichannel(tmp_path, test_case_id):
    multichannel = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [2, 4, 6]},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['inp'], 'perm': [1, 2, 0]},
        {'class_name': 'Activation', 'name': 'act', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    m_multi = ModelGraph.from_layer_list(_make_config(tmp_path / f'{test_case_id}_multi'), multichannel, ['inp'], ['act'])
    assert _transpose_names(m_multi) == ['tr']
    assert m_multi.graph['inp'].get_output_variable().shape == [2, 4, 6]

    non_input = [
        {'class_name': 'Input', 'name': 'inp', 'input_shape': [1, 4, 6]},
        {'class_name': 'Activation', 'name': 'act0', 'inputs': ['inp'], 'activation': 'relu'},
        {'class_name': 'Transpose', 'name': 'tr', 'inputs': ['act0'], 'perm': [1, 2, 0]},
        {'class_name': 'Activation', 'name': 'act1', 'inputs': ['tr'], 'activation': 'relu'},
    ]
    m_non_input = ModelGraph.from_layer_list(
        _make_config(tmp_path / f'{test_case_id}_non_inp'), non_input, ['inp'], ['act1']
    )
    assert _transpose_names(m_non_input) == ['tr']
    assert m_non_input.graph['inp'].get_output_variable().shape == [1, 4, 6]
