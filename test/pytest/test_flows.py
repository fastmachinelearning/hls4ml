import warnings

import numpy as np
import pytest

import hls4ml
from hls4ml.converters import _check_hls_config
from hls4ml.model.graph import HLSConfig

"""
Tests for model flows.
Construct some dummy optimizer passes and flows that do nothing.
Passes record their label to the model.
Tests check that the order of applied passes matches the expectations
"""


class DummyPass(hls4ml.model.optimizer.OptimizerPass):
    def __init__(self, label):
        self.label = label

    def match(self, node):
        return True

    def transform(self, model, node):
        if getattr(model, 'test_flow_passes', None) is None:
            model.test_flow_passes = []
        model.test_flow_passes.append(self.label)
        return False


class DummyPassA(DummyPass):
    def __init__(self):
        super().__init__('A')


class DummyPassB(DummyPass):
    def __init__(self):
        super().__init__('B')


class DummyPassC(DummyPass):
    def __init__(self):
        super().__init__('C')


hls4ml.model.optimizer.register_pass('A', DummyPassA)
hls4ml.model.optimizer.register_pass('B', DummyPassB)
hls4ml.model.optimizer.register_pass('C', DummyPassC)

DummyFlowA = hls4ml.model.flow.register_flow('A', ['A'])
DummyFlowB = hls4ml.model.flow.register_flow('B', ['B'])
DummyFlowC = hls4ml.model.flow.register_flow('C', ['C'])
DummyFlowAB = hls4ml.model.flow.register_flow('AB', ['A', 'B'])
DummyFlowBReqA = hls4ml.model.flow.register_flow('BReqA', ['B'], requires=[DummyFlowA])
DummyFlowCReqBReqA = hls4ml.model.flow.register_flow('CReqBReqA', ['C'], requires=[DummyFlowBReqA])


def dummy_flow_model(skip_optimizers=None):
    layers = [{'class_name': 'Input', 'name': 'layer0_input', 'input_shape': [1]}]
    hls_config = {'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1}, 'Flows': []}
    if skip_optimizers is not None:
        hls_config['SkipOptimizers'] = skip_optimizers
    config = {'HLSConfig': hls_config}
    model = hls4ml.model.ModelGraph.from_layer_list(config, layers)
    return model


class FlowTester:
    index = 0

    def __init__(self, flows_to_apply, expected_pass_order, reapply):
        self.flows_to_apply = flows_to_apply
        self.expected_pass_order = expected_pass_order
        self.reapply = reapply
        self.index = FlowTester.index
        FlowTester.index += 1

    def run(self):
        model = dummy_flow_model()
        model.test_flow_passes = []
        for flow in self.flows_to_apply:
            model.apply_flow(flow, self.reapply)
        self.observed_pass_order = model.test_flow_passes
        return self.observed_pass_order == self.expected_pass_order


flow_tests = [
    FlowTester(['A', 'B', 'C'], ['A', 'B', 'C'], 'single'),  # independent flows in order
    FlowTester(['A', 'A'], ['A', 'A'], 'single'),  # same flow twice, single application
    FlowTester(['A', 'A'], ['A', 'A'], 'all'),  # same flow twice with reapply
    FlowTester(['A', 'A'], ['A'], 'none'),  # same flow twice with none
    FlowTester(['BReqA'], ['A', 'B'], 'single'),  # one flow with a dependency
    FlowTester(['CReqBReqA'], ['A', 'B', 'C'], 'single'),  # one flow with dependency chain
    FlowTester(['CReqBReqA', 'A'], ['A', 'B', 'C', 'A'], 'single'),  # one flow with dependency chain, repeat dependency
    FlowTester(['CReqBReqA', 'A'], ['A', 'B', 'C', 'A'], 'all'),  # one flow with dependency chain, repeat dependency
    FlowTester(['CReqBReqA', 'A'], ['A', 'B', 'C'], 'none'),  # one flow with dependency chain, repeat dependency
    FlowTester(['A', 'CReqBReqA'], ['A', 'B', 'C'], 'single'),  # one flow with dependency chain, repeat dependency
    FlowTester(['A', 'CReqBReqA'], ['A', 'A', 'B', 'C'], 'all'),  # one flow with dependency chain, repeat dependency
    FlowTester(['A', 'CReqBReqA'], ['A', 'B', 'C'], 'none'),  # one flow with dependency chain, repeat dependency
    FlowTester(['A', 'BReqA'], ['A', 'B'], 'single'),  # second flow dependency already run
    FlowTester(['A', 'BReqA'], ['A', 'A', 'B'], 'all'),  # second flow dependency reapply
    FlowTester(['A', 'BReqA'], ['A', 'B'], 'none'),  # second flow dependency no reapply
    FlowTester(['A', 'A', 'BReqA'], ['A', 'A', 'A', 'B'], 'all'),  # second flow dependency reapply
    FlowTester(['A', 'A', 'BReqA'], ['A', 'B'], 'none'),  # second flow dependency no reapply
    FlowTester(['A', 'A', 'BReqA'], ['A', 'A', 'B'], 'single'),  # second flow dependency skip requirements
    FlowTester(['A', 'BReqA', 'CReqBReqA'], ['A', 'B', 'C'], 'single'),  # two flows depending on earlier flows
    FlowTester(['A', 'BReqA', 'CReqBReqA'], ['A', 'B', 'C'], 'none'),  # two flows depending on earlier flows
    FlowTester(['A', 'BReqA', 'CReqBReqA'], ['A', 'A', 'B', 'A', 'B', 'C'], 'all'),  # three flows depending on earlier flows
    FlowTester(['CReqBReqA', 'BReqA', 'A'], ['A', 'B', 'C', 'B', 'A'], 'single'),  # three flows depending on earlier flows
    FlowTester(['CReqBReqA', 'BReqA', 'A'], ['A', 'B', 'C'], 'none'),  # three flows depending on earlier flows
    FlowTester(['CReqBReqA', 'BReqA', 'A'], ['A', 'B', 'C', 'A', 'B', 'A'], 'all'),  # three flows depending on earlier flows
    FlowTester(
        ['A', 'CReqBReqA', 'BReqA', 'A'], ['A', 'B', 'C', 'B', 'A'], 'single'
    ),  # three flows depending on earlier flows
    FlowTester(['A', 'CReqBReqA', 'BReqA', 'A'], ['A', 'B', 'C'], 'none'),  # three flows depending on earlier flows
    FlowTester(
        ['A', 'CReqBReqA', 'BReqA', 'A'], ['A', 'A', 'B', 'C', 'A', 'B', 'A'], 'all'
    ),  # three flows depending on earlier flows
]


@pytest.mark.parametrize('tester', flow_tests)
def test_flows(tester):
    success = tester.run()
    i = tester.index
    expected = tester.expected_pass_order
    observed = tester.observed_pass_order
    assert success, f'Tester {i} fails: expected ({expected}), observed ({observed})'


def test_update_dynamic_flow():
    dynamic_flow = hls4ml.model.flow.register_flow('TestDynamicFlowUpdate', lambda: ['A', 'B'])
    hls4ml.model.flow.update_flow(dynamic_flow, add_optimizers=['C'], remove_optimizers=['A'])
    assert set(hls4ml.model.flow.get_flow(dynamic_flow).optimizers) == {'B', 'C'}


@pytest.mark.parametrize(
    'flows, skip_optimizers, expected',
    [
        (['AB'], ['A'], ['B']),
        (['AB'], ['A', 'B'], []),
        (['BReqA'], ['A'], ['B']),
        (['CReqBReqA'], ['B'], ['A', 'C']),
        (['CReqBReqA'], 'A', ['B', 'C']),
    ],
)
def test_skip_optimizers_in_flows(flows, skip_optimizers, expected):
    model = dummy_flow_model(skip_optimizers=skip_optimizers)
    model.test_flow_passes = []
    for flow in flows:
        model.apply_flow(flow)
    assert model.test_flow_passes == expected

    # Skipping optimizers on one model must not affect subsequent models.
    clean_model = dummy_flow_model()
    clean_model.test_flow_passes = []
    clean_model.apply_flow('CReqBReqA')
    assert clean_model.test_flow_passes == ['A', 'B', 'C']


def test_skip_optimizers_dynamic_flow():
    dynamic_flow = hls4ml.model.flow.register_flow('TestDynamicFlowSkip', lambda: ['A', 'B'])
    model = dummy_flow_model(skip_optimizers=['A'])
    model.test_flow_passes = []
    model.apply_flow(dynamic_flow)
    assert model.test_flow_passes == ['B']
    assert hls4ml.model.flow.get_flow(dynamic_flow).optimizers == ['A', 'B']


def test_skip_optimizers_validation_and_warning():
    # Explicit None behaves like unset.
    layers = [{'class_name': 'Input', 'name': 'layer0_input', 'input_shape': [1]}]
    config = {
        'HLSConfig': {
            'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1},
            'Flows': [],
            'SkipOptimizers': None,
        }
    }
    model_none = hls4ml.model.ModelGraph.from_layer_list(config, layers)
    assert model_none.config.skip_optimizers == []

    with pytest.warns(UserWarning, match="'nonexistent_pass' in SkipOptimizers is not a pass of the flows"):
        model_warn = dummy_flow_model(skip_optimizers=['A', 'nonexistent_pass'])
    model_warn.test_flow_passes = []
    model_warn.apply_flow('AB')
    assert model_warn.test_flow_passes == ['B']

    # Backends built on Vivado (such as Vitis) run vivado: passes, not vitis:optimize_pointwise_conv.
    vitis_warn_cfg = {
        'Backend': 'Vitis',
        'HLSConfig': {
            'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1},
            'SkipOptimizers': ['vitis:optimize_pointwise_conv'],
        },
    }
    with pytest.warns(
        UserWarning,
        match=(
            r"'vitis:optimize_pointwise_conv' in SkipOptimizers is not a pass of the flows "
            r'vitis:ip, vitis:write or the flows they require\.'
        ),
    ):
        HLSConfig(vitis_warn_cfg)

    # A pass executed by the model's flows or required sub-flows emits no warning.
    vitis_ok_cfg = {
        'Backend': 'Vitis',
        'HLSConfig': {
            'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1},
            'SkipOptimizers': ['vivado:optimize_pointwise_conv'],
        },
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        HLSConfig(vitis_ok_cfg)
    assert not [w for w in caught if 'SkipOptimizers' in str(w.message)]


def test_skip_optimizers_copied_by_check_hls_config():
    config = {'HLSConfig': {}}
    _check_hls_config(config, {'SkipOptimizers': ['vivado:optimize_pointwise_conv']})
    assert config['HLSConfig']['SkipOptimizers'] == ['vivado:optimize_pointwise_conv']

    config_empty = {'HLSConfig': {}}
    _check_hls_config(config_empty, {})
    assert 'SkipOptimizers' not in config_empty['HLSConfig']


def test_skip_optimizers_serialization_roundtrip():
    model = dummy_flow_model(skip_optimizers=['A'])
    state = model.config.serialize()
    assert state['skip_optimizers'] == ['A']

    restored = HLSConfig.deserialize(state)
    assert restored.skip_optimizers == ['A']

    # Deserializing older saved configs without skip_optimizers defaults to empty.
    legacy_state = state.copy()
    legacy_state.pop('skip_optimizers')
    legacy_state['config'] = {'HLSConfig': {'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1}, 'Flows': []}}
    restored_legacy = HLSConfig.deserialize(legacy_state)
    assert restored_legacy.skip_optimizers == []


@pytest.mark.parametrize(
    'backend, skip_pass, io_type, run_csim',
    [
        ('Vivado', 'vivado:optimize_pointwise_conv', 'io_parallel', True),
        ('Vivado', 'vivado:optimize_pointwise_conv', 'io_stream', True),
        ('Vitis', 'vivado:optimize_pointwise_conv', 'io_parallel', True),
        ('Vitis', 'vivado:optimize_pointwise_conv', 'io_stream', True),
        ('Altera', 'altera:optimize_pointwise_conv', 'io_parallel', False),
        ('Catapult', 'catapult:optimize_pointwise_conv', 'io_stream', False),
    ],
)
def test_skip_pointwise_conv_optimizer(tmp_path, test_case_id, backend, skip_pass, io_type, run_csim):
    w = np.linspace(0.1, 1.2, 12, dtype=np.float32).reshape(1, 3, 4)
    b = np.array([0.5, -0.5, 0.25, -0.25], dtype=np.float32)
    layers = [
        {'class_name': 'InputLayer', 'name': 'input_1', 'input_shape': [8, 3]},
        {
            'class_name': 'Conv1D',
            'name': 'conv1d_1',
            'in_width': 8,
            'out_width': 8,
            'n_chan': 3,
            'n_filt': 4,
            'filt_width': 1,
            'stride_width': 1,
            'pad_left': 0,
            'pad_right': 0,
            'data_format': 'channels_last',
            'weight_data': w,
            'bias_data': b,
        },
    ]

    skip_dir = tmp_path / f'{test_case_id}_skip'
    cfg_skip = {
        'Backend': backend,
        'IOType': io_type,
        'OutputDir': str(skip_dir),
        'ProjectName': 'myprj',
        'HLSConfig': {
            'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1},
            'SkipOptimizers': [skip_pass],
        },
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model_skip = hls4ml.model.ModelGraph.from_layer_list(cfg_skip, layers)
    assert not [w for w in caught if 'SkipOptimizers' in str(w.message)]
    assert model_skip.graph['conv1d_1'].class_name == 'Conv1D'

    if run_csim:
        rng = np.random.default_rng(42)
        x = rng.uniform(-1, 1, size=(4, 8, 3)).astype(np.float32)
        expected = np.einsum('nwc,cf->nwf', x, w[0]) + b
        model_skip.compile()
        y = model_skip.predict(x).reshape(expected.shape)
        np.testing.assert_allclose(y, expected, rtol=0, atol=1e-3)
        cpp = (skip_dir / 'firmware' / 'myprj.cpp').read_text()
        assert 'pointwise_conv_1d' not in cpp

    cfg_default = {
        'Backend': backend,
        'IOType': io_type,
        'OutputDir': str(tmp_path / f'{test_case_id}_default'),
        'ProjectName': 'myprj',
        'HLSConfig': {'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1}},
    }
    model_default = hls4ml.model.ModelGraph.from_layer_list(cfg_default, layers)
    assert model_default.graph['conv1d_1'].class_name == 'PointwiseConv1D'


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'Catapult', 'Libero'])
def test_skip_core_optimizer_across_backends(tmp_path, test_case_id, backend):
    layers = [
        {'class_name': 'InputLayer', 'name': 'input_1', 'input_shape': [4]},
        {
            'class_name': 'Dense',
            'name': 'dense_1',
            'n_in': 4,
            'n_out': 4,
            'weight_data': np.eye(4, dtype=np.float32),
            'bias_data': np.zeros(4, dtype=np.float32),
        },
        {
            'class_name': 'BatchNormalization',
            'name': 'bn_1',
            'n_in': 4,
            'n_out': 4,
            'n_filt': -1,
            'scale_data': np.full(4, 2.0, dtype=np.float32),
            'bias_data': np.full(4, 0.5, dtype=np.float32),
        },
    ]

    base_hls_config = {
        'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1},
        'LayerName': {'dense_1': {'Precision': {'result': 'auto'}}},
    }

    cfg_default = {
        'Backend': backend,
        'IOType': 'io_parallel',
        'OutputDir': str(tmp_path / f'{test_case_id}_default'),
        'ProjectName': 'myprj',
        'HLSConfig': base_hls_config.copy(),
    }
    model_default = hls4ml.model.ModelGraph.from_layer_list(cfg_default, layers)
    assert 'bn_1' not in model_default.graph

    cfg_skip = {
        'Backend': backend,
        'IOType': 'io_parallel',
        'OutputDir': str(tmp_path / f'{test_case_id}_skip'),
        'ProjectName': 'myprj',
        'HLSConfig': {
            **base_hls_config,
            'SkipOptimizers': ['fuse_batch_normalization'],
        },
    }
    model_skip = hls4ml.model.ModelGraph.from_layer_list(cfg_skip, layers)
    assert 'bn_1' in model_skip.graph
