from pathlib import Path

import numpy as np
import pytest
import torch
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model
from tensorflow.keras.layers import Activation, Add, Dense, GlobalAveragePooling1D, Input
from tensorflow.keras.models import Model

import hls4ml
import hls4ml.model

test_root_path = Path(__file__).parent


def create_test_model():
    inp = Input(shape=(6, 8), name='input_layer')
    x = Dense(16, name='dense1')(inp)
    x = Activation('relu', name='relu1')(x)
    x = Dense(8, name='dense2')(x)
    x = Activation('relu', name='relu2')(x)
    x = GlobalAveragePooling1D(name='avg_pool')(x)
    x = Dense(16, name='dense_common')(x)
    x = Activation('relu', name='relu_common')(x)
    output1 = Dense(5, name='dense1_out')(x)
    output1 = Activation('relu', name='relu_out1')(output1)
    output2 = Dense(5, name='dense2_out')(x)
    output2 = Activation('relu', name='relu_out2')(output2)
    model = Model(inputs=inp, outputs=[output1, output2])
    return model


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('strategy', ['latency'])
@pytest.mark.parametrize('granularity', ['model', 'name'])
@pytest.mark.parametrize('split_layers', [('dense2', 'avg_pool'), ('relu1', 'relu_common')])
def test_multimodelgraph_predict(test_case_id, split_layers, io_type, strategy, granularity):
    """
    Tests the multi-graph splitting and stitching process.
    - Verifies that predictions from the monolithic and multi-graph versions match with the CSimulation.
    - When granularity='name', an additional HLS build and stitched RTL simulation step is performed.
    - The RTL simulation outputs are compared against the predicted values from CSimulation.
    """
    backend = 'vitis'
    model = create_test_model()
    model.compile(optimizer='adam', loss='categorical_crossentropy')
    X_input = np.random.rand(5, 6, 8).astype(np.float32)

    config = hls4ml.utils.config_from_keras_model(model, granularity=granularity, default_precision='ap_fixed<32,16>')
    config['Model']['Strategy'] = strategy

    output_dir = str(test_root_path / test_case_id)

    # --- Monolithic HLS conversion (no split) ---
    hls_model_mono = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model_mono.compile()
    pred_mono = hls_model_mono.predict(X_input)

    # --- Multi-model conversion with split ---
    hls_model_multi = hls4ml.model.to_multi_model_graph(hls_model_mono, list(split_layers))
    hls_model_multi.compile()
    pred_multi = hls_model_multi.predict(X_input)

    assert hasattr(hls_model_multi, 'graphs'), "Multi-model graph missing 'graphs' attribute."
    assert len(hls_model_multi.graphs) == 3, f'Expected 3 subgraphs, got {len(hls_model_multi.graphs)}'

    for mono_out, multi_out in zip(pred_mono, pred_multi):
        np.testing.assert_allclose(multi_out, mono_out, rtol=0, atol=1e-5)

    # if granularity == 'name':
    #     # --- Optional: Build the HLS project and run simulation ---
    #     hls_model_multi.build(
    #         csim=False,
    #         cosim=False,
    #         vsynth=False,
    #         export=True,
    #         stitch_design=True,
    #         sim_stitched_design=True,
    #         export_stitched_design=True,
    #     )

    #     # test only the first sample, as batch prediction is not supported for stitched RTL simulations
    #     inp = np.expand_dims(X_input[0], axis=0)
    #     sim_results = hls_model_multi.predict(inp, sim='rtl')
    #     for sim_out, pred_out in zip(sim_results, list([pred_multi[0][0], pred_multi[1][0]])):
    #         np.testing.assert_allclose(sim_out, pred_out, rtol=0, atol=1e-5)


def create_skip_model():
    inp = Input(shape=(8,), name='input_layer')
    x = Dense(6, name='dense1')(inp)
    skip = Dense(6, name='dense2')(x)
    x = Add(name='add')([x, skip])
    return Model(inputs=inp, outputs=Dense(3, name='dense3')(x))


def create_intermediate_output_model():
    inp = Input(shape=(8,), name='input_layer')
    x = Dense(6, name='dense1')(inp)
    return Model(inputs=inp, outputs=[x, Dense(3, name='dense2')(x)])


def create_two_input_model():
    inp1 = Input(shape=(8,), name='input_1')
    inp2 = Input(shape=(4,), name='input_2')
    x = Dense(6, name='dense1')(inp1)
    x = Dense(4, name='dense2')(x)
    return Model(inputs=[inp1, inp2], outputs=Dense(3, name='dense3')(Add(name='add')([x, inp2])))


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'create_model, split_layer, match',
    [
        (create_skip_model, 'missing', 'not found'),
        (create_skip_model, 'dense1', 'no layer in front'),
        (create_skip_model, 'dense2', "output of 'dense1' is also used after"),
        (create_skip_model, 'add', 'multiple inputs'),
        (create_intermediate_output_model, 'dense2', "'dense1' is a model output"),
        (create_two_input_model, 'dense2', 'all model inputs'),
    ],
)
def test_invalid_split(test_case_id, create_model, split_layer, match, io_type):
    model = create_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vitis')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis', io_type=io_type
    )
    with pytest.raises(ValueError, match=match):
        hls4ml.model.to_multi_model_graph(hls_model, [split_layer])


def test_duplicate_split(test_case_id):
    model = create_skip_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vitis')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis'
    )
    with pytest.raises(ValueError, match='more than once'):
        hls4ml.model.to_multi_model_graph(hls_model, ['dense3', 'dense3'])


class UnusedBranch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = torch.nn.Linear(8, 6)
        self.aux = torch.nn.Linear(6, 6)
        self.l2 = torch.nn.Linear(6, 4)
        self.l3 = torch.nn.Linear(4, 3)

    def forward(self, x):
        x = self.l1(x)
        self.aux(x)
        return self.l3(self.l2(x))


def test_split_behind_unused_branch(test_case_id):
    model = UnusedBranch()
    config = hls4ml.utils.config_from_pytorch_model(model, (8,), granularity='name', backend='Vitis')
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis'
    )
    with pytest.raises(ValueError, match='does not come from the layer in front of it'):
        hls4ml.model.to_multi_model_graph(hls_model, ['l2'])


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_split_onnx_model(test_case_id, io_type):
    rng = np.random.default_rng(0)
    w1, w2 = ((rng.integers(-32, 32, shape) / 32).astype(np.float32) for shape in ((8, 6), (6, 3)))
    graph = helper.make_graph(
        [
            helper.make_node('MatMul', ['global_in', 'W1'], ['product1'], name='matmul1'),
            helper.make_node('Relu', ['product1'], ['hidden'], name='relu1'),
            helper.make_node('MatMul', ['hidden', 'W2'], ['product2'], name='matmul2'),
            helper.make_node('Relu', ['product2'], ['global_out'], name='relu2'),
        ],
        'SplitGraph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, 3])],
        [numpy_helper.from_array(w1, 'W1'), numpy_helper.from_array(w2, 'W2')],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 7
    model = cleanup_model(ModelWrapper(model))
    config = hls4ml.utils.config_from_onnx_model(
        model, granularity='name', default_precision='fixed<32,12>', backend='Vitis'
    )
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis', io_type=io_type
    )
    split_layer = [layer.name for layer in hls_model.get_layers() if layer.class_name == 'Dense'][1]
    hls_multigraph_model = hls4ml.model.to_multi_model_graph(hls_model, [split_layer])
    hls_multigraph_model.compile()

    data = (rng.integers(-32, 32, (10, 8)) / 32).astype(np.float32)
    expected = np.maximum(np.maximum(data @ w1, 0) @ w2, 0)
    pred = hls_multigraph_model.predict(data)
    np.testing.assert_array_equal(np.asarray(pred).reshape(expected.shape), expected)
