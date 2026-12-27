from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.util.cleanup import cleanup_model

import hls4ml
from hls4ml.model.layers import GlobalPooling1D, GlobalPooling2D, Transpose

test_root_path = Path(__file__).parent


def make_model(op_type, shape, with_conv):
    n_dim = len(shape) - 1
    nodes, initializers = [], []
    pool_input, n_filt = 'x', shape[0]
    if with_conv:
        n_filt = 5
        weights = np.random.default_rng(1).uniform(-0.5, 0.5, [n_filt, shape[0]] + [3] * n_dim).astype(np.float32)
        initializers.append(numpy_helper.from_array(weights, 'w'))
        attrs = {'kernel_shape': [3] * n_dim, 'strides': [1] * n_dim, 'dilations': [1] * n_dim}
        nodes.append(helper.make_node('Conv', ['x', 'w'], ['c'], name='conv', pads=[0] * 2 * n_dim, group=1, **attrs))
        pool_input = 'c'
    nodes.append(helper.make_node(op_type, [pool_input], ['y'], name='pool'))
    graph = helper.make_graph(
        nodes,
        'global_pooling',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, *shape])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, n_filt] + [1] * n_dim)],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model)
    return model


# Catapult does not support Transpose with io_stream
@pytest.mark.parametrize(
    'backend, io_type',
    [
        ('Vivado', 'io_parallel'),
        ('Vivado', 'io_stream'),
        ('Vitis', 'io_parallel'),
        ('Vitis', 'io_stream'),
        ('Catapult', 'io_parallel'),
        ('Altera', 'io_parallel'),
        ('Altera', 'io_stream'),
    ],
)
@pytest.mark.parametrize('with_conv', [False, True])
@pytest.mark.parametrize('shape', [(3, 9), (3, 8, 6)])
@pytest.mark.parametrize('op_type', ['GlobalAveragePool', 'GlobalMaxPool'])
def test_onnx_global_pooling(test_case_id, op_type, shape, with_conv, backend, io_type):
    model = make_model(op_type, shape, with_conv)
    inputs = np.random.default_rng(0).uniform(-1, 1, (1, *shape)).astype(np.float32)
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    expected = session.run(None, {'x': inputs})[0]

    qonnx_model = cleanup_model(cleanup_model(ModelWrapper(model)).transform(ConvertToChannelsLastAndClean()))
    config = hls4ml.utils.config_from_onnx_model(
        qonnx_model, granularity='name', backend=backend, default_precision='fixed<32,12>'
    )
    hls_model = hls4ml.converters.convert_from_onnx_model(
        qonnx_model,
        hls_config=config,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
        io_type=io_type,
    )
    hls_model.compile()

    pool = next(node for node in hls_model.get_layers() if isinstance(node, (GlobalPooling1D, GlobalPooling2D)))
    assert isinstance(pool.get_input_node(), Transpose) != with_conv

    np.testing.assert_allclose(hls_model.predict(inputs).ravel(), expected.ravel(), rtol=0, atol=1e-2)
