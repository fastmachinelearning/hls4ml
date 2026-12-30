import copy
import os
import urllib
from pathlib import Path

import numpy as np
import onnx
import pytest
import qonnx.core.onnx_exec as oxe
import qonnx.util.cleanup
import qonnx.util.to_channels_last

# To conveniently run QONNX inference
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.transformation.channels_last import ConvertToChannelsLastAndClean
from qonnx.transformation.gemm_to_matmul import GemmToMatMul
from qonnx.util.cleanup import cleanup_model

import hls4ml
from hls4ml.converters.onnx.pooling import parse_pool_layer

test_root_path = Path(__file__).parent
example_model_path = (test_root_path / '../../example-models').resolve()


def import_channels_last_domain(model):
    """
    The stored channels-last models were made with qonnx 0.4.0 or older, which did not add the channels-last domain to
    the opset imports. qonnx 1.0.0 then runs these ops at opset 1, where MaxPool has no ceil_mode. Add the domain at the
    standard ONNX opset, as current qonnx does.
    """
    opsets = {opset.domain: opset.version for opset in model.model.opset_import}
    if 'qonnx.custom_op.channels_last' not in opsets:
        model.model.opset_import.append(onnx.helper.make_opsetid('qonnx.custom_op.channels_last', opsets['']))


# The models


@pytest.fixture(scope='module')
def tfc_2w2a_model():
    """
    Load the tiny fully-connected model
    """
    dl_dir = test_root_path
    dl_file = str(dl_dir / 'qonnx-tfc-2w2a.onnx')
    tfc_w2a2_qonnx_url = (
        'https://raw.githubusercontent.com/fastmachinelearning/'
        'QONNX_model_zoo/main/models/MNIST/Brevitas_FINN_TFC/TFC/TFC_2W2A.onnx'
    )
    urllib.request.urlretrieve(tfc_w2a2_qonnx_url, dl_file)
    assert os.path.isfile(dl_file)
    out_file = str(dl_dir / 'qonnx-tfc-2w2a-clean.onnx')

    # cleanup
    qonnx.util.cleanup.cleanup(dl_file, out_file=out_file)
    model = ModelWrapper(out_file)
    return model


@pytest.fixture(scope='module')
def cnv_2w2a_model():
    """
    Load the small convolution model
    """
    dl_dir = test_root_path
    dl_file = str(dl_dir / 'qonnx-cnv-2w2a.onnx')
    cnv_w2a2_qonnx_url = (
        'https://raw.githubusercontent.com/fastmachinelearning/'
        'QONNX_model_zoo/main/models/CIFAR10/Brevitas_FINN_CNV/CNV_2W2A.onnx'
    )
    urllib.request.urlretrieve(cnv_w2a2_qonnx_url, dl_file)
    assert os.path.isfile(dl_file)
    out_clean = str(dl_dir / 'qonnx-cnv-2w2a-clean.onnx')
    out_chanlast = str(dl_dir / 'qonnx-cnv-2w2a-clean-channels-last.onnx')
    out_file = str(dl_dir / 'qonnx-cnv-2w2a-clean-channels-last-clean.onnx')

    # cleanup
    qonnx.util.cleanup.cleanup(dl_file, out_file=out_clean)
    qonnx.util.to_channels_last.to_channels_last(out_clean, make_input_channels_last=True, out_file=out_chanlast)
    qonnx.util.cleanup.cleanup(out_chanlast, out_file=out_file)
    model = ModelWrapper(out_file)
    return model


@pytest.fixture(scope='module')
def jettagging_model():
    """
    Load the 3 hidden layer QKeras example model trained on the jet tagging dataset
    """
    dl_dir = test_root_path
    dl_file = str(dl_dir / 'qkeras_jettagging.onnx')
    jet_tagging_qonnx_url = (
        'https://raw.githubusercontent.com/fastmachinelearning/'
        'QONNX_model_zoo/main/models/JetTagging/QKeras_hls4ml_3layer/qkeras_jettagging.onnx'
    )
    urllib.request.urlretrieve(jet_tagging_qonnx_url, dl_file)
    assert os.path.isfile(dl_file)
    out_file = str(dl_dir / 'qkeras_jettagging-clean.onnx')

    # cleanup
    qonnx.util.cleanup.cleanup(dl_file, out_file=out_file)
    model = ModelWrapper(out_file)
    return model


@pytest.fixture(scope='module')
def sep_conv_model():
    """
    Load separabale conv model, already channels-last and cleaned
    """
    dl_file = str(example_model_path / 'onnx/separable_conv_model_ch_last.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)

    import_channels_last_domain(model)

    return model


@pytest.fixture(scope='module')
def branched_model():
    """
    Load branched model using separable convs, already channels-last and cleaned
    """
    dl_file = str(example_model_path / 'onnx/branched_model_ch_last.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)

    import_channels_last_domain(model)

    return model


@pytest.fixture(scope='module')
def tiny_unet_model():
    """
    Load tiny unet model, already channels-last and cleaned
    """
    dl_file = str(example_model_path / 'onnx/tiny_unet_ch_last.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)

    import_channels_last_domain(model)

    return model


@pytest.fixture(scope='module')
def two_layer_keras_model():
    """
    Load a simple, two-layer, originally keras, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/two_layer_keras.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def three_layer_keras_model():
    """
    Load a simple, three-layer, originally keras, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/three_layer_keras.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def two_layer_pytorch_model():
    """
    Load a simple, two-layer, originally pytorch, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/two_layer_keras.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    model = model.transform(GemmToMatMul())
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def three_layer_pytorch_model():
    """
    Load a simple, three-layer, originally pytorch, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/three_layer_pytorch.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    model = model.transform(GemmToMatMul())
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def conv1d_small_keras_model():
    """
    Load a simple conv1d, originally keras, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/conv1d_small_keras.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    model = model.transform(ConvertToChannelsLastAndClean())
    model = model.transform(GemmToMatMul())
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def conv2d_small_keras_model():
    """
    Load a simple conv2d, originally keras, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/conv2d_small_keras.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    model = model.transform(ConvertToChannelsLastAndClean())
    model = model.transform(GemmToMatMul())
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def conv2d_small_mp_keras_model():
    """
    Load a conv2d model with max pooling, originally keras, unquantized model
    """
    dl_file = str(example_model_path / 'onnx/conv2d_small_mp_keras.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = qonnx.util.cleanup.cleanup_model(model)
    model = model.transform(ConvertToChannelsLastAndClean())
    model = model.transform(GemmToMatMul())
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def bnn_fc_small_qonnx_model():
    """
    Load a small binarized model of a single fully connected layer.
    """
    dl_file = str(example_model_path / 'onnx/bnn_model_fc_1layer.onnx')
    assert os.path.isfile(dl_file)

    model = ModelWrapper(dl_file)
    model = cleanup_model(model)
    model = model.transform(GemmToMatMul())  # ishape = (1, 3)
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def bnn_fc_small_qonnx_model_scale_nonunit(bnn_fc_small_qonnx_model):
    """
    Use scale factors of 0.5 to see if that works.
    This is done by modifying the bnn_fc_small_qonnx_model, which has unit scale factors.
    """

    model = copy.deepcopy(bnn_fc_small_qonnx_model)  # is copying necessary?
    new_iscale = onnx.helper.make_tensor('BipolarQuant_0_param0', 1, [1], [0.5])
    new_wscale = onnx.helper.make_tensor('BipolarQuant_1_param1', 1, [1], [0.5])
    old_iscale = old_wscale = None
    for init in model.graph.initializer:
        if init.name == 'BipolarQuant_0_param0':
            old_iscale = init
        elif init.name == 'BipolarQuant_1_param1':
            old_wscale = init
    model.graph.initializer.remove(old_iscale)
    model.graph.initializer.remove(old_wscale)
    model.graph.initializer.append(new_iscale)
    model.graph.initializer.append(new_wscale)
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def bnn_fc_small_qonnx_model_scale_nonunit2(bnn_fc_small_qonnx_model):
    """
    Use po2 scale factors to see if that works.
    This is done by modifying the bnn_fc_small_qonnx_model, which has unit scale factors.
    """

    model = copy.deepcopy(bnn_fc_small_qonnx_model)  # is copying necessary?
    new_iscale = onnx.helper.make_tensor('BipolarQuant_0_param0', 1, [1], [2])
    new_wscale = onnx.helper.make_tensor('BipolarQuant_1_param1', 1, [1], [4])
    old_iscale = old_wscale = None
    for init in model.graph.initializer:
        if init.name == 'BipolarQuant_0_param0':
            old_iscale = init
        elif init.name == 'BipolarQuant_1_param1':
            old_wscale = init
    model.graph.initializer.remove(old_iscale)
    model.graph.initializer.remove(old_wscale)
    model.graph.initializer.append(new_iscale)
    model.graph.initializer.append(new_wscale)
    model = qonnx.util.cleanup.cleanup_model(model)
    return model


@pytest.fixture(scope='module')
def bnn_fc_between_activations_qonnx_model():
    """
    Make a binarized fully connected layer between two binary activations: batch normalization, BipolarQuant, MatMul
    with BipolarQuant weights, batch normalization and BipolarQuant. The second batch normalization has scales of both
    signs and thresholds beyond the range of fixed<16,6>.
    """

    weights = np.random.default_rng(0).choice([-1.0, 1.0], (64, 6))
    weights[:, 0] = 1
    params = {
        'g0': np.ones(64),
        'b0': np.zeros(64),
        'm0': np.zeros(64),
        'v0': np.ones(64),
        'g1': np.array([1, 1, -1, -1, 0.5, 1]),
        'b1': np.zeros(6),
        'm1': np.array([39, -39, 3, 35, -5, 1]),
        'v1': np.ones(6),
        'scale': np.ones(1),
        'weights': weights,
    }
    nodes = [
        onnx.helper.make_node('BatchNormalization', ['x', 'g0', 'b0', 'm0', 'v0'], ['bn0']),
        onnx.helper.make_node('BipolarQuant', ['bn0', 'scale'], ['q0'], domain='qonnx.custom_op.general'),
        onnx.helper.make_node('BipolarQuant', ['weights', 'scale'], ['qw'], domain='qonnx.custom_op.general'),
        onnx.helper.make_node('MatMul', ['q0', 'qw'], ['mm']),
        onnx.helper.make_node('BatchNormalization', ['mm', 'g1', 'b1', 'm1', 'v1'], ['bn1']),
        onnx.helper.make_node('BipolarQuant', ['bn1', 'scale'], ['y'], domain='qonnx.custom_op.general'),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        'bnn_fc_between_activations',
        [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 64])],
        [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 6])],
        [onnx.numpy_helper.from_array(value.astype(np.float32), name) for name, value in params.items()],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 13)])
    return cleanup_model(ModelWrapper(model))


# The actual tests


def make_max_pool1d_model(pad, **attrs):
    domain = 'qonnx.custom_op.channels_last'
    node = onnx.helper.make_node(
        'MaxPool',
        ['x'],
        ['y'],
        name='pool',
        domain=domain,
        kernel_shape=[2],
        strides=[2],
        pads=[pad, pad],
        **attrs,
    )
    graph = onnx.helper.make_graph(
        [node],
        'max_pool1d',
        [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 6, 3])],
        [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 3 + pad, 3])],
    )
    return ModelWrapper(
        onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 13), onnx.helper.make_opsetid(domain, 1)])
    )


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type,pad', [('io_parallel', 0), ('io_parallel', 1), ('io_stream', 0)])
def test_max_pool1d_channels_last(test_case_id, backend, io_type, pad):
    model = make_max_pool1d_model(pad)
    inputs = np.arange(-9, 9, dtype=np.float32).reshape(1, 6, 3)
    expected = oxe.execute_onnx(model, {'x': inputs})['y']

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        hls_config=hls4ml.utils.config_from_onnx_model(model, backend=backend),
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
        io_type=io_type,
    )
    assert tuple(hls_model.get_output_variables()[0].shape) == expected.shape[1:]
    hls_model.compile()
    np.testing.assert_array_equal(hls_model.predict(inputs), expected.ravel())


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_max_pool1d_stream_padding(test_case_id, backend):
    model = make_max_pool1d_model(pad=1)
    config = hls4ml.utils.config_from_onnx_model(model, backend=backend)
    with pytest.raises(NotImplementedError, match=f'{backend}.Pooling1D.pad_left'):
        hls4ml.converters.convert_from_onnx_model(
            model,
            hls_config=config,
            output_dir=str(test_root_path / test_case_id),
            backend=backend,
            io_type='io_stream',
        )


def test_max_pool1d_default_attributes(test_case_id):
    """dilations and ceil_mode at their default values convert as if they were not given."""
    model = make_max_pool1d_model(pad=0, dilations=[1], ceil_mode=0)
    inputs = np.arange(-9, 9, dtype=np.float32).reshape(1, 6, 3)
    # qonnx runs this node at opset 1, which has no ceil_mode, so the reference leaves the attributes out
    expected = oxe.execute_onnx(make_max_pool1d_model(pad=0), {'x': inputs})['y']

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        hls_config=hls4ml.utils.config_from_onnx_model(model, backend='Vitis'),
        output_dir=str(test_root_path / test_case_id),
        backend='Vitis',
    )
    hls_model.compile()
    np.testing.assert_array_equal(hls_model.predict(inputs), expected.ravel())


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera', 'XLS'])
@pytest.mark.parametrize('attrs, rule', [({'dilations': [2]}, 'dilation'), ({'ceil_mode': 1}, 'ceil_mode')])
def test_max_pool1d_unsupported_attributes(test_case_id, attrs, rule, backend):
    model = make_max_pool1d_model(pad=0, **attrs)
    config = hls4ml.utils.config_from_onnx_model(model, backend=backend)
    with pytest.raises(NotImplementedError, match=f'{backend}.Pooling1D.{rule}'):
        hls4ml.converters.convert_from_onnx_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend
        )


def test_pool2d_different_dilations_rejected():
    node = onnx.helper.make_node(
        'MaxPool',
        ['x'],
        ['y'],
        name='pool',
        domain='qonnx.custom_op.channels_last',
        kernel_shape=[2, 2],
        strides=[1, 1],
        pads=[0, 0, 0, 0],
        dilations=[1, 2],
    )
    with pytest.raises(NotImplementedError, match='different dilations per axis'):
        parse_pool_layer(node, ['x'], [[1, 8, 8, 3]], None)


@pytest.mark.parametrize('count_include_pad', [0, 1])
def test_average_pool1d_count_include_pad(test_case_id, count_include_pad):
    node = onnx.helper.make_node(
        'AveragePool',
        ['x'],
        ['y'],
        name='pool',
        domain='qonnx.custom_op.channels_last',
        kernel_shape=[3],
        strides=[1],
        pads=[1, 1],
        count_include_pad=count_include_pad,
    )
    graph = onnx.helper.make_graph(
        [node],
        'average_pool1d',
        [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 6, 2])],
        [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 6, 2])],
    )
    model = ModelWrapper(onnx.helper.make_model(graph))
    inputs = np.arange(1, 13, dtype=np.float32).reshape(1, 6, 2)
    padded = np.pad(inputs[0], ((1, 1), (0, 0)))
    sums = np.stack([padded[i : i + 3].sum(axis=0) for i in range(6)])
    counts = np.full((6, 1), 3) if count_include_pad else np.array([2, 3, 3, 3, 3, 2]).reshape(6, 1)

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        hls_config=hls4ml.utils.config_from_onnx_model(model, backend='Vitis'),
        output_dir=str(test_root_path / test_case_id),
        backend='Vitis',
    )
    hls_model.compile()
    np.testing.assert_allclose(hls_model.predict(inputs).reshape(6, 2), sums / counts, rtol=0, atol=1e-2)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_tfc_2w2a(test_case_id, tfc_2w2a_model, backend):
    model = tfc_2w2a_model

    ishape = (1, 1, 28, 28)
    X = np.random.uniform(low=-1, high=+1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**16) * 2**-16).astype(np.float32)

    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    # Convert QONNX model, compile, and run inference
    config = hls4ml.utils.config_from_onnx_model(model, backend=backend, default_precision='fixed<32,16>')
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, output_dir=str(test_root_path / test_case_id), backend=backend, hls_config=config
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qonnx.ravel(), y_hls4ml.ravel(), atol=1e-2, rtol=1)


@pytest.mark.parametrize('backend', ['Vitis'])
def test_cnv_2w2a(test_case_id, cnv_2w2a_model, backend):
    """
    This tests a convolution model. Note:  the batch normalizations weights not quantized, so it is
    difficult to make this match perfectly. It is also a slow test, which is why only Vitis is tested.
    """
    model = cnv_2w2a_model

    ishape = (1, 32, 32, 3)
    X = np.random.uniform(low=-1, high=+1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**6) * 2**-6).astype(np.float32)
    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    # Convert QONNX model, compile, and run inference
    config = hls4ml.utils.config_from_onnx_model(model, backend=backend, default_precision='fixed<32,6>')
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        output_dir=str(test_root_path / test_case_id),
        io_type='io_stream',
        backend=backend,
        hls_config=config,
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qonnx.ravel(), y_hls4ml.ravel(), atol=1e-2, rtol=1)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_jet_tagging(test_case_id, jettagging_model, backend):
    model = jettagging_model

    # Execute QONNX model inference
    # TODO make the test bigger
    ishape = (1, 16)
    X = np.random.uniform(low=-1, high=+1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**16) * 2**-16).astype(np.float32)
    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    # Convert QONNX model, compile, and run inference
    config = hls4ml.utils.config_from_onnx_model(model, backend=backend, default_precision='fixed<32,16>')

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, output_dir=str(test_root_path / test_case_id), backend=backend, hls_config=config
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qonnx.ravel(), y_hls4ml.ravel(), atol=1e-2, rtol=1)


def dilated_conv_model(weights, dilations, group, width):
    n_dim = len(dilations)
    node = onnx.helper.make_node(
        'Conv',
        ['x', 'w'],
        ['y'],
        name='conv',
        domain='qonnx.custom_op.channels_last',
        kernel_shape=[3] * n_dim,
        strides=[1] * n_dim,
        pads=[0] * (2 * n_dim),
        dilations=dilations,
        group=group,
    )
    graph = onnx.helper.make_graph(
        [node],
        'conv_dilation',
        [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1] + [width] * n_dim + [3])],
        [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1] + [width - 2 * d for d in dilations] + [3])],
        [onnx.numpy_helper.from_array(weights, 'w')],
        value_info=[onnx.helper.make_tensor_value_info('w', onnx.TensorProto.FLOAT, weights.shape)],
    )
    return ModelWrapper(onnx.helper.make_model(graph))


@pytest.mark.parametrize(
    'dilations, group, match',
    [
        ([2], 1, 'Vitis.Conv1D.dilation'),
        ([2, 2], 1, 'Vitis.Conv2D.dilation'),
        ([2], 3, 'Vitis.DepthwiseConv1D.dilation'),
        ([2, 2], 3, 'Vitis.DepthwiseConv2D.dilation'),
        ([1, 2], 1, 'different dilations per axis'),
    ],
)
def test_conv_dilation_rejected(test_case_id, dilations, group, match):
    weights = np.ones([3] + [3] * len(dilations) + [3 // group], dtype=np.float32)
    model = dilated_conv_model(weights, dilations, group, width=8)
    with pytest.raises(NotImplementedError, match=match):
        config = hls4ml.utils.config_from_onnx_model(model, backend='Vitis')
        hls4ml.converters.convert_from_onnx_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis'
        )


@pytest.mark.parametrize('group', [1, 3])
@pytest.mark.parametrize('dilation', [2, 4])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_conv1d_dilation_stream(test_case_id, backend, dilation, group):
    rng = np.random.default_rng(0)
    weights = rng.uniform(-1, 1, (3, 3, 3 // group)).astype(np.float32)
    x = rng.uniform(-1, 1, (1, 16, 3)).astype(np.float32)
    model = dilated_conv_model(weights, [dilation], group, width=16)
    config = hls4ml.utils.config_from_onnx_model(
        model, granularity='name', backend=backend, default_precision='fixed<32,12>'
    )
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        hls_config=config,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
        io_type='io_stream',
    )
    hls_model.compile()

    y_qonnx = oxe.execute_onnx(model, {'x': x})['y']
    np.testing.assert_allclose(hls_model.predict(x).reshape(y_qonnx.shape), y_qonnx, rtol=0, atol=1e-4)


@pytest.mark.parametrize('backend', ['Vitis'])
def test_sep_conv(test_case_id, sep_conv_model, backend):
    model = sep_conv_model
    ishape = tuple(model.get_tensor_shape(model.graph.input[0].name))
    X = np.random.uniform(low=0, high=1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**16) * 2**-16).astype(np.float32)
    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    config = hls4ml.utils.config.config_from_onnx_model(
        model, granularity='name', backend=backend, default_precision='fixed<32,16>'
    )

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        output_dir=str(test_root_path / test_case_id),
        io_type='io_stream',
        backend=backend,
        hls_config=config,
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(np.ascontiguousarray(X))

    np.testing.assert_allclose(y_qonnx.ravel(), y_hls4ml.ravel(), atol=1e-2, rtol=1)


@pytest.mark.parametrize('backend', ['Vitis'])
def test_branched_model(test_case_id, branched_model, backend):
    model = branched_model
    ishape = tuple(model.get_tensor_shape(model.graph.input[0].name))
    X = np.random.uniform(low=0, high=1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**16) * 2**-16).astype(np.float32)
    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    config = hls4ml.utils.config.config_from_onnx_model(
        model, granularity='name', backend=backend, default_precision='fixed<32,16>'
    )
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        output_dir=str(test_root_path / test_case_id),
        io_type='io_stream',
        backend=backend,
        hls_config=config,
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(np.ascontiguousarray(X))

    np.testing.assert_array_equal(y_qonnx.ravel(), y_hls4ml.ravel())


@pytest.mark.parametrize('backend', ['Vitis'])
def test_tiny_unet_model(test_case_id, tiny_unet_model, backend):
    model = tiny_unet_model
    ishape = tuple(model.get_tensor_shape(model.graph.input[0].name))
    X = np.random.uniform(low=0, high=1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**16) * 2**-16).astype(np.float32)
    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    config = hls4ml.utils.config.config_from_onnx_model(
        model, granularity='name', backend=backend, default_precision='fixed<32,16>'
    )

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        output_dir=str(test_root_path / test_case_id),
        io_type='io_stream',
        backend=backend,
        hls_config=config,
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(np.ascontiguousarray(X))

    np.testing.assert_array_equal(y_qonnx.ravel(), y_hls4ml.ravel())


@pytest.mark.parametrize(
    'model_name',
    [
        'two_layer_keras_model',
        'three_layer_keras_model',
        'two_layer_pytorch_model',
        'three_layer_pytorch_model',
        'conv1d_small_keras_model',
        'conv2d_small_keras_model',
        'conv2d_small_mp_keras_model',
    ],
)
@pytest.mark.parametrize('backend', ['Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_simple_model(test_case_id, request, model_name, io_type, backend):
    model = request.getfixturevalue(model_name)
    ishape = tuple(model.get_tensor_shape(model.graph.input[0].name))
    X = np.random.uniform(low=0, high=1, size=np.prod(ishape)).reshape(ishape)
    X = (np.round(X * 2**10) * 2**-10).astype(np.float32)
    idict = {model.graph.input[0].name: X}
    y_qonnx = oxe.execute_onnx(model, idict)[model.graph.output[0].name]

    config = hls4ml.utils.config.config_from_onnx_model(
        model, granularity='name', backend=backend, default_precision='fixed<16,6>'
    )

    for layer in config['LayerName']:
        if layer.startswith('Softmax'):
            config['LayerName'][layer]['Implementation'] = 'legacy'

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model,
        output_dir=str(test_root_path / test_case_id),
        io_type=io_type,
        backend=backend,
        hls_config=config,
    )
    hls_model.compile()
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qonnx.ravel(), y_hls4ml.ravel(), atol=1e-2, rtol=1)


@pytest.mark.parametrize(
    'model_name',
    ['bnn_fc_small_qonnx_model', 'bnn_fc_small_qonnx_model_scale_nonunit', 'bnn_fc_small_qonnx_model_scale_nonunit2'],
)
@pytest.mark.parametrize(
    'backend,strategy',
    [
        ('Catapult', 'Resource'),
        ('Catapult', 'Latency'),
        ('Vitis', 'Resource'),
        ('Vitis', 'Latency'),
        ('Altera', 'Resource'),
    ],
)
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_bnn(test_case_id, request, model_name, io_type, backend, strategy):
    "Checks if a basic binarized model works correctly."
    qonnx_model = request.getfixturevalue(model_name)

    config = hls4ml.utils.config.config_from_onnx_model(
        qonnx_model, granularity='name', backend=backend, default_precision='fixed<16,6>'
    )
    config['Model']['Strategy'] = strategy
    hls_model = hls4ml.converters.convert_from_onnx_model(
        qonnx_model,
        output_dir=str(test_root_path / test_case_id),
        io_type=io_type,
        backend=backend,
        hls_config=config,
    )
    hls_model.compile()

    data_x = np.array(
        [
            [[+1, +1, +1]],
            [[+1, +1, -1]],
            [[+1, -1, +1]],
            [[-1, -1, -1]],
            [[-1, +1, +1]],
            [[-1, +1, -1]],
            [[-1, -1, +1]],
            [[-1, -1, -1]],
        ],
        dtype=np.float32,
    )
    for x in data_x:
        idict = {qonnx_model.graph.input[0].name: x}
        y_qonnx = oxe.execute_onnx(qonnx_model, idict)[qonnx_model.graph.output[0].name]
        y_hls4ml = hls_model.predict(x[0])
        # note, y_hls4ml returns xnor type, so let's interpret it
        y_hls4ml_logical = 2 * y_hls4ml - 1
        np.testing.assert_array_equal(y_qonnx.ravel(), y_hls4ml_logical.ravel())


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('axis', [1, -1])
def test_softmax_multidim(test_case_id, axis, io_type, backend):
    """Multidimensional softmax normalizes along axis."""
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node('Softmax', ['x'], ['y'], axis=axis, name='softmax')],
        'softmax',
        [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 4, 6])],
        [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 4, 6])],
    )
    model = cleanup_model(ModelWrapper(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 13)])))
    X = np.random.default_rng(0).uniform(-4, 4, (200, 4, 6)).astype(np.float32)
    y_ref = np.exp(X) / np.exp(X).sum(axis=axis, keepdims=True)

    config = hls4ml.utils.config.config_from_onnx_model(model, backend=backend, default_precision='fixed<16,6>')
    output_dir = str(test_root_path / test_case_id)
    if io_type == 'io_stream' and axis != -1:
        with pytest.raises(ValueError, match='last axis'):
            hls4ml.converters.convert_from_onnx_model(
                model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
            )
        return

    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()
    y_hls = np.asarray(hls_model.predict(X)).reshape(y_ref.shape)
    np.testing.assert_allclose(y_hls, y_ref, atol=0.05)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_activation_name_casing(test_case_id, io_type, backend):
    """The ONNX converter does not lowercase activation names (ReLU), so the config and the call must agree on casing."""
    rng = np.random.default_rng(0)
    W = rng.uniform(-1, 1, (8, 4)).astype(np.float32)
    b = rng.uniform(-1, 1, (4,)).astype(np.float32)
    graph = onnx.helper.make_graph(
        [
            onnx.helper.make_node('MatMul', ['x', 'W'], ['h'], name='matmul'),
            onnx.helper.make_node('Add', ['h', 'b'], ['z'], name='add'),
            onnx.helper.make_node('Relu', ['z'], ['y'], name='relu'),
        ],
        'dense_relu',
        [onnx.helper.make_tensor_value_info('x', onnx.TensorProto.FLOAT, [1, 8])],
        [onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, [1, 4])],
        initializer=[onnx.numpy_helper.from_array(W, 'W'), onnx.numpy_helper.from_array(b, 'b')],
    )
    model = cleanup_model(ModelWrapper(onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 13)])))
    X = rng.uniform(-2, 2, (100, 8)).astype(np.float32)
    y_ref = np.maximum(X @ W + b, 0)

    config = hls4ml.utils.config.config_from_onnx_model(model, backend=backend, default_precision='fixed<16,6>')
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend=backend, io_type=io_type
    )
    hls_model.compile()
    y_hls = np.asarray(hls_model.predict(X)).reshape(y_ref.shape)
    np.testing.assert_allclose(y_hls, y_ref, atol=0.05)


@pytest.mark.parametrize('backend', ['Vitis', 'Catapult', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_bnn_between_activations(test_case_id, bnn_fc_between_activations_qonnx_model, io_type, backend):
    """
    Checks a binarized layer between two binary activations, whose output type hls4ml changes to an integer.
    """

    qonnx_model = bnn_fc_between_activations_qonnx_model
    config = hls4ml.utils.config.config_from_onnx_model(
        qonnx_model, granularity='model', backend=backend, default_precision='fixed<16,6>'
    )
    hls_model = hls4ml.converters.convert_from_onnx_model(
        qonnx_model, output_dir=str(test_root_path / test_case_id), io_type=io_type, backend=backend, hls_config=config
    )
    hls_model.compile()

    # Every even number of positive inputs, so that the sums of the first column, whose weights are all 1, cover their range
    X = np.where(np.arange(64) < np.arange(0, 65, 2)[:, None], 1.0, -1.0)
    X = np.concatenate([X, np.random.default_rng(1).choice([-1.0, 1.0], (30, 64))]).astype(np.float32)
    input_name, output_name = qonnx_model.graph.input[0].name, qonnx_model.graph.output[0].name
    y_qonnx = np.concatenate([oxe.execute_onnx(qonnx_model, {input_name: x[None]})[output_name] for x in X])
    # The output is binary, with 0 for -1
    y_hls4ml = 2 * hls_model.predict(X).reshape(y_qonnx.shape) - 1
    np.testing.assert_array_equal(y_hls4ml, y_qonnx)
