from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
import torch

import hls4ml

test_root_path = Path(__file__).parent

in_width = 24
n_chan = 2

# (kernel size, dilation, padding); (2, 23, 'valid') has an output width of 1
geometries = [(3, 2, 'same'), (3, 4, 'causal'), (2, 3, 'valid'), (5, 2, 'causal'), (4, 5, 'same'), (2, 23, 'valid')]
# Keras has no causal padding for depthwise and separable convolutions
depthwise_geometries = [(3, 2, 'same'), (4, 5, 'same'), (2, 3, 'valid')]


def make_model(layer, kernel_size, dilation, padding='valid', **kwargs):
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input((in_width, n_chan)),
            layer(kernel_size=kernel_size, dilation_rate=dilation, padding=padding, name='conv', **kwargs),
        ]
    )
    rng = np.random.default_rng(0)
    model.set_weights([rng.uniform(-1, 1, w.shape) for w in model.get_weights()])
    return model


def undilate(model):
    """Return the same Conv1D without dilation, with the zeros between the kernel elements written out."""
    conv = model.get_layer('conv')
    kernel, bias = conv.get_weights()
    dilation = conv.dilation_rate[0]
    dense_kernel = np.zeros(((kernel.shape[0] - 1) * dilation + 1, *kernel.shape[1:]))
    dense_kernel[::dilation] = kernel
    new_model = make_model(tf.keras.layers.Conv1D, dense_kernel.shape[0], 1, conv.padding, filters=conv.filters)
    new_model.set_weights([dense_kernel, bias])
    return new_model


def convert(model, output_dir, backend, io_type='io_stream', strategy='Latency', precision='fixed<32,12>', **layer_config):
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend, default_precision=precision)
    config['Model']['Strategy'] = strategy
    config['LayerName']['conv'].update(Strategy=strategy, **layer_config)
    return hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend=backend, io_type=io_type, output_dir=str(output_dir)
    )


def random_input(n_samples=10):
    return np.random.default_rng(1).uniform(-1, 1, (n_samples, in_width, n_chan)).astype(np.float32)


@pytest.mark.parametrize('kernel_size, dilation, padding', geometries)
@pytest.mark.parametrize('strategy, reuse_factor', [('Latency', 1), ('Resource', 1), ('Resource', 2)])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_conv1d_dilation_stream(test_case_id, backend, strategy, reuse_factor, kernel_size, dilation, padding):
    model = make_model(tf.keras.layers.Conv1D, kernel_size, dilation, padding, filters=3)
    hls_model = convert(model, test_root_path / test_case_id, backend, strategy=strategy, ReuseFactor=reuse_factor)
    hls_model.compile()

    x = random_input()
    y_keras = model.predict(x)
    np.testing.assert_allclose(hls_model.predict(x).reshape(y_keras.shape), y_keras, rtol=0, atol=1e-4)


@pytest.mark.parametrize('layer', [tf.keras.layers.DepthwiseConv1D, tf.keras.layers.SeparableConv1D])
@pytest.mark.parametrize('kernel_size, dilation, padding', depthwise_geometries)
@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_depthwise_dilation_stream(test_case_id, backend, strategy, kernel_size, dilation, padding, layer):
    kwargs = {'filters': 3} if layer is tf.keras.layers.SeparableConv1D else {}
    model = make_model(layer, kernel_size, dilation, padding, **kwargs)
    hls_model = convert(model, test_root_path / test_case_id, backend, strategy=strategy)
    hls_model.compile()

    x = random_input()
    y_keras = model.predict(x)
    np.testing.assert_allclose(hls_model.predict(x).reshape(y_keras.shape), y_keras, rtol=0, atol=1e-4)


@pytest.mark.parametrize('kernel_size, dilation, padding', geometries)
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_dilation_stream_matches_zero_filled_kernel(test_case_id, backend, kernel_size, dilation, padding):
    """At a coarse precision, the result has to be bit by bit the one of the kernel with the zeros written out."""
    model = make_model(tf.keras.layers.Conv1D, kernel_size, dilation, padding, filters=3)
    x = random_input()
    predictions = []
    for name, keras_model in (('dilated', model), ('zero_filled', undilate(model))):
        precision = dict.fromkeys(('weight', 'bias', 'accum', 'result'), 'fixed<10,4>')
        hls_model = convert(keras_model, test_root_path / test_case_id / name, backend, Precision=precision)
        assert hls_model.graph['conv'].get_output_variable().type.precision.width == 10
        hls_model.compile()
        predictions.append(hls_model.predict(x))
    assert np.max(np.abs(predictions[0] - model.predict(x).reshape(predictions[0].shape))) > 1e-3
    np.testing.assert_array_equal(*predictions)


# Keras does not allow a stride together with a dilation
@pytest.mark.parametrize('stride, dilation, padding', [(1, 3, 3), (2, 2, 0), (3, 4, 2)])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_conv1d_dilation_stream_pytorch(test_case_id, backend, stride, dilation, padding):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Conv1d(n_chan, 3, 3, stride=stride, padding=padding, dilation=dilation)).eval()
    config = hls4ml.utils.config_from_pytorch_model(
        model,
        (n_chan, in_width),
        backend=backend,
        default_precision='fixed<32,12>',
        channels_last_conversion='internal',
        transpose_outputs=False,
    )
    hls_model = hls4ml.converters.convert_from_pytorch_model(
        model, hls_config=config, backend=backend, io_type='io_stream', output_dir=str(test_root_path / test_case_id)
    )
    hls_model.compile()

    x = random_input()
    y_torch = model(torch.from_numpy(x.transpose(0, 2, 1))).detach().numpy().transpose(0, 2, 1)
    np.testing.assert_allclose(hls_model.predict(x).reshape(y_torch.shape), y_torch, rtol=0, atol=1e-4)


@pytest.mark.parametrize('layer', [tf.keras.layers.Conv1D, tf.keras.layers.DepthwiseConv1D])
@pytest.mark.parametrize(
    'backend, io_type, implementation, rule',
    [
        ('Vivado', 'io_parallel', 'LineBuffer', 'dilation_parallel'),
        ('Vitis', 'io_parallel', 'LineBuffer', 'dilation_parallel'),
        ('Vivado', 'io_stream', 'Encoded', 'encoded_dilation'),
        ('Catapult', 'io_stream', 'LineBuffer', 'dilation'),
    ],
)
def test_dilation_refused(test_case_id, layer, backend, io_type, implementation, rule):
    kwargs = {'filters': 3} if layer is tf.keras.layers.Conv1D else {}
    model = make_model(layer, 3, 2, **kwargs)
    with pytest.raises(NotImplementedError, match=rf'{backend}\.{layer.__name__}\.{rule}, '):
        convert(model, test_root_path / test_case_id, backend, io_type=io_type, ConvImplementation=implementation)
