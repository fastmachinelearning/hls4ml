import numpy as np
import pytest
from keras import Input, Sequential
from qkeras import QGRU, QLSTM, QSimpleRNN

import hls4ml


def _quantize_expected(layer, attr_name, values):
    quantizer = layer.get_attr(attr_name)
    assert quantizer is not None
    return quantizer(values.copy())


@pytest.mark.parametrize('backend', ['Vivado', 'Altera'])
def test_qsimplernn_weight_quantizers_applied(backend, tmp_path):
    model = Sequential(
        [
            Input(shape=(3, 2)),
            QSimpleRNN(
                4,
                kernel_quantizer='quantized_bits(4, 0, alpha=1)',
                recurrent_quantizer='quantized_bits(6, 0, alpha=1)',
                bias_quantizer='quantized_bits(8, 0, alpha=1)',
                activation='relu',
            ),
        ]
    )
    rng = np.random.default_rng(0)
    raw_weights = [rng.uniform(-0.5, 0.5, size=w.shape).astype(np.float32) for w in model.layers[0].get_weights()]
    model.layers[0].set_weights(raw_weights)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(tmp_path / f'qsimplernn_{backend}'),
        backend=backend,
    )
    hls_layer = next(layer for layer in hls_model.get_layers() if layer.class_name == 'SimpleRNN')

    expected_weight = _quantize_expected(hls_layer, 'weight_quantizer', raw_weights[0])
    expected_recurrent = _quantize_expected(hls_layer, 'recurrent_weight_quantizer', raw_weights[1])
    if backend == 'Altera':
        expected_weight = expected_weight.T
        expected_recurrent = expected_recurrent.T

    np.testing.assert_allclose(hls_layer.weights['weight'].data, expected_weight)
    np.testing.assert_allclose(hls_layer.weights['recurrent_weight'].data, expected_recurrent)
    np.testing.assert_allclose(
        hls_layer.weights['bias'].data,
        _quantize_expected(hls_layer, 'bias_quantizer', raw_weights[2]),
    )


@pytest.mark.parametrize('backend', ['Vivado', 'Altera'])
def test_qlstm_weight_quantizers_applied(backend, tmp_path):
    model = Sequential(
        [
            Input(shape=(3, 2)),
            QLSTM(
                4,
                kernel_quantizer='quantized_bits(4, 0, alpha=1)',
                recurrent_quantizer='quantized_bits(6, 0, alpha=1)',
                bias_quantizer='quantized_bits(8, 0, alpha=1)',
                activation='tanh',
                recurrent_activation='sigmoid',
            ),
        ]
    )
    rng = np.random.default_rng(1)
    raw_weights = [rng.uniform(-0.5, 0.5, size=w.shape).astype(np.float32) for w in model.layers[0].get_weights()]
    model.layers[0].set_weights(raw_weights)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(tmp_path / f'qlstm_{backend}'),
        backend=backend,
    )
    hls_layer = next(layer for layer in hls_model.get_layers() if layer.class_name == 'LSTM')

    expected_weight = _quantize_expected(hls_layer, 'weight_quantizer', raw_weights[0])
    expected_recurrent = _quantize_expected(hls_layer, 'recurrent_weight_quantizer', raw_weights[1])
    if backend == 'Altera':
        expected_weight = expected_weight.T
        expected_recurrent = expected_recurrent.T

    np.testing.assert_allclose(hls_layer.weights['weight'].data, expected_weight)
    np.testing.assert_allclose(hls_layer.weights['recurrent_weight'].data, expected_recurrent)
    np.testing.assert_allclose(
        hls_layer.weights['bias'].data,
        _quantize_expected(hls_layer, 'bias_quantizer', raw_weights[2]),
    )

    if backend == 'Altera':
        assert hls_layer.weights['weight_i'].type.precision.width == 4
        assert hls_layer.weights['recurrent_weight_i'].type.precision.width == 6
        assert hls_layer.weights['bias_i'].type.precision.width == 8


@pytest.mark.parametrize('backend', ['Vivado', 'Altera'])
def test_qgru_weight_quantizers_applied(backend, tmp_path):
    model = Sequential(
        [
            Input(shape=(3, 2)),
            QGRU(
                4,
                kernel_quantizer='quantized_bits(4, 0, alpha=1)',
                recurrent_quantizer='quantized_bits(6, 0, alpha=1)',
                bias_quantizer='quantized_bits(8, 0, alpha=1)',
                activation='tanh',
                recurrent_activation='sigmoid',
                reset_after=True,
            ),
        ]
    )
    rng = np.random.default_rng(2)
    raw_weights = [rng.uniform(-0.5, 0.5, size=w.shape).astype(np.float32) for w in model.layers[0].get_weights()]
    model.layers[0].set_weights(raw_weights)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(tmp_path / f'qgru_{backend}'),
        backend=backend,
    )
    hls_layer = next(layer for layer in hls_model.get_layers() if layer.class_name == 'GRU')

    expected_weight = _quantize_expected(hls_layer, 'weight_quantizer', raw_weights[0])
    expected_recurrent = _quantize_expected(hls_layer, 'recurrent_weight_quantizer', raw_weights[1])
    if backend == 'Altera':
        expected_weight = expected_weight.T
        expected_recurrent = expected_recurrent.T

    np.testing.assert_allclose(hls_layer.weights['weight'].data, expected_weight)
    np.testing.assert_allclose(hls_layer.weights['recurrent_weight'].data, expected_recurrent)
    np.testing.assert_allclose(
        hls_layer.weights['bias'].data,
        _quantize_expected(hls_layer, 'bias_quantizer', raw_weights[2][0]),
    )
    np.testing.assert_allclose(
        hls_layer.weights['recurrent_bias'].data,
        _quantize_expected(hls_layer, 'bias_quantizer', raw_weights[2][1]),
    )
