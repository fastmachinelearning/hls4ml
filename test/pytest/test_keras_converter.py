"""Tests of the Keras layer handlers on models of a single layer.

Unsupported layer options must raise a clear error instead of being silently dropped;
options the IR can represent must be parsed faithfully.
"""

import keras
import pytest

from hls4ml.converters import parse_keras_v3_model


def parse_layer(layer, input_shape, **input_kwargs):
    """The configuration of the first layer that the handlers return for a model of one layer."""
    inp = keras.Input(input_shape, **input_kwargs)
    model = keras.Model(inp, layer(inp))
    layer_list, *_ = parse_keras_v3_model(model, allow_da_fallback=False)
    return next(conf for conf in layer_list if conf['class_name'] != 'InputLayer')


# ----- Convolution ----- #


def test_conv1d_parses_dilation():
    # No kernel computes dilation yet; the parser stores the attribute (a field the conv
    # config structs already have) and the backends are responsible for rejecting it
    layer = parse_layer(keras.layers.Conv1D(4, 3, dilation_rate=2), (64, 1))
    assert layer['dilation'] == 2
    # effective kernel extent is (3-1)*2+1 = 5, so valid padding gives 64-5+1 = 60
    assert layer['out_width'] == 60
    assert layer['filt_width'] == 3


def test_conv2d_parses_dilation():
    layer = parse_layer(keras.layers.Conv2D(4, 3, dilation_rate=2), (16, 16, 3))
    assert layer['dilation'] == 2
    assert (layer['out_height'], layer['out_width']) == (12, 12)
    assert (layer['filt_height'], layer['filt_width']) == (3, 3)


def test_conv2d_rejects_asymmetric_dilation():
    # The conv config structs carry a single dilation value
    with pytest.raises(NotImplementedError, match='dilation'):
        parse_layer(keras.layers.Conv2D(4, 3, dilation_rate=(2, 3)), (16, 16, 3))


def test_conv2d_rejects_grouped():
    # groups that are not depthwise-shaped (groups == in_channels == filters) have no kernel
    with pytest.raises(NotImplementedError, match='[Gg]rouped convolution'):
        parse_layer(keras.layers.Conv2D(8, 3, groups=2), (16, 16, 4))


def test_conv2d_routes_depthwise_shaped_groups():
    # groups == in_channels == filters is a depthwise convolution
    layer = parse_layer(keras.layers.Conv2D(4, 3, groups=4), (16, 16, 4))
    assert layer['class_name'] == 'DepthwiseConv2D'
    assert layer['depthwise_data'].shape == (3, 3, 4, 1)
    assert (layer['out_height'], layer['out_width'], layer['n_filt']) == (14, 14, 4)


# ----- Recurrent ----- #


def test_rnn_no_bias_substitutes_zeros():
    layer = parse_layer(keras.layers.LSTM(4, use_bias=False), (5, 8))
    assert layer['bias_data'].shape == (16,)
    assert not layer['bias_data'].any()


def test_gru_reset_after_false_parsed():
    # reset_after=False has a flat bias and a zero recurrent bias;
    # backends are responsible for implementing or rejecting it
    layer = parse_layer(keras.layers.GRU(4, reset_after=False), (5, 8))
    assert layer['apply_reset_gate'] == 'before'
    assert layer['bias_data'].shape == (12,)
    assert layer['recurrent_bias_data'].shape == (12,)
    assert not layer['recurrent_bias_data'].any()


def test_rnn_rejects_go_backwards():
    with pytest.raises(NotImplementedError, match='go_backwards'):
        parse_layer(keras.layers.LSTM(4, go_backwards=True), (5, 8))


# ----- Normalization, embedding, padding ----- #


def test_batchnorm_rejects_non_channel_axis():
    with pytest.raises(NotImplementedError, match='axis'):
        parse_layer(keras.layers.BatchNormalization(axis=1), (8, 4))


def test_embedding_rejects_mask_zero():
    with pytest.raises(NotImplementedError, match='mask_zero'):
        parse_layer(keras.layers.Embedding(16, 3, mask_zero=True), (4,), dtype='int32')


def test_zeropadding2d_symmetric_tuple():
    layer = parse_layer(keras.layers.ZeroPadding2D((1, 2)), (8, 8, 3))
    assert (layer['pad_top'], layer['pad_bottom'], layer['pad_left'], layer['pad_right']) == (1, 1, 2, 2)
    assert (layer['out_height'], layer['out_width'], layer['n_chan']) == (10, 12, 3)
