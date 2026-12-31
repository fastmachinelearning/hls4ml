import typing
from collections.abc import Sequence
from typing import Any

from ._base import KerasV3LayerHandler

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


def spatial_config(layer: 'keras.Layer', in_tensor: 'KerasTensor', out_tensor: 'KerasTensor') -> dict[str, Any]:
    """The sizes of the input and output of a layer that changes the spatial dimensions, and its data format."""
    data_format = getattr(layer, 'data_format', 'channels_last')
    in_shape, out_shape = in_tensor.shape[1:], out_tensor.shape[1:]
    if data_format == 'channels_first':
        n_chan, *px_in_shape = in_shape
        _, *px_out_shape = out_shape
    else:
        *px_in_shape, n_chan = in_shape
        *px_out_shape, _ = out_shape

    config = {'data_format': data_format, 'n_chan': n_chan}
    names = ('width',) if len(px_in_shape) == 1 else ('height', 'width')
    for name, n_in, n_out in zip(names, px_in_shape, px_out_shape):
        config[f'in_{name}'] = n_in
        config[f'out_{name}'] = n_out
    return config


class ZeroPaddingHandler(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.reshaping.zero_padding1d.ZeroPadding1D',
        'keras.src.layers.reshaping.zero_padding2d.ZeroPadding2D',
    )

    def handle(
        self,
        layer: 'keras.layers.ZeroPadding1D|keras.layers.ZeroPadding2D',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = spatial_config(layer, in_tensors[0], out_tensors[0])
        if len(layer.padding) == 2 and isinstance(layer.padding[0], int):
            config['pad_left'], config['pad_right'] = layer.padding
        else:
            (config['pad_top'], config['pad_bottom']), (config['pad_left'], config['pad_right']) = layer.padding
        return config


class CroppingHandler(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.reshaping.cropping1d.Cropping1D',
        'keras.src.layers.reshaping.cropping2d.Cropping2D',
    )

    def handle(
        self,
        layer: 'keras.layers.Cropping1D|keras.layers.Cropping2D',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = spatial_config(layer, in_tensors[0], out_tensors[0])
        if len(layer.cropping) == 2 and isinstance(layer.cropping[0], int):
            config['crop_left'], config['crop_right'] = layer.cropping
        else:
            (config['crop_top'], config['crop_bottom']), (config['crop_left'], config['crop_right']) = layer.cropping
        return config


class UpSamplingHandler(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.reshaping.up_sampling1d.UpSampling1D',
        'keras.src.layers.reshaping.up_sampling2d.UpSampling2D',
    )

    def handle(
        self,
        layer: 'keras.layers.UpSampling1D|keras.layers.UpSampling2D',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = spatial_config(layer, in_tensors[0], out_tensors[0])
        if isinstance(layer.size, int):
            config.update({'in_height': 1, 'out_height': 1, 'width_factor': layer.size, 'algorithm': 'nearest'})
        else:
            config['height_factor'], config['width_factor'] = layer.size
            config['algorithm'] = layer.interpolation
        return config
