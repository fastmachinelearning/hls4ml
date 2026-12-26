import typing
from collections.abc import Sequence
from typing import Any

from .._base import KerasV3LayerHandler
from ..conv import ConvHandler, ConvTransposeHandler
from ..core import BatchNormalizationHandler, DenseHandler, batchnorm_config
from ..recurrent import RecurentHandler
from .utils import get_activation_quantizer, get_quantizer_from_config

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class QKerasLayerHandler(KerasV3LayerHandler):
    """Base of the handlers of QKeras layers. They convert the Keras layer a QKeras layer is based on, add its
    quantizers, and split a quantized activation off as a layer of its own."""

    quantizers: dict[str, str] = {}  # hls4ml attribute: QKeras quantizer

    def handle(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        ret = super().handle(layer, in_tensors, out_tensors)
        config = ret[0] if isinstance(ret, tuple) else ret
        layer_config = layer.get_config()
        for attr, quantizer_var in self.get_quantizers(layer, config).items():
            config[attr] = get_quantizer_from_config(layer_config, layer.__class__.__name__, quantizer_var)
        return ret

    def get_quantizers(self, layer: 'keras.Layer', config: dict[str, Any]) -> dict[str, str]:
        return self.quantizers

    def maybe_get_activation_config(self, layer, out_tensors):
        activation = layer.get_config().get('activation')
        if activation in (None, 'linear') or layer.activation.__module__.startswith('keras'):
            return super().maybe_get_activation_config(layer, out_tensors)

        intermediate_tensor_name = f'{out_tensors[0].name}_activation'
        act_config = get_activation_quantizer(activation)
        act_config.update(
            {
                'name': f'{layer.name}_activation',
                'input_keras_tensor_names': [intermediate_tensor_name],
                'output_keras_tensor_names': [out_tensors[0].name],
            }
        )
        return act_config, intermediate_tensor_name


class QDenseHandler(QKerasLayerHandler, DenseHandler):
    handles = ('qkeras.qlayers.QDense',)
    quantizers = {'weight_quantizer': 'kernel', 'bias_quantizer': 'bias'}


class QConvHandler(QKerasLayerHandler, ConvHandler):
    handles = (
        'qkeras.qconvolutional.QConv1D',
        'qkeras.qconvolutional.QConv2D',
        'qkeras.qconvolutional.QDepthwiseConv2D',
        'qkeras.qconvolutional.QSeparableConv1D',
        'qkeras.qconvolutional.QSeparableConv2D',
    )

    def get_quantizers(self, layer, config):
        from keras.src.layers.convolutional.base_depthwise_conv import BaseDepthwiseConv
        from keras.src.layers.convolutional.base_separable_conv import BaseSeparableConv

        if isinstance(layer, BaseSeparableConv):
            return {'depthwise_quantizer': 'depthwise', 'pointwise_quantizer': 'pointwise', 'bias_quantizer': 'bias'}
        if isinstance(layer, BaseDepthwiseConv):
            return {'depthwise_quantizer': 'depthwise', 'bias_quantizer': 'bias'}
        if config.get('class_name', '').startswith('DepthwiseConv'):
            # A grouped convolution shaped like a depthwise one is converted to one
            return {'depthwise_quantizer': 'kernel', 'bias_quantizer': 'bias'}
        return {'weight_quantizer': 'kernel', 'bias_quantizer': 'bias'}

    def load_weight(self, layer, key):
        from keras.src.layers.convolutional.base_depthwise_conv import BaseDepthwiseConv

        # QDepthwiseConv2D keeps its kernel as depthwise_kernel, where Keras keeps it as kernel
        if key == 'kernel' and isinstance(layer, BaseDepthwiseConv) and not hasattr(layer, 'kernel'):
            key = 'depthwise_kernel'
        return super().load_weight(layer, key)


class QConv2DBatchnormHandler(QConvHandler):
    handles = ('qkeras.qconv2d_batchnorm.QConv2DBatchnorm',)

    def handle(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = super().handle(layer, in_tensors, out_tensors)
        config.update(batchnorm_config(layer.batchnorm, out_tensors[0].shape[1:]))
        return config


class QConvTransposeHandler(QKerasLayerHandler, ConvTransposeHandler):
    handles = (
        'qkeras.qconvolutional.QConv1DTranspose',
        'qkeras.qconvolutional.QConv2DTranspose',
    )
    quantizers = {'weight_quantizer': 'kernel', 'bias_quantizer': 'bias'}


class QBatchNormalizationHandler(QKerasLayerHandler, BatchNormalizationHandler):
    handles = ('qkeras.qnormalization.QBatchNormalization',)
    quantizers = {
        'mean_quantizer': 'mean',
        'variance_quantizer': 'variance',
        'beta_quantizer': 'beta',
        'gamma_quantizer': 'gamma',
        'inverse_quantizer': 'inverse',
    }


class QRecurrentHandler(QKerasLayerHandler, RecurentHandler):
    handles = (
        'qkeras.qrecurrent.QSimpleRNN',
        'qkeras.qrecurrent.QLSTM',
        'qkeras.qrecurrent.QGRU',
    )
    quantizers = {
        'weight_quantizer': 'kernel',
        'recurrent_weight_quantizer': 'recurrent',
        'bias_quantizer': 'bias',
        'accum_quantizer': 'state',
    }

    def activation_config(self, layer, name):
        activation = layer.get_config()[name]
        if isinstance(activation, str):
            return super().activation_config(layer, name)

        act_config = get_activation_quantizer(activation, name)
        if act_config['class_name'] == 'HardActivation':
            raise NotImplementedError(f'Layer {layer.name}: the {name} {act_config[name]} is not supported.')
        config = {name: act_config[name]}
        if name == 'activation':
            # Its quantizer sets the precision of the result
            config['activation_quantizer'] = act_config['activation_quantizer']
        return config
