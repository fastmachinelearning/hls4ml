import inspect
import typing
from collections.abc import Sequence
from math import log10, prod
from typing import Any

import numpy as np

from hls4ml.model.quantizers import BinaryQuantizer, TernaryQuantizer

from ._base import KerasV3LayerHandler

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class DenseHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.core.dense.Dense',)

    def handle(
        self,
        layer: 'keras.layers.Dense',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        kernel = self.load_weight(layer, 'kernel')
        bias = self.load_weight(layer, 'bias') if layer.use_bias else None
        n_in, n_out = kernel.shape  # type: ignore

        config = {
            'data_format': 'channels_last',
            'weight_data': kernel,
            'bias_data': bias,
            'n_out': n_out,
            'n_in': n_in,
        }
        return config


class BinaryDenseHandler(DenseHandler):
    """Dense layers of a class named BinaryDense or TernaryDense, whose weights are binary or ternary."""

    handles = ('BinaryDense', 'TernaryDense')

    def handle(
        self,
        layer: 'keras.layers.Dense',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = super().handle(layer, in_tensors, out_tensors)
        if layer.__class__.__name__ == 'BinaryDense':
            config['weight_quantizer'] = BinaryQuantizer(bits=2)
            config['bias_quantizer'] = BinaryQuantizer(bits=2)
        else:
            config['weight_quantizer'] = TernaryQuantizer()
            config['bias_quantizer'] = TernaryQuantizer()
        return config


class InputHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.core.input_layer.InputLayer',)

    def handle(
        self,
        layer: 'keras.layers.InputLayer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = {'input_shape': list(layer._batch_shape[1:])}
        return config


class ActivationHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.activations.activation.Activation',)

    def handle(
        self,
        layer: 'keras.layers.Activation',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        import keras

        config = {}
        config.update(self.default_config)

        activation = getattr(layer, 'activation', keras.activations.linear)
        match activation:
            case keras.activations.softmax:
                class_name = 'Softmax'
                ax = len(in_tensors[0].shape) - 1
                n_outer: int = prod(in_tensors[0].shape[1:ax])  # type: ignore
                n_inner: int = prod(in_tensors[0].shape[ax + 1 :])  # type: ignore
                config['axis'] = -1
                config['activation'] = 'softmax'
                config['n_outer'] = n_outer
                config['n_inner'] = n_inner
            case keras.activations.hard_sigmoid:
                class_name = 'HardActivation'
                config['slope'] = 1 / 6  # It was 0.2 in Keras 2
            case keras.activations.leaky_relu:
                class_name = 'LeakyReLU'
                signature = inspect.signature(keras.activations.leaky_relu)
                config['activ_param'] = signature.parameters['negative_slope'].default
            case keras.activations.elu:
                class_name = 'ELU'
                signature = inspect.signature(keras.activations.elu)
                config['activ_param'] = signature.parameters['alpha'].default
            case _:
                class_name = 'Activation'

        config['activation'] = activation.__name__
        config['class_name'] = class_name
        config['n_in'] = prod(in_tensors[0].shape[1:])  # type: ignore
        return (config,)


class ReLUHandler(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.activations.leaky_relu.LeakyReLU',
        'keras.src.layers.activations.prelu.PReLU',
        'keras.src.layers.activations.relu.ReLU',
    )

    def handle(
        self,
        layer: 'keras.layers.ReLU|keras.layers.PReLU|keras.layers.LeakyReLU',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = {}
        config.update(self.default_config)

        if layer.__class__.__name__ == 'PReLU':
            config['class_name'] = 'PReLU'
            alpha, shape = np.array(layer.alpha), in_tensors[0].shape[1:]
            # expand shared_axes, a dynamic dimension is rejected later by the Input layer
            config['param_data'] = alpha if None in shape else np.broadcast_to(alpha, shape).copy()
            config['activation'] = 'prelu'

        if layer.__class__.__name__ in ('ReLU', 'LeakyReLU'):
            max_value = getattr(layer, 'max_value', None)
            if max_value is not None and float(max_value) == float('inf'):
                max_value = None
            negative_slope = float(layer.negative_slope)
            threshold = float(layer.threshold) if hasattr(layer, 'threshold') else 0.0

            if max_value is not None and (negative_slope != 0.0 or threshold != 0.0):
                raise NotImplementedError(
                    f'Layer {layer.name}: ReLU with max_value combined with threshold or negative_slope is not supported.'
                )
            if threshold != 0.0 and negative_slope != 0.0:
                raise NotImplementedError(f'Layer {layer.name}: ReLU must have threshold=0 or negative_slope=0.')

            if max_value is not None:
                config['class_name'] = 'ClippedReLU'
                config['activ_param'] = float(max_value)
                config['activation'] = 'clippedrelu'
            elif negative_slope != 0.0:
                config['class_name'] = 'LeakyReLU'
                config['activ_param'] = negative_slope
                config['activation'] = 'leakyrelu'
            elif threshold != 0.0:
                config['class_name'] = 'ThresholdedReLU'
                config['activ_param'] = threshold
                config['activation'] = 'thresholdedrelu'
            else:
                config['class_name'] = 'Activation'
                config['activation'] = 'relu'

        return (config,)


class SoftmaxHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.activations.softmax.Softmax',)

    def handle(
        self,
        layer: 'keras.layers.Softmax',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        ax = layer.axis
        ax = ax if ax >= 0 else len(in_tensors[0].shape) + ax
        # io_stream asserts axis=-1, convert to -1 when it is
        n_outer: int = prod(in_tensors[0].shape[1:ax])  # type: ignore
        n_inner: int = prod(in_tensors[0].shape[ax + 1 :])  # type: ignore
        ax = -1 if ax == len(in_tensors[0].shape) - 1 else ax
        config = {}
        config.update(self.default_config)
        if len(in_tensors) == 2:
            raise NotImplementedError('Masked softmax not supported yet')
            config['class_name'] = 'MaskedSoftmax'
        elif len(in_tensors) == 1:
            config['class_name'] = 'Softmax'
        else:
            raise ValueError(f'Too many inputs for softmax layer {layer.name}: expected 1 or 2, got {len(in_tensors)}')
        config['axis'] = layer.axis
        config['activation'] = 'softmax'
        config['n_outer'] = n_outer
        config['n_inner'] = n_inner

        return (config,)


class EluHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.activations.elu.ELU',)

    def handle(
        self,
        layer: 'keras.layers.ELU',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = {}
        config.update(self.default_config)

        config['class_name'] = 'ELU'
        config['activ_param'] = float(layer.alpha)
        config['activation'] = 'elu'
        config['n_in'] = prod(in_tensors[0].shape[1:])  # type: ignore

        return (config,)


class ReshapeHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.reshaping.reshape.Reshape', 'keras.src.layers.reshaping.flatten.Flatten')

    def handle(
        self,
        layer: 'keras.layers.Reshape',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        return {
            'class_name': 'Reshape',
            'target_shape': list(out_tensors[0].shape[1:]),
        }


class PermuteHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.reshaping.permute.Permute',)

    def handle(
        self,
        layer: 'keras.layers.Permute',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = {'class_name': 'Transpose', 'perm': [dim - 1 for dim in layer.dims]}  # rm batch dim
        return config


class NoOp(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.preprocessing.image_preprocessing.random_brightness.RandomBrightness',
        'keras.src.layers.preprocessing.image_preprocessing.random_color_degeneration.RandomColorDegeneration',
        'keras.src.layers.preprocessing.image_preprocessing.random_color_jitter.RandomColorJitter',
        'keras.src.layers.preprocessing.image_preprocessing.random_contrast.RandomContrast',
        'keras.src.layers.preprocessing.image_preprocessing.random_crop.RandomCrop',
        'keras.src.layers.preprocessing.image_preprocessing.random_elastic_transform.RandomElasticTransform',
        'keras.src.layers.preprocessing.image_preprocessing.random_erasing.RandomErasing',
        'keras.src.layers.preprocessing.image_preprocessing.random_flip.RandomFlip',
        'keras.src.layers.preprocessing.image_preprocessing.random_gaussian_blur.RandomGaussianBlur',
        'keras.src.layers.preprocessing.image_preprocessing.random_grayscale.RandomGrayscale',
        'keras.src.layers.preprocessing.image_preprocessing.random_hue.RandomHue',
        'keras.src.layers.preprocessing.image_preprocessing.random_invert.RandomInvert',
        'keras.src.layers.preprocessing.image_preprocessing.random_perspective.RandomPerspective',
        'keras.src.layers.preprocessing.image_preprocessing.random_posterization.RandomPosterization',
        'keras.src.layers.preprocessing.image_preprocessing.random_rotation.RandomRotation',
        'keras.src.layers.preprocessing.image_preprocessing.random_saturation.RandomSaturation',
        'keras.src.layers.preprocessing.image_preprocessing.random_sharpness.RandomSharpness',
        'keras.src.layers.preprocessing.image_preprocessing.random_shear.RandomShear',
        'keras.src.layers.preprocessing.image_preprocessing.random_translation.RandomTranslation',
        'keras.src.layers.preprocessing.image_preprocessing.random_zoom.RandomZoom',
        'keras.src.layers.regularization.alpha_dropout.AlphaDropout',
        'keras.src.layers.regularization.dropout.Dropout',
        'keras.src.layers.regularization.gaussian_dropout.GaussianDropout',
        'keras.src.layers.regularization.spatial_dropout.SpatialDropout1D',
        'keras.src.layers.regularization.spatial_dropout.SpatialDropout2D',
        'keras.src.layers.regularization.spatial_dropout.SpatialDropout3D',
    )

    def handle(
        self,
        layer: 'keras.layers.Activation',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        if in_tensors[0].shape[1:] != out_tensors[0].shape[1:]:
            # e.g. RandomCrop still crops at inference time; a shape-changing layer cannot be a no-op
            raise NotImplementedError(
                f'Layer {layer.name} ({layer.__class__.__name__}) changes the tensor shape at inference '
                f'({in_tensors[0].shape[1:]} -> {out_tensors[0].shape[1:]}) and cannot be skipped.'
            )
        config = {
            'activation': 'linear',
            'class_name': 'Activation',
            'n_in': prod(in_tensors[0].shape[1:]),  # type: ignore
        }
        return config


def batchnorm_config(layer: 'keras.layers.BatchNormalization', in_shape: Sequence[int]) -> dict[str, Any]:
    """The attributes of a batch normalization of an input of shape ``in_shape``, without the batch dimension."""
    import keras

    if layer.axis not in (-1, len(in_shape)):
        raise NotImplementedError(
            f'Layer {layer.name}: normalization along axis {layer.axis} is not supported; only the last (channel) '
            'dimension is.'
        )

    return {
        'n_in': prod(in_shape),
        'n_out': prod(in_shape),
        'n_filt': -1 if len(in_shape) == 1 else in_shape[-1],
        'epsilon': layer.epsilon,
        'use_gamma': layer.scale,
        'gamma_data': keras.ops.convert_to_numpy(layer.gamma) if layer.scale else 1,
        'use_beta': layer.center,
        'beta_data': keras.ops.convert_to_numpy(layer.beta) if layer.center else 0,
        'mean_data': keras.ops.convert_to_numpy(layer.moving_mean),
        'variance_data': keras.ops.convert_to_numpy(layer.moving_variance),
    }


class BatchNormalizationHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.normalization.batch_normalization.BatchNormalization',)

    def handle(
        self,
        layer: 'keras.layers.BatchNormalization',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        return batchnorm_config(layer, in_tensors[0].shape[1:])


class LayerNormalizationHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.normalization.layer_normalization.LayerNormalization',)

    def handle(
        self,
        layer: 'keras.layers.LayerNormalization',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        in_shape = in_tensors[0].shape[1:]
        if len(in_shape) != 2:
            raise Exception(
                'input size is not currently supported by hls4ml; '
                'only three-dimensional input (including batch dimension) is supported'
            )
        axes = layer.axis if isinstance(layer.axis, (list, tuple)) else [layer.axis]
        if [axis % 3 for axis in axes] != [2]:
            raise Exception('assigning the axis is not currently supported by hls4ml; only axis 2 is supported')
        if layer.epsilon <= 0:
            raise Exception('epsilon must be positive')
        epsilon_power_of_10 = -round(log10(layer.epsilon))
        if epsilon_power_of_10 <= 0:
            raise Exception('epsilon must be less than 1e-1')

        n_norm = in_shape[-1]
        return {
            'n_in': prod(in_shape),
            'n_out': prod(in_shape),
            'seq_len': in_shape[0],
            'axis': 2,
            'gamma_data': self.load_weight(layer, 'gamma') if layer.scale else np.ones(n_norm),
            'beta_data': self.load_weight(layer, 'beta') if layer.center else np.zeros(n_norm),
            'epsilon_power_of_10': epsilon_power_of_10,
        }


class EmbeddingHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.core.embedding.Embedding',)

    def handle(
        self,
        layer: 'keras.layers.Embedding',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        if layer.mask_zero:
            raise NotImplementedError(f'Layer {layer.name}: mask_zero=True is not supported.')

        return {
            'n_in': in_tensors[0].shape[1],
            'vocab_size': layer.input_dim,
            'n_out': layer.output_dim,
            'embeddings_data': self.load_weight(layer, 'embeddings'),
        }


class ThresholdedReLUHandler(KerasV3LayerHandler):
    handles = ('keras.src.legacy.layers.ThresholdedReLU',)

    def handle(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        return {'activation': 'thresholdedrelu', 'activ_param': float(layer.theta)}
