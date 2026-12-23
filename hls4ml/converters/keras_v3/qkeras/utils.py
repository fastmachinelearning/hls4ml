from typing import Any

from hls4ml.model.quantizers import QKerasBinaryQuantizer, QKerasPO2Quantizer, QKerasQuantizer
from hls4ml.model.types import FixedPrecisionType

supported_activations = [
    'quantized_relu',
    'quantized_tanh',
    'binary_tanh',
    'ternary_tanh',
    'quantized_sigmoid',
    'quantized_bits',
    'binary',
    'ternary',
]


def get_quantizer_from_config(layer_config: dict[str, Any], class_name: str, quantizer_var: str):
    """The quantizer ``{quantizer_var}_quantizer`` of a QKeras layer, from the configuration of the layer."""
    quantizer_config = layer_config.get(f'{quantizer_var}_quantizer', None)
    if quantizer_config is None:
        return None  # No quantizer specified in the layer
    if class_name == 'QBatchNormalization':
        return QKerasQuantizer(quantizer_config)
    elif 'binary' in quantizer_config['class_name']:
        return QKerasBinaryQuantizer(quantizer_config, xnor=(quantizer_var == 'kernel'))
    elif quantizer_config['class_name'] == 'quantized_po2':
        return QKerasPO2Quantizer(quantizer_config)
    else:
        return QKerasQuantizer(quantizer_config)


def get_activation_quantizer(activation, activation_name: str = 'activation') -> dict[str, Any]:
    """The attributes of the layer that applies a QKeras activation quantizer.

    Args:
        activation: The quantizer, or its configuration, as the ``activation_name`` entry of the layer configuration.
        activation_name: The name of the activation in the layer, such as ``activation`` or ``recurrent_activation``.
    """
    from qkeras.quantizers import get_quantizer

    quantizer_obj = get_quantizer(activation)
    activation_config = {}
    # some activations are classes
    if hasattr(quantizer_obj, 'get_config'):
        activation_config['class_name'] = quantizer_obj.__class__.__name__
        if activation_config['class_name'] == 'ternary' or activation_config['class_name'] == 'binary':
            activation_config['class_name'] += '_tanh'
        activation_config['config'] = quantizer_obj.get_config()
    # some activation quantizers are just functions with no config
    else:
        activation_config['config'] = {}
        if 'binary' in quantizer_obj.__name__:
            activation_config['class_name'] = 'binary_tanh'
            activation_config['config']['bits'] = 1
            activation_config['config']['integer'] = 1
        elif 'ternary' in quantizer_obj.__name__:
            activation_config['class_name'] = 'ternary_tanh'
            activation_config['config']['bits'] = 2
            activation_config['config']['integer'] = 2
        else:
            activation_config['class_name'] = 'unknown'

    if activation_config['class_name'] not in supported_activations:
        raise Exception('Unsupported QKeras activation: {}'.format(activation_config['class_name']))

    if activation_config['class_name'] == 'quantized_bits':
        activation_config['class_name'] = 'linear'

    layer = {}
    if activation_config['class_name'] == 'ternary_tanh':
        layer['class_name'] = 'TernaryTanh'
        layer['threshold'] = activation_config.get('config', {}).get('threshold', 0.33)
        if layer['threshold'] is None:
            layer['threshold'] = 0.33  # the default ternary tanh threshold for QKeras
        layer[activation_name] = 'ternary_tanh'
    elif (
        activation_config['class_name'] == 'quantized_sigmoid'
        and not activation_config['config'].get('use_real_sigmoid', False)
    ) or (
        activation_config['class_name'] == 'quantized_tanh' and not activation_config['config'].get('use_real_tanh', False)
    ):
        layer['class_name'] = 'HardActivation'
        layer['slope'] = 0.5  # the default values in QKeras
        layer['shift'] = 0.5
        layer['slope_prec'] = FixedPrecisionType(width=2, integer=0, signed=False)
        layer['shift_prec'] = FixedPrecisionType(width=2, integer=0, signed=False)
        layer[activation_name] = activation_config['class_name'].replace('quantized_', 'hard_')
    elif activation_config['class_name'] == 'quantized_relu' and activation_config['config']['negative_slope'] != 0:
        layer['class_name'] = 'LeakyReLU'
        layer[activation_name] = activation_config['class_name'].replace('quantized_', 'leaky_')
        layer['activ_param'] = activation_config['config']['negative_slope']
    else:
        layer['class_name'] = 'Activation'
        layer[activation_name] = activation_config['class_name'].replace('quantized_', '')

    layer[f'{activation_name}_quantizer'] = activation_config
    layer['trusted'] = True

    return layer
