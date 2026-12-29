import numpy as np

from hls4ml.converters.onnx_to_hls import get_constant_value, get_onnx_attribute, onnx_handler


@onnx_handler('MatMul')
def parse_matmul_layer(node, input_names, input_shapes, graph):
    layer = {}

    layer['class_name'] = 'MatMul'
    layer['name'] = node.name
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    return layer


# TODO: repair HardSigmoid support
# https://github.com/fastmachinelearning/hls4ml/issues/409
activation_layers = [
    'Relu',
    'Tanh',
    'Sigmoid',
    'LeakyRelu',
    'ThresholdedRelu',
    'Elu',
    'Selu',
    'PRelu',
    'Softmax',
    'Softsign',
    'Softplus',
]

# ONNX default of the `alpha` attribute for each activation that has one
_onnx_alpha_defaults = {'LeakyReLU': 0.01, 'ELU': 1.0, 'ThresholdedReLU': 1.0}

activation_map = {
    'Relu': 'ReLU',
    'Tanh': 'Activation',
    'Sigmoid': 'Activation',
    'LeakyRelu': 'LeakyReLU',
    'ThresholdedRelu': 'ThresholdedReLU',
    'HardSigmoid': 'Activation',
    'Elu': 'ELU',
    'Selu': 'Activation',
    'PRelu': 'PReLU',
    'Softmax': 'Softmax',
    'Softsign': 'Activation',
    'Softplus': 'Activation',
}
# ---------


def _softmax_slicing(node, shape, opset):
    """Work out which values a Softmax node normalizes together.

    The meaning of the ``axis`` attribute changed in opset 13. Before it, the default is 1 and the input is
    coerced to 2D at ``axis``, so everything from ``axis`` onwards is normalized as one block. From opset 13 on,
    the default is -1 and only ``axis`` is normalized.

    Arguments:
        node:  the onnx Softmax node
        shape (list):  the input shape, including the batch dimension
        opset (int):  the version of the default operator set, or None if unknown

    Returns:
        tuple: ``axis``, ``n_outer`` and ``n_inner`` of the layer. The normalized slice has
        ``prod(shape[1:]) // n_outer // n_inner`` values.
    """
    rank = len(shape)
    legacy = opset is not None and opset < 13

    axis = get_onnx_attribute(node, 'axis', 1 if legacy else -1)
    ax = axis + rank if axis < 0 else axis
    if not 0 <= ax < rank:
        raise RuntimeError(f'Softmax node {node.name}: axis {axis} is out of range for an input of rank {rank}')
    if ax == 0 and rank > 1:
        raise RuntimeError(f'Softmax node {node.name} normalizes over the batch dimension, which is not supported')
    if legacy:
        # Leading singleton dimensions do not change the normalization group.
        while ax < rank - 1 and shape[ax] == 1:
            ax += 1

    n_outer = int(np.prod(shape[1:ax]))
    n_inner = 1 if legacy else int(np.prod(shape[ax + 1 :]))
    # -1 is better supported than an explicit index, so use it when it is the same
    return (-1 if ax == rank - 1 else ax), n_outer, n_inner


@onnx_handler(*activation_layers)
def parse_activation_layer(node, input_names, input_shapes, graph, opset=None):
    layer = {}

    layer['name'] = node.name
    layer['class_name'] = activation_map[node.op_type]
    layer['activation'] = node.op_type.lower()
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    if layer['class_name'] != 'Activation':
        if layer['class_name'] == 'Softmax':
            layer['activation'] = 'softmax'
            layer['axis'], layer['n_outer'], layer['n_inner'] = _softmax_slicing(node, input_shapes[0], opset)
            if opset is not None and opset < 13 and layer['axis'] != -1:
                layer['flatten_softmax_suffix'] = True

        elif layer['class_name'] in ['ELU', 'LeakyReLU', 'ThresholdedReLU']:
            layer['activation'] = layer['class_name']
            layer['activ_param'] = get_onnx_attribute(node, 'alpha', _onnx_alpha_defaults[layer['class_name']])

        elif layer['class_name'] == 'PReLU':
            # The kernel reads one slope per element, so expand it to the shape of the input without the batch axis
            if not any(x.name == node.input[1] for x in graph.initializer):
                raise NotImplementedError(f'PRelu node {node.name}: only constant slopes are supported')
            slope = get_constant_value(graph, node.input[1])
            layer['param_data'] = np.broadcast_to(slope, [1, *input_shapes[0][1:]])[0].copy()

        else:
            layer['activation'] = layer['class_name']
            layer['class_name'] = 'Activation'

    return layer


@onnx_handler('BatchNormalization')
def parse_batchnorm_layer(node, input_names, input_shapes, graph):
    layer = {}

    layer['class_name'] = 'BatchNormOnnx'
    layer['name'] = node.name
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    # Other attributes
    layer['epsilon'] = get_onnx_attribute(node, 'epsilon', 1e-05)
    # layer['momentum'] = get_onnx_attribute(node, 'momentum', 0.9)  # not used

    layer['n_in'] = layer['n_out'] = np.prod(input_shapes[0][1:])

    if len(input_shapes[0]) == 2:
        layer['n_filt'] = -1
    elif len(input_shapes[0]) > 2:
        if node.domain != 'qonnx.custom_op.channels_last':
            raise RuntimeError('Please convert the model to channels-last format with qonnx-to-channels-last')
        layer['data_format'] = 'channels_last'  # QONNX needs to be channels-last.
        layer['n_filt'] = input_shapes[0][-1]
    else:
        raise RuntimeError(f'Unexpected input shape: {input_shapes[0]}')

    return layer


@onnx_handler('Quant', 'IntQuant')
def parse_quant_layer(node, input_names, input_shapes, graph):
    layer = {}

    layer['class_name'] = 'Quant'
    layer['name'] = node.name
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)

    # Other attributes
    layer['narrow'] = bool(get_onnx_attribute(node, 'narrow'))
    layer['rounding_mode'] = get_onnx_attribute(node, 'rounding_mode')
    layer['signed'] = bool(get_onnx_attribute(node, 'signed'))

    return layer


@onnx_handler('BipolarQuant')
def parse_bipolar_quant_layer(node, input_names, input_shapes, graph):
    layer = {}

    layer['class_name'] = 'BipolarQuant'
    layer['name'] = node.name
    layer['inputs'] = input_names
    layer['outputs'] = list(node.output)
    return layer
