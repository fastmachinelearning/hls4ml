import numpy as np

from hls4ml.model.layers import Dense
from hls4ml.model.optimizer import OptimizerPass


class ReplaceMultidimensionalDenseWithConv(OptimizerPass):
    """
    This matches all multidimensional Dense layers and changes them to a convolution.
    Note:  the convolution may subsequently be changed to a pointwise convolution for
    backends that implement special pointwise convolutions.
    """

    def match(self, node):
        return isinstance(node, Dense) and len(node.get_input_variable().shape) > 1

    def transform(self, model, node):
        dim = len(node.get_input_variable().shape) - 1
        input_shape = node.get_input_variable().shape

        # Read the current weights, not the *_data attributes: earlier passes may have fused a scale or bias into them
        weight = node.weights['weight'].data_unquantized
        bias = node.weights['bias'].data_unquantized
        if node.get_attr('bias_data') is None and not np.any(bias):
            bias = None

        conv_attrs = {
            'data_format': 'channels_last',
            'n_chan': input_shape[-1],
            'n_filt': node.get_attr('n_out'),
            'weight_data': np.expand_dims(weight, axis=tuple(range(dim))),
            'bias_data': bias,
        }

        if (pf := node.get_attr('parallelization_factor', None)) is not None:
            conv_attrs['parallelization_factor'] = pf

        if external_parameters := node.get_attr('external_parameters'):
            conv_attrs['external_parameters'] = external_parameters

        if dim == 1:
            conv_attrs.update(
                {
                    'in_width': input_shape[0],
                    'out_width': input_shape[0],
                    'filt_width': 1,
                    'stride_width': 1,
                    'pad_left': 0,
                    'pad_right': 0,
                }
            )
        elif dim == 2:
            conv_attrs.update(
                {
                    'in_height': input_shape[0],
                    'in_width': input_shape[1],
                    'out_height': input_shape[0],
                    'out_width': input_shape[1],
                    'filt_height': 1,
                    'filt_width': 1,
                    'stride_height': 1,
                    'stride_width': 1,
                    'pad_top': 0,
                    'pad_bottom': 0,
                    'pad_left': 0,
                    'pad_right': 0,
                }
            )
        else:
            raise Exception('Cannot replace Dense over {dim}D tensor with Conv{dim}D.'.format(dim=dim))

        class_name = 'Conv' + str(dim) + 'D'
        conv_node = model.make_node(class_name, node.name, conv_attrs, node.inputs.copy())
        model.replace_node(node, conv_node)

        return True
