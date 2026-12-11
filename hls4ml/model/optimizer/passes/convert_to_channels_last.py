# Conversion of model from channels_first to channels_last data format
# Based on https://github.com/fastmachinelearning/qonnx/blob/
# 12c96a3ded06beacab08e0f554e4ed014476c0aa/src/qonnx/transformation/channels_last.py

import numpy as np

from hls4ml.model.layers import (
    GRU,
    LSTM,
    Concatenate,
    Conv1D,
    Conv1DTranspose,
    Conv2D,
    Conv2DTranspose,
    Dense,
    Input,
    LayerNormalization,
    Reshape,
    Softmax,
    Transpose,
)
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.optimizer.passes.hgq_proxy_model import FixedPointQuantizer
from hls4ml.model.types import WeightVariable


class ChannelsLastConverter(OptimizerPass):
    """Converts a model from channels_first to channels_last data format by transposing the weights of relevant layers
    and adding a transpose layer for the inputs and outputs, if necessary"""

    def match(self, node):
        # If this parameter has not been set, this model does not need to be converted
        model_config = node.model.config.config['HLSConfig']['Model']
        do_convert = model_config.get('ChannelsLastConversion', 'off')
        if do_convert == 'off' or model_config.get('LayoutInference', False):
            return False
        if not hasattr(node, 'channels_last_converted'):
            return True

    def transform(self, model, node):
        if isinstance(node, Transpose):
            raise NotImplementedError(
                f'Layer {node.name}: permute/transpose is only supported with layout inference, '
                "or with ChannelsLastConversion set to 'off'."
            )

        outshape = node.get_output_variable().shape

        if isinstance(node, Input):
            # if inputs are not yet transposed into channels_last, add transpose layer
            if model.config.config['HLSConfig']['Model']['ChannelsLastConversion'] == 'full' and len(outshape) > 1:
                # Add transpose for input layer
                input = node.name
                if len(outshape) == 2:
                    attributes = {'perm': [1, 0]}
                else:
                    attributes = {'perm': [1, 2, 0]}

                transpose_node = model.make_node(
                    'Transpose', f'transpose_input_for_{node.get_attr("name")}', attributes, [input]
                )
                transpose_node.set_attr('name', f'transpose_input_for_{node.get_attr("name")}')
                transpose_node.channels_last_converted = True

                model.insert_node(transpose_node)
            elif model.config.config['HLSConfig']['Model']['ChannelsLastConversion'] == 'internal' and len(outshape) > 1:
                input_shape = node.get_output_variable().shape
                input_shape.append(input_shape.pop(0))
                node.get_output_variable().shape = input_shape
        elif isinstance(node, LayerNormalization):
            # LayerNorm only works on the last dimension in PyTorch
            perm = [1, 0]
            pre_transpose = model.make_node(
                'Transpose', f'pre_transpose_for_{node.get_attr("name")}', {'perm': perm}, [node.get_input_node().name]
            )
            pre_transpose.channels_last_converted = True
            model.insert_node(pre_transpose)

            # If not the output layer, transpose again
            if node.get_attr('name') not in model.outputs or model.config.config['HLSConfig']['Model']['TransposeOutputs']:
                post_transpose = model.make_node(
                    'Transpose', f'post_transpose_for_{node.get_attr("name")}', {'perm': perm}, [node.name]
                )
                post_transpose.channels_last_converted = True
                model.insert_node(post_transpose)
        elif isinstance(node, LSTM) or isinstance(node, GRU):
            pass
        else:
            if isinstance(node, FixedPointQuantizer):
                transpose_map = {3: (0, 2, 1), 4: (0, 2, 3, 1), 5: (0, 2, 3, 4, 1)}
                node.mask_kbi = tuple(
                    np.transpose(t, transpose_map[t.ndim]) if t.ndim in transpose_map else t for t in node.mask_kbi
                )
            elif not isinstance(node, (Dense, Conv1D, Conv2D, Conv1DTranspose, Conv2DTranspose)):
                # The parser already stores Dense and convolution weights in hls4ml order
                tensors = ['weight', 'depthwise', 'pointwise', 'zero_bias', 'scale', 'recurrent_weight']
                for tensor in tensors:
                    try:
                        t_shape = node.get_weights(tensor).shape
                        if len(t_shape) == 2:
                            weights_channels_last = node.get_weights(tensor).data.transpose()
                            node.get_weights(tensor).data = weights_channels_last
                        elif len(t_shape) == 3:
                            weights_channels_last = node.get_weights(tensor).data.transpose([2, 1, 0])
                            node.get_weights(tensor).data = weights_channels_last
                        elif len(t_shape) == 4:
                            weights_channels_last = node.get_weights(tensor).data.transpose([2, 3, 1, 0])
                            node.get_weights(tensor).data = weights_channels_last
                    except KeyError:
                        pass
            try:
                node.set_attr('data_format', 'channels_last')
            except AttributeError:
                pass

            # Adjust axis of operation
            if isinstance(node, Concatenate):
                old_axis = node.get_attr('axis')
                if len(outshape) == 2:
                    if old_axis == -1 or old_axis == 2:
                        node.set_attr('axis', 1)
                    else:
                        node.set_attr('axis', 2)
                elif len(outshape) == 3:
                    if old_axis == 3 or old_axis == -1:
                        node.set_attr('axis', 1)
                    elif old_axis == 2 or old_axis == -2:
                        node.set_attr('axis', 2)  # Not required, but left for clarity
                    else:
                        node.set_attr('axis', 3)
            elif isinstance(node, Softmax) and len(outshape) in (2, 3):
                # Move the axis from channels_first to channels_last; 'axis' counts the batch dimension
                axis = node.get_attr('axis', -1)
                ax = axis - 1 if axis > 0 else len(outshape) + axis
                new_axis = len(outshape) - 1 if ax == 0 else ax - 1
                if node.get_attr('flatten_softmax_suffix', False):
                    # If channels are outside the normalized suffix, they become its innermost stride.
                    node.set_attr('n_outer', int(np.prod(outshape[1:ax])))
                    node.set_attr('n_inner', outshape[0] if ax > 0 else 1)
                else:
                    shape = outshape[1:] + outshape[:1]
                    node.set_attr('n_outer', int(np.prod(shape[:new_axis])))
                    node.set_attr('n_inner', int(np.prod(shape[new_axis + 1 :])))
                node.set_attr('axis', -1 if new_axis == len(outshape) - 1 else new_axis + 1)

            # Adjust output shape
            if len(outshape) == 2:
                shape = [outshape[1], outshape[0]]
                node.add_output_variable(shape)
            elif len(outshape) == 3:
                shape = [outshape[1], outshape[2], outshape[0]]
                node.add_output_variable(shape)

            # Have to transpose back before flattening to get correct order of elements in the flattened tensor
            if (
                isinstance(node, Reshape)
                and len(node.attributes['target_shape']) == 1
                and not model.config.config['HLSConfig']['Model']['ChannelsLastConversion'] == 'off'
            ):
                previous_node = node.get_input_node(node.inputs[0])
                input = previous_node.name
                outshape = previous_node.get_output_variable().shape

                if len(outshape) == 2:
                    attributes = {'perm': [1, 0]}
                else:
                    attributes = {'perm': [2, 0, 1]}

                transpose_node = model.make_node(
                    'Transpose', f'transpose_input_for_{node.get_attr("name")}', attributes, [input]
                )
                transpose_node.channels_last_converted = True

                model.insert_node(transpose_node)

            # Add transpose for output layer
            elif (
                node.get_attr('name') in model.outputs
                and len(outshape) > 1
                and model.config.config['HLSConfig']['Model']['TransposeOutputs']
            ):
                input = node.name
                outshape = node.get_output_variable().shape

                if len(outshape) == 2:
                    attributes = {'perm': [1, 0]}
                else:
                    attributes = {'perm': [2, 0, 1]}

                transpose_node = model.make_node(
                    'Transpose', f'transpose_ouput_for_{node.get_attr("name")}', attributes, [input]
                )
                transpose_node.channels_last_converted = True

                model.insert_node(transpose_node)

        node.channels_last_converted = True
        return True


class RemoveTransposeBeforeFlatten(OptimizerPass):
    """After the channels last conversion, model may have a sequence: Transpose -> Flatten -> Dense.
    In this case we can remove the expensive transpose and instead transpose the weights of the Dense layer."""

    def match(self, node):
        if node.model.config.get_config_value('IOType') != 'io_parallel':
            return False

        if hasattr(node, '_channels_last_keep_transpose') and node._channels_last_keep_transpose:
            return False

        if isinstance(node, Reshape):
            input_node = node.get_input_node()
            output_nodes = node.get_output_nodes()
            if (
                len(node.get_attr('target_shape')) == 1
                and isinstance(input_node, Transpose)
                and len(input_node.get_output_nodes()) == 1
                and input_node.outputs[0] not in node.model.outputs
                and len(output_nodes) == 1
                and isinstance(output_nodes[0], Dense)
            ):
                return True

        return False

    def transform(self, model, node):
        transpose_node = node.get_input_node()
        dense_node = node.get_output_nodes()[0]
        input_shape = transpose_node.get_output_variable().shape

        if len(input_shape) not in (2, 3):  # In this case we bail
            node._channels_last_keep_transpose = True
            return False
        # Weight rows follow the transposed order; reorder them to follow the order before the Transpose
        tran_axis = [int(i) for i in np.argsort(transpose_node.get_attr('perm'))] + [len(input_shape)]

        weight_var = dense_node.get_weights('weight')
        # Transpose the weights to achieve the same computation with transposed input
        weight_data_t = weight_var.data.reshape(*input_shape, -1).transpose(*tran_axis)
        weight_data_t = weight_data_t.reshape(-1, weight_data_t.shape[-1])
        new_weight_var = WeightVariable(
            var_name=weight_var.name,
            type_name=weight_var.type.name,
            precision=weight_var.type.precision,
            quantizer=weight_var.quantizer,
            data=weight_data_t,
            index=dense_node.index,
        )

        # Update the weight variable of the node
        dense_node.set_attr('weight', new_weight_var)

        # Get rid of the Transpose node
        model.remove_node(transpose_node)

        return True
