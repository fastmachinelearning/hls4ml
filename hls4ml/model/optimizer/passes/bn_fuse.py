import numpy as np

from hls4ml.model.layers import BatchNormalization, Conv1D, Conv2D, Dense, DepthwiseConv1D, DepthwiseConv2D
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.types import FixedPrecisionType, IntegerPrecisionType, UnspecifiedPrecisionType, XnorPrecisionType


class FuseBatchNormalization(OptimizerPass):
    """
    OptimizerPass to merge a BatchNormalization layer with Dense or Conv layer, only if the Dense or Conv layer does not
    have the output type specified. There is a further check on the compatibility to merge: except in cases when merging a
    weight/scale of 1 or a bias of 0, this optimizer does not merge nodes when both the weight and scale or both biases
    are quantized.

    Note:  Consider restricting this to ApplyAlpha.

    Note:  This optimizer may not be safe if weights are updateable. May need to turn off. A BatchNormalization with
    external parameters is not merged, so that its parameters can be loaded at run time.
    """

    def match(self, node):
        prev_node = node.get_input_node()
        basic_match = (
            isinstance(node, BatchNormalization)
            and not node.get_attr('external_parameters')
            and isinstance(prev_node, (Dense, Conv1D, Conv2D))
            and isinstance(prev_node.get_output_variable().type.precision, UnspecifiedPrecisionType)
        )
        if basic_match:
            # don't merge if binary weights.
            # (Can technically merge if only one of weight or input is not binary, be more conservative here)
            weight_t = prev_node.get_attr('weight_t')
            if weight_t and isinstance(weight_t.precision, XnorPrecisionType):
                return False
            s0 = prev_node.weights['weight'].data_unquantized
            b0 = prev_node.weights['bias'].data_unquantized
            s1 = node.weights['scale'].data_unquantized
            b1 = node.weights['bias'].data_unquantized
            weight_quantizer = self.weight_quantizer(prev_node)
            scale_compatible = (
                (weight_quantizer is None and node.get_attr('scale_quantizer') is None)
                or ((s0 == np.ones_like(s0)).all() and weight_quantizer is None)
                or ((s1 == np.ones_like(s1)).all() and node.get_attr('scale_quantizer') is None)
            )
            bias_compatible = (
                (prev_node.get_attr('bias_quantizer') is None and node.get_attr('bias_quantizer') is None)
                or ((b0 == np.zeros_like(b0)).all() and prev_node.get_attr('bias_quantizer') is None)
                or ((b1 == np.zeros_like(b1)).all() and node.get_attr('bias_quantizer') is None)
            )
            return scale_compatible and bias_compatible

        else:
            return False

    def weight_quantizer(self, node):
        return node.get_attr('weight_quantizer') or node.get_attr('depthwise_quantizer')

    def transform(self, model, node):
        """Fuse weight and bias of Dense/Conv1D/Conv2D layer with BN values."""
        parent_node = node.get_input_node()
        parent_map = parent_node.get_output_use_map()
        if len(parent_map[parent_node.outputs[0]]) > 1:
            return False

        parent_weight = parent_node.weights['weight']
        parent_bias = parent_node.weights['bias']

        bn_scale = node.weights['scale']
        bn_bias = node.weights['bias']

        allowed_precisions = (IntegerPrecisionType, FixedPrecisionType, UnspecifiedPrecisionType)

        # only merge if the types are integer or fixed
        if (
            not isinstance(parent_weight.type.precision, allowed_precisions)
            or not isinstance(parent_bias.type.precision, allowed_precisions)
            or not isinstance(bn_scale.type.precision, allowed_precisions)
            or not isinstance(bn_bias.type.precision, allowed_precisions)
        ):
            return False

        scale, bias = bn_scale.data, bn_bias.data
        if scale.ndim > 1:
            # A constant merged on multi-dimensional data arrives broadcast to the full output shape, but the parent
            # layer holds one scale and bias per output feature. Fuse only if they repeat over the leading axes.
            n_features = parent_bias.data.size
            scale_rows, bias_rows = scale.reshape(-1, n_features), bias.reshape(-1, n_features)
            if (scale_rows != scale_rows[0]).any() or (bias_rows != bias_rows[0]).any():
                return False
            scale, bias = scale_rows[0], bias_rows[0]

        if isinstance(parent_node, (DepthwiseConv1D, DepthwiseConv2D)):
            # The last two axes of a depthwise kernel, the input channels and the depth multiplier, together hold its
            # output channels
            shape = parent_weight.data.shape
            fused_weight = (scale * parent_weight.data.reshape(*shape[:-2], -1)).reshape(shape)
        else:
            fused_weight = scale * parent_weight.data
        fused_bias = scale * parent_bias.data + bias

        w_quantizer = (
            node.get_attr('scale_quantizer')
            if node.get_attr('scale_quantizer') is not None
            else self.weight_quantizer(parent_node)
        )
        b_quantizer = (
            node.get_attr('bias_quantizer')
            if node.get_attr('bias_quantizer') is not None
            else parent_node.get_attr('bias_quantizer')
        )

        node.set_attr('weight_quantizer', w_quantizer)
        node.set_attr('bias_quantizer', b_quantizer)

        # call function so that quantizer would be called if needed
        parent_node.add_weights_variable(name='weight', var_name='w{index}', data=fused_weight, quantizer=w_quantizer)
        parent_node.add_weights_variable(name='bias', var_name='b{index}', data=fused_bias, quantizer=b_quantizer)

        model.remove_node(node)

        return True
