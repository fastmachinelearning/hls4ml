from hls4ml.model.layers import Activation, BatchNormalization, Conv1D, Conv1DTranspose, Conv2D, Conv2DTranspose, Dense
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.types import UnspecifiedPrecisionType


def joins_model_boundaries(node):
    """Whether removing the single-input, single-output ``node`` would join a model input or output to another
    model output, which ``ModelGraph.remove_node`` cannot do."""
    model = node.model
    return node.outputs[0] in model.outputs and (node.inputs[0] in model.inputs or node.inputs[0] in model.outputs)


class EliminateLinearActivation(OptimizerPass):
    def match(self, node):
        if not isinstance(node, Activation) or node.get_attr('activation') != 'linear':
            return False
        cast = node.get_input_variable().type.precision != node.get_output_variable().type.precision
        return not cast and not joins_model_boundaries(node)

    def transform(self, model, node):
        model.remove_node(node)
        return True


_safe_parents = (Dense, Conv1D, Conv2D, Conv1DTranspose, Conv2DTranspose, BatchNormalization, Activation)


class MergeLinearActivation(OptimizerPass):
    """
    For many objects it's safe to change the output precision independently of the calculation.
    """

    def match(self, node):
        """
        Only match if the parent is safe and the precision is not explicitly set.
        """
        if isinstance(node, Activation) and node.get_attr('activation') == 'linear':
            parent = node.get_input_node(node.inputs[0])
            safe_parent = isinstance(parent, _safe_parents)
            return (
                safe_parent
                and isinstance(parent.get_output_variable().type.precision, UnspecifiedPrecisionType)
                and not joins_model_boundaries(node)
            )
        else:
            return False

    def transform(self, model, node):
        prev_node = node.get_input_node(node.inputs[0])
        quantizer = node.get_attr('quantizer')
        # if the activation has a quantizer (usually from a QONNX Quant node), set the previous node's output precision
        if quantizer is not None:
            prev_node.set_attr('quantizer', quantizer)
            prev_node.get_output_variable().type.precision = quantizer.hls_type
        model.remove_node(node)
        return True
