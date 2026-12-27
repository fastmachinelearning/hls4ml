import numpy as np

from hls4ml.model.layers import ApplyAlpha
from hls4ml.model.optimizer import OptimizerPass


class MergeTernaryThreshold(OptimizerPass):
    """Moves the scale that extract_ternary_threshold puts before a ternary activation back into its threshold.

    Vivado, Catapult and Altera fold the scale into a BatchNormalizationQuantizedTanh layer. As a separate layer, it
    would round the threshold to the precision of the scale and could overflow the type of its output.
    """

    def match(self, node):
        if node.class_name != 'TernaryTanh' or not isinstance(node.get_input_node(), ApplyAlpha):
            return False
        alpha = node.get_input_node()
        scale = alpha.get_weights('scale').data
        bias = alpha.get_weights('bias').data
        return (
            len(alpha.get_output_nodes()) == 1
            and alpha.outputs[0] not in node.model.outputs
            and np.all(bias == 0)
            and np.all(scale == scale.flat[0])
            and scale.flat[0] > 0
        )

    def transform(self, model, node):
        alpha = node.get_input_node()
        node.set_attr('threshold', node.get_attr('threshold', 0.5) / float(alpha.get_weights('scale').data.flat[0]))
        model.remove_node(alpha)
        return True
