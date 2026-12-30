from hls4ml.model.layers import Constant, PReLU
from hls4ml.model.optimizer import OptimizerPass


class SlopeConstant(OptimizerPass):
    """
    ONNX has the PRelu slope come as an input, not a parameter. This removes the Constant node from the input.
    The slope was already used; this is just a cleanup optimization.
    """

    def match(self, node):
        return isinstance(node, PReLU) and len(node.inputs) > 1 and isinstance(node.get_input_node(node.inputs[1]), Constant)

    def transform(self, model, node):
        const_node = node.get_input_node(node.inputs[1])
        slope = node.inputs.pop(1)
        if not any(slope in other.inputs for other in model.get_layers()):
            model.remove_node(const_node)

        return True
