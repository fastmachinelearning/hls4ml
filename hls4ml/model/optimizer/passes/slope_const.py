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
        model.remove_node(node.get_input_node(node.inputs[1]))
        node.inputs.pop(1)

        return True
