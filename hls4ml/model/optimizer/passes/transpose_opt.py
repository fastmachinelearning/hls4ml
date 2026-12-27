from hls4ml.model.layers import Input, Transpose
from hls4ml.model.optimizer import OptimizerPass


class RemoveNopTranspose(OptimizerPass):
    """
    Remove a transpose layer if it doesn't do anything to a 1D array. i.e, 1D input and perm = [0]
    """

    def match(self, node):
        is_match = isinstance(node, Transpose) and node.get_attr('perm') == [0]  # Useless transpose
        return is_match

    def transform(self, model, node):
        print(f'Unnecessary transpose node ({node.name}) detected, optimizing ...')
        model.remove_node(node)

        return True


class RemoveSingleChannelTranspose(OptimizerPass):
    """
    Remove a channels-first to channels-last transpose of a single-channel input when safe, as for io_parallel this
    doesn't affect the flattened array representation used.
    """

    def match(self, node):
        if node.model.config.get_config_value('IOType') != 'io_parallel':
            return False

        if not isinstance(node, Transpose) or len(node.inputs) != 1 or len(node.outputs) != 1:
            return False

        input_node = node.get_input_node()
        if not isinstance(input_node, Input):
            return False

        input_shape = node.get_input_variable().shape
        ndim = len(input_shape)
        if ndim < 2 or input_shape[0] != 1:
            return False

        perm = node.get_attr('perm')
        if perm is None or len(perm) != ndim:
            return False
        normalized_perm = [axis + ndim if axis < 0 else axis for axis in perm]
        if normalized_perm != list(range(1, ndim)) + [0]:
            return False

        if node.inputs[0] in node.model.outputs or node.outputs[0] in node.model.outputs:
            return False

        return input_node.get_output_nodes(node.inputs[0]) == [node]

    def transform(self, model, node):
        # Adjust the input shape and remove the Transpose node
        input_var = node.get_input_variable()
        input_var.shape.append(input_var.shape.pop(0))
        model.remove_node(node)

        return True
