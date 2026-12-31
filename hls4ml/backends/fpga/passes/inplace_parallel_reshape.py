from hls4ml.model.layers import Activation, Reshape
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.optimizer.passes.linear import joins_model_boundaries
from hls4ml.model.types import InplaceTensorVariable


class InplaceParallelReshape(OptimizerPass):
    """
    Replaces the output variable of Reshape layer with an inplace variable when using io_parallel.

    This is done because in io_parallel tensors are stored as flat arrays, requiring no reshaping.
    """

    def match(self, node):
        if not isinstance(node, Reshape):
            return False
        return node.model.config.get_config_value('IOType') == 'io_parallel'

    def transform(self, model, node):
        outvar = node.get_output_variable()
        invar = node.get_input_variable()
        newoutvar = InplaceTensorVariable(outvar, invar)
        node.set_attr(node.outputs[0], newoutvar)
        if node.outputs[0] not in model.outputs:
            return False

        if joins_model_boundaries(node):
            # The input is already a model input or output, so this output has to be a copy of it
            copy = model.make_node(Activation, f'{node.name}_copy', {'activation': 'linear'}, node.outputs.copy())
            copy.get_output_variable().type.precision = invar.type.precision
            model.insert_node(copy)
            new_output = copy.outputs[0]
        else:
            new_output = node.inputs[0]
        model.outputs = [new_output if name == node.outputs[0] else name for name in model.outputs]
        return True
