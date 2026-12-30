from hls4ml.backends.fpga.passes.clone import Clone
from hls4ml.model.layers import Concatenate, Dense, Reshape
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.types import InplaceTensorVariable


class InplaceStreamFlatten(OptimizerPass):
    """
    Replaces the output variable of Reshape (flatten) layer with an inplace variable when using io_stream.

    This optimizer avoids the expensive repacking of the stream when Reshape layer flattens the tensor to 1d.
    """

    def match(self, node):
        # Dense, Concatenate and Reshape can gather the flatten data from the stream, no need for repacking.
        # Reshape acts as a Flatten layer when the result has 1 dimension. Make it a inplace tensor if it happens.

        if node.model.config.get_config_value('IOType') != 'io_stream':
            return False
        if not (isinstance(node, Reshape) and len(node.get_output_variable().shape) == 1):
            # If is not flatten
            return False
        if node.name in node.model.outputs:
            # If used as model output. Output shape shall be preserved in this case.
            return False
        if isinstance(node.get_output_variable(), InplaceTensorVariable):
            # Already inplace, update it in case a later pass replaced the layer before it
            return True
        invar = node.get_input_variable()
        while isinstance(invar, InplaceTensorVariable):
            invar = invar.input_var
        if invar.shape[-1] == node.get_output_variable().shape[0]:
            # The packing doesn't change
            return True
        # Other layers expect the packing of the flattened shape, see ReshapeStream
        return all(isinstance(layer, (Dense, Concatenate, Reshape)) for layer in node.get_output_nodes())

    def transform(self, model, node):
        outvar = node.get_output_variable()
        invar = node.get_input_variable()
        newoutvar = InplaceTensorVariable(outvar, invar)
        node.set_attr(node.outputs[0], newoutvar)
        for layer in node.get_output_nodes():
            if isinstance(layer, Clone):
                # The copies have the packing of the input because they share its type
                for output in layer.outputs:
                    layer.get_output_variable(output).type = newoutvar.type
        return False
