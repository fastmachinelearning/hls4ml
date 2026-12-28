import numpy as np

from hls4ml.backends.template import FunctionCallTemplate
from hls4ml.model.layers import Layer, Reshape, register_layer
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.types import InplaceTensorVariable


class Repack(Layer):
    """Inserted between layers with different packing factors."""

    def initialize(self):
        shape = self.attributes['target_shape']
        if shape[0] is None:
            shape = shape[1:]

        self.add_output_variable(shape)


repack_function_template = 'nnet::repack_stream<{input_t}, {output_t}, {size}>({input}, {output});'
repack_include_list = ['nnet_utils/nnet_stream.h']


class RepackFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(Repack, include_header=repack_include_list)
        self.template = repack_function_template

    def format(self, node):
        params = self._default_function_params(node)
        params['size'] = np.prod(node.get_output_variable().shape)

        return self.template.format(**params)


def register_repack_stream(backend):
    # Register the layer types to the layer map
    register_layer('Repack', Repack)

    # Register the optimization passes
    backend.register_pass('reshape_stream', ReshapeStream)

    # Declare the layer as supported and register its templates
    backend.register_feature(Repack, templates=[RepackFunctionTemplate])


class ReshapeStream(OptimizerPass):
    """Repacks stream for Reshape layer"""

    def match(self, node):
        if not isinstance(node, Reshape):
            return False
        if node.outputs[0] in node.model.outputs:
            return True

        if len(node.get_output_variable().shape) > 1:
            return True

        # InplaceStreamFlatten keeps the original packet layout when every
        # consumer can handle it. A non-inplace flatten needs repacking before
        # consumers that expect packets matching the flattened shape.
        return not isinstance(node.get_output_variable(), InplaceTensorVariable)

    def transform(self, model, node):
        if model.config.get_config_value('IOType') != 'io_stream':
            return False

        attrs = {'target_shape': node.get_attr('target_shape')}

        # Insert new Repack node instead of Reshape
        repack_layer = model.make_node(Repack, 'repack_' + node.name, attrs, node.inputs.copy())
        # As result_t attribute is not honored by type conversion, set it manually here
        repack_type = node.attributes[node.name].type
        if len(node.get_output_variable().shape) == 1 and node.outputs[0] not in model.outputs:
            # A flatten that isn't repacked has the type of its input.
            repack_type.precision = node.get_input_variable().type.precision
        repack_layer.attributes[repack_layer.name].type = repack_type
        repack_layer.set_attr('result_t', repack_type)
        model.replace_node(node, repack_layer)

        return True
