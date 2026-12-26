from hls4ml.model.layers import GlobalPooling1D, GlobalPooling2D
from hls4ml.model.optimizer import OptimizerPass


class GlobalPoolingToChannelsLast(OptimizerPass):
    """Transpose the input of channels-first global pooling, as the backends only implement channels-last."""

    def match(self, node):
        return isinstance(node, (GlobalPooling1D, GlobalPooling2D)) and node.get_attr('data_format') == 'channels_first'

    def transform(self, model, node):
        perm = [1, 0] if isinstance(node, GlobalPooling1D) else [1, 2, 0]
        transpose = model.make_node('Transpose', f'transpose_input_for_{node.name}', {'perm': perm}, [node.inputs[0]])
        transpose.get_output_variable().type.precision = node.get_input_variable().type.precision
        node.set_attr('data_format', 'channels_last')
        model.insert_node(transpose, before=node)

        return True
