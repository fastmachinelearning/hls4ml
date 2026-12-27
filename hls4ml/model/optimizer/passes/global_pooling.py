import numpy as np

from hls4ml.model.layers import GlobalPooling1D, GlobalPooling2D, Transpose
from hls4ml.model.optimizer import OptimizerPass


class GlobalPoolingToChannelsLast(OptimizerPass):
    """Make the input of channels-first global pooling channels-last, as the backends only implement channels-last.

    A preceding Transpose to channels-first that feeds only the pooling is removed, otherwise a Transpose is added.
    With keepdims the output is channels-first too, so those layers are left for the backends to reject.
    """

    def match(self, node):
        return (
            isinstance(node, (GlobalPooling1D, GlobalPooling2D))
            and node.get_attr('data_format') == 'channels_first'
            and not node.get_attr('keepdims')
        )

    def transform(self, model, node):
        perm = [1, 0] if isinstance(node, GlobalPooling1D) else [1, 2, 0]
        node.set_attr('data_format', 'channels_last')

        prev = node.get_input_node()
        if isinstance(prev, Transpose) and list(prev.get_attr('perm')) == list(np.argsort(perm)):
            users = [n for n in model.graph.values() if prev.outputs[0] in n.inputs]
            if len(users) == 1 and prev.outputs[0] not in model.outputs:
                model.remove_node(prev)
                return True

        transpose = model.make_node('Transpose', f'transpose_input_for_{node.name}', {'perm': perm}, [node.inputs[0]])
        transpose.get_output_variable().type.precision = node.get_input_variable().type.precision
        model.insert_node(transpose, before=node)

        return True
