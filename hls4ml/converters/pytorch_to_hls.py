import operator

import numpy as np

from hls4ml.converters.utils import is_depthwise_conv
from hls4ml.model import ModelGraph
from hls4ml.utils.config import resolve_pytorch_layout_config
from hls4ml.utils.dependency import requires


class PyTorchModelReader:
    """
    PyTorch reader to extract weights data.
    """

    def __init__(self, config):
        self.torch_model = config['PytorchModel']
        self.state_dict = self.torch_model.state_dict()
        self.input_shape = config['InputShape']

    def get_weights_data(self, layer_name, var_name):
        data = None

        tensorName = layer_name + '.' + var_name

        if tensorName in self.state_dict:
            data = self.state_dict[tensorName].numpy()

        return data


class PyTorchFileReader(PyTorchModelReader):  # Inherit get_weights_data method
    def __init__(self, config):
        import torch

        self.config = config

        if not torch.cuda.is_available():
            self.torch_model = torch.load(config['PytorchModel'], map_location=lambda storage, loc: storage)
        else:
            self.torch_model = torch.load(config['PytorchModel'])

        # Get input tensor's shape
        self.input_shape = config.get('InputShape')

        if self.input_shape is None:
            raise Exception('Must specify input shape ("InputShape") in config!')

        # Convert it to a list
        self.input_shape = self.input_shape.strip('(,)').split(',')
        self.input_shape = [None if n == 'None' else int(n) for n in self.input_shape]

        self.state_dict = self.torch_model.state_dict()


def get_weights_data(data_reader, layer_name, var_name):
    if not isinstance(var_name, (list, tuple)):
        var_name = [var_name]

    data = [data_reader.get_weights_data(layer_name, var) for var in var_name]

    if len(data) == 1:
        return data[0]
    else:
        return (*data,)


# ----------------------Layer handling--------------------- #
layer_handlers = {}


def register_pytorch_layer_handler(layer_name, handler_func):
    if layer_name in layer_handlers:
        raise Exception(f'Layer {layer_name} already registered')
    else:
        layer_handlers[layer_name] = handler_func


def get_supported_pytorch_layers():
    return list(layer_handlers.keys())


def pytorch_handler(*args):
    def decorator(function):
        function.handles = [arg for arg in args]
        return function

    return decorator


def get_call_arg(node, position, name, default=None):
    """Reads an argument of a traced function call, whether it was passed positionally or by keyword.

    Args:
        node: The traced call node.
        position (int): Position of the argument in the call signature, counting the input tensor as position 0.
        name (str): Keyword name of the argument.
        default: Value to return if the argument was not passed.

    Returns:
        The argument value, or ``default`` if it was not passed.
    """
    if len(node.args) > position:
        return node.args[position]
    return node.kwargs.get(name, default)


def get_input_nodes(node):
    """Returns the input nodes of a traced call in argument order.

    Unlike ``node.all_input_nodes``, a node passed more than once, as in ``x * x``, is listed once per use.
    """
    from torch.fx.node import map_arg

    input_nodes = []
    map_arg((node.args, node.kwargs), input_nodes.append)
    return input_nodes


# map names of operations between torch.nn and torch.nn.functionals
layer_name_map = {
    'relu': 'ReLU',
    'relu6': 'ReLU6',
    'hardtanh': 'Hardtanh',
    'tanh': 'Tanh',
    'leaky_relu': 'LeakyReLU',
    'elu': 'ELU',
    'prelu': 'PReLU',
    'sigmoid': 'Sigmoid',
    '_threshold': 'Threshold',
    'softmax': 'Softmax',
    'softplus': 'Softplus',
    'softsign': 'Softsign',
    'selu': 'SELU',
    'hardsigmoid': 'Hardsigmoid',
    'max_pool1d': 'MaxPool1d',
    'max_pool2d': 'MaxPool2d',
    'avg_pool1d': 'AvgPool1d',
    'avg_pool2d': 'AvgPool2d',
    'flatten': 'Flatten',
    'view': 'View',
}


# ----------------------------------------------------------------


def parse_pytorch_model(config, verbose=True):
    """Convert PyTorch model to hls4ml ModelGraph.

    Args:
        config (dict): The conversion config

    Raises:
        Exception: On unsupported features of the model.

    Returns:
        ModelGraph: hls4ml model object.
    """
    import torch

    from hls4ml.utils.torch import CustomFXTracer

    # This is a list of dictionaries to hold all the layer info we need to generate HLS
    layer_list = []

    if verbose:
        print('Interpreting Model ...')
    reader = PyTorchFileReader(config) if isinstance(config['PytorchModel'], str) else PyTorchModelReader(config)
    if type(reader.input_shape) is tuple:
        input_shapes = [list(reader.input_shape)]
    else:
        input_shapes = list(reader.input_shape)
    # first element needs to 'None' as placeholder for the batch size, insert it if not present
    input_shapes = [[None] + list(shape) if shape[0] is not None else list(shape) for shape in input_shapes]

    model = reader.torch_model

    # dict of layer objects in non-traced form for access later on
    children = {c[0]: c[1] for c in model.named_children()}
    # use symbolic_trace to get a full graph of the model

    tracer = CustomFXTracer()
    traced_model = tracer.trace(model)
    # Define layers to skip for conversion to HLS
    skip_layers = ['Dropout', 'Sequential']

    # Define layers with associated Quantizer
    quantizer_layers = [
        'PQDense',
        'PQBatchNorm1d',
        'PQBatchNorm2d',
        'PQConv1d',
        'PQConv2d',
        'PQAvgPool1d',
        'PQAvgPool2d',
        'PQActivation',
    ]

    # All supported layers
    supported_layers = get_supported_pytorch_layers() + skip_layers

    # Map inputs of skipped and split (activation) layers
    inputs_map = {}

    input_layers = []
    output_layers = []

    # Output shape tracking
    output_shapes = {}
    output_shape = None

    # Loop through layers
    if verbose:
        print('Topology:')
    layer_counter = 0

    n_inputs = 0

    # check for constant nodes
    merge_layers = ['add', 'mul', 'sub', 'fmin', 'fmax']
    i = 0  # count number of consts and use it in the name
    for node in traced_model.nodes:
        if node.name.split('_')[0] in merge_layers:
            for arg_idx, arg in enumerate(node.args):
                if np.isscalar(arg):
                    # add an input node with the constant value, in the position the scalar had in the call
                    new_node = traced_model.placeholder(name='const_' + str(i), type_expr=torch.Tensor, default_value=arg)
                    node.prepend(new_node)
                    node.update_arg(arg_idx, new_node)
                    i += 1

    traced_model.lint()

    def resolve_getitem_source(node_name, visited=None):
        """Recursively resolve nested getitem calls to find the actual source node."""
        if visited is None:
            visited = set()

        if node_name in visited:
            raise Exception(f'Circular reference detected in getitem chain: {node_name}')
        visited.add(node_name)

        for tmp_node in traced_model.nodes:
            if tmp_node.name == node_name:
                if 'getitem' in tmp_node.args[0].name:
                    return resolve_getitem_source(tmp_node.args[0].name, visited)
                else:
                    return tmp_node.args[0]
        raise Exception(f'Could not find source node for getitem: {node_name}')

    # Getitem nodes are skipped below, which is only correct when they unpack the outputs of a recurrent layer or drop
    # the (size one) layer dimension of its final state. Any other indexing would be silently ignored.
    safe_getitems = set()
    keeps_layer_dim = (
        'linear',
        'dropout',
        'relu',
        'leakyrelu',
        'prelu',
        'elu',
        'sigmoid',
        'tanh',
        'softmax',
        'relu6',
        'hardtanh',
        'threshold',
    )
    rnn_tuples = {}  # node holding a tuple of recurrent layer outputs -> what each element is
    rnn_states = set()  # nodes that still have the layer dimension of a final state
    for node in traced_model.nodes:
        if node.op == 'call_module':
            module_type = type(model.get_submodule(node.target)).__name__
            if module_type in ['RNN', 'LSTM', 'GRU']:
                rnn_tuples[node] = ('sequence', 'state_pair' if module_type == 'LSTM' else 'state')
            elif module_type.lower() in keeps_layer_dim and node.args and node.args[0] in rnn_states:
                rnn_states.add(node)
        elif node.target is operator.getitem:
            source, index = node.args
            if source in rnn_tuples and index in (0, 1, -1, -2):
                safe_getitems.add(node)
                if rnn_tuples[source][index] == 'state_pair':
                    rnn_tuples[node] = ('state', 'state')
                elif rnn_tuples[source][index] == 'state':
                    rnn_states.add(node)
            elif source in rnn_states and index in (0, -1):
                safe_getitems.add(node)
        elif node.op in ['call_function', 'call_method'] and node.args and node.args[0] in rnn_states:
            name = node.target if node.op == 'call_method' else node.target.__name__
            if name.replace('_', '') in keeps_layer_dim:
                rnn_states.add(node)

        if node.op == 'call_module':
            # modules that are part of a torch.nn.Sequential with name 'name' have target names 'name.x',
            # where x is an integer numbering the elements of the Sequential
            if '.' in node.target:
                fqn_path = node.target.split('.')
                sub_children = dict(children[fqn_path[0]].named_children())
                for name in fqn_path[1:-1]:
                    sub_children = dict(sub_children[name].named_children())
                sub_children[fqn_path[-1]]
                class_object = sub_children[fqn_path[-1]]
            else:
                class_object = children[node.target]

            pytorch_class = class_object.__class__.__name__

            if pytorch_class not in supported_layers:
                raise Exception(f'Unsupported layer {pytorch_class}')

            if layer_counter != 0:
                input_shapes = [output_shape]  # In case there are multiple inputs

            layer_name = node.name

            # Handle skipped layers
            if pytorch_class in skip_layers:
                if pytorch_class == 'Sequential':  # Ignore the mother module's class name
                    continue

                # Assuming only one input
                parent_input = [str(i) for i in node.args][0]
                inputs_map[layer_name] = inputs_map.get(parent_input, parent_input)

                output_shapes[layer_name] = input_shapes[0]

                continue

            # Increment the layer counter after initial screenings
            if pytorch_class in supported_layers:
                layer_counter += 1

            # parse info from class object
            input_names = [inputs_map.get(str(i), str(i)) for i in node.args]
            if pytorch_class in ['RNN', 'GRU', 'LSTM']:
                input_shapes = []
                input_names = []
                for arg in node.args:
                    if isinstance(arg, tuple):
                        for input in arg:
                            source = input
                            if hasattr(input, 'name') and 'getitem' in input.name:
                                source = resolve_getitem_source(input.name)
                            input_shapes.append(output_shapes[str(source)])
                            input_names.append(inputs_map.get(str(source), str(source)))
                    else:
                        source = arg
                        if hasattr(arg, 'name') and 'getitem' in arg.name:
                            source = resolve_getitem_source(arg.name)
                        input_shapes.append(output_shapes[str(source)])
                        input_names.append(inputs_map.get(str(source), str(source)))

            # if a 'getitem' is the input to a node, step back in the graph to find the real source of the input
            elif 'getitem' in node.args[0].name:
                source_node = resolve_getitem_source(node.args[0].name)
                input_names = [inputs_map.get(str(source_node), str(source_node))]
                input_shapes = [output_shapes[str(source_node)]]
                node.args = [source_node]
            else:
                input_shapes = [output_shapes[str(i)] for i in node.args]
            # for Conv layers
            if 'Conv' in pytorch_class:
                if not class_object.padding_mode == 'zeros':
                    raise Exception('Padding modes other than "zeros" not implemented yet')
                if not (class_object.groups == 1 or is_depthwise_conv(class_object)):
                    raise Exception('Non-default options for groups outside of depthwise convolution not implemented yet')

            # Process the layer
            layer, output_shape = layer_handlers[pytorch_class](
                pytorch_class, layer_name, input_names, input_shapes, node, class_object, reader, config
            )

            if isinstance(layer, dict):
                if verbose:
                    print(
                        'Layer name: {}, layer type: {}, input shape: {}'.format(
                            layer['name'],
                            layer['class_name'],
                            input_shapes,
                        )
                    )
                layer_list.append(layer)

                assert output_shape is not None
                output_shapes[layer['name']] = output_shape

                layer_counter += 1

            else:
                for lay, out_shape in zip(layer, output_shape):
                    if verbose:
                        print(
                            'Layer name: {}, layer type: {}, input shape: {}'.format(
                                lay['name'],
                                lay['class_name'],
                                input_shapes,
                            )
                        )
                    layer_list.append(lay)

                    assert out_shape is not None
                    output_shapes[lay['name']] = out_shape

                    layer_counter += 1

                # Handle layers with output quantizer (assuming only one output)
                if pytorch_class in quantizer_layers:
                    if getattr(class_object, 'quantize_output', False) and hasattr(class_object, 'output_quantizer'):
                        inputs_map[layer_name] = layer[-1]['name']

        if node.op == 'placeholder':
            # 'placeholder' indicates an input layer. Multiple inputs are supported

            input_layer = {}
            input_layer['name'] = node.name

            if 'const' in node.name:
                pytorch_class = 'Constant'
                layer, output_shape = layer_handlers[pytorch_class](pytorch_class, node.name, node)

                layer_list.append(layer)

                assert output_shape is not None
                output_shapes[layer['name']] = output_shape

            else:
                input_layer['class_name'] = 'InputLayer'
                input_layer['input_shape'] = list(input_shapes[n_inputs][1:])
                layer_list.insert(n_inputs, input_layer)

                output_shapes[input_layer['name']] = list(input_shapes[n_inputs])

                input_layers.append(input_layer['name'])
                n_inputs += 1

            layer_counter += 1

        if node.op == 'call_function':
            # Function calls in the graph have to be transformed to layers known to hls4ml

            # operations that appear repeatedly have '_n' appended to their name for the nth repetition
            operation = node.name
            if node.name.split('_')[-1].isdigit():
                operation = '_'.join(node.name.split('_')[:-1])

            if operation in layer_name_map:
                operation = layer_name_map[operation]

            # only a limited number of functions are supported
            if operation == 'getitem':
                if node not in safe_getitems:
                    raise NotImplementedError(f'Layer {node.name}: indexing or slicing a tensor is not supported.')
                continue
            if operation not in supported_layers:
                raise Exception(f'Unsupported function {operation}')
            if operation == 'PReLU' or operation == 'batch_norm' or operation == 'conv1d' or operation == 'conv2d':
                raise Exception(
                    f'Function {operation} cannot be parsed as torch.nn.functional. Use the torch.nn implementation instead'
                )

            layer_name = node.name

            layer_counter += 1

            input_nodes = [resolve_getitem_source(i.name) if 'getitem' in i.name else i for i in get_input_nodes(node)]
            input_names = [inputs_map.get(str(i), str(i)) for i in input_nodes]
            input_shapes = [list(output_shapes[str(i)]) for i in input_names]

            # Process the layer
            layer, output_shape = layer_handlers[operation](
                operation, layer_name, input_names, input_shapes, node, None, reader, config
            )

            if verbose:
                print(
                    'Layer name: {}, layer type: {}, input shape: {}'.format(
                        layer['name'], layer['class_name'], input_shapes
                    )
                )
            layer_list.append(layer)

            assert output_shape is not None
            output_shapes[layer['name']] = output_shape

        if node.op == 'get_attr':
            # Deals with tensors that are member variables of the model class
            # We insert these tensors are input layer nodes into the hls4ML model graph
            if '.' not in node.target:
                obj = getattr(model, node.name)
            else:
                obj = getattr(children[node.target.split('.')[0], node.name])

            input_layer = {}
            input_layer['name'] = node.name
            input_layer['class_name'] = 'InputLayer'
            input_layer['input_shape'] = [None] + list(obj.size())
            layer_list.insert(n_inputs, input_layer)

            output_shapes[input_layer['name']] = [None] + list(obj.size())
            input_layers.append(input_layer['name'])
            n_inputs += 1

            layer_counter += 1

        if node.op == 'call_method':
            # Method calls in the graph have to be transformed to layers known to hls4ml

            # operations that appear repeatedly have '_n' appended to their name for the nth repetition
            operation = node.name
            if node.name.split('_')[-1].isdigit():
                operation = '_'.join(node.name.split('_')[:-1])

            if operation in layer_name_map:
                operation = layer_name_map[operation]

            # only a limited number of functions are supported
            if operation not in supported_layers:
                raise Exception(f'Unsupported function {operation}')

            layer_name = node.name

            layer_counter += 1

            input_nodes = [resolve_getitem_source(i.name) if 'getitem' in i.name else i for i in get_input_nodes(node)]
            input_names = [inputs_map.get(str(i), str(i)) for i in input_nodes]

            # Process the layer
            input_shapes = [list(output_shapes[str(i)]) for i in input_names]

            layer, output_shape = layer_handlers[operation](
                operation, layer_name, input_names, input_shapes, node, None, reader, config
            )

            if verbose:
                print(
                    'Layer name: {}, layer type: {}, input shape: {}'.format(
                        layer['name'], layer['class_name'], input_shapes
                    )
                )
            layer_list.append(layer)

            assert output_shape is not None
            output_shapes[layer['name']] = output_shape

    if len(input_layers) == 0:
        input_layers = None

    # The outputs of the model are what forward() returns (flattened, in return order).
    # A tensor returned more than once becomes a single output.
    output_node = next(node for node in traced_model.nodes if node.op == 'output')
    returned = []
    torch.fx.node.map_arg(output_node.args[0], returned.append)  # flattens nested tuples/lists/dicts
    input_names = {layer['name'] for layer in layer_list if layer['class_name'] == 'InputLayer'}
    layer_names = {layer['name'] for layer in layer_list if layer['class_name'] != 'InputLayer'}
    for ret in returned:
        src = resolve_getitem_source(ret.name) if 'getitem' in ret.name else ret
        name = inputs_map.get(str(src), str(src))
        if name in input_names:
            raise Exception(f'Model output {ret.name} is a model input, which is not supported as an output')
        if name not in layer_names:
            raise Exception(f'Model output {ret.name} does not map to an hls4ml layer')
        if name not in output_layers:
            output_layers.append(name)
    return layer_list, input_layers, output_layers


@requires('_torch')
def pytorch_to_hls(config):
    resolve_pytorch_layout_config(config['HLSConfig'].setdefault('Model', {}))
    layer_list, input_layers, output_layers = parse_pytorch_model(config)
    return ModelGraph.from_layer_list(config, layer_list, inputs=input_layers, outputs=output_layers)
