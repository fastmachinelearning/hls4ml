"""
This package includes Altera-specific templates
"""

from hls4ml.backends.altera.passes.external_parameters import get_external_type
from hls4ml.backends.template import LayerConfigTemplate, Template
from hls4ml.model.types import NamedType


def activation_table_type(layer, attr):
    """Return the lookup function shared by the config template and table writer."""
    activation = (layer.get_attr(attr) or '').lower()
    if activation == 'dense_tanh':
        return 'tanh'
    if activation in ('elu', 'sigmoid', 'tanh', 'softplus', 'softsign', 'selu'):
        return activation
    return None


def activation_table_name(layer, attr):
    # A layer named "rnn_recurrent" must not shadow the gate table of "rnn".
    suffix = '_recr' if attr == 'recurrent_activation' else ''
    return f'{layer.name}_activation_table{suffix}'


def table_cpp(*tables):
    """Declare the array types before the table members that use them."""
    aliases = []
    members = []
    for name, member, table_t, table_size in tables:
        aliases.append(f'    using {name}_arr_t = nnet::array<{table_t}, {table_size}>;')
        members.append(f'    static constexpr const {name}_arr_t {member} = {name};')
    return '\n'.join(aliases + members)


def activation_table_cpp(layer, attr='activation'):
    if activation_table_type(layer, attr) is None:
        return ''
    return table_cpp((activation_table_name(layer, attr), 'activation_table', 'table_t', 'table_size'))


class ParameterConfigTemplate(LayerConfigTemplate):
    """Base class for the config templates of layers that support external parameters in Altera:  the parameter types of
    the config are those of the external parameters where there are any.

    Args:
        layer_class (Layer or list, tuple, or set of Layers): The Layers that this template handles.
    """

    def _default_config_params(self, layer):
        params = super()._default_config_params(layer)
        for role, var in layer.weights.items():
            if var.storage == 'external':
                params[f'{role}_t'] = NamedType(get_external_type(var), var.type.precision)
        return params


def constant_parameters_cpp(layer, members):
    """The parameters of a layer as constants of its config, which its task passes to the kernel in io_stream. A layer
    with external parameters gets them as task arguments instead, and io_parallel passes them as function arguments.

    Args:
        layer (Layer): The layer.
        members (dict): The config member name of each parameter role, e.g. ``{'weights': 'weight', 'biases': 'bias'}``.
    """
    if layer.model.config.get_config_value('IOType') != 'io_stream':
        return ''
    if any(w.storage == 'external' for w in layer.get_weights()):
        return ''
    lines = [f'    static constexpr {role}_t {member} = {layer.get_weights(role).name};' for member, role in members.items()]
    return '\n' + '\n'.join(lines) + '\n'


class StreamFunctionCallTemplate(Template):
    """Base class for the streaming function call templates in Altera:  provides the 'stream_function_cpp' attribute.
    This generally provides the async call to the task sequence that executes the streaming function.

    Note:  the include header files are specified in the regular FunctionCallTemplate, not here.

    Args:
        layer_class (Layer or list, tuple, or set of Layers): The Layers that this template handles.
    """

    def __init__(self, layer_class):
        if isinstance(layer_class, (list, tuple, set)):
            name = '_'.join([cls.__name__.lower() for cls in layer_class])
        else:
            name = layer_class.__name__.lower()
        name += '_stream_function_template'
        super().__init__(name, layer_class, 'stream_function_cpp')

    def _default_function_params(self, layer):
        params = self._default_params(layer)
        params['name'] = layer.name
        return params

    def transform(self, model, node):
        return super().transform(model, node)


class TaskSequenceTemplate(Template):
    """Base class for the task sequence definition in Altera:  provides the 'task_sequence_cpp' attribute.
    This defines the task sequence that is then called by the StreamFunctionCallTemplate.

    Args:
        layer_class (Layer or list, tuple, or set of Layers): The Layers that this template handles.
    """

    def __init__(self, layer_class):
        if isinstance(layer_class, (list, tuple, set)):
            name = '_'.join([cls.__name__.lower() for cls in layer_class])
        else:
            name = layer_class.__name__.lower()
        name += '_task_sequence_template'
        super().__init__(name, layer_class, 'task_sequence_cpp')

    def _default_function_params(self, layer):
        params = self._default_params(layer)
        params['name'] = layer.name
        params['config'] = f'config{layer.index}'
        params['input_pipe'] = layer.get_input_variable().pipe_name
        params['output_pipe'] = layer.get_output_variable().pipe_name

        return params

    def transform(self, model, node):
        return super().transform(model, node)
