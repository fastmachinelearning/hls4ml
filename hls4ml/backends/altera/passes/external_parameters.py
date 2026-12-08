from hls4ml.model.layers import GRU, BatchNormalization, Conv1D, Conv2D, Dense
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.types import ExponentPrecisionType, FixedPrecisionType, IntegerPrecisionType

# Layers that support external parameters, with the roles of their parameters in the order the kernels take them
external_parameter_roles = {
    Dense: ('weight', 'bias'),
    Conv1D: ('weight', 'bias'),
    Conv2D: ('weight', 'bias'),
    GRU: ('weight', 'recurrent_weight', 'bias', 'recurrent_bias'),
    BatchNormalization: ('scale', 'bias'),
}

# The initial values are arguments of the constructor of the memory, and the compiler crashes with more than this
max_external_values = 65535


def _get_roles(node):
    return next((roles for cls, roles in external_parameter_roles.items() if isinstance(node, cls)), ())


def get_external_parameters(model):
    """The external parameters of the model, in the order in which they are loaded. Within a layer this is the order
    in which its kernel takes them, which is also the order in which its task reads them in io_stream."""
    external = []
    for layer in model.get_layers():
        external.extend(w for w in (layer.get_weights(role) for role in _get_roles(layer)) if w.storage == 'external')
    return external


def has_external_parameters(node):
    return any(w.storage == 'external' for w in node.get_weights())


def get_external_type(var):
    """The C++ type of an external parameter."""
    return f'{var.name}_external_t'


def get_parameter_types(node):
    """The C++ types of the parameters of the node, in the order its kernel takes them."""
    return ', '.join(f'config{node.index}::{role}_t' for role in _get_roles(node))


class RegisterExternalParameters(OptimizerPass):
    """Moves the parameters selected with ``external_parameters`` from constants to on-chip memory that is loaded
    at run time."""

    def match(self, node):
        roles = node.get_attr('external_parameters')
        if not roles:
            return False
        if not isinstance(roles, (list, tuple)):
            return True
        return any(r not in node.weights or node.weights[r].storage != 'external' for r in roles)

    def transform(self, model, node):
        roles = node.get_attr('external_parameters')
        if not isinstance(node, tuple(external_parameter_roles)):
            supported = ', '.join(cls.__name__ for cls in external_parameter_roles)
            raise Exception(
                f'External parameters are only supported for {supported} layers, not {node.class_name} ({node.name})'
            )
        if not isinstance(roles, (list, tuple)) or not all(isinstance(r, str) for r in roles):
            raise Exception(f'ExternalParameters must be a list of parameter names, not {roles!r} ({node.name})')
        unknown = sorted(set(roles) - set(node.weights))
        if unknown:
            raise Exception(f'ExternalParameters names {unknown}, but {node.name} has parameters {sorted(node.weights)}')
        # The Winograd transformation changes the parameters, and sizes their type, for the values known at conversion
        if isinstance(node, (Conv1D, Conv2D)) and node.get_attr('implementation', 'im2col') != 'im2col':
            raise Exception(f'External parameters need the im2col implementation ({node.name})')
        # Bit-exact precision analysis sizes the parameter types, and the arithmetic after them, for the known values
        if node.get_attr('bit_exact_transformed'):
            raise Exception(f'External parameters cannot be used with BitExact, convert with bit_exact=False ({node.name})')
        if model.config.get_compression(node):
            raise Exception(f'External parameters cannot be compressed ({node.name})')
        banks = model.config.get_config_value('ParameterBanks', 1)
        if not isinstance(banks, int) or banks < 1:
            raise Exception(f'ParameterBanks must be a positive integer, not {banks}')

        for role in roles:
            w = node.weights[role]
            if w.storage == 'bram':
                raise Exception(f'{w.name} of {node.name} is already on the interface (BramFactor), it cannot be external')
            if not isinstance(w.type.precision, (FixedPrecisionType, IntegerPrecisionType, ExponentPrecisionType)):
                raise Exception(f'External parameters must have a fixed-point, integer or power-of-two type ({w.name})')
            if w.data_length > max_external_values:
                raise Exception(
                    f'External parameters can have at most {max_external_values} values, but {w.name} of {node.name} has '
                    f'{w.data_length} (including any padding for the reuse factor)'
                )
            w.storage = 'external'
        return False
