from hls4ml.model.layers import Dense
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.types import FixedPrecisionType, IntegerPrecisionType


def get_external_parameters(model):
    """The external parameters of the model, in the order in which they are loaded."""
    return [w for layer in model.get_layers() for w in layer.get_weights() if w.storage == 'external']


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
        if not isinstance(node, Dense):
            raise Exception(f'External parameters are only supported for Dense layers, not {node.class_name} ({node.name})')
        if not isinstance(roles, (list, tuple)) or not all(isinstance(r, str) for r in roles):
            raise Exception(f'ExternalParameters must be a list of parameter names, not {roles!r} ({node.name})')
        unknown = sorted(set(roles) - set(node.weights))
        if unknown:
            raise Exception(f'ExternalParameters names {unknown}, but {node.name} has parameters {sorted(node.weights)}')
        if model.config.get_compression(node):
            raise Exception(f'External parameters cannot be compressed ({node.name})')
        banks = model.config.get_config_value('ParameterBanks', 1)
        if not isinstance(banks, int) or banks < 1:
            raise Exception(f'ParameterBanks must be a positive integer, not {banks}')

        for role in roles:
            w = node.weights[role]
            if w.storage == 'bram':
                raise Exception(f'{w.name} of {node.name} is already on the interface (BramFactor), it cannot be external')
            if not isinstance(w.type.precision, (FixedPrecisionType, IntegerPrecisionType)):
                raise Exception(f'External parameters must have a fixed-point or integer type ({w.name})')
            w.storage = 'external'
        return False
