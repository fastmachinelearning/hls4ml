from functools import partial

from hls4ml.model.optimizer import ModelOptimizerPass

# Values of the whole model that limitations in the model section can read
_model_values = {
    'io_type': lambda model: model.config.get_config_value('IOType'),
    'n_inputs': lambda model: len(model.inputs),
    'n_outputs': lambda model: len(model.outputs),
}

# Settings of a layer that the backends read from the configuration rather than from the layer attributes, read here
# the same way. Every other setting is read from the layer attribute.
_layer_settings = {
    'io_type': lambda node: node.model.config.get_config_value('IOType'),
    'strategy': lambda node: node.model.config.get_strategy(node),
    'reuse_factor': lambda node: node.model.config.get_reuse_factor(node),
}


class CheckSupportedFeatures(ModelOptimizerPass):
    """Reject the model if the backend does not support one of its layers, or a case a layer uses.

    Reads the supported features of the backend (see ``SupportedFeatures``). Runs after the backend-independent flows,
    in most backends before any of their own passes, and lists every problem in the model in one error. A backend
    without supported features is not checked.
    """

    def __init__(self):
        self.name = 'check_supported_features'

    def transform(self, model):
        backend = model.config.backend
        features = backend.supported_features
        if features is None:
            return False

        problems = []
        lookup = partial(self._model_value, model)
        for limitation in features.model.values():
            if limitation.applies(lookup):
                rule = f'{backend.name}.model.{limitation.name}'
                problems.append(f'  model: {rule}, {limitation.description}: {limitation.explain(lookup)}')

        for node in model.get_layers():
            layer = f'{node.name} ({node.class_name})'
            if node.class_name not in features:
                problems.append(f'  {layer}: {backend.name}.{node.class_name}, the layer is not supported')
                continue
            lookup = partial(self._layer_value, node)
            for limitation in features.get_limitations(node.class_name):
                if limitation.applies(lookup):
                    rule = f'{backend.name}.{node.class_name}.{limitation.name}'
                    problems.append(f'  {layer}: {rule}, {limitation.description}: {limitation.explain(lookup)}')

        if problems:
            raise NotImplementedError(f'The {backend.name} backend does not support this model:\n' + '\n'.join(problems))

        return False

    def _model_value(self, model, name):
        value = _model_values.get(name)
        return value(model) if value is not None else None

    def _layer_value(self, node, name):
        setting = _layer_settings.get(name)
        return setting(node) if setting is not None else node.get_attr(name)
