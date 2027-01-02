import typing
from collections.abc import Callable, Sequence
from math import prod
from types import FunctionType
from typing import Any, TypedDict


class DefaultConfig(TypedDict, total=False):
    name: str
    class_name: str
    module: str
    input_keras_tensor_names: list[str]
    input_shape: list[list[int]]
    output_keras_tensor_names: list[str]
    epsilon: float
    use_bias: bool
    data_format: str


if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor

T_kv3_handler = Callable[
    ['keras.Layer', Sequence['keras.KerasTensor'], Sequence['keras.KerasTensor']], tuple[dict[str, Any], ...]
]

registry: dict[str, T_kv3_handler] = {}


def maybe_add_attrs(config: dict[str, Any] | DefaultConfig, obj: Any, *attrs: str):
    for attr in attrs:
        if attr not in config and hasattr(obj, attr):
            config[attr] = getattr(obj, attr)


class KerasV3LayerHandlerMeta(type):
    def __new__(cls, name, bases, attrs):
        new_class = super().__new__(cls, name, bases, attrs)
        if 'handles' in attrs:
            for handle in attrs['handles']:
                registry[handle] = new_class()
        return new_class


class KerasV3LayerHandler(metaclass=KerasV3LayerHandlerMeta):
    """Base class for keras v3 layer handlers. Subclass this class to create a handler for a specific layer type."""

    handles = ()
    default_config: DefaultConfig
    backend = None

    def __call__(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ) -> tuple[dict[str, Any], ...]:
        """Handle a keras layer. Return a tuple of dictionaries, each dictionary representing
        a layer (module) in the HLS model.

        One layer may correspond to one or more dictionaries
        (e.g., layers with activation functions will be split into two layers).

        Some common attributes are automatically added to the dictionary if the handler returns a single dictionary.
        If the handler returns multiple dictionaries, the attributes must be added manually.
        Anything returned by the handler will override the automatic attributes.

        Automatic attributes:
            - name
            - class_name
            - module
            - input_keras_tensor_names
            - input_shape
            - output_keras_tensor_names

        If the layer has an activation function, an additional dictionary will be added to the return value
        representing the activation function.

        Args:
            layer: The layer to be converted to HLS configuration(s).
            in_tensors: The list of input tensors to the layer.
            out_tensors: The list of output tensors from the layer.

        Returns:
            Layer configuration(s) for the HLS model to be consumed by the ModelGraph constructor.
        """

        name = layer.name
        class_name = self.default_class_name(layer)
        module = layer.__module__

        default_config: DefaultConfig = {
            'name': name,
            'class_name': class_name,
            'module': module,
            'input_keras_tensor_names': [t.name for t in in_tensors],
            'input_shape': [list(t.shape[1:]) for t in in_tensors],  # type: ignore
            'output_keras_tensor_names': [t.name for t in out_tensors],
        }

        maybe_add_attrs(default_config, layer, 'epsilon', 'use_bias', 'data_format')

        mandatory_keys = ['name', 'class_name', 'output_keras_tensor_names', 'input_keras_tensor_names']

        self.default_config = default_config
        config0 = self.handle(layer, in_tensors, out_tensors)
        del self.default_config

        if isinstance(config0, tuple):
            for conf in config0:
                for key in mandatory_keys:
                    assert key in conf, f'Key {key} missing from layer {name} handled by {self.__class__.__name__}'
            return config0

        config = {}
        config.update(default_config)
        config.update(config0)
        ret = (config,)

        # If activation exists, append it

        act_config, intermediate_tensor_name = self.maybe_get_activation_config(layer, out_tensors)
        if act_config is not None:
            ret[0]['output_keras_tensor_names'] = [intermediate_tensor_name]
            ret = *ret, act_config

        return ret

    def default_class_name(self, layer: 'keras.Layer') -> str:
        return layer.__class__.__name__

    def maybe_get_activation_config(self, layer, out_tensors):
        import inspect

        import keras

        activation = getattr(layer, 'activation', None)
        name = layer.name
        if activation not in (keras.activations.linear, None):
            assert len(out_tensors) == 1, f'Layer {name} has more than one output, but has an activation function'
            assert isinstance(activation, FunctionType), f'Activation function for layer {name} is not a function'
            intermediate_tensor_name = f'{out_tensors[0].name}_activation'
            act_cls_name = activation.__name__
            act_config = {
                'activation': act_cls_name,
                'name': f'{name}_{act_cls_name}',
                'input_keras_tensor_names': [intermediate_tensor_name],
                'output_keras_tensor_names': [out_tensors[0].name],
            }

            # Check activation type & update parameters
            match activation:
                case keras.activations.softmax:
                    class_name = 'Softmax'
                    act_config['axis'] = -1
                    act_config['n_outer'] = prod(out_tensors[0].shape[1:-1])
                    act_config['n_inner'] = 1
                case keras.activations.hard_sigmoid:
                    class_name = 'HardActivation'
                    act_config['slope'] = 1 / 6  # It was 0.2 in Keras 2
                case keras.activations.leaky_relu:
                    class_name = 'LeakyReLU'
                    signature = inspect.signature(keras.activations.leaky_relu)
                    act_config['activ_param'] = signature.parameters['negative_slope'].default
                case keras.activations.elu:
                    class_name = 'ELU'
                    signature = inspect.signature(keras.activations.elu)
                    act_config['activ_param'] = signature.parameters['alpha'].default
                case _:
                    class_name = 'Activation'
            act_config['class_name'] = class_name

            return act_config, intermediate_tensor_name
        return None, None

    def handle(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ) -> dict[str, Any] | tuple[dict[str, Any], ...]:
        return {}

    def load_weight(self, layer: 'keras.Layer', key: str):
        """Load a weight from a layer.

        Args:
            layer: The layer to load the weight from.
            key: The key of the weight to load.

        Returns:
            np.ndarray: The weight.
        """
        import keras

        return keras.ops.convert_to_numpy(getattr(layer, key))
