import typing
from collections.abc import Callable, Sequence
from itertools import chain
from typing import Any

from hls4ml.model import ModelGraph

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor

from ..utils.dependency import requires
from .keras_v3 import layer_handlers as v3_layer_handlers

T_kv3_handler = Callable[
    ['keras.Layer', Sequence['keras.KerasTensor'], Sequence['keras.KerasTensor']], tuple[dict[str, Any], ...]
]


def get_io_tensors(layer: 'keras.Layer', node_whitelist: set[int] | None = None):
    """Given a keras layer, return a list of tuples of input and output
    tensors. If the layer is called only once (i.e., layer is not used
    multiple times in the same model), the list will contain only one tuple.

    The layer must have been built before calling this function.

    Args:
        layer: The layer to get input and output tensors from.
        node_whitelist: If not None, only return tensors from nodes
            with ids in this set, used to filter out nodes that are not
            part of the model. Defaults to None.


    Returns:
        A list of tuples of input and output tensors. Each inner tuple
        contains two tuples: the first with input KerasTensors and the
        second with output KerasTensors.
    """

    in_nodes = layer._inbound_nodes
    if node_whitelist is not None:
        in_nodes = [node for node in in_nodes if id(node) in node_whitelist]

    ret: list[tuple[tuple['KerasTensor', ...], tuple['KerasTensor', ...]]] = []
    for node in in_nodes:
        in_tensors = tuple(node.arguments.keras_tensors)
        out_tensors = tuple(node.outputs)
        ret.append((in_tensors, out_tensors))
    return ret


def resolve_dependency_relation(model: 'keras.Model'):
    """Given a keras model, return the following information:
        - A list of input tensor names
        - A list of output tensor names
        - A list of (layer_name, input_tensor_names, output_tensor_names) tuples
        - A dictionary of tensor_name -> KerasTensor

    Args:
        model: The keras model to analyze.

    Returns:
        A tuple containing:
            - inp_tensor_names (tuple[str, ...]): A tuple of input tensor names.
            - out_tensor_names (tuple[str, ...]): A tuple of output tensor names.
            - layer_io (list[tuple[str, tuple[str, ...], tuple[str, ...]]]): A list of
                tuples, where each tuple contains the layer name, a tuple of its
                input tensor names, and a tuple of its output tensor names.
            - tensors (dict[str, KerasTensor]): A dictionary mapping tensor names
                to KerasTensor objects.
    """

    tensors: dict[str, 'KerasTensor'] = {}
    'tensor_name -> KerasTensor'
    depends_on: dict[str, tuple[str, ...]] = {}
    'tensor_name -> {tensor_name}'
    layer_io: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []
    'layer_name -> ((input_tensor_names), (output_tensor_names))'

    inputs = tuple(t.name for t in model.inputs)
    outputs = tuple(t.name for t in model.outputs)
    node_whitelist = {id(node) for v in model._nodes_by_depth.values() for node in v}

    for layer in model.layers:
        for in_tensors, out_tensors in get_io_tensors(layer, node_whitelist):
            in_tensor_names = tuple(t.name for t in in_tensors)
            out_tensor_names = tuple(t.name for t in out_tensors)
            for t in chain(in_tensors, out_tensors):
                tensors[t.name] = t
            for o_name in out_tensor_names:
                depends_on[o_name] = in_tensor_names
            layer_io.append((layer.name, in_tensor_names, out_tensor_names))

    return inputs, outputs, layer_io, tensors


class UniqueName:
    """Helper class to generate unique names for layers, if one being used multiple times."""

    def __init__(self):
        self.used_names: set[str] = set('input')
        # input is reserved in hls4ml, avoid conflict with it

    def next_name(self, name: str):
        i = 0
        if name in self.used_names:
            while f'{name}_{i}' in self.used_names:
                i += 1
            name = f'{name}_{i}'
        self.used_names.add(name)
        return name

    def __call__(self, name: str):
        return self.next_name(name)

    def reset(self):
        self.used_names.clear()


class KerasV3HandlerDispatcher:
    """Dispatcher class to handle different types of keras v3 layers."""

    def __init__(self, layer_handlers: dict[str, T_kv3_handler], allow_da_fallback=False, backend=None):
        self.allow_da_fallback = allow_da_fallback
        self.registry = layer_handlers
        self.backend = backend

    def __call__(
        self, layer: 'keras.Layer', in_tensors: Sequence['keras.KerasTensor'], out_tensors: Sequence['keras.KerasTensor']
    ) -> tuple[dict[str, Any], ...]:
        assert layer.built, f'Layer {layer.name} is not built'

        ret = self.v3_call(layer, in_tensors, out_tensors)
        if ret is not None:
            return ret
        ret = self.nested_model_call(layer, in_tensors, out_tensors)
        if ret is not None:
            return ret
        ret = self.time_distributed_call(layer, in_tensors, out_tensors)
        if ret is not None:
            return ret
        ret = self.fallback_handler(layer, in_tensors, out_tensors)
        if ret is not None:
            return ret

        msg = 'tried: DA Fallback' if self.allow_da_fallback else '(nothing)'
        raise ValueError(f'Layer {layer.__class__} not found in registry, and no fallback option succeeded. {msg}')

    def v3_call(
        self, layer: 'keras.layers.Layer', inp_tensors: Sequence['KerasTensor'], out_tensors: Sequence['KerasTensor']
    ):
        cls_name = layer.__class__.__name__
        module = layer.__module__
        key = f'{module}.{cls_name}'

        # keras v3 handlers
        handler = self.registry.get(key, None)
        handler = handler or self.registry.get(cls_name, None)

        if handler is None:
            return None

        handler.backend = self.backend

        return handler(layer, inp_tensors, out_tensors)

    def nested_model_call(
        self, layer: 'keras.layers.Layer', inp_tensors: Sequence['KerasTensor'], out_tensors: Sequence['KerasTensor']
    ):
        """Expand a Sequential or Functional model used as a layer into the layers it contains."""
        import keras
        from keras.src.models.functional import Functional

        if not isinstance(layer, (keras.Sequential, Functional)):
            return None

        layer_list, inner_inputs, inner_outputs, _ = parse_model_graph(layer, self)

        # Connect the inner model to the tensors of this call. The prefix keeps the inner tensors of several calls of
        # one model apart.
        tensor_names = dict(zip(inner_inputs, (t.name for t in inp_tensors)))
        tensor_names.update(zip(inner_outputs, (t.name for t in out_tensors)))
        prefix = out_tensors[0].name
        ret = []
        for conf in layer_list:
            if conf['class_name'] == 'InputLayer':
                continue
            for key in ('input_keras_tensor_names', 'output_keras_tensor_names'):
                conf[key] = [tensor_names.get(t, f'{prefix}/{t}') for t in conf[key]]
            ret.append(conf)
        return tuple(ret)

    def time_distributed_call(
        self, layer: 'keras.layers.Layer', inp_tensors: Sequence['KerasTensor'], out_tensors: Sequence['KerasTensor']
    ):
        """Convert a TimeDistributed layer, with the layer it wraps converted for a single time step."""
        import keras
        from keras.src.models.functional import Functional

        if not isinstance(layer, keras.layers.TimeDistributed):
            return None

        in_shape = list(inp_tensors[0].shape)
        out_shape = list(out_tensors[0].shape)
        wrapped = layer.layer
        if isinstance(wrapped, (keras.Sequential, Functional)):
            layer_list, input_layers, output_layers, _ = parse_keras_v3_model(
                wrapped, self.allow_da_fallback, backend=self.backend
            )
            wrapped_name = wrapped.name
        else:
            step_in = keras.KerasTensor([None] + in_shape[2:], name=f'{inp_tensors[0].name}_step')
            step_out = keras.KerasTensor([None] + out_shape[2:], name=f'{out_tensors[0].name}_step')
            layer_list = list(self(wrapped, [step_in], [step_out]))
            if len(layer_list) == 1:
                wrapped_layer = layer_list[0]
                layer_list = None
            else:
                # Several layers, such as a layer and its activation, are wrapped as a group after an input layer
                wrapped_name = f'{wrapped.name}_group'
                input_layer = {'class_name': 'InputLayer', 'name': f'{wrapped.name}_input', 'input_shape': in_shape[2:]}
                layer_list = [input_layer] + layer_list
                input_layers, output_layers = [input_layer['name']], [layer_list[-1]['name']]
        if layer_list is not None:
            wrapped_layer = {
                'class_name': 'LayerGroup',
                'name': wrapped_name,
                'layer_list': layer_list,
                'input_layers': input_layers,
                'output_layers': output_layers,
                'data_reader': None,
                'output_shape': out_shape[2:],
            }

        return (
            {
                'class_name': 'TimeDistributed',
                'name': layer.name,
                'input_keras_tensor_names': [t.name for t in inp_tensors],
                'output_keras_tensor_names': [t.name for t in out_tensors],
                'input_shape': [in_shape[1:]],
                'wrapped_layer': wrapped_layer,
                'output_shape': out_shape[1:],
                'n_time_steps': out_shape[1],
            },
        )

    def fallback_handler(
        self, layer: 'keras.layers.Layer', inp_tensors: Sequence['KerasTensor'], out_tensors: Sequence['KerasTensor']
    ):
        if not self.allow_da_fallback:
            return None
        try:
            ret = self.da_call(layer, inp_tensors, out_tensors)
            print(f'DA handler used for layer {layer.name} ({layer.__class__.__module__}.{layer.__class__.__name__}).')
            return ret
        except KeyError:
            pass  # missing DA handler
        except ImportError:
            print('alkaid not installed. Set `allow_da_fallback=False` to disable DA fallback.')
        return None

    @requires('da')
    def da_call(
        self, layer: 'keras.layers.Layer', inp_tensors: Sequence['KerasTensor'], out_tensors: Sequence['KerasTensor']
    ):
        import keras
        from alkaid.converter import trace_model
        from alkaid.trace import FVArrayInput, trace

        if len(out_tensors) > 1:
            n_out = len(out_tensors)
            cls_name = layer.__class__.__name__
            raise ValueError(f'DA combinational requires n_out=1, got {n_out=} for layer {layer.name} ({cls_name}).')

        input_shapes: list[list[int]] = [list(t.shape[1:]) for t in inp_tensors]  # type: ignore
        _model = keras.Model(inp_tensors, out_tensors)
        try:
            inp, out = trace_model(_model)  # When input bw can be determined automatically
        except (AssertionError, ValueError):
            inp = tuple(FVArrayInput(tuple(shape)).quantize(1, 32, 32) for shape in input_shapes)
            inp, out = trace_model(_model, inputs=inp)
        comb = trace(inp, out)
        input_names = [t.name for t in inp_tensors]
        output_names = [t.name for t in out_tensors]

        return (
            {
                'class_name': 'DACombinational',
                'da_comb_logic': comb,
                'name': layer.name,
                'input_keras_tensor_names': input_names,
                'output_keras_tensor_names': output_names,
                'original_type': layer.__class__.__name__,
                'input_shape': [list(t.shape[1:]) for t in inp_tensors],  # type: ignore
                'output_shape': list(out_tensors[0].shape[1:]),  # type: ignore
            },
        )


def parse_model_graph(model: 'keras.Model', dispatcher: KerasV3HandlerDispatcher):
    """Convert the layers of a keras model with the dispatcher, in an order in which each layer follows its inputs.

    Args:
        model: The keras model.
        dispatcher: The dispatcher that converts each layer.

    Returns:
        A tuple containing:
            - layer_list (list[dict[str, Any]]): The layer configurations, connected by keras tensor names.
            - model_inputs (tuple[str, ...]): The names of the input tensors of the model.
            - model_outputs (tuple[str, ...]): The names of the output tensors of the model.
            - tensors (dict[str, KerasTensor]): The tensors of the model by name.

    Raises:
        ValueError: If a circular dependency is detected.
    """

    import keras

    if isinstance(model, keras.Sequential):
        model = model._functional  # everything is functional under the hood lol

    model_inputs, model_outputs, dependency, tensors = resolve_dependency_relation(model)

    satisfied = set()

    unique_name = UniqueName()

    layer_list: list[dict[str, Any]] = []

    while any(t not in satisfied for t in model_outputs):
        # Until all tensors in the model are satisfied
        for i, (layer_name, in_tensor_names, out_tensor_names) in enumerate(dependency):
            if not all(t in satisfied for t in in_tensor_names):
                continue  # Skip layer if some inputs are not ready
            if all(t in satisfied for t in out_tensor_names):
                continue  # Skip layer if the outputs are already satisfied

            layer: 'keras.Layer' = model.get_layer(layer_name)
            inp_tensors = [tensors[t] for t in in_tensor_names]
            out_tensors = [tensors[t] for t in out_tensor_names]

            _configs = dispatcher(layer, inp_tensors, out_tensors)
            # Convert with the handler of the layer if there is one, else with a fallback

            # Prevent name conflicts. If a layer is used multiple times, add a suffix to the name.
            # At this stage connections between modules are recorded by i/o keras tensor names
            for _conf in _configs:
                _conf['name'] = unique_name(_conf['name'])

            layer_list.extend(_configs)  # Add the layer to the list
            satisfied.update(out_tensor_names)  # Mark the outputs as satisfied
            dependency.pop(i)
            break  # Restart the loop to add another layer
        else:
            # If no layer was added in the loop, then there is a circular dependency
            raise ValueError('Circular dependency detected')

    return layer_list, model_inputs, model_outputs, tensors


def parse_keras_v3_model(model: 'keras.Model', allow_da_fallback=True, backend=None):
    """Parse a keras model into a list of dictionaries, each
    representing a layer in the HLS model, and a list of input and
    output layer names.

    Args:
        model: keras.Model
        allow_da_fallback: Whether to allow fallback to DA combinational logic generation
            for unsupported layers. Defaults to True.
        backend: Name of the target backend, made available to the layer handlers
            as ``handler.backend``. Defaults to None.

    Returns:
        A tuple containing:
            - layer_list (list[dict[str, Any]]): A list of dictionaries,
                each representing a layer in the HLS model.
            - input_layer_names (list[str]): A list of input layer names.
            - output_layer_names (list[str]): A list of output layer names.
            - batch_output_shapes (list[list[int]]): A list of output shapes.

    Raises:
        ValueError: If a circular dependency is detected.
    """

    assert model.built, 'Model must be built before parsing'

    keras_v3_dispatcher = KerasV3HandlerDispatcher(v3_layer_handlers, allow_da_fallback, backend)

    layer_list, model_inputs, model_outputs, tensors = parse_model_graph(model, keras_v3_dispatcher)

    # Mark inputs[inp layer name] for ModelGraph to parse from i/o keras tensor names
    provides: dict[str, str] = {}  # tensor_name -> src_layer_name
    for conf in layer_list:
        for out_name in conf['output_keras_tensor_names']:
            provides[out_name] = conf['name']
        inputs = [provides[tname] for tname in conf['input_keras_tensor_names']]
        conf['inputs'] = inputs

    input_layer_names = [provides[tname] for tname in model_inputs]
    output_layer_names = [provides[tname] for tname in model_outputs]
    batch_output_shapes = [list(tensors[tname].shape) for tname in model_outputs]
    batch_output_shapes = [shape if shape != [None] else [1] for shape in batch_output_shapes]

    return layer_list, input_layer_names, output_layer_names, batch_output_shapes


def keras_v3_to_hls(config, allow_da_fallback):
    layer_list, input_layers, output_layers, _ = parse_keras_v3_model(
        config['KerasModel'], allow_da_fallback, backend=config['Backend']
    )
    return ModelGraph.from_layer_list(config, layer_list, input_layers, output_layers)


def get_supported_keras_layers():
    """Returns the list of Keras layers that the converter can parse.

    The returned list contains all Keras layers that can be parsed into the hls4ml internal representation. Support for
    computation of these layers may vary across hls4ml backends and conversion configuration.

    Returns:
        list: The names of supported Keras layers.
    """
    return sorted({key.split('.')[-1] for key in v3_layer_handlers})
