import re
import typing
from copy import copy
from warnings import warn

import numpy as np
from quantizers import get_fixed_quantizer_np

from hls4ml.model.attributes import Attribute, TypeAttribute, WeightAttribute
from hls4ml.model.layers import Activation, Concatenate, Layer, Reshape, Transpose, register_layer
from hls4ml.model.optimizer import OptimizerPass, register_pass
from hls4ml.model.types import FixedPrecisionType, RoundingMode, UnspecifiedPrecisionType

if typing.TYPE_CHECKING:
    from hls4ml.model import ModelGraph

re_purge_prefix = re.compile(r'(?<!\w)(?:ap_|ac_)', re.IGNORECASE)
re_parse_fixed = re.compile(r'\s*(u?)fixed<([^>]+)>\s*', re.IGNORECASE)


class FixedPointQuantizer(Layer):
    def initialize(self):
        inp = self.get_input_variable()
        shape = inp.shape
        self.add_output_variable(shape)
        self.set_attr('n_in', self.get_input_variable().size())
        self.overrides = self.attributes['overrides']
        self.fusible = self.attributes['fusible']
        self.SAT, self.RND = self.attributes['SAT'], self.attributes['RND']
        self.mask_kbi = self.attributes['mask_kbi']


class UnaryLUT(Layer):
    _expected_attributes = [
        Attribute('n_in'),
        TypeAttribute('table_t', default=FixedPrecisionType(18, 8, True)),
        WeightAttribute('table'),
    ]

    def initialize(self):
        inp = self.get_input_variable()
        shape = inp.shape
        self.add_output_variable(shape)
        self.set_attr('n_in', inp.size())
        self.table = self.attributes['table_data']
        self.attributes['table_size'] = len(self.table)

        self.add_weights_variable(name='table')


def userconf_ifdef(key: str, layer_name: str, model):
    hls_config: dict = model.config.config['HLSConfig']
    if key == 'parallelization_factor':
        # A parallelization factor set for the layer type also overrides the proxy model. Other keys are not looked up
        # there, because configurations made with granularity='type' give every layer type a precision.
        type_conf = hls_config.get('LayerType', {}).get(model.graph[layer_name].class_name, None)
        if type_conf and 'ParallelizationFactor' in type_conf:
            return True
    layer_confs: dict = hls_config.get('LayerName', None)
    if not layer_confs:
        return False
    layer_conf = layer_confs.get(layer_name, None)
    if not layer_conf:
        return False
    # return key in layer_conf # Ideal case. Not for now.
    if key.endswith('_t') and key != 'table_t':
        # table_t cannot be defined in Precision, for some reason.
        # On the other hand, result_t, weight_t, bias_t, accum_t cannot be declared explicitly outside Precision, for now.
        # However, still assume that they can be defined explicitly outside Precision.
        precision_conf = layer_conf.get('Precision', None)
        if not precision_conf:
            return key in layer_conf
        return key[:-2] in precision_conf or key in layer_conf

    if key == 'parallelization_factor':
        # Irregular config key name.
        return 'ParallelizationFactor' in layer_conf

    return key in layer_conf


q_kifRS_t = tuple[np.ndarray, np.ndarray, np.ndarray, str, str]


class FuseFixedPointQuantizer(OptimizerPass):
    def match(self, node: Layer):
        if not node.attributes.get('bit_exact_transformed', False):
            return False

        if isinstance(node, FixedPointQuantizer):
            if not all(np.unique(x).size == 1 for x in node.mask_kbi):
                return False
            if int(node.mask_kbi[1].ravel()[0]) <= 0:
                # No bits left: the output is constant zero, which no fixed-point type can carry, so keep the
                # quantizer, which writes the zeros itself
                return False
            config = node.model.config.config
            backend = config['Backend'].lower()
            if int(node.mask_kbi[1].ravel()[0]) == 1 and backend in ('altera', 'catapult'):
                # ac_fixed has no 1-bit type, so keep the quantizer to reproduce 1-bit rounding and saturation exactly.
                # Only Altera with io_parallel can do that. The others refuse the quantizer later, so fuse it if the type
                # with one more bit gives the same values
                can_keep = backend == 'altera' and config['IOType'] == 'io_parallel'
                return not can_keep and not self.exceeds_one_bit(node)
            return True

        if isinstance(node, Activation):
            return node.get_attr('activation') == 'linear' and node.get_attr('trusted', False)

        return False

    def exceeds_one_bit(self, node: FixedPointQuantizer) -> bool:
        """Does a second integer bit change any value of this 1-bit quantizer? It does if an input rounds to a value outside
        the 1-bit type, which has to saturate or wrap. False if the range isn't known, because the inputs of the model have
        no type of their own."""
        low, high = node.input_range
        if high >= 2.0**126:
            return False
        k, _, i = (int(x.ravel()[0]) for x in node.mask_kbi)
        f = 1 - i
        # With two more integer bits, saturation can't hide a value that is outside the type
        low, high = get_fixed_quantizer_np(node.RND, 'SAT')(np.array([low, high]), 1, i - k + 2, f)
        too_low = low < -k * 2.0**-f and (k == 1 or node.SAT == 'WRAP')  # Unsigned types all saturate to zero
        return bool(too_low or high > (1 - k) * 2.0**-f)

    def propagate(self, node: Layer, precision: FixedPrecisionType):
        from hls4ml.model.optimizer.passes.bit_exact import get_input_layers, get_output_layers

        if node.attributes.get('_result_t_propagated', False):
            msg = f'result_t for {node.name} propagated multiple times. \
                Bit-exactness may be compromised. Avoid using consecutive quantizers in your model.'
            warn(msg, stacklevel=1)

        node.get_output_variable().type.precision = precision
        node.attributes['result_t'].precision = precision
        node.attributes['_result_t_propagated'] = True

        if not isinstance(node, (Reshape, Transpose)):
            return node

        inp_layer = get_input_layers(node)[0]
        can_propagate = len(get_output_layers(inp_layer)) == 1

        if not can_propagate:
            return node

        new_precision = copy(precision)
        precision.saturation_bits = 0
        precision.rounding_mode = 'TRN'
        precision.saturation_mode = 'WRAP'
        self.propagate(inp_layer, new_precision)

    def can_round_inputs(self, layer: Layer, precision: FixedPrecisionType) -> bool:
        """A concatenation, maximum or minimum rounds each input from its own type, if the result type rounds. ap_fixed can't
        do that if half a step is above the highest bit of the input. It can always round their output, whose type fits all
        inputs."""
        from hls4ml.model.optimizer.passes.bit_exact import get_input_layers

        def source(layer):  # Reshapes get the type of their input later
            return source(get_input_layers(layer)[0]) if isinstance(layer, (Reshape, Transpose)) else layer

        layer = source(layer)
        copies_inputs = isinstance(layer, Concatenate) or str(layer.get_attr('op')).lower() in ('maximum', 'minimum')
        if precision.rounding_mode == RoundingMode.TRN or not copies_inputs:
            return True
        inputs = [source(inp).get_output_variable().type.precision for inp in get_input_layers(layer)]
        return -precision.fractional <= min(inp.integer for inp in inputs)

    def transform(self, model: 'ModelGraph', node: FixedPointQuantizer):
        from hls4ml.model.optimizer.passes.bit_exact import get_input_layers, get_output_layers

        if isinstance(node, FixedPointQuantizer):
            # Rounding and saturation for FixedPointQuantizer are applied in generated code, thus not reflected in result_t.
            k, b, i = node.mask_kbi
            k, b, i = bool(k.ravel()[0]), max(int(b.ravel()[0]), 1), int(i.ravel()[0])
            precision = FixedPrecisionType(b, i, k, node.RND, node.SAT)
            if node.RND == 'TRN' and node.SAT == 'WRAP':
                # The next layers may need fewer bits than the quantizer has. But if one of several outputs is always zero,
                # the variable can also have more bits, and then the other outputs would not wrap or truncate correctly.
                output_t = node.get_output_variable().type.precision
                if output_t.integer <= i and output_t.fractional <= b - i:
                    precision = copy(output_t)
        else:
            precision = copy(node.get_output_variable().type.precision)

        inp_layer = get_input_layers(node)[0]
        can_fuse = len(get_output_layers(inp_layer)) == 1 and self.can_round_inputs(inp_layer, precision)
        attributes = copy(node.attributes)
        attributes['activation'] = 'linear'
        attributes['table_size'] = -1
        attributes['table_t'] = FixedPrecisionType(1, 0)
        attributes['result_t'] = precision
        if not can_fuse:
            linear = Activation(model, node.name, attributes, node.inputs, node.outputs)
            linear.get_output_variable().type.precision = precision
            model.replace_node(node, linear)
        else:
            self.propagate(inp_layer, precision)
            model.remove_node(node)
        return True


class EnforceProxyModelEmbeddedConfig(OptimizerPass):
    def match(self, node: Layer):
        if not isinstance(node, FixedPointQuantizer):
            return False
        if not node.overrides:
            return False
        return True

    def transform(self, model, node: FixedPointQuantizer):
        if 'layers' not in node.overrides:
            return False

        graph_changed = False
        layers = node.overrides['layers']
        for name, conf in layers.items():
            conf: dict[str, str]
            name: str
            if name not in model.graph:
                # Some layer may be removed by other passes. (e.g. Final flatten layer)
                continue
            target_node: Layer = model.graph[name]

            # Invoke automatic precision derivation for pooling layers accum_t, if undefined.
            if 'pool' in target_node.__class__.__name__.lower():
                if not userconf_ifdef('accum_t', name, model):
                    target_node.attributes['accum_t'].precision = UnspecifiedPrecisionType()

            for k, v in conf.items():
                if userconf_ifdef(k, name, model):
                    warn(
                        f'Config key {k} is defined in hls_config for layer {name} by user. Proxy model config is ignored.',
                        stacklevel=1,
                    )
                    continue

                if k.endswith('_t'):
                    continue  # Handled in bit-exact flow.
                elif k in target_node.attributes:
                    target_node.set_attr(k, v)
                elif k == 'parallelization_factor':
                    target_node.set_attr(k, int(v))

            if linear_node := model.graph.get(f'{name}_linear'):
                # Proxy model does not assume any extra linear layer.
                # Purge them on sight
                model.remove_node(linear_node)
                graph_changed = True

        return graph_changed


def register_hgq_proxy_model():
    register_layer('FixedPointQuantizer', FixedPointQuantizer)
    register_layer('HGQ>FixedPointQuantizer', FixedPointQuantizer)
    register_layer('UnaryLUT', UnaryLUT)
    register_layer('HGQ>UnaryLUT', UnaryLUT)
    register_pass('enforce_proxy_model_embedded_config', EnforceProxyModelEmbeddedConfig)
    register_pass('fuse_fixed_point_quantizer', FuseFixedPointQuantizer)
