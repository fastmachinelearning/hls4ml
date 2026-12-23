import re
import typing
from copy import copy
from warnings import warn

import numpy as np

from hls4ml.model.attributes import Attribute, TypeAttribute, WeightAttribute
from hls4ml.model.layers import Activation, Layer, Reshape, Transpose, register_layer
from hls4ml.model.optimizer import OptimizerPass, register_pass
from hls4ml.model.types import FixedPrecisionType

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
            if (
                config['Backend'].lower() == 'altera'
                and config['IOType'] == 'io_parallel'
                and int(node.mask_kbi[1].ravel()[0]) == 1
            ):
                # ac_fixed has no 1-bit type, so keep the quantizer to reproduce 1-bit rounding and saturation exactly
                return False
            return True

        if isinstance(node, Activation):
            return node.get_attr('activation') == 'linear' and node.get_attr('trusted', False)

        return False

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

    def transform(self, model: 'ModelGraph', node: FixedPointQuantizer):
        from hls4ml.model.optimizer.passes.bit_exact import get_input_layers, get_output_layers

        if isinstance(node, FixedPointQuantizer):
            # Rounding and saturation for FixedPointQuantizer are applied in generated code, thus not reflected in result_t.
            if node.RND == 'TRN' and node.SAT == 'WRAP':
                precision: FixedPrecisionType = copy(node.get_output_variable().type.precision)
            else:
                k, b, i = node.mask_kbi
                k, b, i = bool(k.ravel()[0]), max(int(b.ravel()[0]), 1), int(i.ravel()[0])
                precision = FixedPrecisionType(b, i, k, node.RND, node.SAT)
        else:
            precision = copy(node.get_output_variable().type.precision)

        inp_layer = get_input_layers(node)[0]
        can_fuse = len(get_output_layers(inp_layer)) == 1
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


def register_hgq_proxy_model():
    register_layer('FixedPointQuantizer', FixedPointQuantizer)
    register_layer('UnaryLUT', UnaryLUT)
    register_pass('fuse_fixed_point_quantizer', FuseFixedPointQuantizer)
