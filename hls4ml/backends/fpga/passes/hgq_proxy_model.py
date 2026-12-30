import copy
import warnings

import numpy as np

from hls4ml.backends.fpga.passes.clone import Clone
from hls4ml.backends.template import FunctionCallTemplate
from hls4ml.model.layers import Activation, Layer
from hls4ml.model.optimizer import OptimizerPass
from hls4ml.model.optimizer.passes.hgq_proxy_model import FixedPointQuantizer, UnaryLUT
from hls4ml.model.types import FixedPrecisionType, Source


def to_apfixed(k, b, i, RND, SAT):
    u = 'u' if k == 0 else ''
    return f'ap_{u}fixed<{b},{i},AP_{RND},AP_{SAT}>'


def to_acfixed(k, b, i, RND, SAT):
    k = 'false' if k == 0 else 'true'
    return f'ac_fixed<{b},{i},{k},AC_{RND},AC_{SAT}>'


def acfixed_1bit_mask(idx, k, i, RND, SAT):
    """ac_fixed needs at least two bits, so quantize to a 2-bit type with the same step and select the 1-bit value"""
    t = f'{to_acfixed(k, 2, i + 1, RND, SAT)}(inp[{idx}])'
    value = float(-(2.0 ** (i - 1)) if k else 2.0 ** (i - 1))
    if SAT == 'WRAP':
        cond = f'{t}[0]'
    elif k:
        cond = f'{t} < 0'
    else:
        cond = f'{t} != 0'
    return f'out[{idx}] = ({cond}) ? {value!r} : 0.0;'


def generate_mask_fn(
    name: str, shape: tuple[int, ...], k: np.ndarray, b: np.ndarray, i: np.ndarray, RND: str, SAT: str, backend: str
) -> str:
    """Generate heterogeneous quantization mask function, ONLY works for IOType=io_parallel"""
    assert k.shape[0] == b.shape[0] == i.shape[0] == 1
    if backend.lower() not in ('altera', 'vivado', 'vitis', 'vivadoaccelerator', 'coyote'):
        raise NotImplementedError(f'The {backend} backend does not support heterogeneous quantization (layer {name})')
    Ks, Bs, Is = k[0], b[0], i[0]
    Ks, Bs, Is = np.broadcast_to(Ks, shape), np.broadcast_to(Bs, shape), np.broadcast_to(Is, shape)
    Ks, Bs, Is = Ks.ravel(), Bs.ravel(), Is.ravel()
    masks = []
    to_fixed = to_acfixed if backend.lower() == 'altera' else to_apfixed
    for idx, (k, b, i) in enumerate(zip(Ks, Bs, Is)):
        if b <= 0:
            # b <= 0 means nothing is representable: the channel is a constant zero
            fn = f'out[{idx}] = 0;'
        elif b == 1 and to_fixed is to_acfixed:
            fn = acfixed_1bit_mask(idx, k, i, RND, SAT)
        else:
            fn = f'out[{idx}] = {to_fixed(k, b, i, RND, SAT)}(inp[{idx}]);'
        masks.append(f'    {fn}')
    body = '\n'.join(masks)
    arguments = 'input_t *inp, output_t *out' if backend.lower() != 'altera' else 'input_t &inp, output_t &out'
    mask_fn = f"""
template<typename input_t, typename output_t>
void {name}({arguments}) {{
    {'#pragma HLS INLINE' if backend.lower() != 'altera' else ''}

{body}
}}
"""
    return mask_fn


class ProcessFixedPointQuantizerLayer(OptimizerPass):
    def match(self, node: Layer):
        return isinstance(node, FixedPointQuantizer)

    def transform(self, model, node: FixedPointQuantizer):

        if model.config.config['IOType'] != 'io_parallel':
            if model.config.config['Backend'].lower() != 'altera':
                raise NotImplementedError(
                    'Heterogenous quantization for activations is only supported with IOType=io_parallel'
                )

            # io_stream carries one type per tensor, so retype the input to one type that holds every element.
            k, b, i = (np.asarray(x) for x in node.mask_kbi)
            if np.all(b <= 0):
                raise NotImplementedError(
                    f'{node.name}: the quantizer has total bitwidth <= 0 everywhere and outputs a constant zero, which '
                    'one io_stream type cannot carry. Use IOType=io_parallel.'
                )
            if np.all(b == 1) and all(np.unique(x).size == 1 for x in (k, i)):
                raise NotImplementedError(
                    f'{node.name}: the quantizer has 1 bit, and its input can exceed that. ac_fixed has no 1-bit type, so '
                    'the values would not saturate or wrap correctly. Use IOType=io_parallel.'
                )
            signed = bool(np.any(k))
            # unsigned elements need one more bit when turned to signed since i includes sign bit
            i_val = int(np.max(i + signed - k))
            f_val = int(np.max(b - i))
            b_val = max(i_val + f_val, 2)
            i_val += b_val - (i_val + f_val)  # widen with integer bits to keep the step

            precision = FixedPrecisionType(b_val, i_val, signed, node.RND, node.SAT)
            if any(np.unique(x).size > 1 for x in node.mask_kbi):
                warnings.warn(
                    f'{node.name}: heterogeneous quantization is not supported with io_stream, so the input is quantized '
                    f'to the single type {precision} and the output is no longer bit-exact.',
                    stacklevel=1,
                )

            if isinstance(node.get_input_node(), Clone):
                # clone outputs share one type so retyping here changes the other branch too, use a linear cast instead
                attributes = copy.copy(node.attributes)
                attributes['activation'] = 'linear'
                attributes['table_size'] = -1
                attributes['table_t'] = FixedPrecisionType(1, 0)
                attributes['result_t'] = precision
                linear = Activation(model, node.name, attributes, node.inputs, node.outputs)
                linear.get_output_variable().type.precision = precision
                model.replace_node(node, linear)
            else:
                node.get_input_variable().type.precision = precision
                model.remove_node(node)
            return True
        else:
            backend = model.config.config['Backend']
            name = node.name

            assert node.mask_kbi is not None
            k, b, i = node.mask_kbi
            RND = node.RND
            SAT = node.SAT
            mask_fn: str = generate_mask_fn(name, node.get_input_variable().shape, k, b, i, RND, SAT, backend)

            node.set_attr('mask_fn_codegen', Source(mask_fn))


class ProcessFixedPointQuantizerCall(FunctionCallTemplate):
    def __init__(self):
        super().__init__(FixedPointQuantizer, include_header=[])
        self.template = '{namespace}::{name}<{input_t}, {output_t}>({input}, {output});'

    def format(self, node):
        params = self._default_function_params(node)
        namespace = node.model.config.writer_config.get('Namespace', None) or 'nnet'
        params['namespace'] = namespace

        return self.template.format(**params)


class ProcessUnaryLUTCall(FunctionCallTemplate):
    def __init__(self):
        super().__init__(UnaryLUT, include_header=[])
        self.template = 'nnet::unary_lut<{input_t}, {output_t}, {config}>({input}, {output}, {table});'
        self.include_header = [
            'nnet_utils/nnet_activation.h',
            'nnet_utils/nnet_activation_stream.h',
        ]

    def format(self, node):
        params = self._default_function_params(node)
        params['config'] = f'unary_lut_config{node.index}'
        params['table'] = node.get_weights('table').name

        return self.template.format(**params)
