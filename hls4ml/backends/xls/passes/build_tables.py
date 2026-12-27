# Typing imports
from __future__ import annotations  # makes all annotations into strings

import math
import sys
import warnings
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING, Literal

from hls4ml.backends.xls.xls_types import (
    XLSFixedPointDefinition,
    XLSFixedPointPrecisionDefinitionBase,
    XLSLookupTableDefinition,
    float_to_significand,
)
from hls4ml.model.optimizer import OptimizerPass

if TYPE_CHECKING:
    from hls4ml.model.graph import ModelGraph
    from hls4ml.model.layers import Layer


class LookupTableRange(Enum):
    FULL = 1
    NON_NEGATIVE = 2
    NEGATIVE = 3
    NON_POSITIVE = 4


def build_table(
    name: str,
    func: Callable[[float], float],
    table_size: int,
    input_precision: XLSFixedPointPrecisionDefinitionBase,
    output_precision: XLSFixedPointPrecisionDefinitionBase,
    table_range: LookupTableRange,
    clamp_top: bool = False,
    midpoint: bool = False,
    exact_at: float | None = None,
) -> XLSLookupTableDefinition:
    # Hereafter 'raw' means operations with significand values, i.e.
    # raw_x == x.significand == int(x * 2**precision.fractional)

    raw_to_float = 2**input_precision.xls_binary_exponent

    def raw_func(raw_x: int) -> int:
        return float_to_significand(func(raw_x * raw_to_float), output_precision)

    def raw_entry(raw_x: int, raw_step: int) -> int:
        # With midpoint, an entry is the value in the middle of the inputs that share it, except at exact_at
        if midpoint and raw_x * raw_to_float != exact_at:
            return raw_func(raw_x + raw_step // 2)
        return raw_func(raw_x)

    raw_minus_inf = XLSFixedPointDefinition.min_value(input_precision).significand
    raw_plus_inf = XLSFixedPointDefinition.max_value(input_precision).significand
    match table_range:
        # x = -inf..+inf
        case LookupTableRange.FULL:
            raw_original_x_min = raw_minus_inf
            raw_original_x_max = raw_plus_inf
        # x = 0..+inf
        case LookupTableRange.NON_NEGATIVE:
            raw_original_x_min = 0
            raw_original_x_max = raw_plus_inf
        # x = -inf..0
        case LookupTableRange.NEGATIVE:
            raw_original_x_min = raw_minus_inf
            raw_original_x_max = -1
        # x = -inf..0, including 0
        case LookupTableRange.NON_POSITIVE:
            raw_original_x_min = raw_minus_inf
            raw_original_x_max = 0

    raw_x_min = raw_original_x_min
    raw_x_max = raw_original_x_max

    # Build input range for lookup table.
    # If the function saturates at the table edges,
    # we adjust the range to account for that.
    recompute_range = True
    while recompute_range:
        if raw_x_min == raw_x_max:
            # The output precision makes the function constant over the range
            raw_log2_step = 0
            raw_range = [raw_x_min]
            break
        # Every entry covers a whole step, including the last one
        raw_log2_step = math.ceil(math.log2((raw_x_max - raw_x_min + 1) / table_size))
        if raw_log2_step < 0:
            raw_log2_step = 0
        raw_step = 2**raw_log2_step
        f_min = raw_entry(raw_x_min, raw_step)
        f_max = raw_entry(raw_x_max, raw_step)
        raw_range = list(range(raw_x_min, raw_x_max + 1, raw_step))

        recompute_range = False
        for x in raw_range[1:]:
            if raw_entry(x, raw_step) == f_min:
                raw_x_min = x
                recompute_range = True
            else:
                break
        for x in reversed(raw_range[:-1]):
            if x < raw_x_min:
                break
            if raw_entry(x, raw_step) == f_max:
                raw_x_max = x
                recompute_range = True

    if raw_x_min != raw_original_x_min or raw_x_max != raw_original_x_max:
        warnings.warn(
            f'Lookup table {name} range has been reduced to account for saturation at the table edges. '
            f'The original significand range was {raw_original_x_min}..{raw_original_x_max}, '
            f'and the adjusted range is {raw_x_min}..{raw_x_max}.',
            stacklevel=1,
        )

    # For a monotonic function that does not saturate, a table over the whole input range can be too coarse.
    # With clamp_top, the step is the one with the smallest lookup error, counting that the inputs above
    # the end of the table get its last value.
    if clamp_top:

        def max_error(log2_step: int) -> int:
            step = 2**log2_step
            xs = range(raw_x_min, min(raw_x_min + (table_size - 1) * step, raw_x_max) + 1, step)
            ends = [x + step - 1 for x in xs[:-1]] + [raw_x_max]
            return max(abs(raw_func(end) - raw_func(x)) for x, end in zip(xs, ends))

        raw_log2_step = min(range(raw_log2_step, -1, -1), key=max_error)
        raw_step = 2**raw_log2_step
        raw_range = list(range(raw_x_min, min(raw_x_min + (table_size - 1) * raw_step, raw_x_max) + 1, raw_step))
        if raw_range[-1] < raw_x_max:
            warnings.warn(
                f'Lookup table {name} ends at significand {raw_range[-1]} instead of {raw_x_max}; '
                'larger inputs get its last value.',
                stacklevel=1,
            )
            raw_x_max = raw_range[-1]

    if len(raw_range) < table_size:
        warnings.warn(f'Lookup table {name} size has been reduced from {table_size} to {len(raw_range)}.', stacklevel=1)

    assert 0 < len(raw_range) <= table_size
    assert raw_range[0] == raw_x_min >= raw_original_x_min
    assert raw_range[-1] <= raw_x_max <= raw_original_x_max

    return XLSLookupTableDefinition(
        name=name,
        input_precision=input_precision,
        output_precision=output_precision,
        x_min=XLSFixedPointDefinition(significand=raw_x_min, precision=input_precision),
        log2_step=raw_log2_step + input_precision.xls_binary_exponent,
        raw_table=[raw_entry(x, 2**raw_log2_step) for x in raw_range],
    )


def build_softmax_tables(node: Layer) -> list[XLSLookupTableDefinition]:
    table_size = int(node.get_attr('table_size'))
    exp_table_size = int(node.get_attr('exp_table_size', table_size))
    inv_table_size = int(node.get_attr('inv_table_size', table_size))
    implementation = node.get_attr('implementation', 'stable')
    input_precision = node.get_input_variable().type.precision

    EXP_ARG_MAX = math.log(sys.float_info.max)
    match implementation:
        case 'stable':
            exp_in = node.get_attr('inp_norm_t').precision
            exp_name = 'EXP_NEG_TABLE'

            def exp_func(x):
                return math.exp(-x)

            # Arguments of exp_func are (x_max - x_i) > 0
            exp_table_range = LookupTableRange.NON_NEGATIVE
        case 'latency':
            exp_in = input_precision
            exp_name = 'EXP_TABLE'

            def exp_func(x):
                # avoid OverflowError
                if x > EXP_ARG_MAX:
                    return sys.float_info.max
                return math.exp(x)

            # Arguments of exp_func are x_i, which can be both positive and negative
            exp_table_range = LookupTableRange.FULL
        case _:
            raise ValueError(f'Unknown softmax implementation={implementation}')

    exp_out = node.get_attr('exp_table_t').precision
    inv_in = node.get_attr('inv_inp_t').precision
    inv_out = node.get_attr('inv_table_t').precision
    inv_name = 'INV_TABLE'

    def inv_func(x):
        if x == 0:
            return inv_out.max
        return 1.0 / x

    exp_table = build_table(
        name=exp_name,
        func=exp_func,
        table_size=exp_table_size,
        input_precision=exp_in,
        output_precision=exp_out,
        table_range=exp_table_range,
        # As in the C++ reference. The kernel handles the exact exp(0) of the maximum.
        midpoint=implementation == 'stable',
    )
    inv_table = build_table(
        name=inv_name,
        func=inv_func,
        table_size=inv_table_size,
        input_precision=inv_in,
        output_precision=inv_out,
        # We're inverting sum of exponents, which is always non-negative.
        table_range=LookupTableRange.NON_NEGATIVE,
        # The sum is exactly 1 when only the maximum contributes
        midpoint=implementation == 'stable',
        exact_at=1.0,
    )
    return [exp_table, inv_table]


def build_activation_table(node: Layer) -> XLSLookupTableDefinition:
    activation = node.get_attr('activation').lower()
    table_name = f'{activation.upper()}_TABLE'
    clamp_top = False
    match activation:
        case 'elu':
            table_range = LookupTableRange.NEGATIVE
            alpha = node.get_attr('activ_param')

            def func(x):
                assert x < 0, f'Building ELU table only for x < 0, got {x}'
                return alpha * math.expm1(x)
        case 'selu':
            table_range = LookupTableRange.NEGATIVE
            alpha = 1.6732632423543772848170429916717
            scale = 1.0507009873554804934193349852946

            def func(x):
                assert x < 0, f'Building ELU table only for x < 0, got {x}'
                return scale * alpha * math.expm1(x)
        case 'softplus':
            # softplus(x) = x + softplus(-x) for x > 0
            table_range = LookupTableRange.NON_POSITIVE

            def func(x):
                assert x <= 0, f'Building softplus table only for x <= 0, got {x}'
                return math.log1p(math.exp(x))
        case 'softsign':
            table_range = LookupTableRange.NON_NEGATIVE
            clamp_top = True

            def func(x):
                return x / (1 + abs(x))
        case 'tanh':
            table_range = LookupTableRange.NON_NEGATIVE

            def func(x):
                return math.tanh(x)
        case 'sigmoid':
            table_range = LookupTableRange.FULL

            def func(x):
                # 1 / (1 + exp(-x)), avoid overflow
                if x < 0:
                    z = math.exp(x)
                    return z / (1.0 + z)
                return 1.0 / (1.0 + math.exp(-x))
        case _:
            raise ValueError(f'Unknown activation={activation}')

    match table_range:
        case LookupTableRange.FULL:
            pass
        case LookupTableRange.NON_NEGATIVE:
            table_name += '_NON_NEGATIVE'
        case LookupTableRange.NEGATIVE:
            table_name += '_NEGATIVE'
        case LookupTableRange.NON_POSITIVE:
            table_name += '_NON_POSITIVE'

    return build_table(
        name=table_name,
        func=func,
        table_size=int(node.get_attr('table_size')),
        input_precision=node.get_input_variable().type.precision,
        output_precision=node.get_output_variable().type.precision,
        table_range=table_range,
        clamp_top=clamp_top,
    )


class BuildTables(OptimizerPass):
    """Builds attributes that store the softmax and multiplication inverse for the approximation
    of the Softmax function.
    """

    def match(self, node: Layer) -> bool:
        match node.class_name:
            case 'Softmax':
                return node.get_attr('implementation', 'stable') != 'argmax'
            case 'Activation':
                return node.get_attr('activation').lower() in ['selu', 'softplus', 'softsign', 'tanh', 'sigmoid']
            case 'ParametrizedActivation':
                return node.get_attr('activation').lower() in ['elu', 'prelu']
            case _:
                return False

    def transform(self, model: ModelGraph, node: Layer) -> Literal[False]:
        lookup_tables = node.get_attr('lookup_tables', [])
        match node.class_name:
            case 'Softmax':
                lookup_tables += build_softmax_tables(node)
            case 'Activation':
                lookup_tables.append(build_activation_table(node))
            case 'ParametrizedActivation':
                lookup_tables.append(build_activation_table(node))
            case _:
                raise ValueError(f'Unknown layer type: {node.class_name}')

        node.set_attr('lookup_tables', lookup_tables)
        return False
