"""BitExact must not change the values of a quantizer when it narrows the type of the quantizer."""

from pathlib import Path

import keras
import numpy as np
import pytest

if keras.__version__ < '3.0.0':
    pytest.skip('This test requires keras 3.0.0 or higher', allow_module_level=True)

from hgq.config import QuantizerConfig
from hgq.layers import QDense, QUnaryFunctionLUT
from hgq.quantizer import Quantizer

from hls4ml.converters import convert_from_keras_model

test_root_path = Path(__file__).parent

# Vivado isn't tested, because it uses the same fixed-point types as Vitis
pytestmark = pytest.mark.parametrize('backend', ['Vitis', 'Altera', 'Catapult', 'XLS'])

# Most rules don't depend on the io_type, so most tests only use io_parallel
io_types = pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])


def known_failure(test, case, backend, io_type):
    """The error and the reason if a backend can't pass a case yet"""
    if case & {'sat_lower', 'own_first', 'trn_zero', 'rnd_zero', 'rnd_inf'} and (backend, io_type) in (
        ('Altera', 'io_stream'),
        ('Catapult', 'io_parallel'),
        ('Catapult', 'io_stream'),
    ):
        return NotImplementedError, 'ac_fixed has no 1-bit type, so a quantizer that saturates or wraps to 1 bit is refused'
    if test == 'test_bit_exact_lookup_table' and backend != 'Vitis':
        return NotImplementedError, f'{backend} has no layer for lookup tables'
    if test == 'test_bit_exact_type_between_layers_own' and backend in ('Catapult', 'XLS'):
        return NotImplementedError, f"{backend} has no layer for quantizers that can't be fused"
    always_zero = test in ('test_bit_exact_zero_merge_input', 'test_bit_exact_zero_outputs_next_layer')
    if backend == 'XLS' and (always_zero or 'shared_first' in case):
        return NotImplementedError, "XLS can't keep a bit in a quantizer that is always zero, because of its unsigned types"
    if backend == 'XLS' and case & {'wrap_negative', 'negative', 'own_first', 'unsigned'}:
        # XLS stores an unsigned type as a signed one with one more bit
        return AssertionError, "XLS doesn't wrap or saturate to the range of an unsigned type"
    return None


@pytest.fixture(autouse=True)
def skip_or_xfail(request, backend):
    io_type = request.node.callspec.params.get('io_type', 'io_parallel')
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    failure = known_failure(request.node.originalname, set(request.node.callspec.id.split('-')), backend, io_type)
    if failure:
        request.node.add_marker(pytest.mark.xfail(raises=failure[0], reason=failure[1], strict=True))


def quantizer(k, i, f, overflow_mode='SAT', round_mode='RND'):
    """A quantizer with one type for all its outputs, with k sign bits, i integer bits and f fractional bits"""
    return QuantizerConfig(
        'kif', 'datalane', k0=k, i0=i, f0=f, round_mode=round_mode, overflow_mode=overflow_mode, heterogeneous_axis=()
    )


def dense(kernel, out_quantizer=None, in_quantizer=None, bias=None):
    """A dense layer with weights for (inputs, outputs), and with quantizers only where they are given"""
    kernel = np.array(kernel, dtype=np.float32)
    weights = QuantizerConfig('kif', 'weight', k0=1, i0=4, f0=8, heterogeneous_axis=())
    return QDense(
        kernel.shape[1],
        use_bias=bias is not None,
        kernel_initializer=keras.initializers.Constant(kernel),
        bias_initializer=keras.initializers.Constant(0 if bias is None else bias),
        enable_iq=in_quantizer is not None,
        enable_oq=out_quantizer is not None,
        iq_conf=in_quantizer,
        kq_conf=weights,
        bq_conf=weights,
        oq_conf=out_quantizer,
    )


def sequential(*layers):
    return keras.Sequential([keras.Input(layers[0].kernel_initializer.value.shape[:1]), *layers])


def check_all_values(output_dir, model, in_kif, backend, out_width=None, io_type='io_parallel'):
    """Compares the outputs for all the values of the input type, and the width of the output type"""
    k, i, f = in_kif
    values = np.arange(-k * 2.0**i, 2.0**i, 2.0**-f, dtype=np.float32)
    n_in = model.input_shape[-1]
    data = np.stack(np.meshgrid(*[values] * n_in), axis=-1).reshape(-1, n_in)
    r_keras = np.array(model(data))

    model_hls = convert_from_keras_model(model, output_dir=output_dir, backend=backend, io_type=io_type)
    model_hls.compile()
    r_hls = model_hls.predict(data).reshape(r_keras.shape)

    np.testing.assert_array_equal(r_hls, r_keras)
    if out_width is not None:
        assert model_hls.get_output_variables()[0].type.precision.width == out_width


# (k, i, f) of the input and output quantizers of a layer that doesn't change its input
@io_types
@pytest.mark.parametrize(
    'overflow_mode, in_kif, out_kif, out_width',
    [
        # The largest output is 1.9375, which needs all 4 fractional bits
        pytest.param('SAT', (1, 3, 2), (1, 1, 4), 6, id='sat_upper'),
        # The largest output is 0, but the lowest is -0.5, which needs the fractional bit
        pytest.param('SAT', (1, 0, 0), (1, -1, 1), 1, id='sat_lower'),
        # The input is never negative, so the output needs no sign
        pytest.param('SAT', (0, 3, 2), (1, 1, 4), 5, id='sat_unsigned'),
        # -2 is within the limits, but it isn't with 1 integer bit
        pytest.param('SAT_SYM', (1, 1, 2), (1, 2, 4), 5, id='sat_sym_in_range'),
        # The lowest output is -1.9375
        pytest.param('SAT_SYM', (1, 1, 2), (1, 1, 4), 6, id='sat_sym_lower'),
        # Large inputs wrap to negative outputs, so the output needs a sign although the input has none
        pytest.param('WRAP', (0, 3, 2), (1, 1, 4), 6, id='wrap'),
        # Negative inputs wrap to large outputs
        pytest.param('WRAP', (1, 1, 2), (0, 2, 4), 6, id='wrap_negative'),
    ],
)
def test_bit_exact_saturation(test_case_id, overflow_mode, in_kif, out_kif, out_width, backend, io_type):
    layer = dense([[1]], quantizer(*out_kif, overflow_mode), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend, out_width, io_type)


# The outputs have a smaller range than their type, so the quantizer can be narrowed although the type exceeds its limits
@pytest.mark.parametrize(
    'overflow_mode, in_kif, kernel, out_kif, out_width',
    [
        # From -3.75 to 0 in steps of 0.125, so only the lower limit is reached, which needs no fractional bits
        pytest.param('SAT', (0, 2, 2), [[-0.5], [-0.5]], (1, 1, 6), 5, id='sat'),
        # From -1.5 to 1.125 in steps of 0.125, so the lower limit isn't reached
        pytest.param('SAT_SYM', (1, 0, 2), [[1], [0.5]], (1, 1, 6), 5, id='sat_sym'),
    ],
)
def test_bit_exact_saturation_range(test_case_id, overflow_mode, in_kif, kernel, out_kif, out_width, backend):
    layer = dense(kernel, quantizer(*out_kif, overflow_mode), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend, out_width)


# Two outputs share the type, which needs the bits of both
@pytest.mark.parametrize(
    'round_mode, overflow_mode, in_kif, kernel, out_kif, width',
    [
        # One output needs 3 integer and 2 fractional bits, the other 1 and 4
        pytest.param('RND', 'WRAP', (1, 3, 2), [[1, 0.25]], (1, 5, 5), 8, id='rnd_wrap'),
        pytest.param('RND', 'SAT', (1, 3, 2), [[1, 0.25]], (1, 5, 5), 8, id='rnd_sat'),
        pytest.param('TRN', 'SAT', (1, 3, 2), [[1, 0.25]], (1, 5, 5), 8, id='trn_sat'),
        # The first output needs an integer bit, and only the second one needs the sign
        pytest.param('RND', 'SAT', (0, 3, 2), [[1, -0.0625]], (1, 1, 4), 6, id='sign'),
        # The second output is always zero. The type for the first one has -1 integer bits
        pytest.param('RND', 'WRAP', (1, 3, 2), [[1, 0]], (1, -1, 2), 2, id='rnd_zero_output'),
        pytest.param('TRN', 'WRAP', (1, 3, 2), [[1, 0]], (1, -1, 2), 2, id='trn_zero_output'),
        # -8 needs one more integer bit for the first output. The second one still needs its 6 fractional bits
        pytest.param('RND', 'SAT_SYM', (1, 3, 2), [[1, 0.9375]], (1, 5, 8), 11, id='sat_sym'),
    ],
)
def test_bit_exact_shared_type(test_case_id, round_mode, overflow_mode, in_kif, kernel, out_kif, width, backend):
    layer = dense(kernel, quantizer(*out_kif, overflow_mode, round_mode), quantizer(*in_kif, overflow_mode, round_mode))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend, width)


# A negative input that is much smaller than one step gives minus one step, which is outside the range of the input
@pytest.mark.parametrize('overflow_mode', ['SAT', 'SAT_SYM', 'WRAP'])
def test_bit_exact_coarse_truncation(test_case_id, overflow_mode, backend):
    in_kif = 1, -1, 3  # From -0.5 to 0.375, truncated to multiples of 2
    layer = dense([[1]], quantizer(1, 3, -1, overflow_mode, 'TRN'), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend, 2)


# The type of one quantizer changes the input type of the next one. These models are exact without any of the fixes in this
# file, because one error hides another. Each of them is wrong if only some of the errors are fixed
@pytest.mark.parametrize(
    'in_kif, layers',
    [
        # With the correct limits of the first quantizer, but without the bits that each of its outputs needs
        pytest.param(
            (0, 1, 0),
            [([[0, 1]], None, (1, -3, 8, 'SAT')), ([[-1.75], [1.75]], None, (1, 3, 0, 'SAT'))],
            id='shared_first',
        ),
        # With the correct limits only for quantizers with a single output
        pytest.param(
            (1, 1, 1),
            [([[4, 0.4375]], None, (0, -4, 5, 'SAT', 'TRN')), ([[2], [2]], [-0.75], (0, -2, 5, 'SAT'))],
            id='own_first',
        ),
        # Without the step below the range of the input
        pytest.param(
            (1, 0, 2),
            [([[1, 0, -0.75]], None, (1, -3, 4, 'SAT')), ([[0.25], [0], [-0.25]], None, (1, 3, 1, 'SAT', 'TRN'))],
            id='truncation',
        ),
    ],
)
def test_bit_exact_two_quantizers(test_case_id, in_kif, layers, backend):
    (kernel1, bias1, out1), (kernel2, bias2, out2) = layers
    first = dense(kernel1, quantizer(*out1), quantizer(*in_kif), bias1)
    second = dense(kernel2, quantizer(*out2), bias=bias2)
    check_all_values(str(test_root_path / test_case_id), sequential(first, second), in_kif, backend)


@pytest.mark.parametrize('round_mode', ['RND', 'TRN'])
def test_bit_exact_shared_type_next_layer(test_case_id, round_mode, backend):
    """A layer without a quantizer after a shared type"""
    in_kif = 1, 3, 2
    first = dense([[1, 0.25]], quantizer(1, 5, 5, 'WRAP', round_mode), quantizer(*in_kif, 'WRAP', round_mode))
    check_all_values(str(test_root_path / test_case_id), sequential(first, dense([[1, 0], [0, 1]])), in_kif, backend)


# The output is always zero, because half a step is above the highest bit of the input. ap_fixed stops the C simulation if it
# has to round such an input
@pytest.mark.parametrize('round_mode, overflow_mode', [('RND', 'SAT'), ('RND', 'WRAP'), ('RND_CONV', 'WRAP')])
def test_bit_exact_small_input(test_case_id, round_mode, overflow_mode, backend):
    in_kif = 1, -3, 5
    layer = dense([[1]], quantizer(1, 0, 0, overflow_mode, round_mode), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend)


def test_bit_exact_half_step(test_case_id, backend):
    """An input of minus half a step, the lowest one here, still gives minus one step if the mode rounds it away from zero"""
    in_kif = 1, -1, 3
    layer = dense([[1]], quantizer(1, 3, 0, 'SAT', 'RND_INF'), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend)


# 1-bit quantizers that ac_fixed can use with 2 bits
@pytest.mark.parametrize(
    'in_kif, out_kif',
    [
        # Negative inputs saturate to zero in any unsigned type
        pytest.param((1, -1, 3), (0, 0, 1), id='unsigned'),
        # The range of the inputs of the model isn't known
        pytest.param((1, 0, 0), (1, 1, 1), id='input'),
    ],
)
def test_bit_exact_one_bit(test_case_id, in_kif, out_kif, backend):
    layer = dense([[1]], quantizer(*out_kif), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend)


# The same for one of two inputs of a layer that copies its inputs. The other one needs a type with this step
@io_types
@pytest.mark.parametrize('merge', ['Concatenate', 'Maximum', 'Minimum'])
def test_bit_exact_small_merge_input(test_case_id, merge, backend, io_type):
    in_kif = 1, 3, 2
    inputs = keras.Input((1,))
    x = Quantizer(quantizer(*in_kif))(inputs)
    branches = [dense([[1]], quantizer(1, 3, 2))(x), dense([[0.015625]], quantizer(1, -3, 8))(x)]
    x = getattr(keras.layers, merge)()(branches)
    model = keras.Model(inputs, Quantizer(quantizer(1, 3, 0))(x))
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend, io_type=io_type)


def test_bit_exact_small_merge_input_reshape(test_case_id, backend):
    """The quantizer comes after a layer that only changes the shape"""
    in_kif = 1, 3, 2
    inputs = keras.Input((2,))
    x = Quantizer(quantizer(*in_kif))(inputs)
    branches = [dense(np.eye(2) * scale, quantizer(1, i, f))(x) for scale, i, f in ((1, 3, 2), (0.015625, -3, 8))]
    x = keras.layers.Concatenate()([keras.layers.Reshape((2, 1))(branch) for branch in branches])
    model = keras.Model(inputs, Quantizer(quantizer(1, 3, 0))(keras.layers.Flatten()(x)))
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend)


# The type between two layers keeps only the bits that the next quantizer uses. The layers that are concatenated have no
# quantizers, and multiply the input with these scales
@io_types
@pytest.mark.parametrize(
    'in_kif, scales, out_kif, overflow_mode, round_mode',
    [
        # From -0.125 to 0.109375 without its fractional bits gives -0.5, which is outside this range
        pytest.param((1, 1, 2), (1, 0.0625), (1, 3, 0), 'SAT', 'RND', id='step'),
        # -1 wraps to 3, and -0.5 to 3.5
        pytest.param((1, 0, 2), (1, 0.5), (0, 2, 1), 'WRAP', 'RND', id='negative'),
        # The input has no sign, but 4 wraps to -4
        pytest.param((0, 3, 0), (1, 2), (1, 2, 1), 'WRAP', 'RND', id='sign'),
        # 1.5 wraps to -0.5, which these modes round differently: 1.5 gives 1, 1 and 2, but -0.5 gives 0, 0 and -1
        pytest.param((1, 1, 2), (1, 0.5), (1, 0, 0), 'WRAP', 'TRN_ZERO', id='trn_zero'),
        pytest.param((1, 1, 2), (1, 0.5), (1, 0, 0), 'WRAP', 'RND_ZERO', id='rnd_zero'),
        pytest.param((1, 1, 2), (1, 0.5), (1, 0, 0), 'WRAP', 'RND_INF', id='rnd_inf'),
    ],
)
def test_bit_exact_type_between_layers(test_case_id, in_kif, scales, out_kif, overflow_mode, round_mode, backend, io_type):
    inputs = keras.Input((1,))
    x = Quantizer(quantizer(*in_kif))(inputs)
    x = keras.layers.Concatenate()([dense([[scale]])(x) for scale in scales])
    model = keras.Model(inputs, Quantizer(quantizer(*out_kif, overflow_mode, round_mode))(x))
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend, io_type=io_type)


def test_bit_exact_type_between_layers_own(test_case_id, backend):
    """A quantizer with a type for each output rounds the type of the layer before it"""
    in_kif = 1, -1, 3  # From -0.5 to 0.375, truncated to multiples of 2 and 4
    bits = {
        f'{name}0': keras.initializers.Constant(np.array([values], np.float32))
        for name, values in {'i': (2, 3), 'f': (-1, -2)}.items()
    }
    config = QuantizerConfig('kif', 'datalane', k0=1, round_mode='TRN', overflow_mode='SAT', homogeneous_axis=(0,), **bits)
    model = sequential(dense([[1, 1]], config, quantizer(*in_kif)))
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend)


@pytest.mark.parametrize('merge, reshape', [('Maximum', False), ('Minimum', True)])
def test_bit_exact_zero_merge_input(test_case_id, merge, reshape, backend):
    """One of the inputs is always zero, the other one can be negative"""
    in_kif = 1, 1, 2
    inputs = keras.Input((1,))
    x = Quantizer(quantizer(*in_kif))(inputs)
    branches = [dense([[scale, scale]], quantizer(1, 1, 4))(x) for scale in (0.75, 0)]
    if reshape:
        branches = [keras.layers.Reshape((2, 1))(branch) for branch in branches]
    x = getattr(keras.layers, merge)()(branches)
    model = keras.Model(inputs, Quantizer(quantizer(1, 2, 6))(x))
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend)


# The bits of the input are the index in the table, which was made for the type of the quantizer before it
@pytest.mark.parametrize(
    'in_kif, kernel, round_mode, bits',
    [
        # The second output is always zero, and the first one alone needs no fractional bits
        pytest.param((0, 1, 0), [[1, -0.015625]], 'RND', {'i0': 2, 'f0': 2}, id='step'),
        # From -0.5 to 0.25 without the integer bits, -0.5 has the bits 10, but 1110 in the table
        pytest.param((1, -1, 2), [[1]], 'TRN', {'i0': 1, 'f0': 2}, id='sign'),
        # Each output has its own type. The table was made for the one of the second output, which is always zero
        pytest.param((1, 1, 1), [[1, 0]], 'TRN', {'i0': (1, 2), 'f0': (1, 3)}, id='own'),
    ],
)
def test_bit_exact_lookup_table(test_case_id, in_kif, kernel, round_mode, bits, backend):
    k0 = in_kif[0]
    if isinstance(bits['i0'], tuple):
        bits = {name: keras.initializers.Constant(np.array([values], np.float32)) for name, values in bits.items()}
        axes = {'homogeneous_axis': (0,)}
    else:
        axes = {'heterogeneous_axis': ()}
    config = QuantizerConfig('kif', 'datalane', k0=k0, round_mode=round_mode, overflow_mode='WRAP', **bits, **axes)
    table = QuantizerConfig('kif', 'table', k0=1, i0=4, f0=6, overflow_mode='SAT', heterogeneous_axis=())
    model = sequential(
        dense(kernel, in_quantizer=quantizer(*in_kif)),
        QUnaryFunctionLUT(lambda x: x - x * x / 4, iq_conf=config, oq_conf=table, allow_heterogeneous_table=False),
    )
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend)


@pytest.mark.parametrize('io_type', ['io_stream'])
@pytest.mark.parametrize('overflow_mode', ['SAT', 'WRAP'])
def test_bit_exact_zero_outputs_stream(test_case_id, overflow_mode, backend, io_type):
    """All outputs of a quantizer round to zero. With io_stream, it can't be a layer of its own that writes zeros"""
    in_kif = 0, 1, 0
    layer = dense([[-0.03125, 0.03125]], quantizer(0, 2, 3, overflow_mode), quantizer(*in_kif))
    check_all_values(str(test_root_path / test_case_id), sequential(layer), in_kif, backend, io_type=io_type)


def test_bit_exact_zero_outputs_next_layer(test_case_id, backend):
    """The last quantizer always gives zero. Catapult has no layer for a quantizer without bits, so it has to keep one"""
    in_kif = 1, 1, 2
    first = dense([[0.5, 0]], quantizer(1, -3, 6), quantizer(*in_kif))
    model = sequential(first, dense([[0.75], [0]], quantizer(1, 4, 0)))
    check_all_values(str(test_root_path / test_case_id), model, in_kif, backend)
