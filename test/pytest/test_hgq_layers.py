from pathlib import Path

import HGQ  # noqa: F401
import numpy as np
import pytest
import tensorflow as tf
from HGQ import get_default_paq_conf, set_default_paq_conf, trace_minmax
from HGQ.layers import (  # noqa: F401
    HConv1D,
    HDense,
    HQuantize,
    PAvgPool1D,
    PAvgPool2D,
    PConcatenate,
    PFlatten,
    PMaxPool1D,
    PMaxPool2D,
    PReshape,
    Signature,
)
from HGQ.proxy import FixedPointQuantizer, UnaryLUT, to_proxy_model
from tensorflow import keras

from hls4ml.converters import convert_from_keras_model
from hls4ml.model.optimizer.passes.bit_exact import BitExact

# tf.config.experimental_run_functions_eagerly(True)  # noqa


test_path = Path(__file__).parent


def _run_synth_match_test(proxy: keras.Model, data, io_type: str, backend: str, dir: str, cond=None, strategy='latency'):
    output_dir = dir
    hls_model = convert_from_keras_model(
        proxy,
        io_type=io_type,
        output_dir=output_dir,
        backend=backend,
        hls_config={'Model': {'Precision': 'fixed<1,0>', 'ReuseFactor': 1, 'Strategy': strategy}},
    )
    hls_model.compile()

    data_len = data.shape[0] if isinstance(data, np.ndarray) else data[0].shape[0]
    # Multiple output case. Check each output separately
    if len(proxy.outputs) > 1:  # type: ignore
        r_proxy: list[np.ndarray] = [x.numpy() for x in proxy(data)]  # type: ignore
        r_hls: list[np.ndarray] = hls_model.predict(data)  # type: ignore
        r_hls = [x.reshape(r_proxy[i].shape) for i, x in enumerate(r_hls)]
    else:
        r_proxy: list[np.ndarray] = [proxy(data).numpy()]  # type: ignore
        r_hls: list[np.ndarray] = [hls_model.predict(data).reshape(r_proxy[0].shape)]  # type: ignore

    errors = []
    for i, (p, h) in enumerate(zip(r_proxy, r_hls)):
        try:
            if cond is None:
                mismatch_ph = p != h
                assert np.sum(mismatch_ph) == 0, (
                    f'Proxy-HLS4ML mismatch for out {i}: {np.sum(np.any(mismatch_ph, axis=1))} out of {data_len} samples are different. Sample: {p[mismatch_ph].ravel()[:5]} vs {h[mismatch_ph].ravel()[:5]}'  # noqa: E501
                )
            else:
                cond(p, h)
        except AssertionError as e:
            errors.append(e)
    if len(errors) > 0:
        msgs = [str(e) for e in errors]
        raise AssertionError('\n'.join(msgs))


def run_model_test(
    model: keras.Model,
    cover_factor: float | None,
    data,
    io_type: str,
    backend: str,
    dir: str,
    aggressive: bool,
    cond=None,
    strategy='latency',
):
    data_len = data.shape[0] if isinstance(data, np.ndarray) else data[0].shape[0]
    if cover_factor is not None:
        trace_minmax(model, data, cover_factor=cover_factor, bsz=data_len)
    proxy = to_proxy_model(model, aggressive=aggressive, unary_lut_max_table_size=4096)
    _run_synth_match_test(proxy, data, io_type, backend, dir, cond=cond, strategy=strategy)


def create_hlayer_model(layer: str, rnd_strategy: str, io_type: str):
    pa_config = get_default_paq_conf()
    pa_config['rnd_strategy'] = rnd_strategy
    pa_config['skip_dims'] = 'all' if io_type == 'io_stream' else 'batch'
    set_default_paq_conf(pa_config)

    inp = keras.Input(shape=(16))
    if 'Add' in layer:
        _inp = [HQuantize()(inp)] * 2
    elif 'Conv2D' in layer:
        _inp = PReshape((4, 4, 1))(HQuantize()(inp))
    elif 'Conv1D' in layer:
        _inp = PReshape((16, 1))(HQuantize()(inp))
    elif 'Dense' in layer or 'Activation' in layer:
        _inp = HQuantize()(inp)
    else:
        raise Exception(f'Please add test for {layer}')

    _layer = eval('HGQ.layers.' + layer)
    if hasattr(_layer, 'bias') and _layer.bias is not None:
        bias: tf.Variable = _layer.bias
        bias.assign(tf.constant(np.random.uniform(-4, 4, _layer.bias.shape).astype(np.float32)))

    out = _layer(_inp)
    model = keras.Model(inp, out)

    for layer in model.layers:
        # Randomize weight bitwidths
        if hasattr(layer, 'kq'):
            fbw: tf.Variable = layer.kq.fbw
            fbw.assign(tf.constant(np.random.uniform(2, 6, fbw.shape).astype(np.float32)))
        # And activation bitwidths
        if hasattr(layer, 'paq'):
            fbw: tf.Variable = layer.paq.fbw
            fbw.assign(tf.constant(np.random.uniform(2, 6, fbw.shape).astype(np.float32)))

    return model


def get_data(shape: tuple[int, ...], v: float, max_scale: float):
    rng = np.random.default_rng(np.random.randint(2**31))
    a1 = rng.uniform(-v, v, shape).astype(np.float32)
    a2 = rng.uniform(0, max_scale, (1, shape[1])).astype(np.float32)
    return (a1 * a2).astype(np.float32)


def softmax_cond(proxy, hls):
    match_precent = np.mean(np.argmax(proxy, axis=1) == np.argmax(hls, axis=1))
    assert match_precent > 0.90, (
        f'Proxy-HLS4ML mismatch: {(1 - match_precent) * 100}% of samples are different. Sample: {proxy[:5]} vs {hls[:5]}'
    )


def custom_activation_fn(x):
    return tf.sin(x) ** 2.0 - x  # type: ignore


@pytest.mark.parametrize(
    'layer',
    [
        'HDense(10)',
        'HDense(10, use_bias=False)',
        'HDenseBatchNorm(10)',
        "HConv1D(2, 3, padding='same')",
        "HConv1D(2, 3, padding='valid')",
        "HConv1D(2, 3, padding='valid', use_bias=False)",
        "HConv1D(2, 3, padding='valid', strides=2)",
        "HConv1D(2, 3, padding='same', strides=2)",
        "HConv1DBatchNorm(2, 3, padding='valid')",
        "HConv2D(2, (3,3), padding='same')",
        "HConv2D(2, (3,3), padding='valid')",
        "HConv2D(2, (3,3), padding='valid', use_bias=False)",
        "HConv2D(2, (3,3), padding='valid', strides=2)",
        "HConv2D(2, (3,3), padding='same', strides=2)",
        "HConv2DBatchNorm(2, (3,3), padding='valid')",
        'HAdd()',
        "HActivation('relu')",
        #   "HActivation('leaky_relu')",
        "HActivation('tanh')",
        "HActivation('sigmoid')",
        # "HActivation('softmax')",
        'HActivation(custom_activation_fn)',
    ],
)
@pytest.mark.parametrize('N', [1000])
@pytest.mark.parametrize('rnd_strategy', ['standard_round', 'floor'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('cover_factor', [1.0])
@pytest.mark.parametrize('aggressive', [True, False])
@pytest.mark.parametrize('backend', ['vivado', 'vitis'])
def test_syn_hlayers(
    test_case_id, layer, N: int, rnd_strategy: str, io_type: str, cover_factor: float, aggressive: bool, backend: str
):
    model = create_hlayer_model(layer=layer, rnd_strategy=rnd_strategy, io_type=io_type)
    data = get_data((N, 16), 7, 1)

    cond = None if 'softmax' not in layer else softmax_cond
    path = test_path / test_case_id

    run_model_test(model, cover_factor, data, io_type, backend, str(path), aggressive, cond=cond)


@pytest.mark.parametrize(
    'layer',
    [
        'HDense(10)',
        'HDense(10, use_bias=False)',
        "HConv1D(2, 3, padding='same')",
        "HConv1D(2, 3, padding='valid')",
        "HConv2D(2, (3,3), padding='valid')",
        'HConv2D(2, (3,3), use_bias=False)',
    ],
)
@pytest.mark.parametrize('N', [1000])
@pytest.mark.parametrize('rnd_strategy', ['floor'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('cover_factor', [1.0])
@pytest.mark.parametrize('aggressive', [True, False])
@pytest.mark.parametrize('backend', ['vivado', 'vitis'])
def test_syn_hlayers_da(
    test_case_id, layer, N: int, rnd_strategy: str, io_type: str, cover_factor: float, aggressive: bool, backend: str
):
    model = create_hlayer_model(layer=layer, rnd_strategy=rnd_strategy, io_type=io_type)
    data = get_data((N, 16), 7, 1)

    path = test_path / test_case_id

    run_model_test(
        model=model,
        cover_factor=cover_factor,
        data=data,
        io_type=io_type,
        backend=backend,
        dir=str(path),
        aggressive=aggressive,
        strategy='distributed_arithmetic',
    )


def create_table_model(layer: str, variant: str):
    """A lookup table with a layer between it and the quantizer. The table was made for a larger type than the values need"""

    def conv(*kernel):
        weights = keras.initializers.Constant([[kernel]])
        return keras.layers.Conv1D(len(kernel), 1, use_bias=False, kernel_initializer=weights)

    inp = keras.Input((4, 1))
    x = FixedPointQuantizer(0, 1, 1, 'RND', 'SAT')(inp)
    if layer == 'Concatenate()':
        # Only the second quantizer has negative values, but the table needs the integer bits of the first one for them, also
        # if all values of the first one round to zero
        kernel = 0.125 if variant == 'zeros' else 0.5
        x = [
            FixedPointQuantizer(1, 4, 3, 'TRN', 'WRAP')(conv(kernel)(x)),
            FixedPointQuantizer(1, 2, 1, 'TRN', 'WRAP')(conv(-0.5)(x)),
        ]
        kif_in = 1, 2, 1
    else:
        # The second output is always zero, and the first one alone needs fewer fractional bits than the table
        types = (np.array([[z]], dtype=np.int8) for z in ([0, 0], [4, 5], [3, 3])) if variant == 'own types' else (0, 5, 3)
        x = FixedPointQuantizer(*types, 'RND', 'WRAP')(conv(0.5, -0.03125)(x))
        kif_in = 0, 3, 2
    x = eval('keras.layers.' + layer)(x)
    x = UnaryLUT.from_activation(keras.activations.tanh, kif_in=kif_in, kifRS_out=(1, 0, 6, 'RND', 'WRAP'))(x)
    return keras.Model(inp, x)


table_models = pytest.mark.parametrize(
    'layer, variant',
    [
        ('MaxPooling1D(2)', 'one type'),
        ('MaxPooling1D(2)', 'own types'),
        ('ZeroPadding1D(1)', 'one type'),
        ('Concatenate()', 'one type'),
        ('Concatenate()', 'zeros'),
    ],
)


@table_models
def test_table_after_other_layer(test_case_id, layer: str, variant: str):
    """The bits of the input are the index in a table, also if there is a layer between the quantizer and the table."""
    data = np.array([[0, 0, 0, 1], [1, 1, 0, 0]], dtype=np.float32)[..., None]
    model = create_table_model(layer, variant)
    _run_synth_match_test(model, data, 'io_parallel', 'vitis', str(test_path / test_case_id))


@table_models
def test_bit_exact_runs_again(test_case_id, monkeypatch, layer: str, variant: str):
    """The bit-exact pass gives the same types if it runs again on a model that it has already narrowed."""
    io_type = 'io_parallel' if variant == 'own types' else 'io_stream'  # which needs one type for all outputs
    transform = BitExact.transform
    model = create_table_model(layer, variant)
    types = []
    for runs in (1, 2, 3):

        def repeated(self, hls_model, runs=runs):
            for _ in range(runs):
                for node in hls_model.graph.values():
                    node.attributes.pop('bit_exact_transformed', None)
                transform(self, hls_model)
            return True

        monkeypatch.setattr(BitExact, 'transform', repeated)
        config = {'Model': {'Precision': 'fixed<1,0>', 'ReuseFactor': 1}}
        hls_model = convert_from_keras_model(
            model, io_type=io_type, output_dir=str(test_path / test_case_id), backend='vitis', hls_config=config
        )
        variables = [(node.name, v) for node in hls_model.get_layers() for v in node.variables.values()]
        types.append([(name, str(v.type.precision)) for name, v in variables])
    assert types[0] == types[1] == types[2]


@pytest.mark.parametrize('k, i, f', [(1, -2, 4), (1, 4, -2)], ids=['small', 'coarse'])
@pytest.mark.parametrize('dim', [1, 2])
def test_table_after_padding(test_case_id, dim: int, k: int, i: int, f: int):
    """The zeros of a padding don't change the index in a table, also if all values are small or have a step above 1."""
    inp = keras.Input((2,) * dim + (1,))
    x = FixedPointQuantizer(k, k + i + f, k + i, 'TRN', 'SAT')(inp)
    x = getattr(keras.layers, f'ZeroPadding{dim}D')(1)(x)
    x = UnaryLUT.from_activation(lambda x: x / 2**i / 2 + 0.125, (k, i, f), (1, 0, 6, 'RND', 'WRAP'))(x)

    data = np.array([-1, 0, 0.5, -0.5], dtype=np.float32).reshape((-1,) + (2,) * dim + (1,)) * 2.0**i
    _run_synth_match_test(keras.Model(inp, x), data, 'io_parallel', 'vitis', str(test_path / test_case_id))
