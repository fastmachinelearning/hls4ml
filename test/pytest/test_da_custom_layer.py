from pathlib import Path

import keras
import numpy as np
import pytest
from hgq.config import QuantizerConfigScope
from hgq.layers import QGRU, QDense, QDenseT

from hls4ml.converters import convert_from_keras_model
from hls4ml.utils import config_from_keras_model

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('return_sequences', [True, False])
def test_qgru(return_sequences, test_case_id):
    with QuantizerConfigScope(b0=4, i0=2):
        inp = keras.Input(shape=(8, 4))
        out = QGRU(4, return_sequences=return_sequences, return_state=False)(inp)
        model = keras.Model(inputs=inp, outputs=out)

    model_hls = convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id), backend='Vitis')
    model_hls.compile()

    data_in = np.random.rand(1000, 8, 4).astype(np.float32) * 32 - 16
    data_out = model.predict(data_in, batch_size=1000)
    data_out_hls = model_hls.predict(data_in).reshape(data_out.shape)  # type: ignore

    np.testing.assert_equal(data_out, data_out_hls)


def test_qdense_t(test_case_id):
    with QuantizerConfigScope(b0=4, i0=2):
        inp = keras.Input(shape=(8,))
        out = QDenseT(4)(inp)
        model = keras.Model(inputs=inp, outputs=out)

    model_hls = convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id), backend='Vitis')
    model_hls.compile()

    data_in = np.random.rand(1000, 8).astype(np.float32) * 32 - 16
    data_out = model.predict(data_in, batch_size=1000)
    data_out_hls = model_hls.predict(data_in)

    np.testing.assert_equal(data_out, data_out_hls)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_qdense_t_after_dense(backend, test_case_id):
    with QuantizerConfigScope(b0=4, i0=2):
        inp = keras.Input(shape=(8,))
        x = QDense(8)(inp)
        out = QDenseT(4)(x)
        model = keras.Model(inputs=inp, outputs=out)

    model_hls = convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id), backend=backend)
    assert model_hls.graph[model.layers[-1].name].class_name == 'DACombinational'
    model_hls.compile()

    data_in = np.random.rand(1000, 8).astype(np.float32) * 32 - 16
    data_out = model.predict(data_in, batch_size=1000)
    data_out_hls = model_hls.predict(data_in)

    np.testing.assert_equal(data_out, data_out_hls)


@pytest.mark.parametrize(
    'layer_cls, kwargs, input_shape',
    [
        (keras.layers.BatchNormalization, {}, (4,)),
        (keras.layers.ZeroPadding1D, {'padding': 1}, (4, 2)),
        (keras.layers.ZeroPadding2D, {'padding': 1}, (4, 4, 2)),
        (keras.layers.Cropping1D, {'cropping': 1}, (6, 2)),
        (keras.layers.Cropping2D, {'cropping': 1}, (6, 6, 2)),
        (keras.layers.UpSampling1D, {'size': 2}, (3, 2)),
        (keras.layers.UpSampling2D, {'size': 2}, (3, 3, 2)),
    ],
)
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_keras_layer_after_dense_not_da(layer_cls, kwargs, input_shape, io_type, test_case_id):
    """Keras layers that hls4ml implements are converted to those implementations, not by the DA fallback."""
    inp = keras.Input(shape=input_shape)
    x = keras.layers.Dense(input_shape[-1])(inp)
    out = layer_cls(**kwargs)(x)
    model = keras.Model(inputs=inp, outputs=out)
    rng = np.random.default_rng(0)
    if layer_cls is keras.layers.BatchNormalization:
        gamma, beta, mean = (rng.uniform(-1, 1, 4) for _ in range(3))
        model.layers[-1].set_weights([gamma, beta, mean, rng.uniform(0.5, 2, 4)])

    config = config_from_keras_model(model, granularity='name', backend='Vitis', default_precision='fixed<32,16>')
    model_hls = convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis', io_type=io_type
    )
    assert all(node.class_name != 'DACombinational' for node in model_hls.graph.values())
    model_hls.compile()

    data_in = rng.uniform(-4, 4, (1000, *input_shape)).astype(np.float32)
    data_out = model.predict(data_in, batch_size=1000)
    data_out_hls = model_hls.predict(data_in).reshape(data_out.shape)

    np.testing.assert_allclose(data_out, data_out_hls, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    'layer_cls, kwargs, input_shape',
    [
        (keras.layers.RepeatVector, {'n': 3}, (5,)),
        (keras.layers.Cropping3D, {'cropping': 1}, (4, 4, 4, 2)),
        (keras.layers.ZeroPadding3D, {'padding': 1}, (3, 3, 3, 2)),
        (keras.layers.UpSampling3D, {'size': 2}, (2, 2, 2, 2)),
    ],
)
def test_data_movement_layer_da(layer_cls, kwargs, input_shape, test_case_id):
    """A Keras layer that only moves data never quantizes its input, so DA cannot read the input type from it."""
    inp = keras.Input(shape=input_shape)
    model = keras.Model(inputs=inp, outputs=layer_cls(**kwargs)(inp))

    model_hls = convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id), backend='Vitis')
    assert model_hls.graph[model.layers[-1].name].class_name == 'DACombinational'
    model_hls.compile()

    # Exact in the default input type, fixed<16,6>
    data_in = np.random.default_rng(0).integers(-(2**14), 2**14, (100, *input_shape)).astype(np.float32) / 2**10
    data_out = model.predict(data_in, batch_size=100)
    data_out_hls = model_hls.predict(data_in).reshape(data_out.shape)

    np.testing.assert_equal(data_out, data_out_hls)
