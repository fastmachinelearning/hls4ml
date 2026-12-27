from pathlib import Path

import numpy as np
import pytest
from tensorflow import keras

from hls4ml.converters import convert_from_keras_model

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera'])
def test_repack_precision(test_case_id, backend: str):
    inp = keras.Input(shape=(3, 3), name='inp')
    out = keras.layers.Reshape((3, 3), name='reshape')(inp)
    out = keras.layers.Conv1D(2, 2, name='conv')(out)
    model = keras.Model(inp, out)

    layer_conf = {
        'inp': {'Precision': 'fixed<20,10>'},
        'reshape': {'Precision': 'fixed<20,10>'},
        'conv': {'Precision': 'fixed<20,10>'},
    }

    hls_config = {'Model': {'Precision': 'fixed<2,1>', 'ReuseFactor': 1}, 'LayerName': layer_conf}

    # Repack only happens in io_stream
    model_hls = convert_from_keras_model(
        model,
        backend=backend,
        output_dir=str(test_root_path / test_case_id),
        hls_config=hls_config,
        io_type='io_stream',
    )
    model_hls.write()  # Not needed for this test, but useful for debugging

    reshape_name = 'reshape' if backend == 'Altera' else 'repack_reshape'
    assert reshape_name in model_hls.graph, f'{reshape_name} not found in graph'
    repack_precision = model_hls.graph[reshape_name].attributes['result_t'].precision
    assert repack_precision.integer == 10, 'Precision mismatch'
    assert repack_precision.fractional == 10, 'Precision mismatch'
    assert repack_precision.width == 20, 'Precision mismatch'
    assert repack_precision.signed is True, 'Precision mismatch'


@pytest.mark.parametrize(
    'backend, strategy',
    [
        ('Altera', 'Resource'),
        ('Vivado', 'Resource'),
        ('Vitis', 'Resource'),
        ('Vivado', 'Latency'),
        ('Vitis', 'Latency'),
        ('Catapult', 'Latency'),
        ('Catapult', 'Resource'),
    ],
)
def test_repack(test_case_id, backend: str, strategy: str):
    inp1 = keras.Input(shape=(4,), name='inp1')
    inp2 = keras.Input(shape=(4,), name='inp2')
    r1 = keras.layers.Reshape((2, 2), name='reshape1')(inp1)
    r2 = keras.layers.Reshape((2, 2), name='reshape2')(inp2)
    out = keras.layers.Concatenate(name='concat')([r1, r2])
    model = keras.Model([inp1, inp2], out)

    hls_config = {'Model': {'Precision': 'ap_ufixed<8,8>', 'ReuseFactor': 1}, 'Strategy': strategy}
    model_hls = convert_from_keras_model(
        model,
        io_type='io_stream',
        backend=backend,
        hls_config=hls_config,
        output_dir=str(test_root_path / test_case_id),
    )
    model_hls.compile()
    inp_data = [
        np.random.randint(0, 2**8, (100, 4)).astype(np.float32),
        np.random.randint(0, 2**8, (100, 4)).astype(np.float32),
    ]
    out_target = np.concatenate([inp_data[0].reshape(100, 2, 2), inp_data[1].reshape(100, 2, 2)], axis=-1)
    out_data: np.ndarray = model_hls.predict(inp_data)  # type: ignore
    assert np.all(out_data.reshape(out_target.shape) == out_target), 'Concatenate failed: mismatching output'


def check_stream(model, backend, test_case_id, layer_config=None, precision='fixed<24,8>'):
    """Compare the io_stream project with Keras"""
    model_hls = convert_from_keras_model(
        model,
        io_type='io_stream',
        backend=backend,
        hls_config={'Model': {'Precision': precision, 'ReuseFactor': 1}, 'LayerName': layer_config or {}},
        output_dir=str(test_root_path / test_case_id),
    )
    model_hls.compile()
    data = np.random.default_rng(0).uniform(-2, 2, (100, *model.input_shape[1:])).astype(np.float32)
    y_keras = model.predict(data, verbose=0)
    y_hls = model_hls.predict(data).reshape(y_keras.shape)
    np.testing.assert_allclose(y_hls, y_keras, rtol=0, atol=2e-2)
    return model_hls


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera'])
@pytest.mark.parametrize('case', ['relu', 'batchnorm', 'softmax', 'add', 'dense_and_relu', 'flatten_relu'])
def test_flatten_repacked(test_case_id, case, backend):
    """Layers that expect the flattened tensor in one packet"""
    layers = keras.layers
    inp = keras.Input(shape=(4, 3))
    x = layers.Flatten(name='flatten')(inp)
    if case == 'relu':
        out = layers.ReLU()(x)
    elif case == 'batchnorm':
        out = layers.BatchNormalization(beta_initializer='ones', moving_variance_initializer='ones')(x)
    elif case == 'softmax':
        out = layers.Softmax()(x)
    elif case == 'add':
        out = layers.Add()([x, layers.Flatten(name='flatten_2')(inp)])
    elif case == 'dense_and_relu':
        out = layers.Concatenate()([layers.Dense(2)(x), layers.Dense(3)(layers.ReLU()(x))])
    else:
        out = layers.ReLU()(layers.Flatten(name='flatten_2')(x))
    check_stream(keras.Model(inp, out), backend, test_case_id)


# Altera always repacks a flatten and uses the precision of the flatten layer, here the default
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('n_readers', [1, 2])
def test_flatten_repacked_precision(test_case_id, n_readers, backend):
    """The repacked stream and its copies have the type of the input, not the default precision, which is too narrow here"""
    inp = keras.Input(shape=(4, 3), name='inp')
    x = keras.layers.Flatten(name='flatten')(inp)
    out = keras.layers.ReLU(name='relu')(x)
    if n_readers == 2:
        out = keras.layers.Concatenate(name='concat')([out, keras.layers.ReLU(name='relu_2')(x)])
    layer_config = {name: {'Precision': 'fixed<24,8>'} for name in ('inp', 'relu', 'relu_2', 'concat')}
    check_stream(keras.Model(inp, out), backend, test_case_id, layer_config, precision='fixed<16,1>')


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('case', ['flatten_output', 'reshape'])
def test_repack_keeps_precision(test_case_id, case, backend):
    """A flatten that is the model output and a reshape keep their own precision"""
    inp = keras.Input(shape=(4, 3), name='inp')
    x = keras.layers.ReLU(name='relu')(inp)
    if case == 'flatten_output':
        out = keras.layers.Flatten(name='reshape')(x)
    else:
        out = keras.layers.ReLU(name='relu_2')(keras.layers.Reshape((2, 6), name='reshape')(x))
    layer_config = {'reshape': {'Precision': 'fixed<20,7>'}}
    model_hls = check_stream(keras.Model(inp, out), backend, test_case_id, layer_config)
    precision = model_hls.graph['repack_reshape'].get_output_variable().type.precision
    assert (precision.width, precision.integer) == (20, 7)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('case', ['dense', 'concatenate', 'reshape', 'same_packing'])
def test_flatten_not_repacked(test_case_id, case, backend):
    """Repacking costs resources, so it's skipped if the next layer doesn't need it"""
    layers = keras.layers
    inp = keras.Input(shape=(1, 12) if case == 'same_packing' else (4, 3))
    x = layers.Flatten(name='flatten')(inp)
    if case == 'dense':
        out = layers.Dense(2)(x)
    elif case == 'concatenate':
        out = layers.Concatenate()([x, layers.Dense(2)(x)])
    elif case == 'reshape':
        out = layers.ReLU()(layers.Reshape((2, 6))(x))
    else:
        out = layers.ReLU()(x)
    model_hls = check_stream(keras.Model(inp, out), backend, test_case_id)
    assert 'repack_flatten' not in model_hls.graph


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('case', ['dense_and_dense', 'reshape'])
def test_flatten_after_quantized_tanh(test_case_id, case, backend):
    """BatchNormalization and the binary tanh are merged after the flatten was made inplace"""
    qkeras = pytest.importorskip('qkeras')
    if not hasattr(qkeras, 'QActivation'):
        pytest.skip('HGQ2 installs a qkeras module without layers')
    layers = keras.layers
    inp = keras.Input(shape=(6, 3))
    x = layers.BatchNormalization()(layers.MaxPooling1D(2)(inp))
    x = layers.Flatten(name='flatten')(qkeras.QActivation('binary(alpha=1)')(x))
    if case == 'dense_and_dense':
        out = layers.Concatenate()([layers.Dense(2)(x), layers.Dense(3)(x)])
    else:
        out = layers.Dense(2)(layers.Flatten(name='flatten_2')(layers.ReLU()(layers.Reshape((3, 3))(x))))
    model_hls = check_stream(keras.Model(inp, out), backend, test_case_id)
    assert 'repack_flatten' not in model_hls.graph
