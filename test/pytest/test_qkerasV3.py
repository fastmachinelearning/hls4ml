import warnings
from pathlib import Path

import keras
import numpy as np
import pytest
from jet_tagging_data import fetch_jet_tagging_data
from keras.layers import (
    GRU,
    LSTM,
    Add,
    AveragePooling2D,
    BatchNormalization,
    Bidirectional,
    Concatenate,
    Cropping2D,
    Dense,
    Dot,
    EinsumDense,
    GlobalMaxPooling2D,
    Input,
    Maximum,
    MaxPooling2D,
    Permute,
    ReLU,
    Reshape,
    SimpleRNN,
    UpSampling2D,
    ZeroPadding2D,
)
from keras.models import Model, Sequential
from keras.utils import to_categorical
from qkeras import QGRU, QLSTM, QSimpleRNN
from qkeras.pruning import MagnitudePruner, PolynomialDecay, UpdatePruningStep, strip_pruning
from qkeras.qconv2d_batchnorm import QConv2DBatchnorm
from qkeras.qconvolutional import (
    QConv1D,
    QConv1DTranspose,
    QConv2D,
    QConv2DTranspose,
    QDepthwiseConv2D,
    QSeparableConv1D,
    QSeparableConv2D,
)
from qkeras.qlayers import QActivation, QDense
from qkeras.qnormalization import QBatchNormalization
from qkeras.quantizers import (
    binary,
    get_quantizer,
    quantized_bits,
    quantized_po2,
    quantized_relu,
    quantized_sigmoid,
    quantized_tanh,
    ternary,
)
from qkeras.utils import _add_supported_quantized_objects
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import hls4ml
from hls4ml.contrib.garnet import GarNet, GarNetStack
from hls4ml.model.types import ExponentWeightVariable, XnorPrecisionType

_original_init = QDense.__init__


def patched_init(self, *args, **kwargs):
    kwargs.pop('quantization_config', None)
    _original_init(self, *args, **kwargs)


QDense.__init__ = patched_init

co = {}
_add_supported_quantized_objects(co)


warnings.filterwarnings('ignore', message='numpy.dtype size changed')
warnings.filterwarnings('ignore', message='numpy.ufunc size changed')

test_root_path = Path(__file__).parent
example_model_path = (test_root_path / '../../example-models').resolve()


@pytest.fixture(scope='module')
def get_jettagging_data():
    """
    Download the jet tagging dataset
    """
    X, y = fetch_jet_tagging_data()
    le = LabelEncoder()
    y = le.fit_transform(y)
    y = to_categorical(y, 5)
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_val = scaler.fit_transform(X_train_val)
    X_test = scaler.transform(X_test)
    return X_train_val, X_test, y_train_val, y_test


@pytest.fixture(scope='module')
def load_jettagging_model():
    """
    Load the 3 hidden layer QKeras example model trained on the jet tagging dataset
    """
    model_path = example_model_path / 'keras/qkeras-v3_3layer.keras'
    model = keras.saving.load_model(
        model_path,
        custom_objects=co,
        compile=False,
        safe_mode=False,
    )
    return model


@pytest.fixture
def convert(load_jettagging_model, request, test_case_id):
    """
    Convert a QKeras model trained on the jet tagging dataset
    """

    strategy = request.param
    model = load_jettagging_model

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['Model']['Strategy'] = strategy
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(test_root_path / test_case_id),
        part='xcu250-figd2104-2L-e',
    )
    hls_model.compile()
    return hls_model


@pytest.mark.parametrize('convert', ['latency', 'resource'], indirect=True, ids=['latency', 'resource'])
def test_accuracy(convert, load_jettagging_model, get_jettagging_data):
    """
    Test the hls4ml-evaluated accuracy of a 3 hidden layer QKeras model trained on
    the jet tagging dataset. QKeras model accuracy is required to be over 70%, and
    hls4ml accuracy required to be within 1% of the QKeras model accuracy.
    """
    print('Test accuracy')
    from sklearn.metrics import accuracy_score

    X_train_val, X_test, y_train_val, y_test = get_jettagging_data

    hls_model = convert
    model = load_jettagging_model

    y_qkeras = model.predict(np.ascontiguousarray(X_test))
    y_hls4ml = hls_model.predict(np.ascontiguousarray(X_test))

    acc_qkeras = accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_qkeras, axis=1))
    acc_hls4ml = accuracy_score(np.argmax(y_test, axis=1), np.argmax(y_hls4ml, axis=1))
    rel_diff = abs(acc_qkeras - acc_hls4ml) / acc_qkeras

    print(f'Accuracy qkeras:     {acc_qkeras}')
    print(f'Accuracy hls4ml:     {acc_hls4ml}')
    print(f'Relative difference: {rel_diff}')

    assert acc_qkeras > 0.7 and rel_diff < 0.01


def randX(batch_size, N):
    return np.random.rand(batch_size, N)


@pytest.fixture(scope='module')
def randX_100_16():
    return randX(100, 16)


# TODO: include wider bitwidths when that can be made to pass
# Note 4-bit test can still fail sometimes depending on random seed
# https://github.com/fastmachinelearning/hls4ml/issues/381
# @pytest.mark.parametrize('bits', [4, 6, 8])
@pytest.mark.parametrize('bits,alpha', [(4, 1), (4, 'auto_po2')])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'XLS'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_single_dense_activation_exact(test_case_id, randX_100_16, bits, alpha, backend, io_type):
    """
    Test a single Dense -> Activation layer topology for
    bit exactness with number of bits parameter
    """
    if backend == 'XLS' and io_type != 'io_parallel':
        pytest.skip(f'XLS backend only supports IOType: io_parallel, but got: {io_type}')
    X = randX_100_16
    model = Sequential(
        [
            QActivation(activation=quantized_bits(bits, 0, alpha=1), input_shape=(16,), name='inp_quant'),
            QDense(
                16,
                name='fc1',
                kernel_quantizer=quantized_bits(bits, 0, alpha=alpha),
                bias_quantizer=quantized_bits(bits, 0, alpha=1),
                kernel_initializer='lecun_uniform',
            ),
            QActivation(activation=quantized_relu(bits, 0), name='relu1'),
        ]
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)

    bit_exact = alpha == 1
    # alpha!=po2 case uses non-fixed-point data types, unsupported by the precision propagation flow
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type, bit_exact=bit_exact
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    # alpha!=1 case for weights can be supported if weight conversion is done before writing
    if bit_exact:
        np.testing.assert_array_equal(y_qkeras, y_hls4ml)
    else:
        np.testing.assert_allclose(y_qkeras.ravel(), y_hls4ml.ravel(), atol=2**-bits, rtol=1.0)


@pytest.mark.parametrize('activation', ['relu', 'softmax'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_dense_keras_activation(test_case_id, randX_100_16, activation, backend, io_type):
    """
    Test a QDense layer with a Keras activation, which is not a quantizer and becomes a separate activation layer
    """
    X = randX_100_16
    model = Sequential(
        [
            QActivation(activation=quantized_bits(8, 0, alpha=1), input_shape=(16,), name='inp_quant'),
            QDense(
                8,
                name='fc1',
                kernel_quantizer=quantized_bits(6, 0, alpha=1),
                bias_quantizer=quantized_bits(6, 0, alpha=1),
                activation=activation,
            ),
        ]
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X).reshape(y_qkeras.shape)

    np.testing.assert_allclose(y_qkeras, y_hls4ml, rtol=0, atol=0.02)


@pytest.fixture
def make_btnn(test_no, N, kernel_quantizer, bias_quantizer, activation_quantizer, use_batchnorm, is_xnor):
    shape = (N,)
    model = Sequential()
    model.add(QDense(10, input_shape=shape, kernel_quantizer=kernel_quantizer, bias_quantizer=bias_quantizer, name='dense'))
    if use_batchnorm:
        model.add(BatchNormalization(name='bn'))
    model.add(QActivation(activation=activation_quantizer))
    model.compile()
    return model, is_xnor, test_no


@pytest.fixture(scope='module')
def randX_100_10():
    return randX(100, 10)


@pytest.mark.parametrize(
    'quantizer', [(quantized_tanh(8)), (quantized_sigmoid(5)), (quantized_sigmoid(7, use_real_sigmoid=True))]
)
@pytest.mark.parametrize('backend', ['Vivado', 'Altera', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_quantizer_special(test_case_id, randX_1000_1, quantizer, backend, io_type):
    """
    Test a single quantizer (tanh or sigmoid) as an Activation function.
    Checks the type inference through the conversion is correct without just
    using the same logic.
    """
    X = randX_1000_1
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(QActivation(input_shape=(1,), activation=quantizer, name='quantizer'))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)
    # Goal is to get it passing with all equal
    np.testing.assert_allclose(y_qkeras, y_hls4ml, rtol=1e-2, atol=0.02)


@pytest.mark.parametrize(
    'test_no,N,kernel_quantizer,bias_quantizer,activation_quantizer,use_batchnorm,is_xnor',
    [
        (1, 10, ternary(alpha=1), quantized_bits(5, 2), 'binary_tanh', False, False),
        (2, 10, binary(), quantized_bits(5, 2), 'binary_tanh', False, True),
        (3, 10, ternary(alpha='auto'), quantized_bits(5, 2), binary(), True, True),
        (4, 10, ternary(alpha='auto'), quantized_bits(5, 2), 'ternary', True, False),
        (5, 10, ternary(alpha='auto'), quantized_bits(5, 2), ternary(threshold=0.2), True, False),
        (6, 10, ternary(alpha='auto'), quantized_bits(5, 2), ternary(threshold=0.8), True, False),
        (7, 10, binary(), quantized_bits(5, 2), binary(), False, True),
    ],
)
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_btnn(test_case_id, make_btnn, randX_100_10, backend, io_type):
    model, is_xnor, test_no = make_btnn
    X = randX_100_10
    cfg = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, output_dir=output_dir, hls_config=cfg, backend=backend, io_type=io_type
    )
    hls_model.compile()
    y_hls = hls_model.predict(X)
    # hls4ml may return XNOR binary
    if is_xnor:
        y_hls = np.where(y_hls == 0, -1, 1)
    y_ker = model.predict(X)
    wrong = (y_hls != y_ker).ravel()
    assert sum(wrong) / len(wrong) < 0.005


@pytest.mark.parametrize(
    'quantizer', ['ternary()', 'ternary(threshold=0.5)', 'ternary(alpha=1, threshold=0.2)', 'binary(alpha=1)']
)
@pytest.mark.parametrize('position', ['output', 'before_dense'])
@pytest.mark.parametrize('backend', ['Vivado', 'XLS'])
def test_binary_ternary_activation(test_case_id, quantizer, position, backend):
    """A binary or ternary QActivation as the model output and before a Dense layer, over the whole range of
    ap_fixed<16,6>, with inputs it holds exactly."""
    X = np.random.default_rng(0).integers(-(2**15), 2**15, (1000, 8)) * 2.0**-10

    inp = Input(shape=(8,))
    x = QActivation(quantizer, name='act')(inp)
    if position == 'before_dense':
        x = Dense(4, name='fc')(x)
    model = Model(inputs=inp, outputs=x)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X).reshape(y_qkeras.shape)
    if position == 'output':
        np.testing.assert_array_equal(y_hls4ml, y_qkeras)
    else:
        np.testing.assert_allclose(y_hls4ml, y_qkeras, rtol=0, atol=1e-2)


@pytest.mark.xfail(
    reason='insert_node gives the ApplyAlpha of the QDense only to the first layer that reads it, not to the model output',
    strict=True,
)
def test_ternary_after_scaled_model_output(test_case_id):
    """On XLS, a scaled layer before a ternary activation that is also a model output keeps its scale."""
    backend = 'XLS'
    X = np.random.default_rng(0).uniform(-4, 4, (1000, 8))

    inp = Input(shape=(8,))
    x = QDense(1, kernel_quantizer=quantized_bits(8, 0, alpha='auto'), use_bias=False, name='fc')(inp)
    y = QActivation('ternary(alpha=1, threshold=0.5)', name='act')(x)
    model = Model(inputs=inp, outputs=[x, y])

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    x_qkeras, y_qkeras = model.predict(X)
    x_hls4ml, y_hls4ml = hls_model.predict(X)
    np.testing.assert_allclose(x_hls4ml.reshape(x_qkeras.shape), x_qkeras, rtol=0, atol=1e-2)
    np.testing.assert_array_equal(y_hls4ml.reshape(y_qkeras.shape), y_qkeras)


class BinaryDense(Dense):
    """A Dense layer with binary weights and bias, which hls4ml recognizes by its class name and binarizes itself."""

    def call(self, inputs):
        return keras.ops.matmul(inputs, keras.ops.where(self.kernel >= 0, 1.0, -1.0)) + keras.ops.where(
            self.bias >= 0, 1.0, -1.0
        )


@pytest.mark.parametrize('backend', ['Vitis', 'Catapult', 'Altera'])
@pytest.mark.parametrize('position', ['last', 'between'])
def test_binary_dense_bias(test_case_id, position, backend):
    """
    Test a BinaryDense layer with a bias after a binary activation, as the last layer or followed by batch normalization
    and a binary activation, into which hls4ml moves the bias.
    """

    model = Sequential([Input((16,)), BatchNormalization(), QActivation(binary()), BinaryDense(8)])
    if position == 'between':
        model.add(BatchNormalization())
        model.add(QActivation(binary()))
    rng = np.random.default_rng(0)
    for layer in model.layers:
        if isinstance(layer, BatchNormalization):
            n = layer.get_weights()[0].shape[0]
            layer.set_weights(
                [rng.uniform(0.5, 1.5, n), rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(0.5, 1.5, n)]
            )
        elif layer.get_weights():
            layer.set_weights([rng.uniform(-1, 1, w.shape) for w in layer.get_weights()])

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    # Inputs on a grid of 1/16, which the default precision holds exactly
    X = np.round(rng.uniform(-1, 1, (100, 16)) * 16) / 16
    y_keras = model.predict(X)
    y_hls = hls_model.predict(X).reshape(y_keras.shape)
    if position == 'between':
        # The binary output stores -1 as 0
        y_hls = 2 * y_hls - 1
    np.testing.assert_array_equal(y_hls, y_keras)


@pytest.fixture(scope='module')
def randX_1000_1():
    return randX(1000, 1)


# TODO: include quantized_relu tests when they are made to pass
# https://github.com/fastmachinelearning/hls4ml/issues/377
@pytest.mark.parametrize(
    'quantizer',
    [
        (quantized_bits(8, 0)),
        (quantized_bits(8, 4)),
        (quantized_bits(4, 2)),
        (quantized_bits(4, 0)),
        (quantized_bits(10, 0)),
        (quantized_relu(4)),
        (quantized_relu(4, 2)),
        (quantized_relu(8)),
        (quantized_relu(8, 4)),
        (quantized_relu(10)),
        (quantized_relu(10, 5)),
    ],
)
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_quantizer(test_case_id, randX_1000_1, quantizer, backend, io_type):
    """
    Test a single quantizer as an Activation function.
    Checks the type inference through the conversion is correct without just
    using the same logic.
    """
    X = randX_1000_1
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(QActivation(input_shape=(1,), activation=quantizer, name='quantizer'))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)
    # Goal is to get it passing with all equal
    np.testing.assert_array_equal(y_qkeras, y_hls4ml)


@pytest.mark.parametrize(
    'quantizer',
    [
        (quantized_relu(4, negative_slope=0.5)),
        (quantized_relu(8, 4, negative_slope=1.0)),
        (quantized_relu(10, 2, negative_slope=0.25)),
    ],
)
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_relu_negative_slope(test_case_id, randX_1000_1, quantizer, backend, io_type):
    """
    Test a transformation of quantized_relu with negative_slope to leaky_relu activation layer.
    """
    X = randX_1000_1
    X = -X  # Make it negative so leaky relu does something
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(QActivation(input_shape=(1,), activation=quantizer, name='quantizer'))
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)
    np.testing.assert_allclose(y_hls4ml, y_qkeras, rtol=1e-5, atol=0)


@pytest.mark.parametrize(
    'weight_quantizer,activation_quantizer,',
    [
        ('binary', 'binary'),
        ('ternary', 'ternary'),
        ('quantized_bits(4, 0, alpha=1)', 'quantized_relu(2, 0)'),
        ('quantized_bits(4, 0, alpha=1)', 'quantized_relu(4, 0)'),
        ('quantized_bits(4, 0, alpha=1)', 'quantized_relu(8, 0)'),
    ],
)
def test_qactivation_kwarg(test_case_id, randX_100_10, activation_quantizer, weight_quantizer):
    if activation_quantizer in ['binary']:
        name = 'bnbt_qdense_alpha'
    elif activation_quantizer in ['ternary']:
        name = 'bnbt_qdense_activation_scale'
    else:
        name = 'qdense_activation'

    inputs = Input(shape=(10,))

    outputs = QDense(
        10,
        activation=activation_quantizer,
        name='qdense',
        kernel_quantizer=weight_quantizer,
        bias_quantizer=weight_quantizer,
        kernel_initializer='lecun_uniform',
    )(inputs)
    model = Model(inputs, outputs)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')

    out_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=out_dir)
    hls_model.compile()

    # Verify if activation in hls_model
    assert name in [layer.name for layer in hls_model.get_layers()]

    # Output tests
    X = randX_100_10
    X = np.round(X * 2**10) * 2**-10
    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)
    if hasattr(eval(activation_quantizer), 'bits'):
        np.testing.assert_allclose(
            y_qkeras.ravel(), y_hls4ml.ravel(), atol=2 ** -(eval(activation_quantizer).bits - 1), rtol=1.0
        )
    else:
        if activation_quantizer == 'binary':
            y_hls4ml = np.where(y_hls4ml == 0, -1, 1)
        wrong = (y_hls4ml != y_qkeras).ravel()
        assert sum(wrong) / len(wrong) <= 0.005


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel'])
def test_qkeras_einsum_dense(test_case_id, randX_100_10, backend, io_type):
    """
    Test a QKeras-quantized activation -> EinsumDense -> QKeras-quantized activation topology.
    """
    if keras.__version__ < '3.0':
        pytest.skip('EinsumDense conversion is only supported for Keras v3')

    X = randX_100_10[:, :4]
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>

    inputs = Input(shape=(4,), name='input_layer')
    x = QActivation(quantized_bits(6, 0, alpha=1), name='input_quant')(inputs)
    x = EinsumDense(
        'bi,io->bo',
        output_shape=3,
        name='einsum_dense',
        kernel_initializer=keras.initializers.Constant(0.25),
        bias_axes=None,
    )(x)
    outputs = QActivation(quantized_relu(6, 0), name='output_quant')(x)
    model = Model(inputs, outputs)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_array_equal(y_qkeras, y_hls4ml.reshape(y_qkeras.shape))


ALL_BACKENDS = ['Vivado', 'Vitis', 'Altera']
RNN_LAYERS = ('QSimpleRNN', 'QLSTM', 'QGRU')

# Q layers built without quantizers: name -> (input shape, layer factory, supported backends)
NO_QUANT_LAYERS = {
    'QDense': (
        (10,),
        lambda: QDense(8, kernel_initializer='ones', bias_initializer='zeros', activation='quantized_relu(8, 0)'),
        ALL_BACKENDS,
    ),
    'QConv1D': ((8, 3), lambda: QConv1D(4, 3), ALL_BACKENDS),
    'QConv2D': ((8, 8, 3), lambda: QConv2D(4, (3, 3)), ALL_BACKENDS),
    'QDepthwiseConv2D': ((8, 8, 3), lambda: QDepthwiseConv2D((3, 3)), ['Vivado', 'Vitis']),
    'QSeparableConv1D': ((8, 3), lambda: QSeparableConv1D(4, 3), ['Vivado', 'Vitis']),
    'QSeparableConv2D': ((8, 8, 3), lambda: QSeparableConv2D(4, (3, 3)), ['Vivado', 'Vitis']),
    'QSimpleRNN': ((5, 3), lambda: QSimpleRNN(4, activation='relu'), ALL_BACKENDS),
    'QLSTM': (
        (5, 3),
        lambda: QLSTM(4, activation='tanh', recurrent_activation='sigmoid'),
        ALL_BACKENDS,
    ),
    'QGRU': (
        (5, 3),
        # QKeras' QGRUCell falls back to the input kernel when recurrent_quantizer is None
        # match the default fixed<24,8> since the Quartus GRU kernel shares one weight type
        lambda: QGRU(
            4,
            activation='tanh',
            recurrent_activation='sigmoid',
            reset_after=True,
            recurrent_quantizer='quantized_bits(24, 7, alpha=1)',
        ),
        ALL_BACKENDS,
    ),
    'QBatchNormalization': (
        (10,),
        lambda: QBatchNormalization(beta_quantizer=None, gamma_quantizer=None, mean_quantizer=None, variance_quantizer=None),
        ALL_BACKENDS,
    ),
    'QConv2DBatchnorm': ((8, 8, 3), lambda: QConv2DBatchnorm(4, (3, 3)), ALL_BACKENDS),
}


@pytest.mark.parametrize('layer', NO_QUANT_LAYERS)
@pytest.mark.parametrize('backend', ALL_BACKENDS)
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_quantizer_parsing(test_case_id, layer, backend, io_type):
    shape, make_layer, backends = NO_QUANT_LAYERS[layer]
    if backend not in backends:
        pytest.skip(f'{layer} is not supported on {backend}')
    if io_type == 'io_stream' and layer in RNN_LAYERS:
        pytest.skip('RNN layers are only tested with io_parallel')

    x_in = Input(shape)
    model = Model(x_in, make_layer()(x_in))
    model.compile()

    X = np.random.rand(100, *shape)
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X).reshape(y_qkeras.shape)

    if layer == 'QDense':
        np.testing.assert_array_equal(y_qkeras, y_hls4ml)
    else:
        np.testing.assert_allclose(y_hls4ml, y_qkeras, rtol=2e-2, atol=2e-2)


@pytest.fixture(scope='module')
def randX_100_8_8_1():
    return np.random.rand(100, 8, 8, 1)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'qconv_layer,input_shape,input_data_shape,layer_kwargs',
    [
        (QConv1D, (8, 2), (5, 8, 2), {'filters': 3, 'kernel_size': 3}),
        (QConv2D, (8, 8, 1), (5, 8, 8, 1), {'filters': 2, 'kernel_size': (3, 3)}),
    ],
    ids=['qconv1d', 'qconv2d'],
)
def test_qconv_activation_kwarg(test_case_id, qconv_layer, input_shape, input_data_shape, layer_kwargs, backend, io_type):
    """
    Test QConv1D and QConv2D handling with activation quantizers passed as layer kwargs.
    """
    X = np.random.default_rng(12345).random(input_data_shape)
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>

    inputs = Input(shape=input_shape, name='input_layer')
    outputs = qconv_layer(
        **layer_kwargs,
        name='qconv',
        kernel_quantizer='quantized_bits(4, 0, alpha=1)',
        bias_quantizer='quantized_bits(4, 0, alpha=1)',
        kernel_initializer='ones',
        bias_initializer='zeros',
        activation='quantized_relu(4, 0)',
    )(inputs)
    model = Model(inputs, outputs)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    assert 'qconv_activation' in config['LayerName']

    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        backend=backend,
        io_type=io_type,
        allow_da_fallback=False,
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_array_equal(y_qkeras, y_hls4ml.reshape(y_qkeras.shape))


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_qconv2dbn(test_case_id, randX_100_8_8_1, backend, io_type):
    """
    Test proper handling of QConv2DBatchnorm.
    """
    X = randX_100_8_8_1
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(
        QConv2DBatchnorm(
            4,
            kernel_size=(3, 3),
            input_shape=(8, 8, 1),
            kernel_quantizer='quantized_bits(8, 0, alpha=1)',
            kernel_initializer='ones',
            bias_quantizer='quantized_bits(8, 0, alpha=1)',
            bias_initializer='zeros',
            activation='quantized_relu(8, 0)',
        )
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_array_equal(y_qkeras, y_hls4ml.reshape(y_qkeras.shape))


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_qconv2dbn_no_quantizer(test_case_id, randX_100_8_8_1, backend, io_type):
    """
    QConv2DBatchnorm without kernel_quantizer/bias_quantizer used to either crash
    (weight_quantizer called as None) or silently skip BN folding for the bias
    (bias_quantizer is None), see #928.
    """
    X = randX_100_8_8_1
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(
        QConv2DBatchnorm(
            4,
            kernel_size=(3, 3),
            input_shape=(8, 8, 1),
            kernel_initializer='ones',
            bias_initializer='zeros',
        )
    )
    model.compile()

    # Non-trivial BN stats so folding actually changes the weights/bias
    bn = model.layers[0].batchnorm
    bn.moving_mean.assign(np.array([1.0, -2.0, 0.5, 0.2], dtype=np.float32))
    bn.moving_variance.assign(np.array([4.0, 9.0, 1.0, 0.25], dtype=np.float32))
    bn.gamma.assign(np.array([2.0, 0.5, 1.5, 1.0], dtype=np.float32))
    bn.beta.assign(np.array([0.1, 0.2, -0.3, 0.05], dtype=np.float32))

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=0, atol=2e-2)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
def test_qconv2dbn_strategy(test_case_id, backend, io_type, strategy):
    """
    With weights that are not all equal, the folded weights of QConv2DBatchnorm must reach the kernel in the order
    the strategy expects, see #1668.
    """
    rng = np.random.default_rng(0)
    model = Sequential()
    model.add(
        QConv2DBatchnorm(
            3,
            kernel_size=(3, 3),
            input_shape=(6, 6, 2),
            kernel_quantizer='quantized_bits(6, 0, alpha=1)',
            bias_quantizer='quantized_bits(6, 0, alpha=1)',
        )
    )
    model.compile()

    layer = model.layers[0]
    layer.kernel.assign(rng.uniform(-1, 1, layer.kernel.shape).astype(np.float32))
    bn = layer.batchnorm
    bn.moving_mean.assign(np.array([0.3, -0.2, 0.1], dtype=np.float32))
    bn.moving_variance.assign(np.array([2.0, 0.5, 1.5], dtype=np.float32))
    bn.gamma.assign(np.array([1.5, 0.75, -1.0], dtype=np.float32))
    bn.beta.assign(np.array([0.1, -0.2, 0.3], dtype=np.float32))

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,12>', backend=backend
    )
    config['LayerName'][layer.name]['Strategy'] = strategy
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    X = rng.uniform(-1, 1, (20, 6, 6, 2))
    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=0, atol=2e-2)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('padding', ['valid', 'same'])
@pytest.mark.parametrize(
    'qconv_layer,input_shape,layer_kwargs',
    [
        (QConv1DTranspose, (8, 2), {'kernel_size': 3, 'strides': 2, 'output_padding': 1}),
        (QConv2DTranspose, (8, 8, 1), {'kernel_size': (3, 3), 'strides': (2, 2)}),
    ],
    ids=['qconv1d_transpose', 'qconv2d_transpose'],
)
@pytest.mark.parametrize('alpha', ['1', '"auto_po2"'], ids=['alpha_1', 'alpha_auto_po2'])
def test_qconv_transpose(test_case_id, qconv_layer, input_shape, layer_kwargs, backend, padding, alpha):
    """
    Test proper handling of QConv1DTranspose and QConv2DTranspose.
    """
    X = np.random.default_rng(12345).random((100, *input_shape))
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>

    inputs = Input(shape=input_shape)
    outputs = qconv_layer(
        3,
        **layer_kwargs,
        padding=padding,
        kernel_quantizer=f'quantized_bits(4, 0, alpha={alpha})',
        bias_quantizer='quantized_bits(4, 0, alpha=1)',
        kernel_initializer=keras.initializers.RandomUniform(-0.3, 0.3, seed=1),
        bias_initializer=keras.initializers.RandomUniform(-1, 1, seed=2),
        activation='quantized_relu(6, 2)',
    )(inputs)
    model = Model(inputs, outputs)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type='io_parallel'
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_array_equal(y_qkeras, y_hls4ml.reshape(y_qkeras.shape))


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
@pytest.mark.parametrize(
    'kernel_quantizer',
    ['binary(alpha=1)', 'binary()', 'quantized_bits(4, 0, alpha=1)'],
    ids=['binary', 'binary_po2', 'bits'],
)
def test_qconv_transpose_binary_input(test_case_id, kernel_quantizer, strategy, io_type):
    """
    Test QConv2DTranspose with a binary input, which hls4ml stores as 0 for -1 and 1 for +1.
    """

    # Inputs away from zero, so that the binary activation gives the same signs in QKeras and hls4ml
    rng = np.random.default_rng(12345)
    X = rng.choice([-1, 1], (100, 6, 6, 1)) * rng.uniform(0.25, 1, (100, 6, 6, 1))

    inputs = Input(shape=(6, 6, 1))
    # The scale of the binary kernel and the activation make one layer with a binary output
    x = QConv2D(4, 1, kernel_quantizer=binary(), use_bias=False)(inputs)
    x = QActivation(binary())(x)
    outputs = QConv2DTranspose(
        3,
        kernel_size=3,
        strides=2,
        padding='same',
        kernel_quantizer=kernel_quantizer,
        bias_quantizer='quantized_bits(4, 0, alpha=1)',
        kernel_initializer=keras.initializers.RandomUniform(-1, 1, seed=1),
        bias_initializer=keras.initializers.RandomUniform(-1, 1, seed=2),
        name='qconv2d_transpose',
    )(x)
    model = Model(inputs, outputs)
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend='Vitis'
    )
    config['Model']['Strategy'] = strategy
    if strategy == 'Resource':
        config['LayerName']['qconv2d_transpose']['ReuseFactor'] = 4
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend='Vitis', io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_array_equal(y_qkeras, y_hls4ml.reshape(y_qkeras.shape))


@pytest.fixture(scope='module')
def randX_10_32_32_3():
    return np.random.rand(10, 32, 32, 3)


# Currently only Vivado and Vitis is supported for io_stream.
# Note, qkeras only supports 2d version of depthwise
def KQ():
    return quantized_bits(bits=8, integer=3, keep_negative=True, alpha=1.0, symmetric=False)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_stream'])
@pytest.mark.parametrize('quantized_bits', ['quantized_bits(6, 0, alpha=1)', KQ()])
@pytest.mark.parametrize('use_bias', [True, False])
@pytest.mark.parametrize('padding', ['valid', 'same'])
def test_qdepthwiseconv2d(test_case_id, randX_10_32_32_3, backend, io_type, quantized_bits, use_bias, padding):
    """
    Test proper handling of QDepthwiseConv2D.
    """
    X = randX_10_32_32_3
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(
        QDepthwiseConv2D(
            kernel_size=(3, 3),
            input_shape=(32, 32, 3),
            depthwise_quantizer=quantized_bits,
            bias_quantizer=quantized_bits,
            bias_initializer='he_normal',
            use_bias=use_bias,
            padding=padding,
            activation='quantized_relu(3, 0)',
        )
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=1e-2, atol=0.01)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
def test_quantised_po2_bit_width(test_case_id, backend, io_type, strategy):
    input_shape = 26
    output_shape = 6
    X = np.random.rand(100, input_shape)

    # Set a high bit-width, so that we ensure HLS doesn't allocate 2**bits for the multiplication
    # The biggest allowed bit-width in Vivado HLS is 65,536 (2**16)
    keras_model = Sequential()
    keras_model.add(
        QDense(output_shape, input_shape=(input_shape,), name='dense', kernel_quantizer=quantized_po2(18, max_value=2**20))
    )

    # Set weights to same high random number
    weights = keras_model.layers[0].get_weights()
    weights[0] = (2**18) * np.random.rand(input_shape, output_shape)
    keras_model.layers[0].set_weights(weights)

    # Assert output is the same and bit-width is not over-allocated [it would throw a run-time error]
    keras_model.compile()
    y_keras = keras_model.predict(X)

    hls_config = hls4ml.utils.config_from_keras_model(
        keras_model, granularity='name', default_precision='ap_fixed<64, 32>', default_reuse_factor=1, backend=backend
    )
    hls_config['Model']['Strategy'] = strategy
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, hls_config=hls_config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()
    y_hls = hls_model.predict(np.ascontiguousarray(X))

    np.testing.assert_allclose(y_hls.flatten(), y_keras.flatten(), rtol=2e-2)


def assert_rnn_weights_quantized(hls_layer, quantizers, backend):
    """Check that each weight of a recurrent layer is the model's weight quantized with its own quantizer.

    ``quantizers`` maps weight names to quantizers. Altera stores the kernels transposed.
    """
    for name, quantizer in quantizers.items():
        w = hls_layer.weights[name]
        expected = np.asarray(quantizer(w.data_unquantized))
        if backend == 'Altera' and expected.ndim == 2:
            expected = expected.T
        np.testing.assert_array_equal(w.data, expected)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
def test_qsimplernn(test_case_id, backend):
    """
    Test proper handling of QSimpleRNN.
    """
    X = np.linspace(-0.25, 0.25, 5)
    X = np.stack([X, X], axis=1).reshape(1, 5, 2)

    model = Sequential()
    model.add(Input(shape=(5, 2)))
    model.add(
        QSimpleRNN(
            4,
            kernel_quantizer='quantized_bits(16, 0, alpha=1)',
            recurrent_quantizer='quantized_bits(12, 0, alpha=1)',
            bias_quantizer='quantized_bits(8, 0, alpha=1)',
            state_quantizer='quantized_bits(16, 0, alpha=1)',
            activation='relu',
        )
    )
    # a bias that only its own quantizer rounds to zero
    *weights, bias = model.layers[0].get_weights()
    model.layers[0].set_weights([*weights, np.full_like(bias, 2**-10)])
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,1>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), atol=0.1)
    assert_rnn_weights_quantized(
        hls_model.graph[model.layers[0].name],
        {
            'weight': quantized_bits(16, 0, alpha=1),
            'recurrent_weight': quantized_bits(12, 0, alpha=1),
            'bias': quantized_bits(8, 0, alpha=1),
        },
        backend,
    )


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
def test_qlstm(test_case_id, backend):
    """
    Test proper handling of QLSTM.
    """
    X = np.linspace(-0.5, 0.5, 5)
    X = np.stack([X, X], axis=1).reshape(1, 5, 2)

    model = Sequential()
    model.add(Input(shape=(5, 2)))
    model.add(
        QLSTM(
            4,
            kernel_quantizer='quantized_bits(8, 0, alpha=1)',
            recurrent_quantizer='quantized_bits(6, 0, alpha=1)',
            bias_quantizer='quantized_bits(4, 0, alpha=1)',
            state_quantizer='quantized_bits(8, 0, alpha=1)',
            activation='tanh',
            recurrent_activation='sigmoid',
        )
    )
    # a bias that only its own quantizer rounds to zero
    *weights, bias = model.layers[0].get_weights()
    model.layers[0].set_weights([*weights, np.full_like(bias, 2**-5)])
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<8,1>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), atol=0.1)
    assert_rnn_weights_quantized(
        hls_model.graph[model.layers[0].name],
        {
            'weight': quantized_bits(8, 0, alpha=1),
            'recurrent_weight': quantized_bits(6, 0, alpha=1),
            'bias': quantized_bits(4, 0, alpha=1),
        },
        backend,
    )


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera'])
def test_qgru(test_case_id, backend):
    """
    Test proper handling of QGRU.
    """
    X = np.linspace(-0.5, 0.5, 5)
    X = np.stack([X, X], axis=1).reshape(1, 5, 2)

    model = Sequential()
    model.add(Input(shape=(5, 2)))
    model.add(
        QGRU(
            4,
            kernel_quantizer='quantized_bits(8, 0, alpha=1)',
            recurrent_quantizer='quantized_bits(6, 0, alpha=1)',
            bias_quantizer='quantized_bits(4, 0, alpha=1)',
            state_quantizer='quantized_bits(8, 0, alpha=1)',
            activation='tanh',
            recurrent_activation='sigmoid',
            reset_after='False',
        )
    )
    # a bias that only its own quantizer rounds to zero
    *weights, bias = model.layers[0].get_weights()
    model.layers[0].set_weights([*weights, np.full_like(bias, 2**-5)])
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<8,1>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), atol=0.1)
    assert_rnn_weights_quantized(
        hls_model.graph[model.layers[0].name],
        {
            'weight': quantized_bits(8, 0, alpha=1),
            'recurrent_weight': quantized_bits(6, 0, alpha=1),
            'bias': quantized_bits(4, 0, alpha=1),
            'recurrent_bias': quantized_bits(4, 0, alpha=1),
        },
        backend,
    )


RNN_QUANTIZERS = {
    'quantized_bits': {
        'weight': 'quantized_bits(8, 0, alpha=1)',
        'recurrent_weight': 'quantized_bits(6, 0, alpha=1)',
        'bias': 'quantized_bits(4, 0, alpha=1)',
    },
    'quantized_po2': {
        'weight': 'quantized_po2(4)',
        'recurrent_weight': 'quantized_po2(5)',
        'bias': 'quantized_po2(3)',
    },
}


def make_qrnn_model(layer, quantizers):
    """The model of #1579: one QKeras recurrent layer of 8 units on a (6, 4) input, with the given kernel, recurrent
    and bias quantizers. The weights are drawn from (-0.5, 0.5), so the bias is not zero and the model is the same
    with every Keras version."""
    kwargs = dict(
        kernel_quantizer=quantizers['weight'],
        recurrent_quantizer=quantizers['recurrent_weight'],
        bias_quantizer=quantizers['bias'],
    )
    layers = {
        'QSimpleRNN': lambda: QSimpleRNN(8, activation='relu', **kwargs),
        'QLSTM': lambda: QLSTM(8, activation='tanh', recurrent_activation='sigmoid', **kwargs),
        'QGRU': lambda: QGRU(8, activation='tanh', recurrent_activation='sigmoid', reset_after=True, **kwargs),
    }
    x_in = Input((6, 4))
    model = Model(x_in, layers[layer]()(x_in))
    rng = np.random.default_rng(1)
    model.layers[1].set_weights([rng.uniform(-0.5, 0.5, w.shape).astype('float32') for w in model.layers[1].get_weights()])
    return model


@pytest.mark.parametrize('layer', ['QSimpleRNN', 'QLSTM', 'QGRU'])
@pytest.mark.parametrize(
    'quantizers, strategy, backend',
    [(q, s, b) for q in RNN_QUANTIZERS for s in ('Latency', 'Resource') for b in ('Vivado', 'Vitis')]
    + [('quantized_bits', 'Latency', 'Altera')],  # no power-of-two kernels: Altera's SimpleRNN and LSTM do not compile
)
def test_qrnn_weight_quantizers(test_case_id, layer, quantizers, strategy, backend):
    """The kernel, recurrent and bias quantizers of a QKeras recurrent layer are applied to its weights, so hls4ml
    computes with the same weights as QKeras. The three quantizers differ, so each weight has to get its own."""
    quantizers = RNN_QUANTIZERS[quantizers]
    model = make_qrnn_model(layer, quantizers)
    X = np.round(np.random.default_rng(0).uniform(-0.5, 0.5, (50, 6, 4)) * 2**7) * 2**-7

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='ap_fixed<24,10>'
    )
    config['LayerName'][model.layers[1].name]['Strategy'] = strategy
    if strategy == 'Resource':
        # 4 inputs in 2 lanes over 3 cycles: the weights are padded with zeros
        config['LayerName'][model.layers[1].name]['ReuseFactor'] = 3
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, backend=backend, output_dir=output_dir)
    hls_model.compile()

    hls_layer = hls_model.graph[model.layers[1].name]
    if strategy == 'Latency':  # the Resource strategy lays the weights out in the order its cell reads them
        expected = {name: get_quantizer(q) for name, q in quantizers.items()}
        if layer == 'QGRU':
            expected['recurrent_bias'] = get_quantizer(quantizers['bias'])
        assert_rnn_weights_quantized(hls_layer, expected, backend)
    for w in hls_layer.weights.values():
        if isinstance(w, ExponentWeightVariable):  # every exponent written to the project fits the type, zero padding too
            assert w._format()[..., 1].min() >= -(2 ** (w.type.precision.width - 1))

    y_qkeras = model.predict(X, verbose=0)
    y_hls4ml = hls_model.predict(X).reshape(y_qkeras.shape)
    np.testing.assert_allclose(y_hls4ml, y_qkeras, rtol=0, atol=0.05)


def test_qlstm_altera_gate_quantizers(test_case_id):
    """On Altera the LSTM weights are split per gate, and each piece gets the quantizer and the type of the array it
    comes from: the kernel, the recurrent kernel or the bias. Conversion only; compiling needs the Altera toolchain."""
    bits = {'weight': 8, 'recurrent_weight': 4, 'bias': 3}
    quantizers = {name: f'quantized_bits({b}, 0, alpha=1)' for name, b in bits.items()}
    model = make_qrnn_model('QLSTM', quantizers)
    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend='Altera', default_precision='ap_fixed<24,10>'
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, backend='Altera', output_dir=output_dir)

    hls_layer = hls_model.graph[model.layers[1].name]
    assert_rnn_weights_quantized(hls_layer, {name: get_quantizer(q) for name, q in quantizers.items()}, 'Altera')
    arrays = dict(zip(('weight', 'recurrent_weight', 'bias'), model.layers[1].get_weights()))
    for i, gate in enumerate('ifco'):
        for name, q in quantizers.items():
            w = hls_layer.weights[f'{name}_{gate}']
            expected = np.asarray(get_quantizer(q)(arrays[name][..., 8 * i : 8 * (i + 1)]))
            np.testing.assert_array_equal(w.data, expected.T if expected.ndim == 2 else expected)
            assert (w.type.precision.width, w.type.precision.integer) == (bits[name], 1)


@pytest.mark.parametrize('rnn_layer', ['SimpleRNN', 'LSTM', 'GRU', 'Bidirectional'])
@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('strategy', ['Latency', 'Resource'])
def test_binary_input_rnn(test_case_id, rnn_layer, backend, io_type, strategy):
    """A binary input to a recurrent layer does not make its recurrent multiplication treat the state as binary.

    BatchNormalization followed by a binary activation is merged into one layer whose output has the 1-bit binary type.
    """
    if rnn_layer == 'Bidirectional' and io_type == 'io_stream':
        pytest.skip('Bidirectional is only supported with io_parallel')

    layers = {
        'SimpleRNN': lambda: SimpleRNN(8, name='rnn'),
        'LSTM': lambda: LSTM(8, name='rnn'),
        'GRU': lambda: GRU(8, name='rnn'),
        'Bidirectional': lambda: Bidirectional(LSTM(8), name='rnn'),
    }
    x_in = Input((6, 4))
    x = BatchNormalization()(x_in)
    x = QActivation('binary')(x)
    model = Model(x_in, layers[rnn_layer]()(x))
    model.compile()

    # Exact in the input type and never zero, so the binary activation gives the same sign in Keras and hls4ml
    X = np.round((np.random.rand(50, 6, 4) * 2 - 1) * 2**8) * 2**-8
    X[X == 0] = 2**-8

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<24,10>', backend=backend
    )
    config['LayerName']['rnn']['Strategy'] = strategy
    config['LayerName']['rnn']['ReuseFactor'] = 1 if strategy == 'Latency' else 4
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    hls_model.compile()

    y_keras = model.predict(X)
    y_hls4ml = hls_model.predict(X).reshape(y_keras.shape)
    np.testing.assert_allclose(y_hls4ml, y_keras, rtol=0, atol=5e-2)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_stream'])
@pytest.mark.parametrize('activation', [None, 'quantized_relu(8,3)'])
def test_qseparableconv1d(test_case_id, backend, io_type, activation):
    """
    Test proper handling of QSeparableConv1D, also with a quantized activation, which is split off.
    """
    x_in = Input((13, 20), name='input_layer')
    x = QSeparableConv1D(
        5,
        3,
        depthwise_quantizer=quantized_bits(8, 3, alpha=1),
        pointwise_quantizer=quantized_bits(8, 3, alpha=1),
        bias_quantizer=quantized_bits(8, 3, alpha=1),
        activation=activation,
        name='qsepconv_1',
    )(x_in)
    model = Model(inputs=x_in, outputs=x)

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='fixed<23,7>'
    )

    # Use 8 bits for input
    config['LayerName']['input_layer']['Precision']['result'] = 'fixed<8,1>'
    # default_precision is will be used for accum_t and result_t of the conv layer, so we don't need to set them here
    # We need <15,4> for the result of depthwise step
    config['LayerName']['qsepconv_1']['Precision']['dw_output'] = 'fixed<15,4>'

    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        io_type=io_type,
    )
    hls_model.compile()

    data = np.random.rand(100, 13, 20)
    input_quantizer = quantized_bits(8, 0, alpha=1)
    dataq = input_quantizer(data).numpy()

    y_qkeras = model.predict(dataq)
    y_hls4ml = hls_model.predict(dataq)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=0, atol=0)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
@pytest.mark.parametrize('io_type', ['io_stream'])
def test_qseparableconv2d(test_case_id, backend, io_type):
    """
    Test proper handling of QSeparableConv2D.
    """
    x_in = Input((13, 21, 20), name='input_layer')
    x = QSeparableConv2D(
        5,
        3,
        depthwise_quantizer=quantized_bits(8, 3, alpha=1),
        pointwise_quantizer=quantized_bits(8, 3, alpha=1),
        bias_quantizer=quantized_bits(8, 3, alpha=1),
        name='qsepconv_1',
    )(x_in)
    model = Model(inputs=x_in, outputs=x)

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', backend=backend, default_precision='fixed<23,7>'
    )

    # Use 8 bits for input
    config['LayerName']['input_layer']['Precision']['result'] = 'fixed<8,1>'
    # default_precision is will be used for accum_t and result_t of the conv layer, so we don't need to set them here
    # We need <15,4> for the result of depthwise step
    config['LayerName']['qsepconv_1']['Precision']['dw_output'] = 'fixed<15,4>'

    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        io_type=io_type,
    )
    hls_model.compile()

    data = np.random.rand(100, 13, 21, 20)
    input_quantizer = quantized_bits(8, 0, alpha=1)
    dataq = input_quantizer(data).numpy()

    y_qkeras = model.predict(dataq)
    y_hls4ml = hls_model.predict(dataq)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=0, atol=0)


def test_qconv_dilation_parse():
    """QConv delegates to the base conv parser, so dilation is ingested there (into the
    'dilation' attribute, with the output shape following the dilated kernel extent). The
    backends refuse dilation, so only the parser is run."""
    model = Sequential()
    model.add(
        QConv2D(
            4,
            kernel_size=(3, 3),
            dilation_rate=(2, 2),
            input_shape=(8, 8, 1),
            kernel_quantizer='quantized_bits(8, 0, alpha=1)',
            bias_quantizer='quantized_bits(8, 0, alpha=1)',
        )
    )
    model.compile()

    layer_list, *_ = hls4ml.converters.parse_keras_v3_model(model)
    conv_layer = [layer for layer in layer_list if 'Conv' in layer['class_name']][0]
    assert conv_layer['dilation'] == 2
    assert [conv_layer['out_height'], conv_layer['out_width'], conv_layer['n_filt']] == list(model.output_shape[1:])


@pytest.mark.parametrize('backend', ['Vivado'])
@pytest.mark.parametrize('io_type', ['io_stream'])
def test_qconv_grouped_depthwise(test_case_id, backend, io_type):
    """A depthwise-shaped grouped QConv (groups == in_channels == filters) is routed to
    DepthwiseConv, carrying its kernel quantizer along as the depthwise quantizer."""
    X = np.random.rand(10, 8, 8, 4)
    X = np.round(X * 2**10) * 2**-10  # make it an exact ap_fixed<16,6>
    model = Sequential()
    model.add(
        QConv2D(
            4,
            kernel_size=(3, 3),
            groups=4,
            input_shape=(8, 8, 4),
            kernel_quantizer='quantized_bits(8, 0, alpha=1)',
            bias_quantizer='quantized_bits(8, 0, alpha=1)',
        )
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='fixed<24,8>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type=io_type
    )
    assert 'DepthwiseConv2D' in [layer.class_name for layer in hls_model.get_layers()]
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), rtol=0, atol=1e-3)


@pytest.mark.parametrize('backend', ['Vivado'])
def test_qlstm_no_bias(test_case_id, backend):
    """use_bias=False previously crashed the parser instead of substituting zeros."""
    X = np.linspace(-0.5, 0.5, 5)
    X = np.stack([X, X], axis=1).reshape(1, 5, 2)

    model = Sequential()
    model.add(Input(shape=(5, 2)))
    model.add(
        QLSTM(
            4,
            use_bias=False,
            kernel_quantizer='quantized_bits(16, 0, alpha=1)',
            recurrent_quantizer='quantized_bits(16, 0, alpha=1)',
            state_quantizer='quantized_bits(16, 0, alpha=1)',
            activation='tanh',
            recurrent_activation='sigmoid',
        )
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(
        model, granularity='name', default_precision='ap_fixed<16,1>', backend=backend
    )
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir, backend=backend)
    hls_model.compile()

    y_qkeras = model.predict(X)
    y_hls4ml = hls_model.predict(X)

    np.testing.assert_allclose(y_qkeras, y_hls4ml.reshape(y_qkeras.shape), atol=0.1)


def test_qgru_reset_after_false_parse(test_case_id):
    """reset_after=False is parsed faithfully (apply_reset_gate='before', flat bias,
    zero recurrent bias); backends are responsible for implementing or rejecting it."""
    model = Sequential()
    model.add(Input(shape=(5, 2)))
    model.add(
        QGRU(
            4,
            kernel_quantizer='quantized_bits(8, 0, alpha=1)',
            recurrent_quantizer='quantized_bits(8, 0, alpha=1)',
            bias_quantizer='quantized_bits(8, 0, alpha=1)',
            state_quantizer='quantized_bits(8, 0, alpha=1)',
            activation='tanh',
            recurrent_activation='sigmoid',
            reset_after=False,
        )
    )
    model.compile()

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(model, hls_config=config, output_dir=output_dir)
    gru_layer = [layer for layer in hls_model.get_layers() if layer.class_name == 'GRU'][0]
    assert gru_layer.get_attr('apply_reset_gate') == 'before'
    assert gru_layer.get_weights('bias').data.shape == (12,)
    assert not gru_layer.get_weights('recurrent_bias').data.any()


def binary_input_model(input_shape, layer, seed=0):
    """A model in which ``layer`` has a binary input: a layer, batch normalization and a binary activation, which
    hls4ml merges into one layer whose 1-bit output stores -1 as 0."""

    keras.utils.set_random_seed(seed)
    front_shape = (8,) if len(input_shape) == 1 else (*input_shape[:-1], 3)
    x_in = Input(front_shape)
    front = {1: QDense, 2: QConv1D, 3: QConv2D}[len(input_shape)]
    q = {'kernel_quantizer': quantized_bits(4, 0, alpha=1), 'use_bias': False}
    x = front(input_shape[-1], **q) if front is QDense else front(input_shape[-1], 1, **q)
    x = BatchNormalization()(x(x_in))
    model = Model(x_in, layer(QActivation(binary())(x)))
    rng = np.random.default_rng(seed)
    for lay in model.layers:
        ws = lay.get_weights()
        if ws and isinstance(lay, BatchNormalization):
            lay.set_weights(
                [
                    rng.uniform(0.5, 1.5, ws[0].shape),
                    rng.uniform(-0.3, 0.3, ws[1].shape),
                    rng.uniform(-0.3, 0.3, ws[2].shape),
                    rng.uniform(0.5, 1.5, ws[3].shape),
                ]
            )
        elif ws:
            lay.set_weights([rng.uniform(-1, 1, w.shape) for w in ws])
    return model


def predict_exact(
    model,
    test_case_id,
    backend,
    io_type,
    precision='fixed<24,12>',
    strategy='Latency',
    reuse_factor=1,
    granularity='name',
    parallelization_factor=None,
):
    """The hls4ml model, its output and the Keras output, for inputs that are multiples of 1/16. The values that reach
    a binary or ternary activation are then exact in both, so the two outputs must be equal."""

    config = hls4ml.utils.config_from_keras_model(
        model, granularity=granularity, backend=backend, default_precision=precision
    )
    config['Model']['Strategy'] = strategy
    config['Model']['ReuseFactor'] = reuse_factor
    for layer_config in config.get('LayerName', {}).values():
        layer_config['ReuseFactor'] = reuse_factor
        if parallelization_factor is not None:
            layer_config['ParallelizationFactor'] = parallelization_factor
    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
        io_type=io_type,
        # The DA fallback replaces the batch normalization, which then does not merge with the binary activation
        allow_da_fallback=False,
    )
    hls_model.compile()
    X = (np.round(np.random.default_rng(1).uniform(-1, 1, (50, *model.input_shape[1:])) * 16) / 16).astype(np.float32)
    y_keras = model.predict(X, verbose=0)
    y_hls4ml = hls_model.predict(X).reshape(y_keras.shape)
    if isinstance(list(hls_model.graph.values())[-1].get_output_variable().type.precision, XnorPrecisionType):
        y_hls4ml = 2 * y_hls4ml - 1
    return hls_model, y_hls4ml, y_keras


def binary_layers(hls_model):
    return [
        node for node in hls_model.graph.values() if isinstance(node.get_output_variable().type.precision, XnorPrecisionType)
    ]


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Altera', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'kernel_quantizer',
    [binary(alpha=1), binary(alpha='auto_po2'), quantized_bits(4, 0, alpha=1), quantized_po2()],
    ids=['binary', 'binary_auto_po2', 'bits', 'po2'],
)
@pytest.mark.parametrize('layer', ['dense', 'conv1d', 'conv2d', 'depthwise'])
def test_binary_input(test_case_id, layer, kernel_quantizer, backend, io_type):
    """
    Test layers with a binary input and binary, scaled binary, 4-bit fixed-point and 8-bit power-of-two weights, with a
    bias.
    """

    if layer == 'depthwise' and backend == 'Altera':
        pytest.skip(f'{layer} is not supported on {backend}')
    bias = {'bias_quantizer': quantized_bits(8, 3)}
    if layer == 'dense':
        input_shape, tested = (16,), QDense(5, kernel_quantizer=kernel_quantizer, **bias)
    elif layer == 'conv1d':
        input_shape, tested = (10, 4), QConv1D(5, 3, kernel_quantizer=kernel_quantizer, **bias)
    elif layer == 'conv2d':
        input_shape, tested = (6, 6, 4), QConv2D(5, 3, kernel_quantizer=kernel_quantizer, **bias)
    else:
        input_shape, tested = (6, 6, 4), QDepthwiseConv2D(3, depthwise_quantizer=kernel_quantizer, **bias)
    model = binary_input_model(input_shape, tested)
    hls_model, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    assert len(binary_layers(hls_model)) == 1
    if isinstance(kernel_quantizer, quantized_po2):
        # The exponent field holds only the exponents of the weights, which keeps their products with binary data narrow
        assert hls_model.graph[tested.name].get_weights('weight').type.precision.width < 8
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('kernel_quantizer', [binary(alpha=1), quantized_bits(4, 0, alpha=1)], ids=['binary', 'bits'])
@pytest.mark.parametrize('layer', ['conv1d', 'conv2d', 'depthwise', 'separable'])
def test_binary_same_padding(test_case_id, layer, kernel_quantizer, backend, io_type):
    """
    Test convolutions with 'same' padding and a binary input. The binary type stores -1 as 0 and cannot hold the padded
    zeros.
    """

    if layer in ('depthwise', 'separable') and backend != 'Vitis':
        pytest.skip(f'{layer} is tested on Vitis only')
    q = {'bias_quantizer': quantized_bits(8, 3), 'padding': 'same'}
    if layer == 'conv1d':
        input_shape, tested = (10, 4), QConv1D(5, 3, kernel_quantizer=kernel_quantizer, **q)
    elif layer == 'conv2d':
        input_shape, tested = (6, 6, 4), QConv2D(5, 3, kernel_quantizer=kernel_quantizer, **q)
    elif layer == 'depthwise':
        input_shape, tested = (6, 6, 4), QDepthwiseConv2D(3, depthwise_quantizer=kernel_quantizer, **q)
    else:
        input_shape, tested = (
            (6, 6, 4),
            QSeparableConv2D(5, 3, depthwise_quantizer=kernel_quantizer, pointwise_quantizer=kernel_quantizer, **q),
        )
    model = binary_input_model(input_shape, tested)
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'layer',
    [
        'zero_padding',
        'reshape',
        'upsampling',
        'transpose',
        'cropping',
        'concatenate',
        'maximum',
        'max_pooling_same',
        'global_max_pooling',
    ],
)
def test_binary_data_movement(test_case_id, layer, backend, io_type):
    """
    Test layers that move or select binary data, followed by a layer that computes with it.
    """

    if layer == 'cropping' and backend != 'Vitis':
        pytest.skip(f'{layer} is not supported on {backend}')
    if layer == 'max_pooling_same' and io_type == 'io_stream':
        pytest.skip('Pooling in io_stream does not support padding')
    input_shape, move = {
        'zero_padding': ((4, 4, 4), ZeroPadding2D(1)),
        'reshape': ((64,), Reshape((4, 4, 4))),
        'upsampling': ((3, 3, 4), UpSampling2D(2)),
        'transpose': ((6, 4, 4), Permute((2, 1, 3))),
        'cropping': ((6, 6, 4), Cropping2D(1)),
        'concatenate': ((6, 6, 4), lambda x: Concatenate()([x, x])),
        'maximum': ((6, 6, 4), lambda x: Maximum()([x, Permute((2, 1, 3))(x)])),
        'max_pooling_same': ((5, 5, 4), MaxPooling2D(2, padding='same')),
        'global_max_pooling': ((6, 6, 4), GlobalMaxPooling2D()),
    }[layer]
    q = {'kernel_quantizer': quantized_bits(4, 0, alpha=1), 'bias_quantizer': quantized_bits(8, 3)}
    tested = QDense(5, **q) if layer == 'global_max_pooling' else QConv2D(5, 3, **q)
    model = binary_input_model(input_shape, lambda x: tested(move(x)))
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('layer', ['max_pooling', 'upsampling'])
def test_binary_activation_after_data_movement(test_case_id, layer, backend, io_type):
    """
    Test a batch normalization and binary activation after a layer that moves binary data. The merged layer compares its
    input with thresholds for the type of that input, which the moving layer gets after the merge.
    """

    input_shape, move = {'max_pooling': ((6, 6, 4), MaxPooling2D(2)), 'upsampling': ((3, 3, 4), UpSampling2D(2))}[layer]
    q = {'kernel_quantizer': quantized_bits(4, 0, alpha=1), 'bias_quantizer': quantized_bits(8, 3)}
    bn, tested = BatchNormalization(), QConv2D(5, 3, **q)
    model = binary_input_model(input_shape, lambda x: tested(QActivation(binary())(bn(move(x)))))
    # Thresholds on both sides of 0, and negative scales
    rng = np.random.default_rng(1)
    gamma, beta, mean, var = bn.get_weights()
    bn.set_weights([rng.uniform(-2, 2, gamma.shape), rng.uniform(-2, 2, beta.shape), rng.uniform(-1, 1, mean.shape), var])
    hls_model, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    # The recorded input type still matches after the backend converts the types
    for node in hls_model.graph.values():
        if node.class_name == 'BatchNormalizationQuantizedTanh':
            assert node.get_attr('thresholds_input') == node.thresholds_input()
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('max_value', [None, 0.5], ids=['relu', 'clipped_relu'])
def test_binary_relu(test_case_id, max_value, backend, io_type):
    """
    Test ReLU with a binary input. It gives 0 for both -1 and 0, so taking the 0 that stores -1 as 0 changes nothing.
    """

    if max_value is not None and backend != 'Vitis':
        pytest.skip(f'Clipped ReLU is not supported on {backend}')
    model = binary_input_model((6, 6, 4), ReLU(max_value=max_value))
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera', 'Catapult'])
@pytest.mark.parametrize('layer', ['add', 'average_pooling'])
def test_binary_input_not_supported(test_case_id, layer, backend):
    """
    Test that conversion stops for a layer that would take the 0 that stores -1 in binary data as 0.
    """

    compute = {'add': lambda x: Add()([x, x]), 'average_pooling': AveragePooling2D(2)}[layer]
    model = binary_input_model((6, 6, 4), compute)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    with pytest.raises(RuntimeError, match='has a binary input'):
        hls4ml.converters.convert_from_keras_model(
            model,
            hls_config=config,
            output_dir=str(test_root_path / test_case_id),
            backend=backend,
            # The DA fallback replaces the batch normalization, which then does not merge with the binary activation
            allow_da_fallback=False,
        )


@pytest.mark.parametrize(
    'case', ['binary_input_binary_weights', 'binary_input_po2_weights', 'binary_weights', 'po2_weights']
)
def test_binary_accumulator(test_case_id, case):
    """
    Test that the accumulator type inferred for binary and power-of-two types holds sums beyond the default precision.
    """

    precision = 'fixed<16,6>'
    kernel_quantizer = quantized_po2(4) if 'po2' in case else binary(alpha=1)
    tested = QDense(5, kernel_quantizer=kernel_quantizer, use_bias=False)
    if case.startswith('binary_input'):
        model = binary_input_model((512,), tested)
        # Weights near -1 and +1 give sums of +-1 values that go beyond the range of the default precision
        rng = np.random.default_rng(0)
        tested.set_weights([rng.choice([-1, 1], (512, 5)) * rng.uniform(0.75, 1, (512, 5))])
        _, y_hls4ml, y_keras = predict_exact(model, test_case_id, 'Vitis', 'io_parallel', precision)
    else:
        model = Sequential([Input((512,)), tested])
        # Weights near 1 and positive inputs give sums of a few hundred, beyond the range of the default precision
        model.set_weights([np.random.default_rng(0).uniform(0.75, 1, (512, 5))])
        config = hls4ml.utils.config_from_keras_model(
            model, granularity='name', backend='Vitis', default_precision=precision
        )
        hls_model = hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis'
        )
        hls_model.compile()
        X = np.round(np.random.default_rng(1).uniform(0, 1, (20, 512)) * 2**8) / 2**8
        y_keras = model.predict(X, verbose=0)
        y_hls4ml = hls_model.predict(X).reshape(y_keras.shape)
    assert np.abs(y_keras).max() > 32
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('strategy, reuse_factor', [('Latency', 1), ('Resource', 4), ('resource_unrolled', 4)])
def test_binary_network(test_case_id, io_type, strategy, reuse_factor):
    """
    Test a binary network: binary Dense layers with a bias, each followed by batch normalization and a binary
    activation.
    """

    q = {'kernel_quantizer': binary(alpha=1), 'bias_quantizer': quantized_bits(8, 3)}
    model = binary_input_model(
        (32,), lambda x: QDense(5, **q)(QActivation(binary())(BatchNormalization()(QDense(32, **q)(x))))
    )
    hls_model, y_hls4ml, y_keras = predict_exact(
        model, test_case_id, 'Vitis', io_type, strategy=strategy, reuse_factor=reuse_factor
    )
    assert len(binary_layers(hls_model)) == 2
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_binary_pointwise_conv1d(test_case_id, backend):
    """
    Test a pointwise Conv1D with binary input and weights that computes all its outputs at once.
    """

    q = {'kernel_quantizer': binary(alpha=1), 'bias_quantizer': quantized_bits(8, 3)}
    model = binary_input_model((10, 4), QConv1D(5, 1, **q))
    # A parallelization factor equal to the output width computes all pixels at once, in pointwise_conv_1d_latency_cl
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, 'io_parallel', parallelization_factor=10)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
def test_binary_dot(test_case_id, backend):
    """
    Test the dot product of two binary tensors, whose sum starts at zero rather than at nnet::init.
    """

    q = {'kernel_quantizer': binary(alpha=1), 'use_bias': False}
    model = binary_input_model(
        (16,), lambda x: Dot(axes=1)([x, QActivation(binary())(BatchNormalization()(QDense(16, **q)(x)))])
    )
    hls_model, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, 'io_parallel')
    assert len(binary_layers(hls_model)) == 2
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('activation', [binary(), ternary()], ids=['binary', 'ternary'])
@pytest.mark.parametrize('layer', ['dense', 'conv2d', 'binary'])
def test_binary_activation_scale_sign(test_case_id, layer, activation, backend, io_type):
    """
    Test batch normalization with scales of both signs, after a layer or of binary data, followed by a binary or ternary
    activation, which hls4ml merges into thresholds.
    """

    keras.utils.set_random_seed(0)
    if layer == 'dense':
        x_in = Input((8,))
        x = QDense(16, kernel_quantizer=quantized_bits(4, 0, alpha=1), bias_quantizer=quantized_bits(8, 3))(x_in)
    elif layer == 'conv2d':
        x_in = Input((6, 6, 3))
        x = QConv2D(4, 3, kernel_quantizer=quantized_bits(4, 0, alpha=1), bias_quantizer=quantized_bits(8, 3))(x_in)
    else:
        x_in = Input((8,))
        x = QDense(16, kernel_quantizer=quantized_bits(4, 0, alpha=1), bias_quantizer=quantized_bits(8, 3))(x_in)
        x = QActivation(binary())(BatchNormalization()(x))
    bn = BatchNormalization()
    model = Model(x_in, QActivation(activation)(bn(x)))
    rng = np.random.default_rng(0)
    n = bn.output.shape[-1]
    model.layers[1].set_weights([rng.uniform(-1, 1, w.shape) for w in model.layers[1].get_weights()])
    gamma = rng.uniform(0.5, 1.5, n) * np.tile([1, -1], n // 2)
    bn.set_weights([gamma, rng.uniform(-0.3, 0.3, n), rng.uniform(-0.3, 0.3, n), rng.uniform(0.5, 1.5, n)])

    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'activation', [None, binary(), binary(use_01=True), ternary()], ids=['none', 'binary', 'binary_01', 'ternary']
)
def test_qbatchnorm(test_case_id, activation, backend, io_type):
    """
    Test QBatchNormalization with its default quantizers, which make negative scales zero, alone or followed by a
    binary or ternary activation.
    """

    keras.utils.set_random_seed(0)
    dense = QDense(16, kernel_quantizer=quantized_bits(4, 0, alpha=1), bias_quantizer=quantized_bits(8, 3))
    bn = QBatchNormalization()
    model = Sequential([Input((8,)), dense, bn] + ([QActivation(activation)] if activation is not None else []))
    rng = np.random.default_rng(0)
    dense.set_weights([rng.uniform(-1, 1, w.shape) for w in dense.get_weights()])
    gamma = rng.uniform(0.5, 1.5, 16) * np.tile([1, -1], 8)
    bn.set_weights([gamma, rng.uniform(-0.3, 0.3, 16), rng.uniform(-0.3, 0.3, 16), rng.uniform(0.5, 1.5, 16)])

    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    if activation is None:
        np.testing.assert_allclose(y_hls4ml, y_keras, atol=0.01)
    else:
        np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera', 'Catapult'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('layer', ['dense', 'conv2d'])
@pytest.mark.parametrize('activation', [ternary(), quantized_relu(4, 2)], ids=['ternary', 'relu'])
def test_po2_weights(test_case_id, activation, layer, backend, io_type):
    """
    Test power-of-two weights of the default 8 bits, with small and large exponents, after narrow data. Each product
    must keep every bit of the input shifted by the exponent.
    """

    keras.utils.set_random_seed(0)
    q = {'kernel_quantizer': quantized_po2(), 'bias_quantizer': quantized_bits(8, 3)}
    if layer == 'dense':
        input_shape, tested = (16,), QDense(5, **q)
    else:
        input_shape, tested = (6, 6, 3), QConv2D(4, 3, **q)
    model = Sequential([Input(input_shape), QActivation(activation), tested])
    rng = np.random.default_rng(0)
    kernel, bias = tested.get_weights()
    # Small enough for the float32 sums of Keras to be exact
    kernel = rng.uniform(-1, 1, kernel.shape) * rng.choice([1 / 64, 4], kernel.shape)
    tested.set_weights([kernel, rng.uniform(-1, 1, bias.shape)])
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('layer', ['dense', 'conv2d'])
def test_po2_bias(test_case_id, layer, backend, io_type):
    """
    Test layers with a power-of-two bias of the default 8 bits.
    """

    keras.utils.set_random_seed(0)
    q = {'kernel_quantizer': quantized_bits(4, 0, alpha=1), 'bias_quantizer': quantized_po2()}
    if layer == 'dense':
        model = Sequential([Input((8,)), QDense(5, **q)])
    else:
        model = Sequential([Input((6, 6, 3)), QConv2D(5, 3, **q)])
    rng = np.random.default_rng(0)
    model.set_weights([rng.uniform(-1, 1, w.shape) for w in model.get_weights()])
    hls_model, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    # The bias type holds the values of the bias, rather than 2^e for every exponent of 8 bits, which takes 257 bits
    assert hls_model.graph[model.layers[0].name].get_weights('bias').type.precision.width < 32
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'activation',
    [binary(use_01=True), ternary(), ternary(threshold=0.25), ternary(threshold=0.5)],
    ids=['binary_01', 'ternary', 'ternary_t025', 'ternary_t05'],
)
def test_binary_activation_without_batchnorm(test_case_id, activation, backend, io_type):
    """
    Test binary and ternary activations that follow a layer directly, without batch normalization.
    """

    keras.utils.set_random_seed(0)
    q = {'kernel_quantizer': quantized_bits(4, 0, alpha=1), 'bias_quantizer': quantized_bits(8, 3)}
    model = Sequential([Input((8,)), QDense(16, **q), QActivation(activation)])
    rng = np.random.default_rng(0)
    model.set_weights([rng.uniform(-1, 1, w.shape) for w in model.get_weights()])
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, io_type)
    np.testing.assert_array_equal(y_hls4ml, y_keras)


@pytest.mark.parametrize('backend', ['Vitis'])
@pytest.mark.parametrize(
    'kernel_quantizer', [binary(alpha='auto'), quantized_bits(4, 0, alpha='auto')], ids=['binary', 'bits']
)
@pytest.mark.parametrize('layer', ['depthwise', 'separable'])
def test_depthwise_weight_scale(test_case_id, layer, kernel_quantizer, backend):
    """
    Test depthwise and separable convolutions with a weight scale (alpha) computed by QKeras.
    """

    keras.utils.set_random_seed(0)
    bias = {'bias_quantizer': quantized_bits(8, 3)}
    if layer == 'depthwise':
        conv = QDepthwiseConv2D(3, depthwise_quantizer=kernel_quantizer, **bias)
    else:
        conv = QSeparableConv2D(4, 3, depthwise_quantizer=kernel_quantizer, pointwise_quantizer=kernel_quantizer, **bias)
    model = Sequential([Input((6, 6, 3)), conv])
    rng = np.random.default_rng(0)
    model.set_weights([rng.uniform(-1, 1, w.shape) for w in model.get_weights()])
    _, y_hls4ml, y_keras = predict_exact(model, test_case_id, backend, 'io_stream')
    np.testing.assert_allclose(y_hls4ml, y_keras, atol=0.01)


@pytest.mark.parametrize('backend', ['Vivado', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_qkeras_pruning(test_case_id, backend, io_type):
    """
    Test conversion of a pruned QKeras model to hls4ml.

    Checks that:
      - Magnitude pruning is applied during training.
      - strip_pruning() produces a regular QKeras model.
      - hls4ml conversion preserves the pruned model's predictions.
    """
    rng = np.random.default_rng(42)

    X_train = rng.uniform(-1, 1, (672, 16)).astype(np.float32)
    y_train = keras.utils.to_categorical(rng.integers(0, 5, size=672), num_classes=5)

    X_test = rng.uniform(-1, 1, (100, 16)).astype(np.float32)

    def make_pruner():
        return MagnitudePruner(
            PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=0.75,
                begin_step=0,
                end_step=20,
                frequency=1,
            )
        )

    inputs = keras.Input(shape=(16,))

    x = QDense(
        64,
        kernel_quantizer='quantized_bits(6,0,1)',
        bias_quantizer='quantized_bits(6,0,1)',
        kernel_pruner=make_pruner(),
    )(inputs)

    x = QActivation('quantized_relu(6)')(x)

    outputs = QDense(
        5,
        kernel_quantizer='quantized_bits(6,0,1)',
        kernel_pruner=make_pruner(),
    )(x)

    model = keras.Model(inputs, outputs)

    model.compile(
        optimizer='adam',
        loss=keras.losses.CategoricalCrossentropy(from_logits=True),
    )

    model.fit(
        X_train,
        y_train,
        batch_size=32,
        epochs=1,
        callbacks=[UpdatePruningStep(verbose=0)],
        verbose=0,
    )

    # Remove pruning wrappers.
    model = strip_pruning(model)

    # Check that pruning actually produced sparse kernels.
    pruned_layers = [layer for layer in model.layers if isinstance(layer, QDense)]

    assert len(pruned_layers) == 2

    for layer in pruned_layers:
        kernel = layer.get_weights()[0]
        sparsity = np.mean(kernel == 0)

        assert sparsity >= 0.70, f'Expected approximately 75% sparsity in {layer.name}, got {sparsity:.2%}'

    # Convert the stripped QKeras model to hls4ml.
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)

    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=output_dir,
        backend=backend,
        io_type=io_type,
    )

    hls_model.compile()

    # Compare predictions.
    y_qkeras = model.predict(X_test, verbose=0)
    y_hls4ml = hls_model.predict(X_test)

    np.testing.assert_allclose(
        y_qkeras,
        y_hls4ml,
        rtol=1e-2,
        atol=0.02,
    )


@pytest.mark.parametrize('garnet_cls, n_units', [(GarNet, (8, 4, 4)), (GarNetStack, ([4, 4, 8], [4, 4, 8], [8, 8, 4]))])
def test_garnet_quantized(test_case_id, garnet_cls, n_units):
    """
    Test GarNet and GarNetStack with quantize_transforms, whose transforms are QDense layers
    """
    keras.utils.set_random_seed(0)
    vmax, feat = 16, 3
    x = Input(shape=(vmax, feat))
    n = Input(shape=(1,), dtype='uint16')
    outputs = garnet_cls(
        *n_units,
        simplified=True,
        collapse='mean',
        input_format='xn',
        output_activation=None,
        name='gar_1',
        quantize_transforms=True,
        total_bits=8,
        int_bits=2,
    )([x, n])
    model = Model(inputs=[x, n], outputs=outputs)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['Model']['ReuseFactor'] = 1
    config['Model']['Strategy'] = 'Latency'
    config['Model']['Precision'] = 'ap_fixed<32,6>'
    config['LayerName']['gar_1']['Precision'] = {'default': 'ap_fixed<32, 6, AP_RND, AP_SAT>', 'result': 'ap_fixed<32, 6>'}
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend='Vivado', part='xc7z020clg400-1'
    )
    hls_model.compile()

    rng = np.random.default_rng(0)
    X = [rng.uniform(-1, 1, (100, vmax, feat)), rng.integers(1, vmax, (100, 1))]
    y_keras = model.predict(X)
    y_hls4ml = hls_model.predict([X[0], X[1].astype(np.float64)]).reshape(y_keras.shape)

    np.testing.assert_allclose(y_hls4ml, y_keras, rtol=0, atol=0.1)
