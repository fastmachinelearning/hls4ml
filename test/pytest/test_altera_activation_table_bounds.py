from pathlib import Path

import numpy as np
import pytest

from hls4ml.converters import create_config
from hls4ml.model import ModelGraph

test_root_path = Path(__file__).parent

# The Altera sigmoid, softsign and tanh lookup tables cover |x| in [0, MAX_VALUE), with MAX_VALUE = 8, 8 and 4.
# Every input at or beyond +-MAX_VALUE must read the last table entry. Two ways to miss that:
#   - an input of exactly +-MAX_VALUE gives index = table_size, one past the end of the table;
#   - the most negative value of the input type has no positive counterpart, so its absolute value wraps
#     back to itself and the index goes negative (fixed<16,4> for sigmoid and softsign, fixed<16,3> for tanh,
#     any type whose minimum lies below -MAX_VALUE and, for sigmoid, any type whose minimum lies above it).
# Both are out-of-bounds reads: the result is wrong or the process crashes.

MAX_VALUE = {'sigmoid': 8.0, 'softsign': 8.0, 'tanh': 4.0}

REFERENCE = {
    'sigmoid': lambda x: 1 / (1 + np.exp(-x)),
    'softsign': lambda x: x / (1 + np.abs(x)),
    'tanh': np.tanh,
}


def expected_output(activation, X):
    # Beyond +-MAX_VALUE the hardware returns the last table entry, i.e. the function at +-MAX_VALUE.
    # For sigmoid and tanh that is the saturated value; for softsign it is +-8/9, not the true value.
    max_value = MAX_VALUE[activation]
    return REFERENCE[activation](np.clip(X, -max_value, max_value))


def build_activation_model(activation, precision, io_type, n_in, output_dir):
    layer_list = [
        {'name': 'x', 'class_name': 'InputLayer', 'input_shape': [n_in]},
        {'name': 'act', 'class_name': 'Activation', 'activation': activation, 'inputs': ['x']},
    ]
    config = create_config(output_dir=output_dir, backend='Altera', io_type=io_type)
    config['HLSConfig'] = {'Model': {'Precision': precision, 'ReuseFactor': 1}}
    hls_model = ModelGraph.from_layer_list(config, layer_list)
    hls_model.compile()
    return hls_model


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('activation', ['sigmoid', 'softsign', 'tanh'])
def test_activation_at_table_boundary(test_case_id, activation, io_type):
    max_value = MAX_VALUE[activation]
    X = np.array([[max_value, -max_value, max_value - 0.5, -(max_value - 0.5)]] * 4, dtype=np.float64)

    hls_model = build_activation_model(activation, 'fixed<16,6>', io_type, X.shape[1], str(test_root_path / test_case_id))
    predicted = hls_model.predict(X).reshape(X.shape)

    np.testing.assert_allclose(predicted, expected_output(activation, X), rtol=0, atol=2e-2)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize(
    'activation, width, integer',
    [
        # The type minimum is exactly -MAX_VALUE.
        ('sigmoid', 16, 4),
        ('softsign', 16, 4),
        ('tanh', 16, 3),
        # The type minimum lies below -MAX_VALUE.
        ('sigmoid', 16, 6),
        ('softsign', 16, 6),
        ('tanh', 16, 6),
        # The type minimum lies inside the table, above -MAX_VALUE: no clamp applies, the absolute value must not wrap.
        ('sigmoid', 16, 3),
        ('sigmoid', 8, 1),
    ],
    ids=[
        'sigmoid_16_4',
        'softsign_16_4',
        'tanh_16_3',
        'sigmoid_16_6',
        'softsign_16_6',
        'tanh_16_6',
        'sigmoid_16_3',
        'sigmoid_8_1',
    ],
)
def test_activation_at_type_min(test_case_id, activation, width, integer, io_type):
    # Inputs and outputs share the type, so the most negative input is exactly representable.
    type_min = -(2.0 ** (integer - 1))
    lsb = 2.0 ** (integer - width)
    X = np.array([[type_min, type_min + lsb, -0.5, 0.5]] * 4, dtype=np.float64)

    hls_model = build_activation_model(
        activation, f'fixed<{width},{integer}>', io_type, X.shape[1], str(test_root_path / test_case_id)
    )
    predicted = hls_model.predict(X).reshape(X.shape)

    np.testing.assert_allclose(predicted, expected_output(activation, X), rtol=0, atol=2e-2)
