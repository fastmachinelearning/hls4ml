from pathlib import Path

import pytest
import tensorflow as tf

import hls4ml
from hls4ml.model.layers import Conv1D
from hls4ml.model.types import FixedPrecisionType

test_root_path = Path(__file__).parent


def make_model():
    inp = tf.keras.Input(shape=(16, 3))
    x = tf.keras.layers.Conv1D(4, 3, name='conv')(inp)
    x = tf.keras.layers.Flatten(name='flatten')(x)
    out = tf.keras.layers.Dense(5, name='dense')(x)
    return tf.keras.Model(inp, out)


def convert(model, config, test_case_id):
    return hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend='Vivado', output_dir=str(test_root_path / test_case_id)
    )


def test_config_values_reach_layer(test_case_id):
    model = make_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['LayerName']['dense']['ReuseFactor'] = 4
    config['LayerName']['dense']['Precision']['weight'] = 'fixed<8,3>'

    dense = convert(model, config, test_case_id).graph['dense']

    assert dense.get_attr('reuse_factor') == 4
    assert dense.get_attr('weight_t').name == 'dense_weight_t'
    assert dense.get_attr('weight_t').precision == FixedPrecisionType(8, 3)


def test_defaults_fill_unset_attributes(test_case_id):
    model = make_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend='Vivado')

    conv = convert(model, config, test_case_id).graph['conv']

    assert conv.get_attr('trace') is False
    assert conv.get_attr('conv_implementation') == 'LineBuffer'


def test_backend_adds_attributes():
    base = {attr.name for attr in Conv1D.expected_attributes}
    vivado = {attr.name for attr in hls4ml.backends.get_backend('Vivado').create_layer_class(Conv1D).expected_attributes}
    assert {'reuse_factor', 'conv_implementation'} <= vivado - base

    config = hls4ml.utils.config_from_keras_model(make_model(), granularity='name', backend='Vivado')
    assert 'ConvImplementation' in config['LayerName']['conv']


def test_attribute_views(test_case_id):
    model = make_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')

    dense = convert(model, config, test_case_id).graph['dense']

    assert set(dense.weights) == {'weight', 'bias'}
    assert {'weight_t', 'bias_t', 'result_t'} <= set(dense.types)
    assert list(dense.variables) == ['dense']


def test_wrong_type_is_rejected(test_case_id):
    model = make_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['LayerName']['dense']['ReuseFactor'] = 'four'

    with pytest.raises(Exception, match=r'"reuse_factor" of layer "dense" \(Dense\)\. Expected .*Integral'):
        convert(model, config, test_case_id)


def test_choice_error_lists_choices(test_case_id):
    model = make_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    config['LayerName']['conv']['ConvImplementation'] = 'Bogus'

    with pytest.raises(Exception, match=r"Expected one of \['LineBuffer', 'Encoded'\]"):
        convert(model, config, test_case_id)
