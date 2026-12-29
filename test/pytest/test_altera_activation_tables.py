from pathlib import Path

import keras
import numpy as np
import pytest

import hls4ml

test_root_path = Path(__file__).parent


def _read_activation_table(firmware, layer, attr='activation'):
    name = f'{layer.name}_{attr}_table'
    path = f'nnet_utils/activation_tables/{name}.h'
    parameters = (firmware / 'parameters.h').read_text()
    assert parameters.index(f'#include "{path}"') < parameters.index(layer.get_attr('config_cpp'))
    assert f'activation_table = {name};' in layer.get_attr('config_cpp')
    header = (firmware / path).read_text()
    table_type = layer.get_attr('table_t').name
    size = layer.get_attr('table_size')
    assert f'static constexpr nnet::array<{table_type},{size}> {name} =' in header
    values = np.fromstring(header.split('{', 1)[1].split('}', 1)[0], sep=',')
    assert values.size == size
    return values


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_altera_activation_tables_per_layer(tmp_path, test_case_id, io_type):
    activation_sizes = [
        ('tanh', 512),
        ('tanh', 1024),
        ('tanh', 8192),
        ('sigmoid', 1024),
        ('sigmoid', 16384),
        ('ELU', 256),
        ('elu', 2048),
        ('softplus', 256),
        ('softplus', 2048),
        ('softsign', 256),
        ('softsign', 2048),
        ('selu', 256),
        ('selu', 2048),
    ]
    layers = [{'class_name': 'InputLayer', 'name': 'input_layer', 'input_shape': [4]}]
    for index, (activation, table_size) in enumerate(activation_sizes):
        name = f'{activation}_{index}'
        layer = {
            'class_name': 'ELU' if activation.lower() == 'elu' else 'Activation',
            'name': name,
            'activation': activation,
            'table_size': table_size,
            'inputs': [layers[-1]['name']],
        }
        if activation.lower() == 'elu':
            layer['activ_param'] = 1.0
        layers.append(layer)
    layers.append({'class_name': 'Softmax', 'name': 'sm', 'activation': 'softmax', 'inputs': [layers[-1]['name']]})

    # A stale table from an earlier run could mask a missing file.
    output_dir = tmp_path / test_case_id
    config = {
        'Backend': 'Altera',
        'IOType': io_type,
        'OutputDir': str(output_dir),
        'ProjectName': 'myproject',
        'HLSConfig': {'Model': {'Precision': 'fixed<16,6>', 'ReuseFactor': 1}},
    }
    hls_model = hls4ml.model.ModelGraph.from_layer_list(config, layers)
    hls_model.write()

    firmware = output_dir / 'src/firmware'
    parameters = (firmware / 'parameters.h').read_text()
    for kind in ('exp', 'inv'):
        path = f'nnet_utils/activation_tables/sm_{kind}_table.h'
        assert f'#include "{path}"' in parameters
        assert (firmware / path).is_file()
    for name, (activation, table_size) in zip((layer['name'] for layer in layers[1:-1]), activation_sizes):
        layer = hls_model.graph[name]
        assert layer.get_attr('table_size') == table_size
        config_cpp = layer.get_attr('config_cpp')
        assert f'table_size = {table_size}' in config_cpp
        _read_activation_table(firmware, layer)

        # Altera dispatches tanh through dense_tanh, but its per-layer table must still be included.
        config_name = 'dense_tanh' if activation == 'tanh' else activation
        assert f'{config_name}_config{layer.index}' in layer.get_attr('function_cpp')


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('implementation', ['stable', 'latency', 'argmax', 'legacy'])
def test_altera_softmax_table_config(tmp_path, io_type, implementation):
    inputs = keras.Input(shape=(8,))
    x = keras.layers.Activation('relu', name='relu')(inputs)
    model = keras.Model(inputs, keras.layers.Softmax(name='sm')(x))
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['sm']['Implementation'] = implementation
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(tmp_path), backend='Altera', io_type=io_type
    )

    assert 'activation_table' not in hls_model.graph['relu'].get_attr('config_cpp')
    config_cpp = hls_model.graph['sm'].get_attr('config_cpp')
    assert f'softmax_implementation::{implementation};' in config_cpp
    assert ('inp_norm_t' in config_cpp) == (implementation == 'stable')
    assert 'activation_table' not in config_cpp
    for kind, member in [('exp', 'exp_table'), ('inv', 'invert_table')]:
        name = f'sm_{kind}_table'
        assert f'using {name}_arr_t = nnet::array<{kind}_table_t, {kind}_table_size>;' in config_cpp
        assert f'static constexpr const {name}_arr_t {member} = {name};' in config_cpp


@pytest.mark.parametrize(
    'layer_type,io_type',
    [
        (keras.layers.SimpleRNN, 'io_parallel'),
        (keras.layers.GRU, 'io_parallel'),
        (keras.layers.GRU, 'io_stream'),
        (keras.layers.LSTM, 'io_parallel'),
    ],
)
def test_altera_recurrent_activation_tables(tmp_path, test_case_id, layer_type, io_type):
    inputs = keras.Input(shape=(3, 2))
    outputs = layer_type(4, name='rnn')(inputs)
    model = keras.Model(inputs, outputs)
    output_dir = tmp_path / test_case_id
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Altera')
    config['LayerName']['rnn']['TableSize'] = 512
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=str(output_dir), backend='Altera', io_type=io_type
    )
    hls_model.write()

    layer = hls_model.graph['rnn']
    firmware = output_dir / 'src/firmware'
    tanh = _read_activation_table(firmware, layer)
    assert tanh.size == 512
    np.testing.assert_allclose(tanh[0], np.tanh(2 / tanh.size))
    if layer_type is keras.layers.SimpleRNN:
        assert 'rnn_recurrent_activation_table' not in (firmware / 'parameters.h').read_text()
        assert not (firmware / 'nnet_utils/activation_tables/rnn_recurrent_activation_table.h').exists()
    else:
        sigmoid = _read_activation_table(firmware, layer, 'recurrent_activation')
        assert sigmoid.size == 512
        np.testing.assert_allclose(sigmoid[0], 1 / (1 + np.exp(-4 / sigmoid.size)))


def test_altera_lstm_zero_input(test_case_id):
    # With zero input and biases, both tanh calls should give nearly zero, unlike the sigmoid gates.
    inputs = keras.Input(shape=(3, 2))
    outputs = keras.layers.LSTM(
        4, kernel_initializer='zeros', recurrent_initializer='zeros', unit_forget_bias=False, name='rnn'
    )(inputs)
    model = keras.Model(inputs, outputs)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, output_dir=str(test_root_path / test_case_id), backend='Altera', io_type='io_parallel'
    )
    hls_model.compile()
    data = np.zeros((2, 3, 2), dtype=np.float32)
    np.testing.assert_allclose(hls_model.predict(data), model.predict(data, verbose=0), rtol=0, atol=0.02)
