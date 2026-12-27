from pathlib import Path

import pytest

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_altera_activation_tables_per_layer(test_case_id, io_type):
    activation_sizes = [
        ('tanh', 512),
        ('tanh', 1024),
        ('tanh', 8192),
        ('sigmoid', 1024),
        ('sigmoid', 16384),
        ('elu', 256),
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
            'class_name': 'ELU' if activation == 'elu' else 'Activation',
            'name': name,
            'activation': activation,
            'table_size': table_size,
            'inputs': [layers[-1]['name']],
        }
        if activation == 'elu':
            layer['activ_param'] = 1.0
        layers.append(layer)

    output_dir = str(test_root_path / test_case_id)
    config = {
        'Backend': 'Altera',
        'IOType': io_type,
        'OutputDir': output_dir,
        'ProjectName': 'myproject',
        'HLSConfig': {'Model': {'Precision': 'fixed<16,6>', 'ReuseFactor': 1}},
    }
    hls_model = hls4ml.model.ModelGraph.from_layer_list(config, layers)
    hls_model.write()

    table_dir = Path(output_dir) / 'src/firmware/nnet_utils/activation_tables'
    for name, (activation, table_size) in zip((layer['name'] for layer in layers[1:]), activation_sizes):
        layer = hls_model.graph[name]
        assert layer.get_attr('table_size') == table_size
        config_cpp = layer.get_attr('config_cpp')
        assert f'table_size = {table_size}' in config_cpp
        assert 'activation_table[table_size]' in config_cpp
        table_path = table_dir / f'{name}_activation_table.tb'
        assert table_path.is_file()
        assert len(table_path.read_text().split(',')) == table_size

        # Altera dispatches tanh through dense_tanh, but its per-layer table must still be included.
        config_name = 'dense_tanh' if activation == 'tanh' else activation
        assert f'{config_name}_config{layer.index}' in layer.get_attr('function_cpp')
        assert f'{name}_activation_table.tb' in config_cpp
