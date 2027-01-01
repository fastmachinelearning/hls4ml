from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult'])
def test_keras_h5_loader(test_case_id, backend):
    input_shape = (10,)
    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.InputLayer(input_shape=input_shape),
            tf.keras.layers.Activation(activation='relu'),
        ]
    )

    hls_config = hls4ml.utils.config_from_keras_model(model, granularity='name')

    output_dir = str(test_root_path / test_case_id)
    config = {
        'OutputDir': output_dir,
        'ProjectName': f'KerasH5_loader_test_{backend}',
        'Backend': backend,
        'ClockPeriod': 25.0,
        'IOType': 'io_parallel',
        'HLSConfig': hls_config,
        'KerasH5': str(Path(output_dir) / 'model.h5'),
    }

    model.save(config['KerasH5'])
    hls_model = hls4ml.converters.keras_v2_to_hls(config)
    hls_model.compile()
    data = np.random.rand(1000, 10).astype(np.float32)
    pred = hls_model.predict(data)
    np.testing.assert_allclose(pred, model.predict(data), rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize('model_files', ['h5', 'json'])
def test_convert_from_config_keras_files(test_case_id, model_files):
    model = tf.keras.models.Sequential([tf.keras.layers.InputLayer(input_shape=(10,)), tf.keras.layers.Dense(4)])

    output_dir = test_root_path / test_case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        'OutputDir': str(output_dir),
        'ProjectName': 'myproject',
        'Backend': 'Vivado',
        'IOType': 'io_parallel',
        'HLSConfig': hls4ml.utils.config_from_keras_model(model, default_precision='fixed<32,16>'),
        'KerasH5': str(output_dir / 'model.h5'),
    }
    if model_files == 'h5':
        model.save(config['KerasH5'])
    else:
        model.save_weights(config['KerasH5'])
        config['KerasJson'] = str(output_dir / 'model.json')
        Path(config['KerasJson']).write_text(model.to_json())

    hls_model = hls4ml.converters.convert_from_config(config)
    hls_model.compile()
    data = np.random.rand(100, 10).astype(np.float32)
    np.testing.assert_allclose(hls_model.predict(data), model.predict(data), rtol=5e-3, atol=5e-3)
