import sys
from pathlib import Path

import pytest
import tensorflow as tf
import yaml

from hls4ml.cli import main

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('model_files', ['h5', 'json'])
def test_cli_config_keras(test_case_id, model_files, monkeypatch):
    model = tf.keras.models.Sequential([tf.keras.Input(shape=(10,)), tf.keras.layers.Dense(4, name='dense')])

    output_dir = test_root_path / test_case_id
    output_dir.mkdir(parents=True, exist_ok=True)
    if model_files == 'h5':
        model_args = ['-m', str(output_dir / 'model.h5')]
        model.save(str(output_dir / 'model.h5'))
    else:
        model_args = ['-m', str(output_dir / 'model.json'), '-w', str(output_dir / 'model.weights.h5')]
        (output_dir / 'model.json').write_text(model.to_json())
        model.save_weights(str(output_dir / 'model.weights.h5'))
    config_file = output_dir / 'config.yml'

    monkeypatch.setattr(sys, 'argv', ['hls4ml', 'config', *model_args, '-g', 'name', '-o', str(config_file)])
    main()

    config = yaml.safe_load(config_file.read_text())
    assert 'dense' in config['HLSConfig']['LayerName']
