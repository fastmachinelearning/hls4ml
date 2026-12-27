import sys
import warnings
from pathlib import Path

import pytest
import tensorflow as tf
from tensorflow.keras.layers import Dense

import hls4ml
import hls4ml.cli

test_root_path = Path(__file__).parent


def test_keras2_frontend_deprecation_warning(test_case_id):
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with pytest.warns(FutureWarning, match='Keras 2 frontend is deprecated'):
        hls4ml.converters.convert_from_keras_model(model, backend='Vitis', output_dir=str(test_root_path / test_case_id))


@pytest.mark.parametrize('backend, replacement', [('Vivado', 'Vitis'), ('VivadoAccelerator', 'VitisUnified')])
def test_removed_vivado_backends(test_case_id, backend, replacement):
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with pytest.raises(Exception, match=f'The {backend} backend has been removed. Use the {replacement} backend'):
        hls4ml.converters.convert_from_keras_model(model, backend=backend, output_dir=str(test_root_path / test_case_id))


def test_default_backend_is_vitis(test_case_id):
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        hls_model = hls4ml.converters.convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id))
    assert hls_model.config.get_config_value('Backend') == 'Vitis'


def test_cli_deprecation_warning(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['hls4ml'])
    with pytest.warns(FutureWarning, match='command line interface is deprecated'):
        hls4ml.cli.main()


@pytest.fixture
def vitis_project(test_case_id):
    output_dir = str(test_root_path / test_case_id)
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        hls_model = hls4ml.converters.convert_from_keras_model(model, output_dir=output_dir)
    hls_model.write()
    return output_dir


def _run_cli(monkeypatch, *args):
    monkeypatch.setattr(sys, 'argv', ['hls4ml', *args])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', FutureWarning)
        hls4ml.cli.main()


def test_cli_report_vitis(vitis_project, monkeypatch, capsys):
    _run_cli(monkeypatch, 'report', '-p', vitis_project)

    out = capsys.readouterr().out
    assert 'does not support' not in out
    assert 'Rerun "hls4ml build' in out
