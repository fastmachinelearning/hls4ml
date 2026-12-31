import sys
import warnings
from pathlib import Path

import pytest
import tensorflow as tf
from tensorflow.keras.layers import Dense

import hls4ml
import hls4ml.cli

test_root_path = Path(__file__).parent


def test_keras2_models_rejected():
    with pytest.raises(ValueError, match='KerasJson and KerasH5 are no longer supported'):
        hls4ml.converters.convert_from_config({'KerasJson': 'model.json', 'KerasH5': 'model_weights.h5'})
    with pytest.raises(ValueError, match='Keras 2 model configurations'):
        hls4ml.utils.config_from_keras_model({'class_name': 'Sequential', 'config': {'layers': []}})


@pytest.mark.parametrize('backend', ['Vivado', 'VivadoAccelerator', 'Vitis'])
def test_vivado_backend_deprecation_warning(test_case_id, backend):
    """Vivado and VivadoAccelerator warn, Vitis, which is also derived from the Vivado backend, does not."""
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        hls4ml.converters.convert_from_keras_model(model, backend=backend, output_dir=str(test_root_path / test_case_id))
    backend_warnings = [
        str(w.message) for w in caught if w.category is FutureWarning and 'backend is deprecated' in str(w.message)
    ]
    if backend == 'Vitis':
        assert not backend_warnings
    else:
        assert backend_warnings and all(m.startswith(f'The {backend} backend is deprecated') for m in backend_warnings)


def test_default_backend_is_vitis(test_case_id):
    model = tf.keras.models.Sequential([Dense(4, input_shape=(8,))])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        hls_model = hls4ml.converters.convert_from_keras_model(model, output_dir=str(test_root_path / test_case_id))
    assert hls_model.config.get_config_value('Backend') == 'Vitis'
    assert not [w for w in caught if 'Vivado backend is deprecated' in str(w.message)]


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
