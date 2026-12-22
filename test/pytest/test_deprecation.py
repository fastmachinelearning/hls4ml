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


def test_cli_build_vitis(vitis_project, monkeypatch, capsys):
    """hls4ml build runs vitis-run on a Vitis project, with the options in build_opt.tcl."""
    commands = []
    monkeypatch.setattr(hls4ml.cli.os, 'system', lambda command: commands.append(command) or 0)

    _run_cli(monkeypatch, 'build', '-p', vitis_project, '-c', '-s', '--reset')

    assert 'does not support' not in capsys.readouterr().out
    assert commands[-1] == f'cd {vitis_project} && vitis-run --tcl build_prj.tcl --mode hls'
    with open(Path(vitis_project) / 'build_opt.tcl') as f:
        opts = dict(line.split() for line in f.read().splitlines()[1:-1])
    assert opts == {
        'reset': '1',
        'csim': '1',
        'synth': '1',
        'cosim': '0',
        'validation': '0',
        'export': '0',
        'vsynth': '0',
        'fifo_opt': '0',
        'pnr': '0',
    }


def test_cli_report_vitis(vitis_project, monkeypatch, capsys):
    _run_cli(monkeypatch, 'report', '-p', vitis_project)

    out = capsys.readouterr().out
    assert 'does not support' not in out
    assert 'Rerun "hls4ml build' in out
