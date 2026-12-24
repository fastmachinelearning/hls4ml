from pathlib import Path

import keras
import pytest

import hls4ml
import hls4ml.writer.coyote_writer

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('present', ['missing', 'empty'])
def test_coyote_sources_missing(test_case_id, tmp_path, monkeypatch, present):
    """Without the Coyote submodule, a project compiles, but building it fails with an error that says how to get it."""
    coyote_dir = tmp_path / 'Coyote'
    if present == 'empty':
        coyote_dir.mkdir()  # as in a clone without submodules
    monkeypatch.setattr(hls4ml.writer.coyote_writer, 'COYOTE_DIR', coyote_dir)

    model = keras.Sequential([keras.Input((4,)), keras.layers.Dense(2)])
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, backend='Coyote', output_dir=str(test_root_path / test_case_id)
    )
    hls_model.compile()
    with pytest.raises(FileNotFoundError, match='git submodule update --init --recursive hls4ml/contrib/Coyote'):
        hls_model.build()
