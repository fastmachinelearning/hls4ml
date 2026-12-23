import ast
import io
from contextlib import redirect_stdout
from pathlib import Path

import pytest

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis'])
def test_fetch_example_utils(test_case_id, backend):
    f = io.StringIO()
    with redirect_stdout(f), pytest.warns(FutureWarning, match='fetch_example_model and fetch_example_list are deprecated'):
        hls4ml.utils.fetch_example_list()
    out = f.getvalue()

    model_list = ast.literal_eval(out)  # Check if we indeed got a dictionary back

    assert 'qkeras_mnist_cnn.json' in model_list['keras']

    # This model has an example config that is also downloaded. It sets Backend: Vivado, which the backend replaces.
    with pytest.warns(FutureWarning, match='fetch_example_model and fetch_example_list are deprecated'):
        config = hls4ml.utils.fetch_example_model('qkeras_mnist_cnn.json', backend=backend)
    assert config['Backend'] == backend
    config['KerasJson'] = 'qkeras_mnist_cnn.json'
    config['KerasH5']
    config['OutputDir'] = str(test_root_path / test_case_id)

    # The examples are Keras 2 models, which are no longer converted
    with pytest.raises(ValueError, match='KerasJson and KerasH5 are no longer supported'):
        hls4ml.converters.convert_from_config(config)
