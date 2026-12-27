from pathlib import Path

import numpy as np
import pytest
from tensorflow.keras.layers import Embedding, Input
from tensorflow.keras.models import Model

import hls4ml

test_root_path = Path(__file__).parent


@pytest.fixture(scope='module')
def data():
    X = np.random.randint(10, size=(32, 100))
    return X


@pytest.fixture(scope='module')
def keras_model():
    inputs = Input(shape=(100,), name='embedding_input')
    embedding = Embedding(13, 8, input_length=100, name='embedding')(inputs)
    model = Model(inputs=inputs, outputs=embedding)
    return model


@pytest.fixture
def hls_model(keras_model, request, test_case_id):
    backend, io_type = request.param
    hls_config = hls4ml.utils.config_from_keras_model(
        keras_model, default_precision='ap_fixed<16,6>', granularity='name', backend=backend
    )
    hls_config['LayerName']['embedding_input']['Precision']['result'] = 'ap_uint<4>'
    out_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, backend=backend, hls_config=hls_config, io_type=io_type, output_dir=out_dir
    )

    hls_model.compile()
    return hls_model


@pytest.mark.parametrize(
    'hls_model',
    [
        ('Vivado', 'io_parallel'),
        ('Vitis', 'io_parallel'),
        ('Catapult', 'io_parallel'),
        ('Altera', 'io_parallel'),
        ('Vivado', 'io_stream'),
        ('Vitis', 'io_stream'),
        ('Catapult', 'io_stream'),
        ('Altera', 'io_stream'),
    ],
    ids=[
        'vivado_parallel',
        'vitis_parallel',
        'catapult_parallel',
        'altera_parallel',
        'vivado_stream',
        'vitis_stream',
        'catapult_stream',
        'altera_stream',
    ],
    indirect=True,
)
def test_embedding_accuracy(data, keras_model, hls_model):
    X = data
    model = keras_model
    # model under test predictions and accuracy
    y_keras = model.predict(X)
    y_hls4ml = hls_model.predict(X.astype(float)).reshape(y_keras.shape)
    # "accuracy" of hls4ml predictions vs keras
    np.testing.assert_allclose(y_keras, y_hls4ml, rtol=0, atol=1e-03, verbose=True)


@pytest.mark.parametrize('backend', ['Catapult', 'Altera'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_embedding_fixed_point_input(data, keras_model, test_case_id, backend, io_type):
    """The configuration helpers give the input a fixed-point type, which the kernels must accept as an index."""
    hls_config = hls4ml.utils.config_from_keras_model(keras_model, granularity='name', backend=backend)
    hls_model = hls4ml.converters.convert_from_keras_model(
        keras_model, backend=backend, hls_config=hls_config, io_type=io_type, output_dir=str(test_root_path / test_case_id)
    )
    hls_model.compile()

    y_keras = keras_model.predict(data)
    y_hls4ml = hls_model.predict(data.astype(float)).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls4ml, rtol=0, atol=1e-03)


def test_embedding_rejects_mask_zero(test_case_id):
    """mask_zero=True implies masking semantics that hls4ml cannot represent."""
    inputs = Input(shape=(10,), name='embedding_input', dtype='int32')
    embedding = Embedding(input_dim=650, output_dim=2, mask_zero=True, name='embedding')(inputs)
    model = Model(inputs=inputs, outputs=embedding)

    with pytest.raises(NotImplementedError, match='mask_zero'):
        config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vivado'
        )
