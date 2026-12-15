from pathlib import Path

import numpy as np
import pytest
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.models import Sequential

import hls4ml

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('input_shape', [(6, 6, 2), (8, 5, 2), (5, 8, 2)])
def test_winograd_conv2d(test_case_id, input_shape):
    """The Winograd kernel must give the same result for square and non-square outputs."""
    model = Sequential()
    model.add(Conv2D(3, (3, 3), padding='same', input_shape=input_shape))
    model.compile()

    X = np.random.rand(20, *input_shape)
    y_keras = model.predict(X)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', default_precision='fixed<16,6>')
    config['Model']['ConvImplementation'] = 'winograd'
    output_dir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend='Altera', io_type='io_parallel'
    )
    conv = list(hls_model.get_layers())[1]
    assert conv.get_attr('_winograd_transformation_applied')

    hls_model.compile()
    y_hls = hls_model.predict(X).reshape(y_keras.shape)
    np.testing.assert_allclose(y_hls, y_keras, rtol=0, atol=0.05)
