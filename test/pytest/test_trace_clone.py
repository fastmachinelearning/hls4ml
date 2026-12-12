from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from tensorflow.keras.layers import Add, Dense, Input

import hls4ml
import hls4ml.model.profiling

test_root_path = Path(__file__).parent


@pytest.mark.parametrize('backend', ['Vivado', 'Vitis', 'Catapult', 'Altera'])
def test_trace_clone(test_case_id, backend):
    """A Clone inserted in io_stream is not traced, even when tracing is requested for it."""
    inputs = Input(shape=(4,))
    x = Dense(4, name='dense')(inputs)
    a = Dense(4, name='a')(x)
    b = Dense(4, name='b')(x)
    outputs = Add(name='add')([a, b])
    model = tf.keras.Model(inputs=inputs, outputs=outputs)

    X_input = np.random.rand(10, 4)
    keras_prediction = model.predict(X_input)

    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend=backend)
    for layer in config['LayerName'].keys():
        config['LayerName'][layer]['Trace'] = True
    config['LayerType'] = {'Clone': {'Trace': True}}

    output_dir = str(test_root_path / test_case_id)

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, output_dir=output_dir, backend=backend, io_type='io_stream'
    )
    assert any(layer.class_name == 'Clone' for layer in hls_model.get_layers())

    hls_model.compile()
    hls4ml_pred, hls4ml_trace = hls_model.trace(X_input)
    keras_trace = hls4ml.model.profiling.get_ymodel_keras(model, X_input)

    assert hls4ml_trace.keys() == keras_trace.keys()
    for key in keras_trace.keys():
        np.testing.assert_allclose(hls4ml_trace[key], keras_trace[key], rtol=1e-2, atol=0.01)
    np.testing.assert_allclose(hls4ml_pred, keras_prediction, rtol=1e-2, atol=0.01)
