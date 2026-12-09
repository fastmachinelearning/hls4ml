"""Checks that configuration values reach the layers they are meant for."""

import shutil
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from onnx import TensorProto, helper, numpy_helper
from qonnx.core.modelwrapper import ModelWrapper
from qonnx.util.cleanup import cleanup_model

import hls4ml
from hls4ml.model.profiling import get_unoptimized_hlsmodel, numerical

test_root_path = Path(__file__).parent


@pytest.fixture(scope='module')
def model():
    return tf.keras.models.Sequential(
        [
            tf.keras.layers.Input((8, 3)),
            tf.keras.layers.Conv1D(4, 3, name='conv'),
            tf.keras.layers.MaxPooling1D(2, name='pool'),
            tf.keras.layers.Flatten(name='flatten'),
            tf.keras.layers.Dense(8, name='dense'),
            tf.keras.layers.Activation('tanh', name='tanh'),
        ]
    )


@pytest.mark.parametrize('level', ['Model', 'LayerType', 'LayerName'])
def test_settings_reach_layers(test_case_id, model, level):
    """A setting reaches the layer from every level of the configuration, and its value may be written in any case."""

    config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend='Vivado')
    settings = {'conv': ('Conv1D', 'ConvImplementation', 'encoded'), 'tanh': ('Activation', 'TableSize', 2048)}
    for name, (layer_type, key, value) in settings.items():
        if level == 'Model':
            config['Model'][key] = value
        elif level == 'LayerType':
            config.setdefault('LayerType', {}).setdefault(layer_type, {})[key] = value
        else:
            config.setdefault('LayerName', {}).setdefault(name, {})[key] = value

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, io_type='io_stream', backend='Vivado', output_dir=str(test_root_path / test_case_id)
    )

    assert hls_model.graph['conv'].get_attr('conv_implementation') == 'Encoded'
    assert hls_model.graph['tanh'].get_attr('table_size') == 2048


def test_type_granularity_uses_layer_classes(test_case_id, model):
    """The configuration made with granularity='type' names layer types the way the lookups do."""

    config = hls4ml.utils.config_from_keras_model(model, granularity='type', backend='Vivado')
    config['LayerType']['Pooling1D']['Precision']['result'] = 'fixed<10,4>'

    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend='Vivado', output_dir=str(test_root_path / test_case_id)
    )

    assert hls_model.graph['pool'].get_output_variable().type.precision.width == 10


def test_profiling_before_optimization(test_case_id):
    """Profiling compares the model as converted, before any optimization, with the final model."""

    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.Input((8,)),
            tf.keras.layers.Dense(4, name='dense'),
            tf.keras.layers.BatchNormalization(name='bn'),
            tf.keras.layers.Activation('linear', name='linear'),
        ]
    )
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend='Vivado', output_dir=str(test_root_path / test_case_id)
    )

    unoptimized, output_dir = get_unoptimized_hlsmodel(hls_model)
    shutil.rmtree(output_dir, ignore_errors=True)
    assert 'linear' in unoptimized.graph
    assert 'linear' not in hls_model.graph

    weight_plot, _, _, _ = numerical(model=model, hls_model=hls_model)
    assert weight_plot is not None


def test_profiling_onnx(test_case_id):
    """Profiling an ONNX model works, which needs the ONNX graph turned into hls4ml layers first."""

    weight = numpy_helper.from_array(np.random.rand(8, 4).astype(np.float32), 'W')
    bias = numpy_helper.from_array(np.random.rand(4).astype(np.float32), 'B')
    nodes = [
        helper.make_node('MatMul', ['global_in', 'W'], ['mm'], name='mm'),
        helper.make_node('Add', ['mm', 'B'], ['add'], name='add'),
        helper.make_node('Relu', ['add'], ['global_out'], name='relu'),
    ]
    graph = helper.make_graph(
        nodes,
        'graph',
        [helper.make_tensor_value_info('global_in', TensorProto.FLOAT, [1, 8])],
        [helper.make_tensor_value_info('global_out', TensorProto.FLOAT, [1, 4])],
        initializer=[weight, bias],
    )
    model = cleanup_model(ModelWrapper(helper.make_model(graph)))
    config = hls4ml.utils.config_from_onnx_model(model, granularity='name', backend='Vivado')
    hls_model = hls4ml.converters.convert_from_onnx_model(
        model, hls_config=config, backend='Vivado', output_dir=str(test_root_path / test_case_id)
    )

    weight_plot, _, _, _ = numerical(hls_model=hls_model)
    assert weight_plot is not None
