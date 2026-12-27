from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

import hls4ml

test_root_path = Path(__file__).parent
w = np.array([2])
b = np.array([1])


def base_model(output_dir='graph_base_model', iotype='io_parallel'):
    layers = [
        {'class_name': 'Input', 'name': 'layer0_input', 'input_shape': [1]},
        {'class_name': 'Dense', 'name': 'layer0', 'n_in': 1, 'n_out': 1, 'weight_data': w, 'bias_data': b},
        {'class_name': 'Dense', 'name': 'layer1', 'n_in': 1, 'n_out': 1, 'weight_data': w, 'bias_data': b},
    ]
    config = {'HLSConfig': {'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1}, 'Flows': []}}
    config['OutputDir'] = output_dir
    config['ProjectName'] = 'myprj'
    config['IOType'] = iotype
    config['Backend'] = 'Vitis'
    model = hls4ml.model.ModelGraph.from_layer_list(config, layers)
    return model


def branch_model(output_dir='graph_branch_model', iotype='io_parallel'):
    layers = [
        {'class_name': 'Input', 'name': 'layer0_input0', 'input_shape': [1], 'inputs': 'input'},
        {'class_name': 'Input', 'name': 'layer0_input1', 'input_shape': [1], 'inputs': 'input'},
        {'class_name': 'Merge', 'name': 'layer0', 'inputs': ['layer0_input0', 'layer0_input1'], 'op': 'add'},
        {'class_name': 'Merge', 'name': 'layer1', 'inputs': ['layer0_input1', 'layer0'], 'op': 'add'},
        {'class_name': 'Merge', 'name': 'layer2', 'inputs': ['layer0_input0', 'layer1'], 'op': 'add'},
    ]
    config = {'HLSConfig': {'Model': {'Precision': 'ap_fixed<32,16>', 'ReuseFactor': 1}}}
    config['OutputDir'] = output_dir
    config['ProjectName'] = 'myprj'
    config['IOType'] = iotype
    model = hls4ml.model.ModelGraph.from_layer_list(config, layers, inputs=['layer0_input0', 'layer0_input1'])
    return model


def do_nop(model, node, layers):
    return model, layers


def do_insert(model, node, layers):
    after, before = node[0], node[1]
    new_node = model.make_node('Dense', 'layer2', {'n_in': 1, 'n_out': 1, 'weight_data': w, 'bias_data': b}, [after])
    if before is not None:
        before = [x for x in model.graph.values() if x.name == before][0]
    model.insert_node(new_node, before=before)
    iInsert = np.argwhere(layers == after)[0][0] + 1
    layers = np.insert(layers, iInsert, 'layer2')
    return model, layers


def do_remove(model, node, layers):
    node_obj = [n for n in list(model.get_layers()) if n.name == node][0]
    model.remove_node(node_obj)
    iRemove = np.argwhere(layers == node)[0][0]
    layers = np.delete(layers, iRemove)
    return model, layers


def do_replace(model, node, layers):
    old_node = model.graph.get(node)
    new_node = model.make_node('Dense', 'layer2', {'n_in': 1, 'n_out': 1, 'weight_data': w, 'bias_data': b}, old_node.inputs)
    model.replace_node(old_node, new_node)
    iInsert = np.argwhere(layers == node)[0][0]
    layers = np.delete(layers, iInsert)
    layers = np.insert(layers, iInsert, 'layer2')
    return model, layers


graph_ops = {'insert': do_insert, 'remove': do_remove, 'replace': do_replace, 'nop': do_nop}


@pytest.mark.parametrize(
    'parameters',
    [
        (base_model, 'nop', None, [3], False),
        (base_model, 'insert', ('layer0_input', None), [7], False),
        (base_model, 'insert', ('layer0', None), [7], False),
        (base_model, 'insert', ('layer1', None), [7], False),
        (base_model, 'remove', 'layer0', [1], False),
        (base_model, 'remove', 'layer1', [1], False),
        (base_model, 'replace', 'layer0', [3], False),
        (base_model, 'replace', 'layer1', [3], False),
    ],
    ids=[
        'nop',
        'insert_layer0_input',
        'insert_layer0',
        'insert_layer1',
        'remove_layer0',
        'remove_layer1',
        'replace_layer0',
        'replace_layer1',
    ],
)
@pytest.mark.parametrize('iotype', ['io_parallel', 'io_stream'])
def test_graph_manipulation(test_case_id, parameters, iotype):
    model, op, node, expected, skip_layers_check = parameters[0], parameters[1], parameters[2], parameters[3], parameters[4]
    odir = str(test_root_path / test_case_id)
    model = model(odir, iotype)
    original_layers = np.array([layer.name for layer in list(model.get_layers())])
    model, expected_layers = graph_ops[op](model, node, original_layers)
    model.compile()
    hls4ml.utils.plot_model(model, show_shapes=True, show_precision=True, to_file=f'{odir}/model.png')
    X = np.zeros((1, 1))
    y = model.predict(X)
    # check the output
    expected = np.array(expected)
    np.testing.assert_array_equal(y, expected)
    # check the order
    actual_layers = np.array([layer.name for layer in list(model.get_layers())])
    if not skip_layers_check:  # skip check for this model since order changes
        np.testing.assert_array_equal(expected_layers, actual_layers)


@pytest.mark.parametrize('iotype', ['io_parallel', 'io_stream'])
@pytest.mark.parametrize('batch', [1, 100])
def test_graph_branch(test_case_id, iotype, batch):
    odir = str(test_root_path / test_case_id)
    model = branch_model(odir, iotype)
    model.compile()
    hls4ml.utils.plot_model(model, show_shapes=True, show_precision=True, to_file=f'{odir}/model.png')
    X0 = np.random.rand(batch, 1)
    X1 = np.random.rand(batch, 1)
    y_expected = 2 * (X0 + X1)
    y = model.predict([X0, X1]).reshape(y_expected.shape)
    # check the output
    np.testing.assert_allclose(y, y_expected, rtol=1, atol=2**-16)


@pytest.mark.parametrize('iotype', ['io_parallel', 'io_stream'])
def test_final_reshape(test_case_id, iotype):
    """Test case for a model with a Reshape as the final layer"""
    inputs = tf.keras.layers.Input(shape=(1, 1, 1))  # 1 input pixel
    conv = tf.keras.layers.Conv2D(6, 1)  # 6 filters, 1x1 kernel
    x = conv(inputs)
    conv.set_weights([np.linspace(1, 6, 6).reshape(1, 1, 1, 6), np.zeros(6)])  # ascending int weights, 0 bias
    x = tf.keras.layers.Reshape((3, 2))(x)  # reshape the (1,1,6) output to (3,2)
    model = tf.keras.models.Model(inputs=inputs, outputs=x)

    # create the ModelGraph
    config = hls4ml.utils.config_from_keras_model(model, granularity='model')
    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, output_dir=odir, backend='Vitis', io_type=iotype, hls_config=config
    )
    hls_model.compile()

    # Test on ascending integers. The weights mean that each output pixel/neuron has
    # a different value
    X = np.linspace(-4, 4, 9).reshape(9, 1, 1, 1)
    y = model.predict(X)
    y_hls = hls_model.predict(X).reshape(y.shape)
    # because of integer inputs and integer weights, we can expect exact matching
    np.testing.assert_allclose(y, y_hls, rtol=0)


@pytest.mark.parametrize(
    'shapes, layer',
    [
        (((2, 2, 3), (2, 2, 1)), tf.keras.layers.Concatenate),
        (((2, 2, 1), (2, 2, 3)), tf.keras.layers.Concatenate),
        (((2, 2, 3), (2, 2, 1)), tf.keras.layers.Add),
        (((2, 2, 1), (2, 2, 3)), tf.keras.layers.Add),
        (((1, 1, 2), (3, 4, 2)), tf.keras.layers.Add),
        (((3, 4, 2), (1, 1, 2)), tf.keras.layers.Add),
    ],
    ids=['Concatenate-223-221', 'Concatenate-221-223', 'Add-223-221', 'Add-221-223', 'Add-112-342', 'Add-342-112'],
)
@pytest.mark.parametrize('backend', ['Vitis', 'VitisUnified'])
def test_broadcast_stream(test_case_id, shapes, layer, backend):
    """Test case for stream broadcast before Add but not before Concatenate"""
    input1 = tf.keras.layers.Input(shape=shapes[0])
    input2 = tf.keras.layers.Input(shape=shapes[1])
    inputs = [input1, input2]
    outputs = layer()(inputs)
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

    # create the ModelGraph
    config = hls4ml.utils.config_from_keras_model(model, granularity='model', default_precision='ap_fixed<32,16>')
    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, output_dir=odir, backend=backend, io_type='io_stream', hls_config=config
    )
    hls_model.compile()

    # Test with integers (for exact agreement)
    X1 = np.random.randint(0, 100, size=(1,) + shapes[0]).astype(float)
    X2 = np.random.randint(0, 100, size=(1,) + shapes[1]).astype(float)
    y = model.predict([X1, X2])
    y_hls = hls_model.predict([X1, X2]).reshape(y.shape)
    np.testing.assert_allclose(y, y_hls, rtol=0)


@pytest.mark.parametrize('broadcast', ['HW1', '11C'])
@pytest.mark.parametrize('backend', ['Vitis', 'Coyote', 'VitisUnified'])
def test_broadcast_stream_single_input(test_case_id, broadcast, backend):
    """Stream broadcast before Add in a model with one input, which Coyote and VitisUnified with axi_stream require"""
    inp = tf.keras.layers.Input(shape=(4, 4, 3))
    if broadcast == 'HW1':
        branch = tf.keras.layers.Conv2D(1, 1, kernel_initializer='ones', use_bias=False)(inp)
    else:
        branch = tf.keras.layers.MaxPooling2D(pool_size=4)(inp)
    model = tf.keras.models.Model(inputs=inp, outputs=tf.keras.layers.Add()([inp, branch]))

    config = hls4ml.utils.config_from_keras_model(model, granularity='model', default_precision='ap_fixed<32,16>')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, output_dir=str(test_root_path / test_case_id), backend=backend, io_type='io_stream', hls_config=config
    )
    assert 'Broadcast' in [layer.class_name for layer in hls_model.get_layers()]
    hls_model.compile()

    X = np.random.randint(0, 100, size=(4, 4, 4, 3)).astype(float)
    y = model.predict(X)
    np.testing.assert_allclose(y, hls_model.predict(X).reshape(y.shape), rtol=0)


@pytest.mark.parametrize('batch', [1, 32])
def test_multiple_outputs(test_case_id, batch):
    """Test case for multiple outputs"""
    input1 = tf.keras.layers.Input(shape=(10,))
    inputs = [input1]
    output1 = tf.keras.layers.Dense(5, kernel_initializer='ones', use_bias=False)(input1)
    output2 = tf.keras.layers.Dense(2, kernel_initializer='ones', use_bias=False)(input1)
    outputs = [output1, output2]
    model = tf.keras.models.Model(inputs=inputs, outputs=outputs)

    # create the ModelGraph
    config = hls4ml.utils.config_from_keras_model(model, granularity='model', default_precision='ap_fixed<32,16>')
    odir = str(test_root_path / test_case_id)
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, output_dir=odir, backend='Vitis', io_type='io_parallel', hls_config=config
    )
    hls_model.compile()

    # Test with integers (for exact agreement)
    X1 = np.random.randint(0, 100, size=(batch, 10)).astype(float)
    y = model.predict(X1)
    y_hls = hls_model.predict(X1)
    # test trace as well
    y_hls, hls_trace = hls_model.trace(X1)
    for y_i, y_hls_i in zip(y, y_hls):
        np.testing.assert_allclose(y_i, y_hls_i.reshape(y_i.shape), rtol=0)
