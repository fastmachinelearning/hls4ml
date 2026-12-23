import numpy as np

from hls4ml.converters.keras_v2_to_hls import get_weights_data, parse_default_keras_layer

rnn_layers = ['SimpleRNN', 'LSTM', 'GRU']


def has_extra_inputs(keras_layer, input_names):
    """Initial states arrive as extra inputs, while an explicit mask is kept with the options of the call."""

    if input_names is not None and len(input_names) > 1:
        return True
    nodes = keras_layer.get('inbound_nodes') or [[]]
    return any(len(node) > 3 and isinstance(node[3], dict) and node[3].get('mask') is not None for node in nodes[0])


def parse_rnn_layer(keras_layer, input_names, input_shapes, data_reader):
    assert keras_layer['class_name'] in rnn_layers or keras_layer['class_name'][1:] in rnn_layers

    layer = parse_default_keras_layer(keras_layer, input_names)
    layer['direction'] = 'forward'

    if keras_layer['config'].get('go_backwards', False):
        raise NotImplementedError(f'Layer {layer["name"]}: go_backwards=True is not supported.')
    if has_extra_inputs(keras_layer, input_names):
        raise NotImplementedError(f'Layer {layer["name"]}: extra inputs (initial_state or mask) are not supported.')
    if keras_layer['config'].get('stateful', False):
        print(
            f'WARNING: "stateful" of layer {layer["name"]} is ignored; hls4ml inference does not carry state between inputs.'
        )

    layer['return_sequences'] = keras_layer['config']['return_sequences']
    layer['return_state'] = keras_layer['config']['return_state']

    if 'SimpleRNN' not in layer['class_name']:
        layer['recurrent_activation'] = keras_layer['config']['recurrent_activation']

    layer['time_major'] = keras_layer['config']['time_major'] if 'time_major' in keras_layer['config'] else False

    # TODO Should we handle time_major?
    if layer['time_major']:
        raise Exception('Time-major format is not supported by hls4ml')

    layer['n_timesteps'] = input_shapes[0][1]
    layer['n_in'] = input_shapes[0][2]

    layer['n_out'] = keras_layer['config']['units']

    layer['weight_data'], layer['recurrent_weight_data'], layer['bias_data'] = get_weights_data(
        data_reader, layer['name'], ['kernel', 'recurrent_kernel', 'bias']
    )

    if layer['bias_data'] is None:
        d_out = layer['weight_data'].shape[-1]
        if 'GRU' in layer['class_name'] and keras_layer['config']['reset_after']:
            layer['bias_data'] = np.zeros((2, d_out), dtype=np.float32)
        else:
            layer['bias_data'] = np.zeros((d_out,), dtype=np.float32)

    if 'GRU' in layer['class_name']:
        layer['apply_reset_gate'] = 'after' if keras_layer['config']['reset_after'] else 'before'

        if keras_layer['config']['reset_after']:
            # biases array is actually a 2-dim array of arrays (bias + recurrent bias)
            # both arrays have shape: n_units * 3 (z, r, h_cand)
            biases = layer['bias_data']
            layer['bias_data'] = biases[0]
            layer['recurrent_bias_data'] = biases[1]
        else:
            # reset_after=False has a single flat bias and no recurrent bias
            layer['recurrent_bias_data'] = np.zeros_like(layer['bias_data'])

    if layer['return_sequences']:
        output_shape = [input_shapes[0][0], layer['n_timesteps'], layer['n_out']]
    else:
        output_shape = [input_shapes[0][0], layer['n_out']]

    if layer['return_state']:
        raise NotImplementedError(f'Layer {layer["name"]}: return_state=True is not supported.')

    return layer, output_shape
