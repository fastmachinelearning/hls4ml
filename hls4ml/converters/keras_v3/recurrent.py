import typing
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._base import KerasV3LayerHandler

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor

rnn_layers = ('SimpleRNN', 'LSTM', 'GRU')


class RecurentHandler(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.rnn.simple_rnn.SimpleRNN',
        'keras.src.layers.rnn.lstm.LSTM',
        'keras.src.layers.rnn.gru.GRU',
    )

    def handle(
        self,
        layer: 'keras.layers.SimpleRNN|keras.layers.LSTM|keras.layers.GRU',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        import keras

        if layer.return_state:
            raise Exception(f'return_state=True is not supported for {layer.__class__} layer.')
        if layer.go_backwards:
            raise NotImplementedError(f'Layer {layer.name}: go_backwards=True is not supported.')
        if len(in_tensors) > 1:
            raise NotImplementedError(f'Layer {layer.name}: extra inputs (initial_state or mask) are not supported.')
        if layer.stateful:
            print(
                f'WARNING: "stateful" of layer {layer.name} is ignored; '
                'hls4ml inference does not carry state between inputs.'
            )

        config = {
            'direction': 'forward',
            'return_sequences': layer.return_sequences,
            'return_state': layer.return_state,
            'time_major': False,
            'n_timesteps': in_tensors[0].shape[1],
            'n_in': in_tensors[0].shape[2],
            'n_out': layer.units,
        }

        config['weight_data'] = self.load_weight(layer.cell, 'kernel')
        config['recurrent_weight_data'] = self.load_weight(layer.cell, 'recurrent_kernel')

        is_gru = isinstance(layer.cell, keras.layers.GRUCell)
        if layer.use_bias:
            if is_gru:
                bias = self.load_weight(layer.cell, 'bias')
                if layer.reset_after:
                    config['bias_data'] = bias[0]
                    config['recurrent_bias_data'] = bias[1]
                else:
                    # reset_after=False has a single flat bias and no recurrent bias
                    config['bias_data'] = bias
                    config['recurrent_bias_data'] = np.zeros_like(bias)
            else:
                config['bias_data'] = self.load_weight(layer.cell, 'bias')
        else:
            d_out = config['weight_data'].shape[-1]
            config['bias_data'] = np.zeros((d_out,), dtype=np.float32)
            if is_gru:
                config['recurrent_bias_data'] = np.zeros((d_out,), dtype=np.float32)

        if is_gru:
            config['apply_reset_gate'] = 'after' if layer.reset_after else 'before'

        for name in ('activation', 'recurrent_activation'):
            if hasattr(layer, name):
                config.update(self.activation_config(layer, name))

        _config = {}
        _config.update(self.default_config)
        _config.update(config)

        return (_config,)

    def activation_config(self, layer: 'keras.Layer', name: str) -> dict[str, Any]:
        """The attributes of the activation ``name`` of the layer, ``activation`` or ``recurrent_activation``."""
        return {name: getattr(layer, name).__name__}


class BidirectionalHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.rnn.bidirectional.Bidirectional',)

    def handle(
        self,
        layer: 'keras.layers.Bidirectional',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        import keras

        if layer.forward_layer.go_backwards:
            # Keras then puts the outputs of the layer that reads backwards first
            raise NotImplementedError(
                f'Layer {layer.name}: a forward layer with go_backwards=True is not supported. Pass the layer that reads '
                'forwards as the layer and the one with go_backwards=True as the backward_layer.'
            )
        if len(in_tensors) > 1:
            raise NotImplementedError(f'Layer {layer.name}: extra inputs (initial_state or mask) are not supported.')
        rnn_forward_layer = layer.forward_layer
        rnn_backward_layer = layer.backward_layer

        for rnn_layer in [rnn_forward_layer, rnn_backward_layer]:
            class_name = rnn_layer.__class__.__name__
            assert class_name in rnn_layers or class_name[1:] in rnn_layers
            if 'SimpleRNN' in class_name:
                raise NotImplementedError(
                    f'Layer {layer.name}: Bidirectional is only supported with LSTM or GRU sub-layers.'
                )

        config = {}

        config['direction'] = 'bidirectional'
        config['return_sequences'] = layer.return_sequences
        config['return_state'] = layer.return_state
        config['time_major'] = False

        if config['return_state']:
            raise Exception(f'return_state=True is not supported for {layer.__class__} layer.')

        config['n_timesteps'] = in_tensors[0].shape[1]
        config['n_in'] = in_tensors[0].shape[2]
        config['merge_mode'] = layer.merge_mode
        if layer.merge_mode is None:
            # merge_mode=None returns two separate output tensors, which the Bidirectional layer cannot represent
            raise NotImplementedError(f'Layer {layer.name}: merge_mode=None is not supported.')

        for direction, rnn_layer in [('forward', rnn_forward_layer), ('backward', rnn_backward_layer)]:
            config[f'{direction}_name'] = rnn_layer.name
            config[f'{direction}_class_name'] = rnn_layer.__class__.__name__
            if hasattr(rnn_layer, 'activation'):
                config[f'{direction}_activation'] = rnn_layer.activation.__name__
            if hasattr(rnn_layer, 'recurrent_activation'):
                config[f'{direction}_recurrent_activation'] = rnn_layer.recurrent_activation.__name__

            # config[f'{direction}_data_format'] = getattr(rnn_layer, 'data_format', 'channels_last')
            if hasattr(rnn_layer, 'use_bias'):
                config[f'{direction}_use_bias'] = rnn_layer.use_bias

            config[f'{direction}_weight_data'] = self.load_weight(rnn_layer.cell, 'kernel')
            config[f'{direction}_recurrent_weight_data'] = self.load_weight(rnn_layer.cell, 'recurrent_kernel')

            if rnn_layer.use_bias:
                if isinstance(rnn_layer, keras.layers.GRU):
                    bias = self.load_weight(rnn_layer.cell, 'bias')
                    if rnn_layer.reset_after:
                        config[f'{direction}_bias_data'] = bias[0]
                        config[f'{direction}_recurrent_bias_data'] = bias[1]
                    else:
                        # reset_after=False has a single flat bias and no recurrent bias
                        config[f'{direction}_bias_data'] = bias
                        config[f'{direction}_recurrent_bias_data'] = np.zeros_like(bias)
                else:
                    config[f'{direction}_bias_data'] = self.load_weight(rnn_layer.cell, 'bias')
            else:
                d_out = config[f'{direction}_weight_data'].shape[-1]
                config[f'{direction}_bias_data'] = np.zeros(d_out, dtype=np.float32)
                if isinstance(rnn_layer, keras.layers.GRU):
                    config[f'{direction}_recurrent_bias_data'] = np.zeros(d_out, dtype=np.float32)

            if isinstance(rnn_layer, keras.layers.GRU):
                config[f'{direction}_apply_reset_gate'] = 'after' if rnn_layer.reset_after else 'before'

            config[f'{direction}_n_states'] = rnn_layer.units

        if config['merge_mode'] == 'concat':
            config['n_out'] = config['forward_n_states'] + config['backward_n_states']
        else:
            config['n_out'] = config['forward_n_states']

        return config
