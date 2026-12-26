import typing
from collections.abc import Sequence

from hls4ml.model.quantizers import QKerasQuantizer

from ._base import KerasV3LayerHandler

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class GarNetHandler(KerasV3LayerHandler):
    """The GarNet layers of ``hls4ml.contrib.garnet``."""

    handles = ('GarNet', 'GarNetStack')

    def handle(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        import keras

        layer_config = layer.get_config()
        if not layer_config['simplified']:
            raise Exception('HLS GarNet is compatible only with keras GarNet with simplified=True')
        if layer_config['output_activation'] not in [None, 'linear']:
            raise Exception('HLS GarNet cannot have nonlinear output activation')
        if layer_config['input_format'] != 'xn':
            raise NotImplementedError('HLS GarNet currently only implements signed inputs (input_format="xn")')

        n_vertices, n_in_features = in_tensors[0].shape[1:]
        config = {
            'input_format': layer_config['input_format'],
            'n_vertices': n_vertices,
            'collapse': layer_config['collapse'],
            'mean_by_nvert': layer_config['mean_by_nvert'],
            'n_aggregators': layer_config['n_aggregators'],
            'n_out_features': layer_config['n_filters'],
            'n_propagate': layer_config['n_propagate'],
        }
        if layer_config['quantize_transforms']:
            total_bits = layer_config.get('total_bits')
            int_bits = layer_config.get('int_bits')
            if total_bits is None or int_bits is None:
                raise Exception('HLS GarNet with quantize_transforms needs total_bits and int_bits in the layer config')
            # The quantizer of the input and output transform kernels and of the input transform bias
            config['quantizer'] = QKerasQuantizer(
                {
                    'class_name': 'quantized_bits',
                    'config': {'bits': total_bits, 'integer': int_bits, 'symmetric': 0, 'alpha': 1},
                }
            )

        if layer.__class__.__name__ == 'GarNet':
            config['n_in_features'] = n_in_features
            sublayers = ['']
        else:
            config['n_sublayers'] = layer_config['n_sublayers']
            config['n_in_features'] = [n_in_features, *config['n_out_features'][:-1]]
            sublayers = [str(il) for il in range(config['n_sublayers'])]

        weights = {w.name: keras.ops.convert_to_numpy(w) for w in layer.weights}
        for il in sublayers:
            for weight in ('FLR', 'S', 'Fout'):
                for var in ('kernel', 'bias'):
                    config[f'{weight}{il}_{var}_data'] = weights[f'{weight}{il}_{var}']

        return config
