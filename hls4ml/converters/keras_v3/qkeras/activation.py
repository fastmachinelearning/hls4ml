import typing
from collections.abc import Sequence

from .._base import KerasV3LayerHandler
from .utils import get_activation_quantizer

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class QActivationHandler(KerasV3LayerHandler):
    handles = ('qkeras.qlayers.QActivation',)

    def handle(
        self,
        layer: 'keras.Layer',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        config = {}
        config.update(self.default_config)
        config.update(get_activation_quantizer(layer.get_config()['activation']))
        # The activation is the layer itself, not one to split off
        return (config,)
