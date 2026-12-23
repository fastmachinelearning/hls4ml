import typing
from collections.abc import Sequence

from hls4ml.utils.einsum_utils import strip_batch_dim

from ._base import KerasV3LayerHandler

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class EinsumDenseHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.core.einsum_dense.EinsumDense',)

    def handle(
        self,
        layer: 'keras.layers.EinsumDense',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        assert len(in_tensors) == 1, 'EinsumDense layer must have exactly one input tensor'
        assert len(out_tensors) == 1, 'EinsumDense layer must have exactly one output tensor'

        inp_shape: tuple[int, ...] = in_tensors[0].shape[1:]  # type: ignore
        out_shape: tuple[int, ...] = out_tensors[0].shape[1:]  # type: ignore

        # fmt: off
        assert all(d is not None for d in inp_shape), \
            f'Error when processing {layer.name}: EinsumDense layer requires fully inp shapes'
        assert all(d is not None for d in out_shape), \
            f'Error when processing {layer.name}: EinsumDense layer requires fully out shapes'
        # fmt: on

        equation = strip_batch_dim(layer.equation, True)

        kernel = self.load_weight(layer, 'kernel')

        bias = None
        if layer.bias_axes:
            bias = self.load_weight(layer, 'bias')

        return {
            'class_name': 'EinsumDense',
            'equation': equation,
            'weight_data': kernel,
            'bias_data': bias,
            'inp_shape': inp_shape,
            'out_shape': out_shape,
        }
