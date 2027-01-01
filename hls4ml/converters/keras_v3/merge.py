import typing
from collections.abc import Sequence
from typing import Any

from ._base import KerasV3LayerHandler

if typing.TYPE_CHECKING:
    from keras import KerasTensor
    from keras.src.layers.merging.base_merge import Merge


class MergeHandler(KerasV3LayerHandler):
    handles = (
        'keras.src.layers.merging.add.Add',
        'keras.src.layers.merging.multiply.Multiply',
        'keras.src.layers.merging.average.Average',
        'keras.src.layers.merging.maximum.Maximum',
        'keras.src.layers.merging.minimum.Minimum',
        'keras.src.layers.merging.concatenate.Concatenate',
        'keras.src.layers.merging.subtract.Subtract',
        'keras.src.layers.merging.dot.Dot',
    )

    def handle(
        self,
        layer: 'Merge',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
        cls_name: str | None = None,
    ):
        assert len(out_tensors) == 1, f'Merge layer {layer.name} has more than one output'
        output_shape = list(out_tensors[0].shape[1:])

        cls_name = cls_name or layer.__class__.__name__
        config: dict[str, Any] = {'output_shape': output_shape}

        op = cls_name.lower()
        match cls_name:
            case 'Concatenate':
                rank = len(output_shape)
                class_name = 'Concatenate'
                op = f'Concatenate{rank}d'
                config['axis'] = layer.axis
            case 'Dot':
                if getattr(layer, 'normalize', False):
                    raise NotImplementedError(f'Layer {layer.name}: Dot with normalize=True is not supported.')
                if all(len(t.shape) == 2 for t in in_tensors):
                    assert in_tensors[0].shape[1] == in_tensors[1].shape[1], f'Input shape mismatch for layer {layer.name}.'
                    class_name = 'Dot'
                    op = 'dot1d'
                    config['axes'] = layer.axes
                elif all(len(t.shape) == 3 for t in in_tensors):
                    axes = (layer.axes, layer.axes) if isinstance(layer.axes, int) else layer.axes
                    ax0, ax1 = (axis % 3 for axis in axes)
                    if 0 in (ax0, ax1):
                        raise NotImplementedError(f'Layer {layer.name}: Dot over the batch axis is not supported.')
                    inp0 = 'ji' if ax0 == 1 else 'ij'
                    inp1 = 'jk' if ax1 == 1 else 'kj'
                    return {
                        'class_name': 'Einsum',
                        'equation': f'{inp0},{inp1}->ik',
                        'inp0_shape': in_tensors[0].shape[1:],
                        'inp1_shape': in_tensors[1].shape[1:],
                        'out_shape': out_tensors[0].shape[1:],
                    }
                else:
                    raise NotImplementedError(
                        'Dot product only supported for rank-2 or rank-3 tensors, got input shapes '
                        f'{in_tensors[0].shape} and {in_tensors[1].shape} for layer {layer.name}.'
                    )
            case _:
                class_name = 'Merge'

        config['class_name'] = class_name
        config['op'] = op
        return config
