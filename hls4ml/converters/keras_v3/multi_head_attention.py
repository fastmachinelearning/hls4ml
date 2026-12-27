import typing
from collections.abc import Sequence
from math import prod

from hls4ml.utils.einsum_utils import _validate_einsum_expr, strip_batch_dim

from ._base import KerasV3LayerHandler
from .einsum_dense import EinsumDenseHandler

if typing.TYPE_CHECKING:
    import keras
    from keras import KerasTensor


class MultiHeadAttentionHandler(KerasV3LayerHandler):
    handles = ('keras.src.layers.attention.multi_head_attention.MultiHeadAttention',)

    def handle(
        self,
        layer: 'keras.layers.MultiHeadAttention',
        in_tensors: Sequence['KerasTensor'],
        out_tensors: Sequence['KerasTensor'],
    ):
        from keras import KerasTensor

        node = next(node for node in layer._inbound_nodes if node.outputs[0] is out_tensors[0])
        bound = layer._call_signature.bind(*node.arguments.args, **node.arguments.kwargs)
        bound.apply_defaults()
        args = bound.arguments

        self._check_supported(layer, args)

        query, value = args['query'], args['value']
        key = value if args['key'] is None else args['key']

        def tensor(name, shape):
            return KerasTensor(name=f'{out_tensors[0].name}_{name}', shape=shape)

        query_proj = tensor('query', (*query.shape[:-1], layer.num_heads, layer.key_dim))
        key_proj = tensor('key', (*key.shape[:-1], layer.num_heads, layer.key_dim))
        value_proj = tensor('value', (*value.shape[:-1], layer.num_heads, layer.value_dim))

        _, score_shape = _validate_einsum_expr(layer._dot_product_equation, key_proj.shape, query_proj.shape)
        _, attention_shape = _validate_einsum_expr(layer._combine_equation, score_shape, value_proj.shape)
        score = tensor('score', score_shape)
        weights = tensor('weights', score_shape)
        attention = tensor('attention', attention_shape)

        dense_handler = EinsumDenseHandler()
        (to_query,) = dense_handler(layer.query_dense, [query], [query_proj])
        (to_key,) = dense_handler(layer.key_dense, [key], [key_proj])
        (to_value,) = dense_handler(layer.value_dense, [value], [value_proj])
        (to_output,) = dense_handler(layer.output_dense, [attention], [out_tensors[0]])

        # Scale the query projection instead of the scores, to keep the range of the scores small
        scale = layer._inverse_sqrt_key_dim
        to_query['weight_data'] = to_query['weight_data'] * scale
        if to_query['bias_data'] is not None:
            to_query['bias_data'] = to_query['bias_data'] * scale

        # The softmax runs over the attention axes, which are the last axes of the scores
        n_in = prod(score_shape[1:])
        softmax = {
            'name': 'softmax',
            'class_name': 'Softmax',
            'activation': 'softmax',
            'axis': -1,
            'n_in': n_in,
            'n_outer': n_in // prod(score_shape[-len(layer.attention_axes) :]),
            'n_inner': 1,
            'input_keras_tensor_names': [score.name],
            'output_keras_tensor_names': [weights.name],
        }

        configs = (
            to_query,
            to_key,
            to_value,
            self._einsum('score', layer._dot_product_equation, key_proj, query_proj, score),
            softmax,
            self._einsum('attention', layer._combine_equation, weights, value_proj, attention),
            to_output,
        )
        for config in configs:
            config['name'] = f'{layer.name}_{config["name"]}'
        return configs

    @staticmethod
    def _einsum(name: str, equation: str, inp0: 'KerasTensor', inp1: 'KerasTensor', out: 'KerasTensor'):
        return {
            'name': name,
            'class_name': 'Einsum',
            'equation': strip_batch_dim(equation, einsum_dense=False),
            'inp0_shape': inp0.shape[1:],
            'inp1_shape': inp1.shape[1:],
            'out_shape': out.shape[1:],
            'input_keras_tensor_names': [inp0.name, inp1.name],
            'output_keras_tensor_names': [out.name],
        }

    @staticmethod
    def _check_supported(layer: 'keras.layers.MultiHeadAttention', args: dict):
        masks = ('query_mask', 'value_mask', 'key_mask', 'attention_mask')
        # A mask created by an earlier layer is not an argument of the call, only an attribute of the tensors
        implicit_mask = any(getattr(args[name], '_keras_mask', None) is not None for name in ('query', 'value', 'key'))
        if implicit_mask or args['use_causal_mask'] or any(args[mask] is not None for mask in masks):
            raise NotImplementedError(f'MultiHeadAttention layer {layer.name}: attention masks are not supported.')
        if args['return_attention_scores']:
            raise NotImplementedError(f'MultiHeadAttention layer {layer.name}: return_attention_scores is not supported.')
        # Not present in all Keras 3 versions
        for option in ('use_gate', 'sliding_window'):
            if getattr(layer, f'_{option}', None):
                raise NotImplementedError(f'MultiHeadAttention layer {layer.name}: {option} is not supported.')
