import inspect
from pathlib import Path

import keras
import numpy as np
import pytest

if keras.__version__ < '3.0.0':
    pytest.skip('Only keras v3 is supported for now', allow_module_level=True)

from keras.layers import Add, Dense, GlobalAveragePooling1D, Input, Masking, MultiHeadAttention

from hls4ml.converters import convert_from_keras_model
from hls4ml.converters.keras_v3.multi_head_attention import MultiHeadAttentionHandler
from hls4ml.utils import config_from_keras_model

test_root_path = Path(__file__).parent


def self_attention(**kwargs):
    x = Input((8, 6))
    return keras.Model(x, MultiHeadAttention(2, 4, name='mha', **kwargs)(x, x))


def cross_attention():
    query, value, key = Input((8, 6)), Input((5, 7)), Input((5, 3))
    out = MultiHeadAttention(3, 4, value_dim=5, output_shape=9, name='mha')(query, value, key)
    return keras.Model([query, value, key], out)


def attention_2d(**kwargs):
    x = Input((3, 4, 6))
    return keras.Model(x, MultiHeadAttention(2, 4, name='mha', **kwargs)(x, x))


def shared_layer():
    x, y = Input((8, 6)), Input((5, 6))
    mha = MultiHeadAttention(2, 4, name='mha')
    return keras.Model([x, y], Add()([mha(x, x), mha(x, y)]))


def transformer_block():
    x = Input((8, 6))
    y = Add()([x, MultiHeadAttention(2, 3, name='mha')(x, x)])
    y = Add()([y, Dense(6)(Dense(12, activation='relu')(y))])
    return keras.Model(x, Dense(5)(GlobalAveragePooling1D()(y)))


MODELS = {
    'self': self_attention,
    'no_bias': lambda: self_attention(use_bias=False),
    'dropout': lambda: self_attention(dropout=0.5),
    'cross': cross_attention,
    '2d': attention_2d,
    '2d_one_axis': lambda: attention_2d(attention_axes=2),
    'shared': shared_layer,
    'transformer_block': transformer_block,
}


@pytest.mark.parametrize('backend', ['Vitis', 'Altera'])
@pytest.mark.parametrize('model_name', MODELS)
def test_multi_head_attention(test_case_id, backend, model_name):
    keras.utils.set_random_seed(0)
    model = MODELS[model_name]()
    for layer in model.layers:
        if isinstance(layer, MultiHeadAttention) and layer.use_bias:
            for dense in (layer.query_dense, layer.key_dense, layer.value_dense, layer.output_dense):
                dense.bias.assign(np.random.uniform(-0.5, 0.5, dense.bias.shape))

    data = [np.random.normal(size=(500, *t.shape[1:])).astype(np.float32) for t in model.inputs]
    data = data if len(data) > 1 else data[0]

    config = config_from_keras_model(model, granularity='name', backend=backend, default_precision='fixed<32,12>')
    for layer_config in config['LayerName'].values():
        if 'TableSize' in layer_config:
            layer_config['TableSize'] = 2**15  # the default softmax table limits the accuracy to a few 1e-2
    hls_model = convert_from_keras_model(
        model,
        hls_config=config,
        output_dir=str(test_root_path / test_case_id),
        backend=backend,
        io_type='io_parallel',
    )
    hls_model.compile()

    r_keras = model.predict(data, verbose=0)
    r_hls = hls_model.predict(data).reshape(r_keras.shape)
    np.testing.assert_allclose(r_hls, r_keras, atol=5e-3, rtol=0)


def test_multi_head_attention_layer_names(test_case_id):
    model = shared_layer()
    config = config_from_keras_model(model, granularity='name', backend='Vitis')
    config['LayerName']['mha_query']['Precision']['accum'] = 'fixed<26,10>'
    hls_model = convert_from_keras_model(
        model, hls_config=config, output_dir=str(test_root_path / test_case_id), backend='Vitis'
    )

    parts = ('query', 'key', 'value', 'score', 'softmax', 'attention', 'attention_output')
    names = {f'mha_{part}{call}' for part in parts for call in ('', '_0')}
    assert names <= {layer.name for layer in hls_model.get_layers()}
    accum_widths = [hls_model.graph[name].get_attr('accum_t').precision.width for name in ('mha_query', 'mha_query_0')]
    assert accum_widths == [26, 16]


def masked(**call_kwargs):
    x = Input((8, 6))
    return keras.Model(x, MultiHeadAttention(2, 4)(x, x, **call_kwargs))


def attention_mask():
    x, mask = Input((8, 6)), Input((8, 8), dtype='bool')
    return keras.Model([x, mask], MultiHeadAttention(2, 4)(x, x, attention_mask=mask))


def layer_option(**kwargs):
    if not set(kwargs) <= set(inspect.signature(MultiHeadAttention).parameters):
        pytest.skip(f'Keras {keras.__version__} has no {next(iter(kwargs))}')
    return self_attention(**kwargs)


def attention_scores():
    x = Input((8, 6))
    return keras.Model(x, MultiHeadAttention(2, 4)(x, x, return_attention_scores=True))


@pytest.mark.parametrize(
    'make_model, message',
    [
        pytest.param(lambda: masked(use_causal_mask=True), 'attention masks', id='causal_mask'),
        pytest.param(attention_mask, 'attention masks', id='attention_mask'),
        pytest.param(attention_scores, 'return_attention_scores', id='attention_scores'),
        pytest.param(lambda: layer_option(use_gate=True), 'use_gate', id='use_gate'),
        pytest.param(lambda: layer_option(sliding_window=3), 'sliding_window', id='sliding_window'),
    ],
)
def test_multi_head_attention_unsupported(test_case_id, make_model, message):
    with pytest.raises(NotImplementedError, match=message):
        convert_from_keras_model(make_model(), output_dir=str(test_root_path / test_case_id), backend='Vitis')


@pytest.mark.parametrize('masked_input', ['query', 'value', 'key'])
def test_multi_head_attention_implicit_mask(masked_input):
    # Calls the handler directly, as converting the whole model already fails on the Masking layer
    inputs = {name: Input((8, 6)) for name in ('query', 'value', 'key')}
    inputs[masked_input] = Masking()(inputs[masked_input])
    layer = MultiHeadAttention(2, 4)
    out = layer(**inputs)
    with pytest.raises(NotImplementedError, match='attention masks'):
        MultiHeadAttentionHandler()(layer, list(inputs.values()), [out])
