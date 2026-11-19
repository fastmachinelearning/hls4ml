import re
from pathlib import Path
from textwrap import dedent

import pytest
import tensorflow as tf
import yaml

import hls4ml
from hls4ml.backends.supported_features import SupportedFeatures
from hls4ml.model.layers import Conv2D

test_root_path = Path(__file__).parent

features_text = dedent(
    """\
    model:
      io_type:
        description: io types other than io_stream
        when:
          io_type: {not_in: [io_stream]}
    layers:
      Input:
      Conv2D:
        dilation:
          description: dilated convolution
          when:
            dilation: {not_in: [1]}
        encoded_strides:
          description: Encoded implementation with different strides
          when:
            conv_implementation: {in: [encoded]}
            stride_height: {not_equal_to: stride_width}
    """
)


def test_load_supported_features(tmp_path):
    path = tmp_path / 'supported_features.yaml'
    path.write_text(features_text)
    features = SupportedFeatures.from_file(path)

    assert 'Input' in features
    assert features.get_limitations('Input') == []
    assert 'Dense' not in features

    io_type = features.model['io_type']
    assert io_type.applies({'io_type': 'io_parallel'}.get)
    assert not io_type.applies({'io_type': 'io_stream'}.get)

    dilation, encoded_strides = features.get_limitations(Conv2D)
    assert dilation.applies({'dilation': 2}.get)
    assert not dilation.applies({'dilation': 1}.get)
    assert not dilation.applies({}.get)

    conv = {'conv_implementation': 'Encoded', 'stride_height': 1, 'stride_width': 2}
    assert encoded_strides.applies(conv.get)
    assert not encoded_strides.applies({**conv, 'stride_width': 1}.get)


format_mistakes = [
    (
        'no_description',
        """\
        layers:
          Conv1D:
            dilation:
              when:
                dilation: {not_in: [1]}
        """,
        'layers.Conv1D.dilation: "description" must be text',
    ),
    (
        'unknown_operator',
        """\
        layers:
          Conv1D:
            dilation:
              description: dilated convolution
              when:
                dilation: {not_inn: [1]}
        """,
        'layers.Conv1D.dilation: unknown operator "not_inn"',
    ),
    (
        'repeated_layer',
        """\
        layers:
          Dense:
          Dense:
        """,
        '"Dense" is repeated',
    ),
]


@pytest.mark.parametrize('text, message', [case[1:] for case in format_mistakes], ids=[case[0] for case in format_mistakes])
def test_format_mistakes_are_reported(tmp_path, text, message):
    path = tmp_path / 'supported_features.yaml'
    path.write_text(dedent(text))

    with pytest.raises(ValueError, match=re.escape(message)):
        SupportedFeatures.from_file(path)


def conv_dense_model(dilation):
    inp = tf.keras.Input(shape=(16, 3))
    x = tf.keras.layers.Conv1D(4, 3, dilation_rate=dilation, name='conv')(inp)
    x = tf.keras.layers.Flatten(name='flatten')(x)
    out = tf.keras.layers.Dense(5, name='dense')(x)
    return tf.keras.Model(inp, out)


def use_features(monkeypatch, text):
    backend = hls4ml.backends.get_backend('Vivado')
    monkeypatch.setattr(backend, 'supported_features', SupportedFeatures.from_dict(yaml.safe_load(dedent(text)), 'test'))


def test_check_lists_every_problem(test_case_id, monkeypatch):
    use_features(
        monkeypatch,
        """\
        model:
          io_type:
            description: io types other than io_parallel
            when:
              io_type: {not_in: [io_parallel]}
        layers:
          Input:
          Conv1D:
            dilation:
              description: dilated convolution
              when:
                dilation: {not_in: [1]}
          Reshape:
        """,
    )
    model = conv_dense_model(dilation=2)
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Vivado')

    with pytest.raises(NotImplementedError) as error:
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, backend='Vivado', io_type='io_stream', output_dir=str(test_root_path / test_case_id)
        )

    message = str(error.value)
    assert 'Vivado.model.io_type' in message
    assert 'Vivado.Conv1D.dilation' in message
    assert 'Vivado.Dense, the layer is not supported' in message


@pytest.mark.parametrize('reuse_factor, supported', [(1, True), (4, False)])
def test_check_reads_settings_from_config(test_case_id, monkeypatch, reuse_factor, supported):
    use_features(
        monkeypatch,
        """\
        layers:
          Input:
          Conv1D:
          Reshape:
          Dense:
            resource_reuse:
              description: Resource strategy with reuse factor other than 1
              when:
                strategy: {in: [resource]}
                reuse_factor: {not_in: [1]}
        """,
    )
    model = conv_dense_model(dilation=1)
    config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend='Vivado')
    config['Model']['Strategy'] = 'Resource'
    config['Model']['ReuseFactor'] = reuse_factor

    def convert():
        return hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, backend='Vivado', output_dir=str(test_root_path / test_case_id)
        )

    if supported:
        convert()
    else:
        with pytest.raises(NotImplementedError, match='Vivado.Dense.resource_reuse'):
            convert()
