import re
from textwrap import dedent

import pytest

from hls4ml.backends.supported_features import SupportedFeatures
from hls4ml.model.layers import Conv2D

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
