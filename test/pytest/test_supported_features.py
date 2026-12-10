import importlib
import re
from pathlib import Path
from textwrap import dedent

import pytest
import tensorflow as tf
import yaml

import hls4ml
from hls4ml.backends.supported_features import SupportedFeatures
from hls4ml.backends.template import FunctionCallTemplate
from hls4ml.model.flow import get_flow
from hls4ml.model.layers import Conv2D, Layer, layer_map
from hls4ml.model.optimizer import get_optimizer
from hls4ml.model.optimizer.passes.check_supported_features import _layer_settings, _model_values

test_root_path = Path(__file__).parent

# The backends of hls4ml, without those of installed plugins
backends = [
    name
    for name in hls4ml.backends.get_available_backends()
    if type(hls4ml.backends.get_backend(name)).__module__.startswith('hls4ml.backends.')
]

# Attributes the converters set on layers without the layer class declaring them
undeclared_attributes = {'data_format', 'dilation', 'merge_mode'}

# Layers the backends write without a function call template
written_without_template = {'Input', 'Reshape', 'DACombinational'}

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


def test_supported_features_from(tmp_path, monkeypatch):
    """A backend can use the file of another backend class, but not while it has a file of its own."""

    def limitations(name):
        features = hls4ml.backends.get_backend(name)._load_supported_features()
        return {layer: list(entries) for layer, entries in features.layers.items()}

    assert limitations('VivadoAccelerator') == limitations('Vivado')
    assert limitations('Coyote') == limitations('Vitis')

    (tmp_path / 'both_backend.py').write_text(
        dedent(
            """\
            from hls4ml.backends import VivadoBackend


            class BothBackend(VivadoBackend):
                supported_features_from = VivadoBackend
            """
        )
    )
    (tmp_path / 'supported_features.yaml').write_text('layers:\n')
    monkeypatch.syspath_prepend(tmp_path)
    both_backend = importlib.import_module('both_backend')

    with pytest.raises(ValueError, match='BothBackend sets supported_features_from'):
        both_backend.BothBackend()


def test_backend_without_file_is_not_checked(tmp_path, monkeypatch):
    """A backend outside hls4ml written before the tables still loads, with a warning."""

    (tmp_path / 'no_table_backend.py').write_text(
        dedent(
            """\
            from hls4ml.backends.backend import Backend


            class NoTableBackend(Backend):
                def __init__(self):
                    super().__init__('NoTable')
            """
        )
    )
    monkeypatch.syspath_prepend(tmp_path)
    no_table_backend = importlib.import_module('no_table_backend')

    with pytest.warns(FutureWarning, match='no supported features file'):
        assert no_table_backend.NoTableBackend().supported_features is None


def test_vitis_unified_layers_match_vitis():
    """VitisUnified uses the Vitis kernels, so its copy of the Vitis layer entries must stay the same."""

    tables = Path(hls4ml.__file__).parent / 'backends'
    vitis, unified = (
        yaml.safe_load((tables / backend / 'supported_features.yaml').read_text()) for backend in ('vitis', 'vitis_unified')
    )
    assert unified['layers'] == vitis['layers']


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


@pytest.mark.parametrize('backend_name', backends)
def test_tables_name_known_layers_and_values(backend_name):
    """A misspelled layer would be refused, and a misspelled value would never be set, so its limitation would never
    apply."""

    backend = hls4ml.backends.get_backend(backend_name)
    features = backend.supported_features
    layer_classes = {cls.__name__: cls for cls in layer_map.values()}
    attribute_map = getattr(backend, 'attribute_map', {})

    unknown = []
    for limitation in features.model.values():
        unknown += [
            f'model.{limitation.name}: {name}' for name in limitation_values(limitation) if name not in _model_values
        ]
    for layer, limitations in features.layers.items():
        if layer not in layer_classes:
            unknown.append(f'{layer}: no such layer')
            continue
        classes = layer_classes[layer].__mro__
        declared = {attr.name for cls in classes for attr in getattr(cls, 'expected_attributes', [])}
        declared |= {attr.name for cls in classes for attr in attribute_map.get(cls, [])}
        for limitation in limitations.values():
            unknown += [
                f'{layer}.{limitation.name}: {name}'
                for name in limitation_values(limitation)
                if name not in declared | set(_layer_settings) | undeclared_attributes
            ]
    assert unknown == []


def limitation_values(limitation):
    return [name for condition in limitation.conditions for name in condition.value_names]


@pytest.mark.parametrize('backend_name', [name for name in backends if name != 'xls'])  # XLS writes without templates
def test_table_layers_have_templates(backend_name):
    """The backend can write every layer its table accepts."""

    backend = hls4ml.backends.get_backend(backend_name)
    templated = set()
    for name in flow_passes(backend.get_default_flow(), set()):
        optimizer = get_optimizer(name)
        if isinstance(optimizer, FunctionCallTemplate):
            templated |= {cls.__name__ for cls in optimizer.layer_class}
    assert set(backend.supported_features.layers) - templated - written_without_template == set()


@pytest.mark.parametrize('backend_name', backends)
def test_default_flow_checks_support(backend_name):
    """A backend whose default flow does not run the check accepts every model, whatever its table says."""

    backend = hls4ml.backends.get_backend(backend_name)
    assert 'check_supported_features' in flow_passes(backend.get_default_flow(), set())


def flow_passes(flow_name, seen):
    if flow_name in seen:
        return []
    seen.add(flow_name)
    flow = get_flow(flow_name)
    return [name for required in flow.requires for name in flow_passes(required, seen)] + list(flow.optimizers)


def conv_transpose_model():
    inp = tf.keras.Input(shape=(8, 2))
    out = tf.keras.layers.Conv1DTranspose(3, 3, name='conv_transpose')(inp)
    return tf.keras.Model(inp, out)


def strided_conv_model():
    inp = tf.keras.Input(shape=(8, 8, 2))
    out = tf.keras.layers.Conv2D(3, 3, strides=(2, 1), name='conv')(inp)
    return tf.keras.Model(inp, out)


refused_cases = [
    ('conv_transpose_catapult', 'Catapult', conv_transpose_model, 'io_parallel', {}, 'Catapult.Conv1DTranspose'),
    ('conv_transpose_altera', 'Altera', conv_transpose_model, 'io_parallel', {}, 'Altera.Conv1DTranspose'),
    ('xls_io_stream', 'XLS', lambda: conv_dense_model(dilation=1), 'io_stream', {}, 'XLS.model.io_type'),
    (
        'encoded_unequal_strides',
        'Vivado',
        strided_conv_model,
        'io_stream',
        {'ConvImplementation': 'Encoded'},
        'Vivado.Conv2D.encoded_strides',
    ),
]


@pytest.mark.parametrize(
    'backend, make_model, io_type, model_config, rule',
    [case[1:] for case in refused_cases],
    ids=[case[0] for case in refused_cases],
)
def test_tables_refuse(test_case_id, backend, make_model, io_type, model_config, rule):
    model = make_model()
    config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend=backend)
    config['Model'].update(model_config)

    with pytest.raises(NotImplementedError, match=re.escape(rule)):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, backend=backend, io_type=io_type, output_dir=str(test_root_path / test_case_id)
        )


def test_check_counts_model_inputs(test_case_id, monkeypatch):
    use_features(
        monkeypatch,
        """\
        model:
          n_inputs:
            description: more than one input
            when:
              n_inputs: {not_in: [1]}
        layers:
          Input:
          Merge:
        """,
    )
    inputs = [tf.keras.Input(shape=(4,)), tf.keras.Input(shape=(4,))]
    model = tf.keras.Model(inputs, tf.keras.layers.Add(name='add')(inputs))
    config = hls4ml.utils.config_from_keras_model(model, granularity='model', backend='Vivado')

    with pytest.raises(NotImplementedError, match=re.escape('Vivado.model.n_inputs')):
        hls4ml.converters.convert_from_keras_model(
            model, hls_config=config, backend='Vivado', output_dir=str(test_root_path / test_case_id)
        )


class Unlisted(Layer):
    def initialize(self):
        self.add_output_variable(self.get_input_variable().shape)


class UnlistedFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(Unlisted)


def test_register_feature_and_template(monkeypatch):
    backend = hls4ml.backends.get_backend('Vivado')
    monkeypatch.setattr(backend, 'supported_features', SupportedFeatures.from_dict({'layers': {}}, 'test'))

    dilation = {'dilation': {'description': 'dilated convolution', 'when': {'dilation': {'not_in': [1]}}}}
    backend.register_feature(Conv2D, limitations=dilation)
    assert [limitation.name for limitation in backend.supported_features.get_limitations(Conv2D)] == ['dilation']
    with pytest.raises(ValueError, match='Conv2D already has an entry'):
        backend.register_feature(Conv2D)

    with pytest.warns(DeprecationWarning, match='register_feature'):
        backend.register_template(UnlistedFunctionTemplate)
    assert backend.supported_features.get_limitations(Unlisted) == []
