from types import SimpleNamespace

from hls4ml.writer.libero_writer import LiberoWriter


def _make_var(name, size, type_name='input_t', struct_name='input_struct_t'):
    return SimpleNamespace(
        name=name,
        type=SimpleNamespace(name=type_name),
        struct_name=struct_name,
        pragma=None,
        size_cpp=lambda: str(size),
        definition_cpp=lambda as_reference=False: (
            f'{struct_name} &{name}_fifo' if as_reference else f'{type_name} {name}[{size}]'
        ),
    )


def _make_model(output_dir, inputs, outputs):
    config = SimpleNamespace(
        get_project_name=lambda: 'myproject',
        get_output_dir=lambda: str(output_dir),
        get_writer_config=lambda: {'Namespace': None, 'WriteWeightsTxt': False},
        get_config_value=lambda key: 'io_parallel' if key == 'IOType' else None,
        pipeline_style='pipeline',
        pipeline_ii=None,
        trace_output=False,
    )
    return SimpleNamespace(
        config=config,
        get_input_variables=lambda: inputs,
        get_output_variables=lambda: outputs,
        get_weight_variables=lambda: [],
        get_layers=lambda: [],
    )


def test_libero_io_parallel_output_copy_loop_uses_output_size(tmp_path):
    """Regression test for #1680: output copy loop must use o.size_cpp(), not i.size_cpp()."""
    inputs = [_make_var('in0', 8, type_name='input_t', struct_name='in0_struct_t')]
    outputs = [
        _make_var('out0', 4, type_name='result_t', struct_name='out0_struct_t'),
        _make_var('out1', 6, type_name='result_t', struct_name='out1_struct_t'),
    ]
    model = _make_model(tmp_path, inputs, outputs)

    writer = LiberoWriter()
    writer.write_project_dir(model)
    writer.write_project_cpp(model)

    cpp = (tmp_path / 'firmware' / 'myproject.cpp').read_text()

    assert 'in0_struct_t in0_struct = in0_fifo.read();\n    for (unsigned i = 0; i < 8; i++) {' in cpp
    assert 'out0_struct_t out0_struct;\n    for (unsigned i = 0; i < 4; i++) {' in cpp
    assert 'out1_struct_t out1_struct;\n    for (unsigned i = 0; i < 6; i++) {' in cpp
