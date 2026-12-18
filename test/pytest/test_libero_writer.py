from tensorflow import keras

import hls4ml


def test_libero_io_parallel_output_copy_loop_uses_output_size(tmp_path):
    """Regression test for #1680: each output copy loop must run over the size of that output."""
    inp = keras.layers.Input((8,))
    model = keras.Model(inp, [keras.layers.Dense(4)(inp), keras.layers.Dense(6)(inp)])
    config = hls4ml.utils.config_from_keras_model(model, granularity='name', backend='Libero')
    hls_model = hls4ml.converters.convert_from_keras_model(
        model, hls_config=config, backend='Libero', output_dir=str(tmp_path), smarthls_path='/opt/SmartHLS'
    )
    writer = hls_model.config.backend.writer
    writer.write_project_dir(hls_model)
    writer.write_project_cpp(hls_model)

    cpp = (tmp_path / 'firmware' / 'myproject.cpp').read_text()
    for out in hls_model.get_output_variables():
        assert f'{out.name}_struct;\n    for (unsigned i = 0; i < {out.size_cpp()}; i++) {{' in cpp
