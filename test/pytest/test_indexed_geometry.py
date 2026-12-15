from pathlib import Path

import keras
import numpy as np
import pytest
import tensorflow as tf

import hls4ml
from hls4ml.contrib.indexed_geometry import (
    IndexedConvolutionLayer,
    IndexedPoolingLayer,
    NeighborGatherLayer,
)

test_root_path = Path(__file__).parent

N_PIXELS = 16
N_NEIGHBORS = 7
N_FEATURES = 4
N_FILT_1 = 4
N_FILT_2 = 8


def _circular_neighbor_map(n_pixels=N_PIXELS, n_neighbors=N_NEIGHBORS, with_border=False):
    """
    Synthetic neighbor map: a circular shift, so every pixel has n_neighbors
    valid neighbors by construction. With with_border=True, the last two
    neighbor slots of the last three pixels are set to -1 (border pixels),
    to exercise the zero-masking path.
    """
    indices = np.stack(
        [np.roll(np.arange(n_pixels), -k) for k in range(1, n_neighbors + 1)],
        axis=1,
    ).astype(np.int32)
    if with_border:
        indices[-3:, -2:] = -1
    return indices


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_neighbor_gather(test_case_id, io_type):
    """
    NeighborGatherLayer, unpacked mode, chained into a native Conv2D probe layer.
    """
    backend_id = 'Vitis'
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = tf.keras.layers.Conv2D(filters=2, kernel_size=(1, 1), padding='same', activation='relu', name='probe_conv')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend=backend_id, default_precision='ap_fixed<16,6>', default_reuse_factor=1
    )
    output_dir = str(test_root_path / test_case_id)
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend=backend_id, io_type=io_type, hls_config=hls_config
    )
    hmodel.compile()

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((4, N_PIXELS, N_FEATURES)).astype(np.float32)
    y_keras = kmodel.predict(x_test, verbose=0)
    y_hls = hmodel.predict(x_test).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=0.1, verbose=True)


def test_neighbor_gather_packed_shape(test_case_id):
    """
    NeighborGatherLayer with pack_neighbors=True (io_stream only): verifies the PackNeighbors
    flag propagates and the output shape is flattened to n_neighbors * n_features.
    No downstream layer is attached, since a generic consumer cannot accept a packed output
    (packed-aware consumers are exercised in test_indexed_conv and test_indexed_pool).
    """
    backend_id = 'Vitis'
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend=backend_id, default_precision='ap_fixed<16,6>', default_reuse_factor=1
    )
    hls_config['LayerName']['gather_1']['PackNeighbors'] = True

    output_dir = str(test_root_path / test_case_id)
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend=backend_id, io_type='io_stream', hls_config=hls_config
    )
    node = hmodel.graph['gather_1']
    assert node.get_attr('pack_neighbors')
    assert list(node.get_output_variable().shape) == [N_PIXELS, N_NEIGHBORS * N_FEATURES]


@pytest.mark.parametrize('pack_neighbors', [False, True])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_indexed_conv(test_case_id, io_type, pack_neighbors):
    """
    IndexedConvolutionLayer, chained after NeighborGatherLayer, both unpacked and packed.
    """
    if pack_neighbors and io_type == 'io_parallel':
        pytest.skip('pack_neighbors is only meaningful for io_stream')

    backend_id = 'Vitis'
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend=backend_id, default_precision='ap_fixed<16,6>', default_reuse_factor=1
    )
    if pack_neighbors:
        hls_config['LayerName']['gather_1']['PackNeighbors'] = True
        hls_config['LayerName']['conv_1']['PackNeighbors'] = True

    output_dir = str(test_root_path / test_case_id)
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend=backend_id, io_type=io_type, hls_config=hls_config
    )
    hmodel.compile()

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((4, N_PIXELS, N_FEATURES)).astype(np.float32)
    y_keras = kmodel.predict(x_test, verbose=0)
    y_hls = hmodel.predict(x_test).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=0.1, verbose=True)


@pytest.mark.parametrize('pack_neighbors', [False, True])
@pytest.mark.parametrize('pooling_type', ['max', 'average'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_indexed_pool(test_case_id, io_type, pooling_type, pack_neighbors):
    """
    IndexedPoolingLayer (max and average), chained inside a full
    gather -> conv -> gather -> pool -> gather -> conv pipeline, both
    unpacked and packed.
    """
    if pack_neighbors and io_type == 'io_parallel':
        pytest.skip('pack_neighbors is only meaningful for io_stream')

    backend_id = 'Vitis'
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_2')(x)
    x = IndexedPoolingLayer(use_3d_conv=False, pooling_type=pooling_type, temporal_pool_size=1, name='pool_1')(x)
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_3')(x)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_2, name='conv_2')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend=backend_id, default_precision='ap_fixed<20,8>', default_reuse_factor=1
    )
    if pack_neighbors:
        for layer_name in ('gather_1', 'conv_1', 'gather_2', 'pool_1', 'gather_3', 'conv_2'):
            hls_config['LayerName'][layer_name]['PackNeighbors'] = True

    output_dir = str(test_root_path / test_case_id)
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend=backend_id, io_type=io_type, hls_config=hls_config
    )
    hmodel.compile()

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((4, N_PIXELS, N_FEATURES)).astype(np.float32)
    y_keras = kmodel.predict(x_test, verbose=0)
    y_hls = hmodel.predict(x_test).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=0.1, verbose=True)


def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_full_chain_with_batchnorm(test_case_id):
    """
    Integration test: BatchNormalization -> gather -> conv -> gather -> pool
    -> BatchNormalization -> gather -> conv -> GAP -> Dense, with border
    pixels (-1 neighbor slots) to exercise zero-masking.

    Pass criteria:
        1. hls4ml conversion and csim compilation succeed without errors.
        2. Agreement between Keras and HLS class predictions (argmax over
           softmax output) >= 95%.
        3. Mean absolute difference in output probabilities < 0.05.

    Uses a fixed ap_fixed<24,10> precision for all layers.
    """
    backend_id = 'Vitis'
    n_test = 20
    neighbor_indices = _circular_neighbor_map(with_border=True)

    def build_model(indices):
        inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
        x = tf.keras.layers.BatchNormalization(name='bn_1')(inp)
        x = NeighborGatherLayer(indices, use_3d_conv=False, name='gather_1')(x)
        x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
        x = NeighborGatherLayer(indices, use_3d_conv=False, name='gather_2')(x)
        x = IndexedPoolingLayer(use_3d_conv=False, pooling_type='max', temporal_pool_size=1, name='pool_1')(x)
        x = tf.keras.layers.BatchNormalization(name='bn_2')(x)
        x = NeighborGatherLayer(indices, use_3d_conv=False, name='gather_3')(x)
        x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_2, name='conv_2')(x)
        x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
        x = tf.keras.layers.Dense(2, activation='linear', name='output')(x)
        return tf.keras.Model(inputs=inp, outputs=x)

    # The real neighbor_indices (including -1) are used in both the Keras reference and the
    # hls4ml conversion: NeighborGatherLayer zero-masks border slots itself, so both compute
    # the same function.
    tf.keras.utils.set_random_seed(42)
    kmodel = build_model(neighbor_indices)

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((n_test, N_PIXELS, N_FEATURES)).astype(np.float32)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend=backend_id, default_precision='ap_fixed<24,10>', default_reuse_factor=1
    )
    output_dir = str(test_root_path / test_case_id)
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend=backend_id, io_type='io_parallel', hls_config=hls_config
    )
    hmodel.compile()

    k_probs = _softmax(kmodel.predict(x_test, verbose=0))
    h_probs = _softmax(hmodel.predict(x_test).reshape(n_test, 2))

    abs_diff = np.abs(k_probs - h_probs)
    agreement = np.mean(np.argmax(k_probs, axis=1) == np.argmax(h_probs, axis=1)) * 100

    assert agreement >= 95.0, f'Classification agreement {agreement:.1f}% is below the 95% threshold.'
    assert abs_diff.mean() < 0.05, f'Mean probability difference {abs_diff.mean():.4f} exceeds the 0.05 threshold.'


def _convert_and_compare(kmodel, hls_config, output_dir, io_type, atol=0.1, x_test=None):
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend='Vitis', io_type=io_type, hls_config=hls_config
    )
    hmodel.compile()
    if x_test is None:
        rng = np.random.default_rng(42)
        x_test = rng.standard_normal((4, N_PIXELS, N_FEATURES)).astype(np.float32)
    y_keras = kmodel.predict(x_test, verbose=0)
    y_hls = hmodel.predict(x_test).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=atol, verbose=True)
    return y_hls


@pytest.mark.parametrize('pooling_type', ['max', 'average'])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_pool_default_config(test_case_id, io_type, pooling_type):
    """gather -> pool -> GAP -> Dense with the default per-layer config must compile (no undeclared accum type)."""
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedPoolingLayer(use_3d_conv=False, pooling_type=pooling_type, temporal_pool_size=1, name='pool_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), io_type)


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_conv_without_dense_layer(test_case_id, io_type):
    """gather -> conv alone must compile: the convolution header must not depend on a Dense layer being present."""
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=4, name='conv_1')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), io_type)


@pytest.mark.parametrize('pack_neighbors', [False, True])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_conv_explicit_bias_precision(test_case_id, io_type, pack_neighbors):
    """A bias precision narrower than the accumulator must compile and agree with Keras in both io types."""
    if pack_neighbors and io_type == 'io_parallel':
        pytest.skip('pack_neighbors is only meaningful for io_stream')

    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    hls_config['LayerName']['conv_1']['Precision'] = {
        'weight': 'ap_fixed<16,6>',
        'bias': 'ap_fixed<8,4>',
        'accum': 'ap_fixed<24,10>',
        'result': 'ap_fixed<16,6>',
    }
    if pack_neighbors:
        hls_config['LayerName']['gather_1']['PackNeighbors'] = True
        hls_config['LayerName']['conv_1']['PackNeighbors'] = True

    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), io_type, atol=0.05)


def test_conv_invalid_reuse_factor(test_case_id):
    """An invalid ReuseFactor in io_stream is adjusted to a valid one instead of aborting the process."""
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FEATURES, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    hls_config['LayerName']['conv_1']['ReuseFactor'] = 3

    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), 'io_stream')


@pytest.mark.parametrize('layer_kind', ['conv', 'pool'])
@pytest.mark.parametrize('n_neighbors', [6, 8])
@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_n_neighbors_other_than_seven(test_case_id, io_type, n_neighbors, layer_kind):
    """The number of neighbors is taken from the input shape instead of being fixed to 7."""
    neighbor_indices = _circular_neighbor_map(n_neighbors=n_neighbors)

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    if layer_kind == 'conv':
        x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='indexed_1')(x)
    else:
        x = IndexedPoolingLayer(use_3d_conv=False, pooling_type='max', temporal_pool_size=1, name='indexed_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), io_type)


@pytest.mark.skipif(
    int(keras.__version__.split('.')[0]) >= 3,
    reason='the HDF5 reader of hls4ml does not support models saved by Keras 3',
)
def test_conversion_from_h5(test_case_id, tmp_path):
    """Weights are read through the data reader, so conversion from a saved H5 file works."""
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    h5_path = str(tmp_path / 'model.h5')
    kmodel.save(h5_path)

    config = {
        'KerasH5': h5_path,
        'OutputDir': str(test_root_path / test_case_id),
        'ProjectName': 'myproject',
        'Backend': 'Vitis',
        'IOType': 'io_parallel',
        'HLSConfig': {'Model': {'Precision': 'fixed<24,12>', 'ReuseFactor': 1}},
    }
    hmodel = hls4ml.converters.keras_v2_to_hls(config)
    hmodel.compile()

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((4, N_PIXELS, N_FEATURES)).astype(np.float32)
    y_keras = kmodel.predict(x_test, verbose=0)
    y_hls = hmodel.predict(x_test).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=0.1, verbose=True)


def _gather_only_model(neighbor_indices):
    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    out = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    return tf.keras.Model(inputs=inp, outputs=out)


def _convert_gather_only(neighbor_indices, output_dir):
    kmodel = _gather_only_model(neighbor_indices)
    hls_config = hls4ml.utils.config_from_keras_model(kmodel, granularity='name', backend='Vitis')
    return hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=output_dir, backend='Vitis', io_type='io_parallel', hls_config=hls_config
    )


def test_neighbor_index_out_of_range(test_case_id):
    neighbor_indices = _circular_neighbor_map()
    neighbor_indices[3, 2] = N_PIXELS + 983
    with pytest.raises(ValueError, match='outside the valid range'):
        _convert_gather_only(neighbor_indices, str(test_root_path / test_case_id))


def test_neighbor_index_wrong_number_of_rows(test_case_id):
    neighbor_indices = _circular_neighbor_map()[:-1]
    with pytest.raises(ValueError, match='rows'):
        _convert_gather_only(neighbor_indices, str(test_root_path / test_case_id))


def test_neighbor_index_isolated_pixel_warns(test_case_id):
    neighbor_indices = _circular_neighbor_map()
    neighbor_indices[5, :] = -1
    with pytest.warns(UserWarning, match='no valid neighbor'):
        _convert_gather_only(neighbor_indices, str(test_root_path / test_case_id))


@pytest.mark.parametrize('pack_neighbors', [False, True])
def test_border_pixels_io_stream(test_case_id, pack_neighbors):
    """Border slots (index -1) are zero-masked in io_stream, packed and unpacked."""
    neighbor_indices = _circular_neighbor_map(with_border=True)

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    if pack_neighbors:
        hls_config['LayerName']['gather_1']['PackNeighbors'] = True
        hls_config['LayerName']['conv_1']['PackNeighbors'] = True

    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), 'io_stream')


def test_pooling_type_validation():
    with pytest.raises(ValueError, match='pooling_type'):
        IndexedPoolingLayer(use_3d_conv=False, pooling_type='median', temporal_pool_size=1, name='pool_1')


@pytest.mark.parametrize('io_type', ['io_parallel', 'io_stream'])
def test_vivado_backend(test_case_id, io_type):
    neighbor_indices = _circular_neighbor_map(with_border=True)

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_2')(x)
    x = IndexedPoolingLayer(use_3d_conv=False, pooling_type='max', temporal_pool_size=1, name='pool_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vivado', default_precision='fixed<24,12>'
    )
    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel, output_dir=str(test_root_path / test_case_id), backend='Vivado', io_type=io_type, hls_config=hls_config
    )
    hmodel.compile()

    rng = np.random.default_rng(42)
    x_test = rng.standard_normal((4, N_PIXELS, N_FEATURES)).astype(np.float32)
    y_keras = kmodel.predict(x_test, verbose=0)
    y_hls = hmodel.predict(x_test).reshape(y_keras.shape)
    np.testing.assert_allclose(y_keras, y_hls, rtol=0, atol=0.1, verbose=True)


@pytest.mark.parametrize('pack_neighbors', [False, True])
def test_gather_result_precision_io_stream(test_case_id, pack_neighbors):
    """In io_stream the gather output can have a different precision from its input."""
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    hls_config = hls4ml.utils.config_from_keras_model(
        kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
    )
    hls_config['LayerName']['gather_1']['Precision']['result'] = 'fixed<16,6>'
    if pack_neighbors:
        hls_config['LayerName']['gather_1']['PackNeighbors'] = True
        hls_config['LayerName']['conv_1']['PackNeighbors'] = True

    _convert_and_compare(kmodel, hls_config, str(test_root_path / test_case_id), 'io_stream')


def test_conv_same_numerics_in_both_io_types(test_case_id):
    """With weights finer than the accumulator, io_parallel and io_stream (packed or not) give identical outputs."""
    neighbor_indices = _circular_neighbor_map()

    inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
    x = NeighborGatherLayer(neighbor_indices=neighbor_indices, use_3d_conv=False, name='gather_1')(inp)
    x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=N_FILT_1, name='conv_1')(x)
    x = tf.keras.layers.GlobalAveragePooling1D(name='gap')(x)
    x = tf.keras.layers.Dense(2, activation='linear', name='output_dense')(x)
    kmodel = tf.keras.Model(inputs=inp, outputs=x)

    outputs = []
    for io_type, pack_neighbors in (('io_parallel', False), ('io_stream', False), ('io_stream', True)):
        hls_config = hls4ml.utils.config_from_keras_model(
            kmodel, granularity='name', backend='Vitis', default_precision='fixed<24,12>'
        )
        hls_config['LayerName']['conv_1']['Precision'] = {
            'weight': 'fixed<12,1>',
            'bias': 'fixed<8,3>',
            'accum': 'fixed<14,6>',
            'result': 'fixed<16,6>',
        }
        if pack_neighbors:
            hls_config['LayerName']['gather_1']['PackNeighbors'] = True
            hls_config['LayerName']['conv_1']['PackNeighbors'] = True
        output_dir = str(test_root_path / f'{test_case_id}_{io_type}_{pack_neighbors}')
        outputs.append(_convert_and_compare(kmodel, hls_config, output_dir, io_type))

    np.testing.assert_array_equal(outputs[0], outputs[1])
    np.testing.assert_array_equal(outputs[0], outputs[2])
