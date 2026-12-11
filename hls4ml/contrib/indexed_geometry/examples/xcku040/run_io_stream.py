"""
run_io_stream.py (xcku040)
==========================
End-to-end conversion, validation and (optional) synthesis of a small,
single-conv CTLearn model, targeting the Xilinx XCKU040.

Model architecture
------------------
    Input(163, 20)
    -> BatchNormalization
    -> NeighborGatherLayer
    -> IndexedConvolutionLayer(8)
    -> BatchNormalization
    -> GlobalAveragePooling1D
    -> Dense(64, relu)
    -> Dense(32, relu)
    -> Dense(2, linear)

The neighbor map and input data are generated synthetically (see
"Synthetic data" below) and the model uses randomly initialized
(untrained) weights, so this example is self-contained: it needs no
external model or data files, and it works with any neighbor-indexing
scheme of this shape, not only a specific camera geometry.

The Softmax layer is excluded from the hls4ml model and applied in Python
after inference (see the package README, "Known limitations").

This is a separate, smaller model than the one in `../ctlearn/`, with a
single conv block and no pooling, sized to fit C synthesis on this target.

Synthetic data
--------------
The neighbor map (163 pixels, 7 neighbors) follows a circular-shift
pattern, with the last 90 neighbor slots set to -1 to exercise border-pixel
zero-masking. Input data is drawn from a fixed-seed standard normal
distribution. Since the model is untrained, its output has no physical
meaning: only the numerical agreement between the Keras and HLS
computations is validated, not classification accuracy.

Usage
-----
    python run_io_stream.py                    # conversion + csim only
    python run_io_stream.py --synth            # + C synthesis (hmodel.build())
    python run_io_stream.py --fifo-opt         # + cosim-based FIFO depth optimization (implies --synth)

Requires Vitis HLS 2025.2 and Vivado 2023.2 active in PATH for --synth.

Pass criteria
-------------
    - Mean absolute difference in softmax probabilities < 0.05
    - Classification agreement between Keras and HLS csim >= 95 %
"""

import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import sys  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings('ignore')

import tensorflow as tf  # noqa: E402

# examples/ (one directory up) holds the helpers shared by both examples
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from example_utils import (  # noqa: E402
    N_FEATURES,
    N_PIXELS,
    N_TEST,
    build_hls_config,
    compare_predictions,
    convert_and_compile,
    make_input_data,
    make_neighbor_map,
    parse_args,
    print_step,
    run_synthesis,
)

from hls4ml.contrib.indexed_geometry import IndexedConvolutionLayer, NeighborGatherLayer  # noqa: E402

args = parse_args(
    description='io_stream integration test for the xcku040 single-conv model',
    rf_hint='Valid values are constrained by nnet::dense_resource, e.g. 1, 2, 4, 5, 10, 20 for the conv block '
    '(20 input features).',
    pack_help='Enable pack_neighbors=True on neighbor_gather_layer and its direct consumer '
    '(SingleCNNIndexed_block_conv_1_1), for a single wide stream packet per pixel instead of one packet per '
    'neighbor. Reduces gather latency from ~n_pixels*n_neighbors to ~n_pixels cycles.',
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hls4mlprj_xcku040_stream')

print(f'\n  Using reuse_factor={args.rf}' + (' (synthesis enabled)' if args.synth else ''))

print_step('[1/5] Generating synthetic neighbor map...')
neighbor_indices = make_neighbor_map()
print(f'  Shape: {neighbor_indices.shape}')
print(f'  Border slots (-1): {(neighbor_indices == -1).sum()}')

print_step('[2/5] Generating synthetic input data...')
x_test = make_input_data()
print(f'  Shape: {x_test.shape}')
print(f'  Using {N_TEST} events for the test')

print_step('[3/5] Building Keras model (random weights)...')

# Random, untrained weights: the seed makes them, and the results, reproducible across runs.
tf.keras.utils.set_random_seed(42)

inp = tf.keras.Input(shape=(N_PIXELS, N_FEATURES), name='input_1')
x = tf.keras.layers.BatchNormalization(momentum=0.99, name='batch_normalization')(inp)
x = NeighborGatherLayer(neighbor_indices, use_3d_conv=False, name='neighbor_gather_layer')(x)
x = IndexedConvolutionLayer(use_3d_conv=False, temporal_kernel_size=1, filters=8, name='SingleCNNIndexed_block_conv_1_1')(x)
x = tf.keras.layers.BatchNormalization(momentum=0.99, name='batch_normalization_1')(x)
x = tf.keras.layers.GlobalAveragePooling1D(name='SingleCNNIndexed_block_global_avgpool')(x)
x = tf.keras.layers.Dense(64, activation='relu', name='fc_type_1')(x)
x = tf.keras.layers.Dense(32, activation='relu', name='fc_type_2')(x)
x = tf.keras.layers.Dense(2, activation='linear', name='type')(x)
kmodel = tf.keras.Model(inputs=inp, outputs=x, name='CTLearn_model')

print('  Model built with random weights and without Softmax layer')
kmodel.summary()

print_step('[4/5] Converting to hls4ml (io_stream) and compiling csim...')
hls_config = build_hls_config(
    kmodel,
    x_test[:10],
    args,
    packed_pairs=[('neighbor_gather_layer', 'SingleCNNIndexed_block_conv_1_1')],
)
hmodel = convert_and_compile(kmodel, hls_config, OUTPUT_DIR, 'xcku040-ffva1156-2-i', x_test, args.fifo_opt)

print_step('[5/5] Comparing predictions...')
if not compare_predictions(kmodel, hmodel, x_test, 'xcku040 io_stream csim validation', OUTPUT_DIR):
    raise AssertionError('run_io_stream (xcku040) failed (csim)')

if args.synth:
    run_synthesis(hmodel, OUTPUT_DIR)
else:
    print('\n  (Skipping C synthesis. Re-run with --synth to enable it.)')
