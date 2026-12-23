"""
Shared helpers for the indexed_geometry examples.

Provides the synthetic data, command line interface, hls4ml configuration,
conversion, Keras/HLS comparison and synthesis steps that both examples
(``ctlearn`` and ``xcku040``) have in common. Each example script only
defines its Keras model and its target-specific settings.
"""

import argparse
import os
import tempfile

import numpy as np
from precision_utils import get_hls_config

import hls4ml

N_PIXELS = 163
N_NEIGHBORS = 7
N_FEATURES = 20
N_BORDER_SLOTS = 90
N_TEST = 30

PASS = '\033[92m✓  PASSED\033[0m'
FAIL = '\033[91m✗  FAILED\033[0m'

RULE = '\u2500' * 55
CUSTOM_LAYER_CALLS = ('neighbor_gather', 'indexed_conv', 'indexed_maxpool', 'indexed_avgpool')


def print_step(title):
    print('\n' + '=' * 65)
    print(f'  {title}')
    print('=' * 65)


def make_neighbor_map(n_pixels=N_PIXELS, n_neighbors=N_NEIGHBORS, n_border_slots=N_BORDER_SLOTS):
    """
    Synthetic neighbor map: the k-th neighbor of pixel p is (p + k + 1) % n_pixels, so every pixel has
    n_neighbors valid neighbors. The last n_border_slots slots are set to -1 to exercise border-pixel masking.
    """
    neighbor_indices = np.stack([np.roll(np.arange(n_pixels), -k) for k in range(1, n_neighbors + 1)], axis=1)
    neighbor_indices = neighbor_indices.astype(np.int32)
    neighbor_indices.reshape(-1)[-n_border_slots:] = -1
    return neighbor_indices


def make_input_data(n_events=N_TEST, n_pixels=N_PIXELS, n_features=N_FEATURES):
    """Synthetic input events drawn from a fixed-seed standard normal distribution."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((n_events, n_pixels, n_features)).astype(np.float32)


def parse_args(description, rf_hint, pack_help):
    """Command line interface shared by the examples."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        '--synth',
        action='store_true',
        help='Also run C synthesis (hmodel.build()) after csim validation. '
        'Requires Vitis HLS 2025.2 and Vivado 2023.2 active in PATH.',
    )
    parser.add_argument(
        '--rf',
        type=int,
        default=1,
        help='Global reuse_factor passed to get_hls_config() (default: 1). '
        'Invalid values for IndexedConvolutionLayer in io_stream are adjusted to the closest valid one. ' + rf_hint,
    )
    parser.add_argument(
        '--layer-rf',
        action='append',
        default=[],
        metavar='LAYER:RF[:STRATEGY]',
        help='Per-layer ReuseFactor override, e.g. --layer-rf fc_type_2:8:Resource. '
        'Strategy defaults to Latency if omitted. Repeatable.',
    )
    parser.add_argument('--pack-neighbors', action='store_true', dest='pack_neighbors', help=pack_help)
    parser.add_argument(
        '--fifo-opt',
        action='store_true',
        dest='fifo_opt',
        help='Run cosim-based FIFO depth optimization (vitis:fifo_depth_optimization flow) during conversion, '
        'using the synthetic events as testbench stimulus. Implies --synth, since a final synthesis with the '
        'corrected FIFO depths is needed for an accurate resource report. Much slower than --synth alone.',
    )
    args = parser.parse_args()
    if args.fifo_opt:
        args.synth = True
    return args


def build_hls_config(kmodel, x_sample, args, packed_pairs):
    """
    Per-layer precisions from profiling, plus the command line overrides.

    packed_pairs is a list of (gather layer name, consumer layer name). With --pack-neighbors, both layers of
    each pair get PackNeighbors=True, because they must have matching settings.
    """
    hls_config = get_hls_config(kmodel, x_sample=x_sample, reuse_factor=args.rf, verbose=True)

    for spec in args.layer_rf:
        parts = spec.split(':')
        layer_name, rf = parts[0], int(parts[1])
        strategy = parts[2] if len(parts) > 2 else 'Latency'
        hls_config['LayerName'][layer_name]['ReuseFactor'] = rf
        hls_config['LayerName'][layer_name]['Strategy'] = strategy
        print(f'  Override: {layer_name} -> ReuseFactor={rf}, Strategy={strategy}')

    if args.pack_neighbors:
        for gather_name, consumer_name in packed_pairs:
            hls_config['LayerName'][gather_name]['PackNeighbors'] = True
            hls_config['LayerName'][consumer_name]['PackNeighbors'] = True
            print(f'  Override: {gather_name} + {consumer_name} -> PackNeighbors=True')

    return hls_config


def convert_and_compile(
    kmodel, hls_config, output_dir, part, x_test, fifo_opt, clock_period=3.03, clock_uncertainty='0.5ns'
):
    """Convert to hls4ml (Vitis, io_stream), write the project and compile the C simulation."""
    convert_kwargs = {}
    if fifo_opt:
        # The FIFO optimization needs the stimulus as a .npy file, kept outside the source tree.
        tb_input_path = os.path.join(tempfile.gettempdir(), 'indexed_geometry_tb_input.npy')
        np.save(tb_input_path, x_test)
        hls_config['Flows'] = ['vitis:fifo_depth_optimization']
        convert_kwargs['input_data_tb'] = tb_input_path
        print(f'  FIFO depth optimization enabled (cosim), input data: {tb_input_path}')

    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel,
        output_dir=output_dir,
        backend='Vitis',
        io_type='io_stream',
        hls_config=hls_config,
        part=part,
        clock_period=clock_period,
        clock_uncertainty=clock_uncertainty,
        **convert_kwargs,
    )
    hmodel.write()

    myproject_cpp = os.path.join(output_dir, 'firmware', 'myproject.cpp')
    print(f'\n--- Generated {myproject_cpp} (custom-layer excerpt) ---')
    with open(myproject_cpp) as f:
        for line in f:
            if any(keyword in line for keyword in CUSTOM_LAYER_CALLS):
                print(' ', line.rstrip())

    hmodel.compile()
    print('  csim compiled successfully')
    return hmodel


def _softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def compare_predictions(kmodel, hmodel, x_test, label, output_dir):
    """
    Compare the Keras and HLS (csim) softmax probabilities, print the report and return True if both pass criteria hold:
    mean absolute difference < 0.05 and classification agreement >= 95 %. The Softmax layer is not part of the hls4ml
    model, so it is applied in Python for both.
    """
    n_test = len(x_test)
    k_probs = _softmax(kmodel.predict(x_test, verbose=0))
    h_probs = _softmax(hmodel.predict(x_test).reshape(n_test, 2))

    abs_diff = np.abs(k_probs - h_probs)
    k_classes = np.argmax(k_probs, axis=1)
    h_classes = np.argmax(h_probs, axis=1)
    agreement = np.mean(k_classes == h_classes) * 100

    print(f'\n  {"Event":>6}  {"Keras p(1)":>12}  {"HLS p(1)":>12}  {"|diff|":>10}  {"Match":>6}')
    print(f'  {RULE}')
    for i in range(min(20, n_test)):
        match = '✓' if k_classes[i] == h_classes[i] else '✗'
        print(f'  {i:>6}  {k_probs[i, 1]:>12.6f}  {h_probs[i, 1]:>12.6f}  {abs_diff[i].max():>10.6f}  {match:>6}')
    if n_test > 20:
        print(f'  ... ({n_test - 20} more events)')

    print('\n  Softmax probability difference:')
    print(f'    Max  diff: {abs_diff.max():.6f}')
    print(f'    Mean diff: {abs_diff.mean():.6f}')
    print(f'\n  Classification agreement: {agreement:.1f}%  ({int(agreement * n_test / 100)}/{n_test} events)')

    ok_diff = abs_diff.mean() < 0.05
    ok_agreement = agreement >= 95.0

    print(f'\n  {RULE}')
    print(f'  Mean diff < 0.05 :  {PASS if ok_diff else FAIL}  ({abs_diff.mean():.4f})')
    print(f'  Agreement >= 95% :  {PASS if ok_agreement else FAIL}  ({agreement:.1f}%)')

    print('\n' + '=' * 65)
    if ok_diff and ok_agreement:
        print(f'  {PASS}: {label} completed')
        print(f'  HLS project: {output_dir}')
    else:
        print(f'  {FAIL}: review the metrics above')
    print('=' * 65)
    return ok_diff and ok_agreement


def run_synthesis(hmodel, output_dir):
    """Run C synthesis and print the report."""
    print_step('[6/6] Running C synthesis...')
    hmodel.build(reset=True, csim=False, synth=True, cosim=False, export=False)
    print(hls4ml.report.read_vivado_report(output_dir))
