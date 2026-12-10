# xcku040 example

End-to-end conversion, csim validation and optional C synthesis of a
small, single-conv CTLearn model, sized to fit on a Xilinx XCKU040. The
neighbor map and input data are
generated synthetically in the script, and the model uses random,
untrained weights, so this example needs no external files (see
`run_io_stream.py`'s own docstring, "Synthetic data").

## Model

```
Input(163, 20)
-> BatchNormalization
-> NeighborGatherLayer         K=7
-> IndexedConvolutionLayer     8 filters
-> BatchNormalization
-> GlobalAveragePooling1D
-> Dense(64, relu)
-> Dense(32, relu)
-> Dense(2, linear)
-> Softmax
```

This is a separate, smaller model than the one in `../ctlearn/`, with a
single conv block and no pooling, sized to fit C synthesis on this
target.

## Contents

| File | Description |
|------|-------------|
| `run_io_stream.py` | Defines the model and runs conversion, validation and optional synthesis |

The synthetic data, command line interface and the conversion,
validation and synthesis steps are shared with the `ctlearn` example in
`../example_utils.py`.

## Running the example

From this directory:

```bash
python run_io_stream.py                    # conversion + csim only
python run_io_stream.py --synth            # + C synthesis
python run_io_stream.py --fifo-opt         # + cosim-based FIFO depth optimization (implies --synth)
```

Other options: `--rf` (global reuse factor), `--layer-rf` (per-layer
override, repeatable), `--pack-neighbors`. Run with `--help` for full
details.

Only `io_stream` is supported for this model (see the package
`README.md`, "Known limitations", for why `io_parallel` is not used
here).

## Expected results

```
Mean absolute difference < 0.05
Classification agreement >= 95 %
```

The HLS project is written to `hls4mlprj_xcku040_stream/` (git-ignored).

## Reference results

C synthesis estimates from Vitis HLS 2025.2 for the Xilinx XCKU040 at
330 MHz (3.03 ns clock, 0.5 ns clock uncertainty). They compare the
general-purpose `io_stream` configuration produced by
`precision_utils.get_hls_config()` with a hand-optimized, model-specific
HLS implementation of the same architecture, synthesized for the same
target. The `io_stream` column comes from running `run_io_stream.py` as shipped; the manual
implementation was measured with a trained model of this architecture. Because
`precision_utils.get_hls_config()` infers the precision of each layer from profiled activation
ranges, which depend on the weights, a different set of weights may give slightly different numbers.

The configuration is equivalent to `--rf 1 --layer-rf fc_type_2:64:Resource
--layer-rf fc_type_1:8:Resource --pack-neighbors --fifo-opt`:

```python
hls_config['LayerName']['neighbor_gather_layer']['PackNeighbors'] = True
hls_config['LayerName']['SingleCNNIndexed_block_conv_1_1']['PackNeighbors'] = True
hls_config['LayerName']['fc_type_1']['ReuseFactor'] = 8
hls_config['LayerName']['fc_type_1']['Strategy'] = 'Resource'
hls_config['LayerName']['fc_type_2']['ReuseFactor'] = 64
hls_config['LayerName']['fc_type_2']['Strategy'] = 'Resource'
hls_config['Flows'] = ['vitis:fifo_depth_optimization']
# and, in convert_from_keras_model(): input_data_tb='path/to/input_sample.npy'
```

| Metric | `io_stream` (this package) | Manual HLS (reference) |
|--------|------------------------------|---------------------------|
| Timing | 2.781 ns (meets 3.03 ns target) | 2.524 ns (meets target) |
| Latency | 335 cycles (1.015 us) | 343 cycles (1.039 us) |
| Interval (II) | 173 cycles | 164 cycles |
| DSP | 1421 (74 %) | 1205 (62 %) |
| FF | 119 889 (24 %) | 51 583 (10 %) |
| LUT | 28 242 (11 %) | 24 390 (10 %) |
| BRAM | 407 (33 %) | 310 (25 %) |

Both designs close timing at the target clock, and latency and throughput
(II) are essentially the same, within 3 % and 6 % respectively. The main
gap is resource usage, particularly FF (roughly 2.3x) and DSP (roughly
18 % more), attributable mainly to the narrower, hand-tuned per-weight
precisions of the manual design and its fusion of `GlobalAveragePooling1D`
into the surrounding accumulation logic, neither of which the generic
layer structure used here does automatically.
