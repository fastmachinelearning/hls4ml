# indexed_geometry

hls4ml Extension API layers for Keras models over non-standard
(irregularly-indexed) pixel geometries, such as the hexagonal cameras
used in imaging atmospheric Cherenkov telescopes (IACTs).

## Overview

This package provides three custom Keras layers and their hls4ml
Extension API registration (`NeighborGatherLayer`,
`IndexedConvolutionLayer`, `IndexedPoolingLayer`) that together enable
convolutional neural network inference over irregularly-pixelated
detector images. They were originally developed for hexagonal camera
geometries, where each pixel has up to seven neighbors described by a
fixed index map (border pixels have fewer, with missing slots
represented as `-1` and zero-masked in hardware), but the layers work
with any neighbor-indexing scheme, not just hexagonal grids, so they
can be reused for other detectors or irregular sensor layouts.

The examples in `examples/` use synthetic data and a model
architecture modeled after real classifiers built with
[CTLearn](https://github.com/ctlearn-project/ctlearn), a library for
IACT event reconstruction and classification with deep learning.

The three layers implement the neighbor-indexed convolution pipeline:

- **`NeighborGatherLayer`**: for each pixel, gathers the features of
  its neighbors into a new dimension, producing a tensor of shape
  `[batch, n_pixels, n_neighbors, n_features]`. Border slots
  (`index == -1`) are zero-masked.
- **`IndexedConvolutionLayer`**: applies a `Conv2D` with
  `kernel_size=(1, n_neighbors)` independently to each pixel over the
  gathered neighbor dimension, mixing all input channels, followed by a
  ReLU activation.
- **`IndexedPoolingLayer`**: applies max or average pooling over the
  neighbor dimension, reducing `[batch, n_pixels, n_neighbors, n_features]`
  to `[batch, n_pixels, n_features]`.

Both the `io_parallel` and `io_stream` hls4ml io types are supported,
with the Vitis and Vivado backends (see "Known limitations" below for
`io_parallel`'s scaling limits). Only `use_3d_conv=False` (2D) models
are supported; `use_3d_conv=True` raises `NotImplementedError`.

The number of neighbors is taken from the shape of the input of each
layer, so it is not limited to seven. The neighbor index map is
validated when the model is converted: it must have one row per pixel,
and its values must lie in `[-1, n_pixels)`. Pixels whose neighbors are
all `-1` produce a warning, since their output is always zero.

## Supported versions

- Keras 2 (`tf.keras`), tested with TensorFlow 2.14 and Keras 2.14:
  conversion from an in-memory model and from an HDF5 file.
- Keras 3: conversion from an in-memory model, tested with Keras 3.10
  and TensorFlow 2.17. Loading a model saved as HDF5 by Keras 3 is not
  supported by the HDF5 reader of hls4ml.

## Files

- `keras_layers.py`: the three Keras layer definitions.
- `neighbor_gather.py`, `indexed_conv.py`, `indexed_pool.py`: hls4ml
  Extension API registration (IR layer, Keras parser, HLS config and
  function-call templates) for each layer. Importing this package
  (`import hls4ml.contrib.indexed_geometry`) registers all three.
- `nnet_utils/`: the three HLS kernel headers (`io_parallel` and
  `io_stream` overloads).
- `examples/`: two worked, runnable examples and their shared helpers
  (see below).

## Usage

```python
import hls4ml
from hls4ml.contrib.indexed_geometry import (
    NeighborGatherLayer,
    IndexedConvolutionLayer,
    IndexedPoolingLayer,
)

# ... build a Keras model using these layers ...

hls_config = hls4ml.utils.config_from_keras_model(
    keras_model,
    granularity='name',
    backend='Vitis',
)
hmodel = hls4ml.converters.convert_from_keras_model(
    keras_model,
    output_dir='my_hls_project',
    backend='Vitis',
    io_type='io_stream',
    hls_config=hls_config,
)
```

## Choosing precision

hls4ml's `'auto'` precision inference does not cover these layers:
`InferPrecisionTypes` dispatches on the layer class and does not know
the three layers of this package, so they take the model-level default
precision. Set it explicitly, for example with
`config_from_keras_model(..., default_precision='fixed<24,12>')`, and
check that the sums of the layers that accumulate (the Dense and
`GlobalAveragePooling1D` layers following the indexed layers, and the
indexed layers themselves) do not overflow.

`IndexedConvolutionLayer` and `IndexedPoolingLayer` have a configurable
accumulator type. Set it per layer with `Precision: {'accum': ...}`. For
`IndexedConvolutionLayer`, `weight`, `bias` and `result` can also be set
per layer. The accumulator type is the one used by both io types, so the
same configuration gives the same numerics in `io_parallel` and
`io_stream`.

The two examples in `examples/` use `examples/precision_utils.py`, a
small profiling-based helper (`get_hls_config()`): it runs a Keras
forward pass to measure per-layer activation ranges, then picks a
safety-margined `ap_fixed` width from the observed maximum. It is an
example-only helper and not part of this package.

## `pack_neighbors`

Setting `PackNeighbors=True` (in `io_stream` only) on a
`NeighborGatherLayer` and its direct consumer flattens the neighbor and
feature dimensions into a single wide stream packet per pixel, instead
of one packet per neighbor. This reduces gather latency from roughly
`n_pixels * n_neighbors` to roughly `n_pixels` cycles. A
`NeighborGatherLayer` and its consumer (`IndexedConvolutionLayer` or
`IndexedPoolingLayer`) must have matching `PackNeighbors` settings, or
conversion fails with a clear shape-mismatch `AssertionError`.
`ReuseFactor` and `Strategy` have no effect on `IndexedConvolutionLayer`
in `io_stream` with `PackNeighbors=True`. In `io_stream` without
`PackNeighbors`, an invalid `ReuseFactor` for `IndexedConvolutionLayer`
is replaced by the closest valid value, with a warning. A `ReuseFactor` larger than 1
there reduces the DSP usage, but the loop over neighbors is no longer pipelined and the
initiation interval grows considerably. In `io_parallel` the layer is fully
unrolled and pipelined with an initiation interval of 1, so `ReuseFactor` does not change its
resource usage or latency.

## Examples

- **`examples/ctlearn/`**: the full, two-block CTLearn model (163
  pixels), `io_stream` only, with optional C synthesis.
- **`examples/xcku040/`**: a smaller, single-conv model, used to
  validate real C synthesis on a Xilinx XCKU040 and to compare against
  a hand-optimized manual HLS implementation (see that example's
  README).

Both examples share `examples/example_utils.py` and
`examples/precision_utils.py`. See each example's own `README.md` for
details and expected results.

## Known limitations

- **2D models only.** `use_3d_conv=True` (Conv3D) is not available in
  hls4ml and raises `NotImplementedError`.
- **`io_parallel` does not scale to realistic model sizes.** The
  `io_parallel` kernels unroll the loops over pixels, neighbors and
  features. They work correctly for each
  layer in isolation or for small models. For a full-size model on a
  real camera geometry (163 pixels), C synthesis of the complete
  pipeline does not complete; `io_stream` is required at that scale (see
  `examples/ctlearn/` and `examples/xcku040/`).
- **`ReuseFactor` and `Strategy` have no effect on
  `IndexedConvolutionLayer` in `io_stream` with `PackNeighbors=True`, nor in `io_parallel`.**
  See "`pack_neighbors`" above.
- **HDF5 files saved by Keras 3.** See "Supported versions" above.
- **MaxPool and negative activations.** Border pixel slots are
  zero-masked by `NeighborGatherLayer` before pooling. For
  `IndexedPoolingLayer` with `pooling_type='max'`, this is only correct
  when upstream activations are non-negative (e.g. after a ReLU). If
  activations can be negative, use `pooling_type='average'` or ensure
  border pixels are excluded at the model level.
- **Softmax.** The examples exclude the Softmax from the hls4ml model
  and apply it in Python after inference.

## Testing

Tests for these layers live in `test/pytest/test_indexed_geometry.py`,
covering both `io_type`s, the Vitis and Vivado backends,
`pack_neighbors`, both pooling types, border pixels, numbers of
neighbors other than seven, explicit weight, bias and accumulator
precisions, invalid `ReuseFactor` values, conversion from an HDF5 file,
validation of the neighbor indices, and a full integration test with
`BatchNormalization`.
Run with:

```bash
python -m pytest test/pytest/test_indexed_geometry.py -v
```
