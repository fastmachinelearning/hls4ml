===================
Status and Features
===================

Status
======

The latest version (built from ``main``) is |version|.
The stable version (released on PyPI) is |release|.
See the :ref:`Release Notes` section for a changelog.


Features
========

A list of supported ML frameworks (Frontends), HLS backends, and neural network architectures, including a summary table is below.  Dependencies are given in the :doc:`Setup <setup>` page.

Frontend support:

* Keras

  * Keras v2

    * QKeras
    * HGQ
  * Keras v3

    * QKeras-v3
    * HGQ2
* PyTorch
* ONNX

  * QONNX

Neural network architectures:

* Fully connected NN (multilayer perceptron, MLP)
* Convolutional NN (1D and 2D)
* Recurrent NN (RNN, LSTM, GRU)
* GarNet
* Einsum and EinsumDense (Einsum)
* Multi-head attention (MHA) (experimental)

HLS backends:

* Vivado HLS
* Intel HLS (deprecated)
* Vitis HLS
* Catapult HLS
* Altera
* XLS (experimental)

A summary of the ongoing status of the ``hls4ml`` tool is in the table below.

.. table:: hls4ml Supported Features

+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Frontend/Backend      | MLP | CNN | Recurrent | LUT-NN | GarNet | Einsum | MHA |
+=======================+=====+=====+===========+========+========+========+=====+
| Keras v2              | ✅  | ✅  | ✅        | N/A    | ✅     | ❌     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| QKeras                | ✅  | ✅  | ✅        | N/A    | ✅     | N/A    | N/A |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| QKeras-v3             | ✅  | ✅  | ✅        | N/A    | ✅     | ✅     | N/A |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| HGQ                   | ✅  | ✅  | N/A       | N/A    | N/A    | N/A    | N/A |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Keras v3              | ✅  | ✅  | ✅        | N/A    | N/A    | ✅     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| HGQ2                  | ✅  | ✅  | ✅*       | ✅*    | N/A    | ✅     | ✅  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Torch                 | ✅  | ✅  | ✅        | N/A    | ❌     | ✅     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| ONNX                  | ✅  | ✅  | ❌        | N/A    | ❌     | ❌     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| QONNX                 | ✅  | ✅  | ❌        | N/A    | N/A    | N/A    | N/A |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Vivado/Vitis HLS      | ✅  | ✅  | ✅        | ✅*    | ❌     | ✅     | ✅  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Intel HLS             | ✅  | ✅  | ✅        | ❌     | ❌     | ❌     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Catapult HLS          | ✅  | ✅  | ✅        | ❌     | ❌     | ❌     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| Altera                | ✅  | ✅  | ✅        | ❌     | ❌     | ✅     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+
| XLS (experimental)    | ✅  | ✅  | ❌        | ❌     | ❌     | ❌     | ❌  |
+-----------------------+-----+-----+-----------+--------+--------+--------+-----+

The layers each backend supports, and the cases of each layer it does not, are listed in
:doc:`Supported Features <../backend/supported_features>`.

Other feature notes:

* ``hls4ml`` is tested on the following platforms. Newer versions might work just fine, but try at your own risk.

  - Vivado HLS 2020.1. Older versions may work, but use at your own risk.
  - Intel HLS versions 20.1 to 21.4, versions > 21.4 have not been tested.
  - Vitis HLS versions 2022.2 to 2024.1. Versions > 2024.1 are less tested.
  - Catapult HLS versions 2024.1_1 to 2024.2
  - Altera HLS IP Gen (Beta) 2026.1

* ``hls4ml`` supports Linux [*]_ and requires python >=3.10. hls4ml does not require a specific Linux distribution version and we recommend following the requirements of the HLS tool you are using.
* Windows and macOS are not supported. Setting up ``hls4ml`` on these platforms, for example using the Windows Subsystem for Linux (WSL), should be possible, but we do not provide support for such use cases.
* BDT support has moved to the `Conifer <https://github.com/thesps/conifer>`__ package
* ``*`` indicates that the support is through symbolic tracing fallback with `Alkaid <https://github.com/calad0i/alkaid>`__, which is available only when using ``io_parallel`` mode and implements the layer fully unrolled.

.. [*] For compiling the projects for simulation or actual HLS. Otherwise, the code **may** be used on other platforms and it will likely work. However, please note that Windows or other platforms are **not supported** in general and are not tested.

Example Models
==============

We also provide and document several example ``hls4ml`` models in `this GitHub repository <https://github.com/fastmachinelearning/example-models>`_, which is included as a submodule.
You can check it out by doing ``git submodule update --init --recursive`` from the top level directory of ``hls4ml``.
