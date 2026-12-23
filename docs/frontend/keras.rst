================================
Keras and its quantized variants
================================

Keras v3 and its quantized variants are supported in ``hls4ml``. The converter inspects the model directly, and the conversion is not tied to any Keras backend.

.. note::
    ``hls4ml`` 1.4.0 is the last release that converts Keras v2 (``tf.keras``) models, including those made with QKeras
    and HGQ, and models saved by Keras v2 as ``json`` and ``h5`` files. Rebuild such models in Keras v3, with QKeras v3
    or HGQ2 for quantized models, or convert them with ``hls4ml`` 1.4.0.

``hls4ml`` supports most Keras layers, including core layers, convolutional layers, pooling layers, merging/reshaping layers, activation layers and the ``EinsumDense`` layer. The ``BatchNormalization`` and ``LayerNormalization`` layers are also supported, and so are the recurrent layers ``SimpleRNN``, ``LSTM``, ``GRU`` and ``Bidirectional``, as well as ``QSimpleRNN``, ``QLSTM`` and ``QGRU`` of QKeras v3. ``TimeDistributed`` is supported with ``io_parallel`` on the Vivado and Vitis backends. Keras v3 ``Dot`` supports 3D inputs (including batch) with ``io_parallel``, and with ``granularity='name'`` its result and accumulator precision should be set manually. For HGQ2, some extra layers are supported in addition, such as ``QEinsum``, ``QMultiHeadAttention``, ``QUnaryFunctionLUT`` (arbitrary unary function as a 1-d lookup table) and some binary operators. Sequential and functional models used as layers of another model are expanded into the layers they contain.

Keras ``Operators`` that are not layers are generally not supported in ``hls4ml``. This includes operators such as ``Add``, ``Subtract``, ``Multiply``, and ``Divide``. Please use the corresponding Keras layers instead.

Arbitrary ``Lambda`` layers are not supported in ``hls4ml``, and are not planned to be, due to the difficulty of parsing generic lambda expressions. For custom operations required, please refer to the :ref:`Extension API` documentation to add custom layers to the conversion process.

The ``data_format='channels_first'`` parameter of Keras layers is supported for a limited subset of layers and it is not extensively tested. All HLS implementations in ``hls4ml`` are based on ``channels_last`` data format convention and need to be converted to that format before the HLS code can be emitted. We encourage users of ``channels_first`` to report their experiences to developers on GitHub.


* `QKeras v3 <https://github.com/fastmachinelearning/qkeras-v3>`_
    The equivalent QKeras API and its quantizers are also supported by ``hls4ml``.
* `HGQ2 <https://github.com/calad0i/HGQ2>`_
    The equivalent HGQ2 API is also supported, plus some additional advanced operators.
