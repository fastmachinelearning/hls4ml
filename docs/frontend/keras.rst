================================
Keras and its quantized variants
================================

Keras and its quantized variants are supported in ``hls4ml``. Both Keras v2 (``tf.keras``) and the new Keras v3 are supported. While the Keras v2 support is based on parsing the serialized json representation of the model, the Keras v3 support uses direct model inspection.

.. warning::
    The Keras v2 frontend, which also converts QKeras and HGQ models, is deprecated and will be removed after ``hls4ml``
    1.4.0. Use Keras v3, with QKeras v3 or HGQ2 for quantized models.

For Keras v2, QKeras, and HGQ, ``hls4ml`` supports most of its layers, including core layers, convolutional layers, pooling layers, recurrent layers (not implemented in HGQ), merging/reshaping layers, and activation layers. The ``(Q)BatchNormalization`` layer is also supported. Experimental support for ``LayerNormalization`` is added for vanilla Keras v2.

For Keras v3, the ``EinsumDense`` layer is supported in addition, and so are the recurrent layers ``SimpleRNN``, ``LSTM``, ``GRU`` and ``Bidirectional``, as well as ``QSimpleRNN``, ``QLSTM`` and ``QGRU`` of QKeras v3. Keras v3 ``Dot`` supports 3D inputs (including batch) with ``io_parallel``, and with ``granularity='name'`` its result and accumulator precision should be set manually. For HGQ2, some extra layers are supported in addition, such as ``QEinsum``, ``QMultiHeadAttention``, ``QUnaryFunctionLUT`` (arbitrary unary function as a 1-d lookup table) and some binary operators.

Keras v3 ``MultiHeadAttention`` is supported with ``io_parallel``, without attention masks and without returning the attention scores. A layer named ``mha`` is converted to ``mha_query``, ``mha_key``, ``mha_value``, ``mha_score``, ``mha_softmax``, ``mha_attention`` and ``mha_attention_output``, which can be configured separately with ``granularity='name'``. If the layer is called more than once, the names of the second call end in ``_0``, those of the third in ``_1``, and so on. The accumulators of the ``EinsumDense`` and ``Einsum`` layers among them truncate every product, so at the default precision the error grows with ``key_dim``, the number of heads, the model width and the sequence length. Errors of about 0.01 on average and up to 0.1 in single values, for inputs of about unit size, only hold for small layers (``key_dim`` of 3 or 4 and up to 12 steps). A wider ``mha_score`` or a larger softmax table does not reduce this error. Use a wider default precision (e.g. ``fixed<24,8>``), or wider accumulators for ``mha_query``, ``mha_key``, ``mha_value``, ``mha_attention`` and ``mha_attention_output``. Long sequences may also need a larger ``TableSize`` for ``mha_softmax``. Larger inputs can overflow the scores, which is avoided with more integer bits in both the result and the accumulator precision of ``mha_score``. The layers after the attention may then need wider types as well.

Keras ``Operators`` that are not layers are generally not supported in ``hls4ml``. This includes operators such as ``Add``, ``Subtract``, ``Multiply``, and ``Divide``. Please use the corresponding Keras layers instead.

Arbitrary ``Lambda`` layers are not supported in ``hls4ml``, and are not planned to be, due to the difficulty of parsing generic lambda expressions. For custom operations required, please refer to the :ref:`Extension API` documentation to add custom layers to the conversion process.

The ``data_format='channels_first'`` parameter of Keras layers is supported for a limited subset of layers and it is not extensively tested. All HLS implementations in ``hls4ml`` are based on ``channels_last`` data format convention and need to be converted to that format before the HLS code can be emitted. We encourage users of ``channels_first`` to report their experiences to developers on GitHub.


* `QKeras <https://github.com/fastmachinelearning/qkeras>`_
    The equivalent QKeras API and its quantizers are also supported by ``hls4ml``. QKeras is not compatible with Keras v3.
* `HGQ <https://github.com/calad0i/HGQ>`_
    The equivalent HGQ API is also supported. Still maintained but deprecated in favor of `HGQ2 <../advanced/hgq.html>`_.
* `HGQ2 <https://github.com/calad0i/HGQ2>`_
    The equivalent HGQ2 API is also supported, plus some additional advanced operators.
