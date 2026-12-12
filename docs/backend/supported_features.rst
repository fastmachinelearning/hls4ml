==================
Supported Features
==================

Each backend lists the layers it can convert, and for each layer the cases it cannot, in a file named
``supported_features.yaml`` next to the code of the backend. Before the backend changes the model, ``hls4ml`` checks
every layer against this file, and stops the conversion if the backend does not support a layer or the way it is used.
The error lists every problem in the model at once:

.. code-block:: text

    NotImplementedError: The Vivado backend does not support this model:
      conv (Conv1D): Vivado.Conv1D.dilation, dilation other than 1: dilation not in [1] (got dilation=2)
      rnn (Bidirectional): Vivado.Bidirectional.io_type, io types other than io_parallel: io_type not in ['io_parallel'] (got io_type='io_stream')
      rnn (Bidirectional): Vivado.Bidirectional.merge_mode, a merge mode other than concat: merge_mode not in ['concat'] (got merge_mode='sum')

Each line names the layer, the rule that applies to it, what the rule does not support, and the values that made it
apply. A rule is named ``<backend>.<layer>.<limitation>``, or ``<backend>.model.<limitation>`` for a rule on the whole
model, such as the io type the backend requires. A layer the backend does not support at all is reported as
``<backend>.<layer>, the layer is not supported``.

Some cases are still checked by the backend while it converts the model, because they depend on the sizes of the
layers, on their precision or on how the layers are connected. For example, Softmax along an axis other than the last
one stops the conversion later, with its own error.

The files
=========

The files are in the ``hls4ml/backends`` directory of the source tree:

* Vivado: ``vivado/supported_features.yaml``
* Vitis: ``vitis/supported_features.yaml``
* Catapult: ``catapult/supported_features.yaml``
* Altera: ``altera/supported_features.yaml``
* Libero: ``libero/supported_features.yaml``
* XLS: ``xls/supported_features.yaml``
* SymbolicExpression: ``symbolic/supported_features.yaml``
* VivadoAccelerator: the Vivado file, and ``vivado_accelerator/supported_features.yaml``
* Coyote: the Vitis file, and ``coyote/supported_features.yaml``
* VitisUnified: the Vitis file, and ``vitis_unified/supported_features.yaml``

VivadoAccelerator, Coyote and VitisUnified use the file of the backend they build on. Their own file lists only the
cases they do not support on top of it.

Format
======

A file has a ``layers`` section, a ``model`` section, or both:

.. code-block:: yaml

    model:
      io_type:
        description: io types other than io_parallel
        when:
          io_type: {not_in: [io_parallel]}

    layers:
      Input:
      Dense:
      Conv2D:
        dilation:
          description: dilation other than 1
          when:
            dilation: {not_in: [1]}
        encoded_strides:
          description: the Encoded implementation with io_stream and different strides along height and width
          when:
            conv_implementation: {in: [encoded]}
            io_type: {in: [io_stream]}
            stride_height: {not_equal_to: stride_width}

* A layer is named by its class in ``hls4ml``, so a subclass, such as ``DepthwiseConv2D`` of ``Conv2D``, needs an entry
  of its own. A layer without an entry is not supported. A layer with an empty entry, such as ``Dense`` above, is
  supported in every case.
* Each limitation under a layer has a name, a ``description`` of the case that is not supported, and the conditions
  under ``when``. The limitation applies when all of its conditions hold.
* A condition compares a value with a list of values (``in``, ``not_in``), or with another attribute of the same layer
  (``equal_to``, ``not_equal_to``). Text is compared without regard to case. A condition on a value that is not set
  does not hold.
* A condition of a layer reads an attribute of the layer, except ``io_type``, ``strategy`` and ``reuse_factor``, which
  are read from the configuration, as the backend reads them. A condition of the ``model`` section reads ``io_type``,
  ``n_inputs`` (the number of inputs of the model) or ``n_outputs``.
* YAML anchors (``&name``) and aliases (``*name``) can share a limitation between layers.

The check runs after the passes that do not depend on the backend (the ``optimize`` flow) and before any pass of the
backend, so it sees the layers those passes leave. For example, a separable convolution has been split into a
depthwise and a pointwise convolution by then.

Custom layers and backends outside hls4ml
=========================================

A custom layer is added to the features of a backend with ``register_feature``, which takes the limitations of the
layer in the same format. See :ref:`Extension API`.

A backend class needs its own ``supported_features.yaml``, in the directory of the module that defines the class. A
backend does not use the file of the backend class it extends. A backend that supports the same cases as another
backend, or fewer, can instead name that backend's class in ``supported_features_from``, as VivadoAccelerator does:

.. code-block:: python

    class VivadoAcceleratorBackend(VivadoBackend):
        supported_features_from = VivadoBackend

The backend then uses the features of the named backend. If it also has its own ``supported_features.yaml``, the file
is added to them: it can add limitations to a layer or to the model, and list layers of its own, but it cannot remove
a limitation or use the name of one again. The setting is not inherited, so a class that extends such a backend needs
a file or a setting of its own.

A backend that has neither is not checked, and warns when it is created; it will not load in a future version. A
backend that defines its own flows must make its first flow require ``check_support``, as ``init_layers`` does in the
backends of hls4ml, or the file is never read. See also
:doc:`External Backend and Writer Plugins <../advanced/plugins>`.
