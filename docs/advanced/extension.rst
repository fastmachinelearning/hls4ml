========================
Extension API
========================

``hls4ml`` natively supports a large number of neural network layers.
But what if a desired layer is not supported?
If it is standard enough and its implementation would benefit the community as a whole, we would welcome a contribution to add it to the standard set of supported layers.
However, if it is a somewhat niche custom layer, there is another approach we can take to extend hls4ml through the *extension API*. This feature is supported for both Keras and PyTorch layers.

Complete end-to-end examples are available for both `keras <https://github.com/fastmachinelearning/hls4ml/blob/main/test/pytest/test_extensions.py>`_ and `pytorch <https://github.com/fastmachinelearning/hls4ml/blob/main/test/pytest/test_extensions_pytorch.py>`_, which are part of our testing suite. The description here uses the keras example.
To implement a custom layer in ``hls4ml`` with the extension API, the required components are:

* Your custom layer class
* Equivalent hls4ml custom layer class
* Parser for the converter
* HLS implementation
* Layer config template
* Function config template
* Registration of layer, source code, and templates

Complete example
================

For concreteness, let's say our custom layer ``KReverse`` is implemented in Keras and reverses the order of the last dimension of the input.

.. code-block:: Python

    # Keras implementation of a custom layer
    class KReverse(keras.layers.Layer):
        '''Keras implementation of a hypothetical custom layer'''

        def __init__(self):
            super().__init__()

        def call(self, inputs):
            return inputs[..., ::-1]

        def get_config(self):
            return super().get_config()

Make sure you define a ``get_config()`` method for your custom layer as this is needed for correct parsing.
We can define the equivalent layer in hls4ml ``HReverse``, which inherits from ``hls4ml.model.layers.Layer``.

.. code-block:: Python

    # hls4ml layer implementation
    class HReverse(hls4ml.model.layers.Layer):
        '''hls4ml implementation of a hypothetical custom layer'''

        def initialize(self):
            inp = self.get_input_variable()
            shape = inp.shape
            dims = inp.dim_names
            self.add_output_variable(shape, dims)

For PyTorch models, the hls4ml layer class can also declare how it uses the order of the tensor axes with a class
attribute ``layout`` (``'channels_last'``, ``'source'`` or ``'elementwise'``); see the PyTorch frontend page. ``HReverse``
reverses the last axis, so its PyTorch version sets ``layout = 'source'``.

A parser for the Keras to HLS converter is also required.
This parser reads the attributes of the Keras layer instance and populates a dictionary of attributes for the hls4ml layer.
It also returns a list of output shapes (one shape for each output).
In this case, there is a single output with the same shape as the input.
The parser can read the layer's configuration dictionary, or be a subclass of ``KerasV3LayerHandler`` that reads the
layer object itself.

.. tabs::
    .. tab:: Configuration dictionary

        .. code-block:: Python

            # Parser for converter
            def parse_reverse_layer(keras_layer, input_names, input_shapes, data_reader):
                layer = {}
                layer['class_name'] = 'KReverse'
                layer['name'] = keras_layer['config']['name']
                layer['n_in'] = input_shapes[0][1]

                if input_names is not None:
                    layer['inputs'] = input_names

                return layer, [shape for shape in input_shapes[0]]

    .. tab:: KerasV3LayerHandler

        .. code-block:: Python

            from hls4ml.converters.keras_v3._base import register, KerasV3LayerHandler

            # Handlers are registered by metaclass
            class KReverseHandler(KerasV3LayerHandler):
                '''Keras v3 layer handler for KReverse'''

                handles = ('KReverse',)
                def handle(
                    self,
                    layer: 'keras.Layer',
                    in_tensors: Sequence['KerasTensor'],
                    out_tensors: Sequence['KerasTensor'],
                ) -> dict[str, Any] | tuple[dict[str, Any], ...]:
                    # Only layer-specific parameters are needed.
                    # Common parameters are automatically added in the base class.
                    assert len(in_tensors[0].shape) == 2, 'KReverse is only supported for 2D tensors'
                    return {'n_in': in_tensors[0].shape[-1]}

Next, we need the actual HLS implementation of the function, which can be written in a header file ``nnet_reverse.h``.

.. code-block:: C++

    #ifndef NNET_REVERSE_H_
    #define NNET_REVERSE_H_

    #include "nnet_common.h"

    namespace nnet {

    struct reverse_config {
        static const unsigned n_in = 10;
    };

    template<class data_T, typename CONFIG_T>
    void reverse(
        data_T input[CONFIG_T::n_in],
        data_T reversed[CONFIG_T::n_in]
    ) {
        for (int i = 0; i < CONFIG_T::n_in; i++) {
            reversed[CONFIG_T::n_in - 1 - i] = input[i];
        }
    }

    }

    #endif

Now, we can define the layer config and function call templates.
These two templates determine how to populate the config template based on the layer attributes and the function call signature for the layer in HLS, respectively.

.. code-block:: Python

    rev_config_template = """struct config{index} : nnet::reverse_config {{
        static const unsigned n_in = {n_in};
    }};\n"""

    rev_function_template = 'nnet::reverse<{input_t}, {config}>({input}, {output});'
    rev_include_list = ['nnet_utils/nnet_reverse.h']


    class HReverseConfigTemplate(hls4ml.backends.template.LayerConfigTemplate):
        def __init__(self):
            super().__init__(HReverse)
            self.template = rev_config_template

        def format(self, node):
            params = self._default_config_params(node)
            return self.template.format(**params)


    class HReverseFunctionTemplate(hls4ml.backends.template.FunctionCallTemplate):
        def __init__(self):
            super().__init__(HReverse, include_header=rev_include_list)
            self.template = rev_function_template

        def format(self, node):
            params = self._default_function_params(node)
            return self.template.format(**params)

Now, we need to tell hls4ml about the existence of this new layer by registering it.
We also need to register the parser (a.k.a. the layer handler), and with the particular backend, the layer as a
supported feature together with its template passes, and the HLS implementation source code.
In this case, the HLS code is valid for the Vitis backend.

.. code-block:: Python

    # Register the converter for custom Keras layer
    hls4ml.converters.register_keras_v2_layer_handler('KReverse', parse_reverse_layer)
    # A subclass of KerasV3LayerHandler is registered when it is defined instead

    # Register the hls4ml's IR layer
    hls4ml.model.layers.register_layer('KReverse', HReverse)

    backend = hls4ml.backends.get_backend('Vitis')

    # Declare the layer as supported by the backend and register its template passes
    backend.register_feature(HReverse, templates=[HReverseConfigTemplate, HReverseFunctionTemplate])

    # Register HLS implementation
    backend.register_source('/path/to/your/nnet_reverse.h')

A backend refuses to convert a model with a layer it has no entry for, so ``register_feature`` is needed even for a
layer without templates. If the backend supports only some cases of the layer, list the cases it does not support as
``limitations``. Each one has a name, a ``description`` of the case, and the conditions under ``when`` that must all
hold for it to apply. The format is the one of the files that list the features of each backend, see
:doc:`Supported Features <../backend/supported_features>`. For example, to refuse the layer in ``io_stream``:

.. code-block:: Python

    backend.register_feature(
        HReverse,
        templates=[HReverseConfigTemplate, HReverseFunctionTemplate],
        limitations={
            'io_stream': {
                'description': 'streaming input and output (io_stream)',
                'when': {'io_type': {'in': ['io_stream']}},
            },
        },
    )

``register_feature`` can also be called for a layer the backend already supports, for example to register the
templates of another implementation of the layer. The limitations it is given are then added to those the layer has.

VivadoAccelerator, Coyote and VitisUnified write their code with the templates of the backend they build on, Vivado or
Vitis, so register the templates there. Each of them checks models against its own features and copies the sources
registered with it, so also call ``register_feature`` and ``register_source`` on it. Templates registered with one of
these backends are not used.

``register_template``, which registers only a template, is deprecated. It still works, and marks the layers of the
template as fully supported.

Finally, we can actually test the ``hls4ml`` custom layer compared to the Keras one.

.. code-block:: Python

    # Test if it works
    kmodel = keras.models.Sequential(
        [
            keras.layers.Input(shape=(8,)),
            KReverse(),
            keras.layers.ReLU(),
        ]
    )

    x = np.random.randint(-5, 5, (1, 8), dtype='int32')
    kres = kmodel(x)[0]

    hmodel = hls4ml.converters.convert_from_keras_model(
        kmodel,
        output_dir='hls4mlprj_extensions_Vitis',
        backend='Vitis',
        io_type='io_parallel',
        hls_config={'Model': {'Precision': 'ap_int<6>', 'ReuseFactor': 1}},
    )

    hmodel.compile()
    hres = hmodel.predict(x.astype('float32'))

    np.testing.assert_array_equal(kres, hres)
