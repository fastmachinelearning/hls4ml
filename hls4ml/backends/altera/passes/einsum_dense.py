from hls4ml.backends.altera.altera_template import StreamFunctionCallTemplate, TaskSequenceTemplate
from hls4ml.backends.backend import get_backend
from hls4ml.backends.template import FunctionCallTemplate, LayerConfigTemplate
from hls4ml.model.layers import EinsumDense
from hls4ml.utils.transpose_utils import transpose_config_gen

from .reshaping_templates import transpose_config_template

# Shared Dense template

dense_config_template = """struct config{index}_dense : nnet::dense_config {{
    static constexpr unsigned n_in = {n_in};
    static constexpr unsigned n_out = {n_out};
    static constexpr unsigned io_type = nnet::{iotype};
    static constexpr unsigned n_zeros = {nzeros};
    static constexpr unsigned n_nonzeros = {nonzeros};
    static constexpr bool store_weights_in_bram = false;

    static constexpr unsigned rf_pad = 0;
    static constexpr unsigned bf_pad = 0;

    static constexpr unsigned reuse_factor = {reuse};
    static constexpr unsigned num_lanes = DIV_ROUNDUP(n_in, reuse_factor);
    static constexpr unsigned num_banks = 1 << nnet::ceil_log2(num_lanes);
    static constexpr unsigned compressed_block_factor = DIV_ROUNDUP(n_nonzeros, reuse_factor);
    static constexpr unsigned reuse_factor_rounded = reuse_factor + rf_pad;
    static constexpr unsigned block_factor = DIV_ROUNDUP(n_in*n_out, reuse_factor);
    static constexpr unsigned block_factor_rounded = block_factor + bf_pad;
    static constexpr unsigned multiplier_factor = MIN(n_in, reuse_factor);
    static constexpr unsigned multiplier_limit = DIV_ROUNDUP(n_in*n_out, multiplier_factor);
    static constexpr unsigned multiplier_scale = multiplier_limit/n_out;

    typedef {accum_t.name} accum_t;
    typedef {bias_t.name} bias_t;
    typedef {weight_t.name} weight_t;
{constant_parameters}
    template<class x_T, class y_T>
    using product = nnet::product::{product_type}<x_T, y_T>;
}};\n"""

# only the streamed kernel reads the weights from the config, io_parallel passes them as function arguments
dense_constant_parameters_template = """
    // weights are stored as (I, L1, C) which is the row-major (n_out, n_in) layout dense_resource expects
    [[intel::fpga_memory, intel::numbanks(num_banks),
    intel::bankwidth(sizeof(weight_t::value_type))]] static constexpr weight_t weights = {w};
    static constexpr bias_t biases = {b};
"""

# EinsumDense template

einsum_dense_transpose_config_header = """
struct config{index} {{
    typedef config{index}_tpose_inp tpose_inp_conf;
    typedef config{index}_tpose_out tpose_out_conf;
"""

einsum_dense_non_transpose_config_header = """
struct config{index} {{
"""

einsum_dense_config_template = """
    typedef {accum_t.name} accum_t;
    typedef {weight_t.name} weight_t;
    typedef {bias_t.name} bias_t;

    static constexpr bool opt_dense = {opt_dense};
    static constexpr unsigned n_head = {n_head};

    {kernel_config};

    // Layer Sizes
    static constexpr unsigned n_free_data = {n_free_data};
    static constexpr unsigned n_free_kernel = {n_free_kernel};
    static constexpr unsigned n_contract = {n_contract};
    static constexpr unsigned n_inplace = {n_inplace};

    // Resource reuse info
    static constexpr unsigned io_type = nnet::{iotype};
    static constexpr unsigned reuse_factor = {reuse_factor};
    static constexpr unsigned parallelization_factor = {parallelization_factor}; // Only useful when n_inplace > 1
}};
"""

einsum_dense_function_template = 'nnet::einsum_dense<{input_t}, {output_t}, {config}>({input}, {output}, {w}, {b});'
einsum_dense_da_function_template = 'nnet::einsum_dense<{input_t}, {output_t}, {config}>({input}, {output}, {b});'

einsum_dense_stream_function_template = (
    'task_sequence<nnet::einsum_dense_stream<{input_pipe}, {output_pipe}, {config}>> {name};'
)

einsum_dense_stream_function_template_async = '{name}.async();'

einsum_dense_include_list = [
    'nnet_utils/nnet_einsum_dense.h',
    'nnet_utils/nnet_einsum_dense_stream.h',
    'nnet_utils/nnet_dense.h',
]


class EinsumDenseConfigTemplate(LayerConfigTemplate):
    def __init__(self):
        super().__init__(EinsumDense)
        self.template = einsum_dense_config_template
        self.dense_template = dense_config_template

    def dense_config(self, node: EinsumDense):
        dense_params = self._default_config_params(node)

        if node.model.config.get_config_value('IOType') == 'io_stream':
            dense_params['constant_parameters'] = dense_constant_parameters_template.format(
                w=node.get_weights('weight').name, b=node.get_weights('bias').name
            )
        else:
            dense_params['constant_parameters'] = ''

        dense_params['n_in'] = node.attributes['n_contract']
        dense_params['n_out'] = node.attributes['n_free_kernel']

        if node.attributes['n_inplace'] == 1:
            dense_params['nzeros'] = node.get_weights('weight').nzeros  # type: ignore
        else:
            dense_params['nzeros'] = '-1; // Not making sense when kernels are switching'
        dense_params['nonzeros'] = node.get_weights('weight').nonzeros

        dense_params['product_type'] = get_backend('Altera').product_type(
            node.get_input_variable().type.precision,
            node.get_weights('weight').type.precision,  # type: ignore
        )

        dense_config = self.dense_template.format(**dense_params)
        return dense_config

    def format(self, node: EinsumDense):
        default_params = self._default_config_params(node)

        strategy = node.attributes['strategy']

        # EinsumDense config
        params = default_params.copy()
        params['strategy'] = strategy
        params['n_free_data'] = node.attributes['n_free_data']
        params['n_free_kernel'] = node.attributes['n_free_kernel']
        params['n_contract'] = node.attributes['n_contract']
        params['n_inplace'] = node.attributes['n_inplace']

        params['opt_dense'] = 1 if 'opt_dense' in node.attributes else 0
        params['n_head'] = 1 if 'n_head' not in node.attributes else node.attributes['n_head']

        if strategy.lower() == 'latency':
            params['kernel_config'] = f'typedef config{node.index}_dense dense_conf'
        else:
            inp_t = node.get_input_variable().type.name
            index = node.index
            conf = f'constexpr static auto da_kernel = nnet::einsum_dense{index}_da_kernel<{inp_t}, accum_t>'
            params['kernel_config'] = conf
        pf = node.attributes['parallelization_factor']
        if pf < 0:
            pf = params['n_inplace']
        params['parallelization_factor'] = pf
        params['dense_in_size'] = (
            node.attributes['n_free_data'] * node.attributes['n_contract'] * node.attributes['n_inplace']
        )
        params['dense_out_size'] = (
            node.attributes['n_free_data'] * node.attributes['n_free_data'] * node.attributes['n_inplace']
        )
        params['dense_weight_size'] = node.attributes['n_free_data']
        params['dense_bias_size'] = node.attributes['n_free_data']

        streamed = node.model.config.get_config_value('IOType') == 'io_stream'
        if streamed:
            # streamed kernel only contracts the last axis with the same kernel for every row, n_head is only
            # used when heads are gathered into one word
            n_head = node.attributes.get('n_head', 1)
            gather = 'opt_dense' in node.attributes
            n_in_word = node.get_input_variable().type.n_elem * (n_head if gather else 1)
            n_out_word = node.get_output_variable().type.n_elem * (1 if gather else n_head)
            if (n_in_word, n_out_word, params['n_inplace']) != (params['n_contract'], params['n_free_kernel'], 1):
                raise NotImplementedError(
                    f'EinsumDense layer {node.name} ({node.attributes["equation"]}): with io_stream, the Altera backend '
                    'only supports contracting the last axis of the input, with the same kernel for every row.'
                )

        # by-pass transpose config since its not used in streamed kernel
        if not streamed:
            self.template = einsum_dense_transpose_config_header + einsum_dense_config_template

            # inp/out transpose config
            inp_shape = node.attributes['inp_shape']
            out_interpert_shape = node.attributes['out_interpert_shape']
            inp_tpose_idxs = node.attributes['inp_tpose_idxs']
            out_tpose_idxs = node.attributes['out_tpose_idxs']
            tpose_inp_conf_name = f'config{node.index}_tpose_inp'
            tpose_out_conf_name = f'config{node.index}_tpose_out'

            conf = transpose_config_gen(tpose_inp_conf_name, inp_shape, inp_tpose_idxs)
            inp_tpose_conf = transpose_config_template.format(**conf)
            conf = transpose_config_gen(tpose_out_conf_name, out_interpert_shape, out_tpose_idxs)
            out_tpose_conf = transpose_config_template.format(**conf)

            einsum_conf = self.template.format(**params)

            if strategy.lower() == 'distributed_arithmetic':
                return '\n\n'.join((inp_tpose_conf, out_tpose_conf, einsum_conf))

        else:
            self.template = einsum_dense_non_transpose_config_header + einsum_dense_config_template
            einsum_conf = self.template.format(**params)

        dense_config = self.dense_config(node)

        if not streamed:
            return '\n\n'.join((inp_tpose_conf, out_tpose_conf, dense_config, einsum_conf))
        return '\n\n'.join((dense_config, einsum_conf))


class EinsumDenseFunctionTemplate(FunctionCallTemplate):
    def __init__(self):
        super().__init__(EinsumDense, include_header=einsum_dense_include_list)
        self.template = einsum_dense_function_template

    def format(self, node):
        params = self._default_function_params(node)
        params['b'] = node.get_weights('bias').name

        strategy = node.attributes['strategy']
        if strategy == 'distributed_arithmetic':
            return einsum_dense_da_function_template.format(**params)

        params['w'] = node.get_weights('weight').name
        return einsum_dense_function_template.format(**params)


class EinsumStreamTaskSequenceTemplate(TaskSequenceTemplate):
    def __init__(self):
        super().__init__(EinsumDense)
        self.template = einsum_dense_stream_function_template

    def format(self, node):
        params = self._default_function_params(node)
        params['input_pipe'] = node.get_input_variable().pipe_name
        if node.get_attr('data_format') == 'channels_first':
            raise RuntimeError('channels_first not supported on Altera HLS')
        params['data_format'] = 'cl'

        return self.template.format(**params)


class EinsumDenseStreamFunctionTemplate(StreamFunctionCallTemplate):
    def __init__(self):
        super().__init__(EinsumDense)
        self.template = einsum_dense_stream_function_template_async

    def format(self, node):
        params = self._default_function_params(node)
        params['name'] = node.name

        return self.template.format(**params)
