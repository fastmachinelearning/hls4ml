import copy
import ctypes
import subprocess
from collections.abc import Sequence
from pathlib import Path
from warnings import warn

import numpy as np
import numpy.ctypeslib as npc

from hls4ml.backends import FPGABackend
from hls4ml.backends.altera.passes.external_parameters import get_external_parameters
from hls4ml.model.attributes import ConfigurableAttribute, TypeAttribute
from hls4ml.model.flow import register_flow
from hls4ml.model.layers import (
    GRU,
    LSTM,
    Activation,
    BatchNormalization,
    Conv1D,
    Conv2D,
    Dense,
    Einsum,
    EinsumDense,
    Embedding,
    Layer,
    SimpleRNN,
    Softmax,
)
from hls4ml.model.optimizer import get_backend_passes, layer_optimizer
from hls4ml.model.optimizer.passes.qkeras import exponent_width
from hls4ml.model.types import ExponentWeightVariable, FixedPrecisionType, IntegerPrecisionType, NamedType
from hls4ml.report import parse_altera_report
from hls4ml.utils import attribute_descriptions as descriptions
from hls4ml.utils.einsum_utils import parse_einsum

# from hls4ml.report import parse_altera_report


class AlteraBackend(FPGABackend):
    def __init__(self):
        super().__init__('Altera')
        self._register_layer_attributes()
        self._register_flows()

    def _register_layer_attributes(self):
        # Add RNN-specific table_size and table attributes
        rnn_layers = [
            SimpleRNN,
            LSTM,
            GRU,
        ]

        for layer in rnn_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(ConfigurableAttribute('table_size', default=1024, description=descriptions.table_size))
            attrs.append(TypeAttribute('table', default=FixedPrecisionType(18, 8), description=descriptions.table_type))
            self.attribute_map[layer] = attrs

        # Add ParallelizationFactor to Conv1D/2D
        pf_layers = [
            Conv1D,
            Conv2D,
        ]

        for layer in pf_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(ConfigurableAttribute('parallelization_factor', default=1, description=descriptions.conv_pf))
            self.attribute_map[layer] = attrs

        for layer in [Dense, Conv1D, Conv2D, GRU, BatchNormalization]:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(
                ConfigurableAttribute(
                    'external_parameters', value_type=Sequence, default=(), description=descriptions.external_parameters
                )
            )
            self.attribute_map[layer] = attrs

    def _register_flows(self):
        initializers = self._get_layer_initializers()
        init_flow = register_flow('init_layers', initializers, requires=['optimize'], backend=self.name)

        streaming_passes = ['altera:clone_output']
        streaming_flow = register_flow('streaming', streaming_passes, requires=[init_flow], backend=self.name)

        altera_types = [
            'altera:transform_types',
            'altera:register_bram_weights',
            'altera:apply_resource_strategy',
            'altera:register_external_parameters',  # after the resource strategy, which can pad the parameters
            'altera:apply_winograd_kernel_transformation',
        ]
        altera_types_flow = register_flow('specific_types', altera_types, requires=[init_flow], backend=self.name)

        quantization_passes = [
            'altera:merge_batch_norm_quantized_tanh',
            'altera:quantize_dense_output',
            'fuse_consecutive_batch_normalization',
            'altera:xnor_pooling',
            'insert_zero_padding_before_binary_conv',
            'binary_zero_padding',
            'update_quantized_tanh_thresholds',
            'validate_binary_input',
            'narrow_po2_exponents',
        ]
        quantization_flow = register_flow('quantization', quantization_passes, requires=[init_flow], backend=self.name)

        optimization_passes = [
            'altera:remove_final_reshape',
            'altera:optimize_pointwise_conv',
            'altera:inplace_parallel_reshape',
            'altera:skip_softmax',
            'altera:fix_softmax_table_size',
            'infer_precision_types',
            'altera:process_fixed_point_quantizer_layer',
            'altera:validate_ac_types',
            'altera:validate_hgq_softmax_types',
        ]
        optimization_flow = register_flow('optimize', optimization_passes, requires=[init_flow], backend=self.name)

        templates = self._get_layer_templates()
        template_flow = register_flow('apply_templates', self._get_layer_templates, requires=[init_flow], backend=self.name)

        writer_passes = ['make_stamp', 'altera:write_hls']

        self._writer_flow = register_flow('write', writer_passes, requires=['altera:ip'], backend=self.name)

        all_passes = get_backend_passes(self.name)

        extras = [
            # Ideally this should be empty
            opt_pass
            for opt_pass in all_passes
            if opt_pass
            not in initializers
            + streaming_passes
            + altera_types
            + quantization_passes
            + templates
            + optimization_passes
            + writer_passes
            + ['altera:inplace_stream_flatten', 'altera:reshape_stream']  # not needed
        ]

        if len(extras) > 0:
            for opt in extras:
                warn(f'WARNING: Optimizer "{opt}" is not part of any flow and will not be executed.')

        ip_flow_requirements = [
            'optimize',
            init_flow,
            streaming_flow,
            quantization_flow,
            optimization_flow,
            altera_types_flow,
            template_flow,
        ]
        ip_flow_requirements = list(filter(None, ip_flow_requirements))

        self._default_flow = register_flow('ip', None, requires=ip_flow_requirements, backend=self.name)

    def get_default_flow(self):
        return self._default_flow

    def get_writer_flow(self):
        return self._writer_flow

    def create_initial_config(
        self,
        part='Agilex7',
        clock_period=5,
        hyperopt_handshake=False,
        io_type='io_parallel',
        namespace=None,
        write_tar=False,
        parameter_banks=1,
        **_,
    ):
        """Create initial configuration of the Altera backend.

        Args:
            part (str, optional): The FPGA part to be used. Defaults to 'Agilex7'.
            clock_period (int, optional): The clock period in ns. Defaults to 5.
            hyperopt_handshake (bool, optional): Should hyper-optimized handshaking be used? Defaults to False
            io_type (str, optional): Type of implementation used. One of
                'io_parallel' or 'io_stream'. Defaults to 'io_parallel'.
            namespace (str, optional): Namespace for the kernel and pipe declarations. If None, the project name is
                used, with the stamp appended if the project name is the default 'myproject'. Defaults to None.
            write_tar (bool, optional): If True, compresses the output directory into a .tar.gz file. Defaults to False.
            parameter_banks (int, optional): Number of banks of on-chip memory for external parameters. Each bank
                holds a full set of them, so the model can switch between stored sets at once by selecting a bank.
                Loading a bank is a separate kernel call, handled in order with the inference calls. Defaults to 1.

        Returns:
            dict: initial configuration.
        """

        config = {}

        config['Part'] = part if part is not None else 'Agilex7'
        config['ClockPeriod'] = clock_period
        config['HyperoptHandshake'] = hyperopt_handshake
        config['IOType'] = io_type
        if parameter_banks != 1:
            config['ParameterBanks'] = parameter_banks
        config['HLSConfig'] = {}
        config['WriterConfig'] = {
            'Namespace': namespace,
            'WriteTar': write_tar,
        }

        return config

    def compile(self, model):
        """Compile the generated project that can be linked into Python runtime.

        Args:
            model (ModelGraph): Model to compile.

        Raises:
            Exception: If the project failed to compile

        Returns:
            Path: Returns the name of the compiled library.
        """
        outdir = Path(Path.cwd(), model.config.get_output_dir())
        self.build(model, build_type='lib', run=False)

        return outdir / f'build/lib{model.config.get_project_name()}-{model.config.get_config_value("Stamp")}.so'

    def load_parameters(self, model, source, bank=0):
        """Load new values of the external parameters of a compiled model into one of its banks.

        The values are taken from ``source``, a model with the same architecture converted with the same
        configuration, so that they have gone through the same transformations as the original parameters.

        Args:
            model (ModelGraph): The compiled model whose parameters are loaded.
            source (ModelGraph): The model holding the new values.
            bank (int, optional): The bank to load. Defaults to 0.
        """
        external = get_external_parameters(model)
        if len(external) == 0:
            raise Exception('The model has no external parameters')
        self._check_bank(model, bank)

        source_weights = {w.name: w for w in source.get_weight_variables()}
        values = []
        for w in external:
            if w.name not in source_weights or source_weights[w.name].data.size != w.data_length:
                raise Exception(f'The source model has no parameter {w.name} with {w.data_length} values')
            source_w = source_weights[w.name]
            if isinstance(source_w, ExponentWeightVariable):
                # Powers of two, which the headers write as sign and exponent
                if (exponent_width(source_w.data) or 0) > w.type.precision.width:
                    raise Exception(f'The exponents of {w.name} in the source model do not fit in {w.type.precision}')
                values.append(source_w.data.flatten())
            else:
                # The values as formatted for the weight headers, so that loading gives the parameters of a conversion
                values.append(np.fromiter(source_w, dtype=np.float64))
        values = np.ascontiguousarray(np.concatenate(values), dtype=np.float64)

        if model._top_function_lib is None:
            model.compile()
        load_func = getattr(model._top_function_lib, model.config.get_project_name() + '_load_parameters')
        load_func.argtypes = [ctypes.c_int, npc.ndpointer(ctypes.c_double, flags='C_CONTIGUOUS')]
        load_func.restype = None
        load_func(bank, values)

    def select_bank(self, model, bank):
        """Select the bank of external parameters used by ``model.predict`` for a compiled model.

        Args:
            model (ModelGraph): The compiled model.
            bank (int): The bank to use.
        """
        self._check_bank(model, bank)
        if model.config.get_config_value('ParameterBanks', 1) == 1:
            return

        if model._top_function_lib is None:
            model.compile()
        select_func = getattr(model._top_function_lib, model.config.get_project_name() + '_select_bank')
        select_func.argtypes = [ctypes.c_int]
        select_func.restype = None
        select_func(bank)

    @staticmethod
    def _check_bank(model, bank):
        banks = model.config.get_config_value('ParameterBanks', 1)
        if not 0 <= bank < banks:
            raise Exception(f'Bank {bank} is out of range, the model has {banks}')

    def build(self, model, build_type='fpga_emu', run=False):
        """
        Builds the project using the Altera DPC++ compiler toolchain.

        Args:
            model (ModelGraph): The model to build
            build_type, optional: What to build (e.g. fpga_emu, fpga_sim, fpga, report)
            run, optional: Whether to run the testbench
        Errors raise exceptions
        """

        # Check software needed is present
        outdir = Path(Path.cwd(), model.config.get_output_dir())
        builddir = outdir / 'build'
        builddir.mkdir(exist_ok=True)
        try:
            subprocess.run('which ahls', shell=True, cwd=builddir, check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError('Could not find ahls. Please configure the Altera HLS IP Gen toolchain appropriately') from e
        subprocess.run('cmake ..', shell=True, cwd=builddir, check=True)
        subprocess.run(f'make {build_type}', shell=True, cwd=builddir, check=True)

        if run:
            if build_type not in ('fpga_emu', 'fpga_sim', 'fpga'):
                raise ValueError('Running is only supported for fpga_emu, fpga_sim, or fpga builds')
            executable = builddir / f'{model.config.get_project_name()}.{build_type}'
            subprocess.run(f'{str(executable)}', shell=True, cwd=builddir, check=True)

        return parse_altera_report(model.config.get_output_dir())

    @layer_optimizer(Layer)
    def init_base_layer(self, layer):
        reuse_factor = layer.model.config.get_reuse_factor(layer)
        layer.set_attr('reuse_factor', reuse_factor)

        target_cycles = layer.model.config.get_target_cycles(layer)
        layer.set_attr('target_cycles', target_cycles)

    @layer_optimizer(Dense)
    def init_dense(self, layer):
        index_t = IntegerPrecisionType(width=1, signed=False)

        layer.set_attr('rfpad', 0)
        layer.set_attr('bfpad', 0)

        if layer.model.config.get_compression(layer):
            layer.set_attr('strategy', 'compressed')
        else:
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
            layer.set_attr('strategy', 'resource')

        if layer.model.config.is_resource_strategy(layer):
            if layer.model.config.get_compression(layer):
                index_t = layer.get_weights('weight').type.index_precision

        layer.set_attr('index_t', NamedType(f'layer{layer.index}_index', index_t))

    @layer_optimizer(Activation)
    def init_activation(self, layer):
        if layer.get_attr('activation') == 'tanh':
            layer.set_attr('activation', 'dense_tanh')
        if layer.get_attr('recurrent_activation') == 'tanh':
            layer.set_attr('recurrent_activation', 'dense_tanh')

    @layer_optimizer(Softmax)
    def init_softmax(self, layer):
        if layer.model.config.get_config_value('IOType') == 'io_parallel':
            assert len(layer.get_input_variable().shape) == 1, (
                'Softmax with io_parallel strategy cannot be used on multidimensional tensors.'
            )
        self.validate_softmax_axis(layer)

    @layer_optimizer(Embedding)
    def init_embed(self, layer):
        if layer.attributes['n_in'] is None:
            raise Exception('Input length of Embedding layer must be specified.')

    @layer_optimizer(GRU)
    def init_gru(self, layer):
        self._warn_removed_reuse_factors(layer, ['recurrent_reuse_factor'])
        reuse_factor = layer.model.config.get_reuse_factor(layer)
        layer.set_attr('recurrent_reuse_factor', reuse_factor)

        # Dense multiplication properties
        layer.set_attr('rfpad', 0)
        layer.set_attr('bfpad', 0)

        index_t = IntegerPrecisionType(width=1, signed=False)
        layer.set_attr('index_t', index_t)

        if 'table_t' not in layer.attributes:
            layer.set_attr(
                'table_t', NamedType(name=layer.name + '_table_t', precision=FixedPrecisionType(width=18, integer=8))
            )
        if 'table_size' not in layer.attributes:
            layer.set_attr('table_size', 1024)
        if True:  # layer.model.config.is_resource_strategy(layer): ... Altera only supports Dense resource multiplication
            n_in, n_out, n_in_recr, n_out_recr = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
            self.set_closest_reuse_factor(layer, n_in_recr, n_out_recr, attribute='recurrent_reuse_factor')
            layer.set_attr('strategy', 'resource')

        layer.set_attr('index_t', index_t)

    @layer_optimizer(Conv1D)
    def init_conv1d(self, layer):
        # This can happen if we assign weights of Dense layer to 1x1 Conv1D
        if len(layer.weights['weight'].data.shape) == 2:
            layer.weights['weight'].data = np.expand_dims(layer.weights['weight'].data, axis=(0, 1))

        # Dense matrix multiply properties
        layer.set_attr('rfpad', 0)
        layer.set_attr('bfpad', 0)

        # Reuse and parallelization factors
        layer.set_attr('strategy', 'resource')
        n_in, n_out = self.get_layer_mult_size(layer)
        self.set_target_reuse_factor(layer)
        self.set_closest_reuse_factor(layer, n_in, n_out)
        layer.set_attr('parallelization', layer.model.config.get_layer_config_value(layer, 'ParallelizationFactor', 1))

        # impl_filt_width determines the filter size post-Winograd transformation
        layer.set_attr('impl_filt_width', layer.get_attr('filt_width'))

        # Implementation:
        # - combination - at compile-time, the decision between Winograd and im2col is made
        # - im2col - specifically use im2col
        # - Winograd - use Winograd, if possible
        layer.set_attr('implementation', layer.model.config.get_layer_config_value(layer, 'Implementation', 'im2col'))

        layer.set_attr(
            'n_partitions', 1
        )  # TODO Not used yet as there is no codegen implementation of CNNs for Altera backend

    @layer_optimizer(Conv2D)
    def init_conv2d(self, layer):
        # This can happen if we assign weights of Dense layer to 1x1 Conv2D
        if len(layer.weights['weight'].data.shape) == 2:
            layer.weights['weight'].data = np.expand_dims(layer.weights['weight'].data, axis=(0, 1))

        # Dense matrix multiply properties
        layer.set_attr('rfpad', 0)
        layer.set_attr('bfpad', 0)

        # Reuse and parallelization factors
        layer.set_attr('strategy', 'resource')
        n_in, n_out = self.get_layer_mult_size(layer)
        self.set_target_reuse_factor(layer)
        self.set_closest_reuse_factor(layer, n_in, n_out)
        layer.set_attr('parallelization', layer.model.config.get_layer_config_value(layer, 'ParallelizationFactor', 1))

        # impl_filt_width & impl_filt_height determine the filter size post-Winograd transformation
        layer.set_attr('impl_filt_height', layer.get_attr('filt_height'))
        layer.set_attr('impl_filt_width', layer.get_attr('filt_width'))

        # Implementation:
        # - combination - at compile-time, the decision between Winograd and im2col is made
        # - im2col - specifically use im2col
        # - Winograd - use Winograd, if possible
        layer.set_attr('implementation', layer.model.config.get_layer_config_value(layer, 'Implementation', 'im2col'))

        layer.set_attr(
            'n_partitions', 1
        )  # TODO Not used yet as there is no codegen implementation of CNNs for Altera backend

    @layer_optimizer(LSTM)
    def init_lstm(self, layer):
        self._warn_removed_reuse_factors(layer, ['recurrent_reuse_factor'])
        reuse_factor = layer.model.config.get_reuse_factor(layer)
        layer.set_attr('recurrent_reuse_factor', reuse_factor)

        # We don't use RF yet
        if True:  # layer.model.config.is_resource_strategy(layer): ... Altera only supports Dense resource multiplication
            n_in, n_out, n_in_recr, n_out_recr = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
            self.set_closest_reuse_factor(layer, n_in_recr, n_out_recr, attribute='recurrent_reuse_factor')
            layer.set_attr('strategy', 'resource')

        # Split weights for easier storage in on-chip memory and implementation in HLS
        weights_data = layer.weights['weight'].data
        rec_weights_data = layer.weights['recurrent_weight'].data
        bias_data = layer.weights['bias'].data

        weight_types = ['i', 'f', 'c', 'o']
        for i in range(0, 4):
            layer.add_weights_variable(
                name=f'weight_{weight_types[i]}',
                var_name=f'kernel_{weight_types[i]}_{{index}}',
                precision=copy.deepcopy(layer.types['weight_t'].precision),
                data=weights_data[
                    0 : layer.get_attr('n_in'), i * layer.get_attr('n_out') : (i + 1) * layer.get_attr('n_out')
                ],
                quantizer=layer.get_attr('weight_quantizer'),
                compression=None,
            )
            layer.add_weights_variable(
                name=f'recurrent_weight_{weight_types[i]}',
                var_name=f'recurrent_kernel_{weight_types[i]}_{{index}}',
                precision=copy.deepcopy(layer.types['recurrent_weight_t'].precision),
                data=rec_weights_data[
                    0 : layer.get_attr('n_out'), i * layer.get_attr('n_out') : (i + 1) * layer.get_attr('n_out')
                ],
                quantizer=layer.get_attr('weight_quantizer'),
                compression=None,
            )
            layer.add_weights_variable(
                name=f'bias_{weight_types[i]}',
                var_name=f'bias_{weight_types[i]}_{{index}}',
                precision=copy.deepcopy(layer.types['bias_t'].precision),
                data=bias_data[i * layer.get_attr('n_out') : (i + 1) * (layer.get_attr('n_out'))],
                quantizer=layer.get_attr('weight_quantizer'),
                compression=None,
            )

    @layer_optimizer(SimpleRNN)
    def init_simple_rnn(self, layer):
        self._warn_removed_reuse_factors(layer, ['recurrent_reuse_factor'])
        reuse_factor = layer.model.config.get_reuse_factor(layer)
        layer.set_attr('recurrent_reuse_factor', reuse_factor)

        # TODO - Consider setting and using RF

    @layer_optimizer(EinsumDense)
    def init_einsum_dense(self, layer: EinsumDense) -> None:
        kernel: np.ndarray = layer.attributes['weight_data']
        bias: np.ndarray | None = layer.attributes['bias_data']
        equation = layer.attributes['equation']
        inp_shape = layer.attributes['inp_shape']
        out_shape = layer.attributes['out_shape']

        kernel_shape = kernel.shape
        recipe = parse_einsum(equation, inp_shape, kernel_shape)
        assert not any(recipe['direct_sum_axis']), (
            'Do not put direct sum indices (e.g., only appears in one of the operands) in the equation.'
            'Use explicit addition operator before instead.'
        )
        inp_tpose_idxs, ker_tpose_idxs = recipe['in_transpose_idxs']
        out_tpose_idxs = recipe['out_transpose_idxs']

        # Pre-transpose kernel (and bias) to save a transpose in cpp. Shouldn't matter for latency strategy though.
        # hls4ml dense acts like i,ij->j
        # parser assumes ij,j->i, so we need to transpose the kernel to match
        kernel = kernel.transpose(ker_tpose_idxs)
        kernel = kernel.reshape(recipe['I'], recipe['L1'], recipe['C']).transpose(0, 2, 1)

        def to_original_kernel(tkernel: np.ndarray) -> np.ndarray:
            _kernel = tkernel.transpose(0, 2, 1)
            _kernel = _kernel.reshape(tuple(kernel_shape[i] for i in ker_tpose_idxs))
            return _kernel.transpose(np.argsort(ker_tpose_idxs))

        # TODO: for weight in bram mode (resource), broadcasting bias here shall be avoided.
        if bias is not None:
            bias = np.broadcast_to(bias, out_shape).transpose(np.argsort(out_tpose_idxs))
        else:
            # The automatically created bias is just the last dimension of the output shape
            # Which is too small in general for einsum dense.
            # The transpose is just to match the shape in case of have real bias, no real effect.
            bias = np.zeros(out_shape).transpose(np.argsort(out_tpose_idxs))

        layer.attributes['weight_data'] = kernel
        layer.attributes['to_original_kernel'] = to_original_kernel
        layer.attributes['bias_data'] = bias
        layer.attributes['inp_tpose_idxs'] = inp_tpose_idxs
        layer.attributes['out_tpose_idxs'] = out_tpose_idxs
        layer.attributes['out_interpert_shape'] = recipe['out_interpert_shape']
        layer.attributes['n_free_data'] = recipe['L0']
        layer.attributes['n_free_kernel'] = recipe['L1']
        layer.attributes['n_inplace'] = recipe['I']
        layer.attributes['n_contract'] = recipe['C']
        pf = layer.attributes.get('parallelization_factor', recipe['L0'])
        layer.attributes['parallelization_factor'] = pf

        layer.add_weights(compression=layer.model.config.get_compression(layer))
        layer.add_bias()

        strategy: str | None = layer.model.config.get_strategy(layer)
        if not strategy:
            layer.set_attr('strategy', 'latency')
            return
        if strategy in ('latency', 'resource', 'distributed_arithmetic'):
            layer.set_attr('strategy', strategy)
            return
        warn(f'Invalid strategy "{strategy}" for EinsumDense layer "{layer.name}". Using "latency" strategy instead.')
        layer.set_attr('strategy', 'latency')

    @layer_optimizer(Einsum)
    def init_einsum(self, layer: Einsum) -> None:
        equation = layer.attributes['equation']
        inp0_shape = layer.attributes['inp0_shape']
        inp1_shape = layer.attributes['inp1_shape']

        recipe = parse_einsum(equation, inp0_shape, inp1_shape)
        assert not any(recipe['direct_sum_axis']), (
            'Do not put direct sum indices (e.g., only appears in one of the operands) in the equation.'
            'Use explicit addition operator before instead.'
        )
        inp0_tpose_idxs, inp1_tpose_idxs = recipe['in_transpose_idxs']
        out_tpose_idxs = recipe['out_transpose_idxs']

        layer.attributes.update(recipe)
        layer.attributes['n_free0'] = recipe['L0']
        layer.attributes['n_free1'] = recipe['L1']
        layer.attributes['n_inplace'] = recipe['I']
        layer.attributes['n_contract'] = recipe['C']
        layer.attributes['out_interpert_shape'] = recipe['out_interpert_shape']

        layer.attributes['inp0_tpose_idxs'] = inp0_tpose_idxs
        layer.attributes['inp1_tpose_idxs'] = inp1_tpose_idxs
        layer.attributes['out_tpose_idxs'] = out_tpose_idxs

        pf = layer.attributes.get('parallelization_factor', recipe['L0'])
        layer.attributes['parallelization_factor'] = pf

        strategy: str | None = layer.model.config.get_strategy(layer)
        if not strategy:
            layer.set_attr('strategy', 'latency')
            return
        if strategy.lower() == 'resource':
            layer.set_attr('strategy', 'resource')
            return
        if strategy.lower() in ('latency', 'distributed_arithmetic'):
            layer.set_attr('strategy', 'latency')
            return
        warn(f'Invalid strategy "{strategy}" for Einsum layer "{layer.name}". Using "latency" strategy instead.')
        layer.set_attr('strategy', 'latency')
