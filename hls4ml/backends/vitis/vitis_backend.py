import importlib.util
import itertools
import json
import os
import shutil
import subprocess
import sys
from warnings import warn

import numpy as np

from hls4ml.backends import FPGABackend
from hls4ml.backends.fpga.fpga_types import APTypeConverter, HLSTypeConverter
from hls4ml.backends.vitis.vitis_types import VitisArrayVariableConverter
from hls4ml.model.attributes import Attribute, ChoiceAttribute, ConfigurableAttribute, TypeAttribute
from hls4ml.model.flow import register_flow
from hls4ml.model.layers import (
    GRU,
    LSTM,
    Bidirectional,
    Conv1D,
    Conv1DTranspose,
    Conv2D,
    Conv2DTranspose,
    Dense,
    DepthwiseConv1D,
    DepthwiseConv2D,
    Einsum,
    EinsumDense,
    Embedding,
    GarNet,
    GarNetStack,
    Layer,
    LayerNormalization,
    Pooling1D,
    Pooling2D,
    PReLU,
    SeparableConv1D,
    SeparableConv2D,
    SimpleRNN,
    Softmax,
    TimeDistributed,
)
from hls4ml.model.optimizer import get_backend_passes, layer_optimizer
from hls4ml.model.types import FixedPrecisionType, IntegerPrecisionType, NamedType, PackedType, RoundingMode, SaturationMode
from hls4ml.report import aggregate_graph_reports, parse_vivado_report
from hls4ml.utils import attribute_descriptions as descriptions
from hls4ml.utils.einsum_utils import parse_einsum
from hls4ml.utils.simulation_utils import (
    annotate_axis_stream_widths,
    prepare_tb_inputs,
    read_testbench_log,
    write_verilog_testbench,
)


class VitisBackend(FPGABackend):
    def __init__(self, name='Vitis'):
        super().__init__(name)
        self._register_layer_attributes()
        self._register_flows()

    def _register_layer_attributes(self):
        # Add RNN-specific attributes, static implementation
        rnn_layers = [SimpleRNN, LSTM, GRU]

        for layer in rnn_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(
                ConfigurableAttribute('static', value_type=bool, default=True, description=descriptions.recurrent_static)
            )
            attrs.append(ConfigurableAttribute('table_size', default=1024, description=descriptions.table_size))
            attrs.append(TypeAttribute('table', default=FixedPrecisionType(18, 8), description=descriptions.table_type))
            self.attribute_map[layer] = attrs

        bidir_rnn_layers = [Bidirectional]
        for layer in bidir_rnn_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(
                ConfigurableAttribute('static', value_type=bool, default=True, description=descriptions.recurrent_static)
            )
            attrs.append(ConfigurableAttribute('table_size', default=1024, description=descriptions.table_size))
            attrs.append(TypeAttribute('table', default=FixedPrecisionType(18, 8), description=descriptions.table_type))
            self.attribute_map[layer] = attrs

        # Add ParallelizationFactor to Conv1D/2D
        pf_layers = [
            Conv1D,
            Conv2D,
            Conv1DTranspose,
            Conv2DTranspose,
        ]

        for layer in pf_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(ConfigurableAttribute('parallelization_factor', default=1, description=descriptions.conv_pf))
            self.attribute_map[layer] = attrs

        # Add the values computed by the backend to Conv1D/2DTranspose
        for layer in [Conv1DTranspose, Conv2DTranspose]:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(
                Attribute('slot_groups', value_type=tuple, default=(), description=descriptions.conv_transpose_slot_groups)
            )
            attrs.append(
                Attribute('slot_shifts', value_type=tuple, default=(), description=descriptions.conv_transpose_slot_shifts)
            )
            attrs.append(Attribute('n_buf', default=0, description=descriptions.conv_transpose_n_buf))
            for axis in ['height', 'width'] if layer is Conv2DTranspose else ['width']:
                attrs.append(
                    Attribute(f'first_block_{axis}', default=0, description=descriptions.conv_transpose_first_block)
                )
                attrs.append(Attribute(f'n_blocks_{axis}', default=0, description=descriptions.conv_transpose_n_blocks))
            self.attribute_map[layer] = attrs

        # Add ConvImplementation to Convolution+Pooling layers
        cnn_layers = [Conv1D, Conv2D, SeparableConv1D, SeparableConv2D, DepthwiseConv2D, Pooling1D, Pooling2D]
        for layer in cnn_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(
                ChoiceAttribute(
                    'conv_implementation',
                    choices=['LineBuffer', 'Encoded'],
                    default='LineBuffer',
                    description=descriptions.conv_implementation,
                )
            )
            self.attribute_map[layer] = attrs

        # Add LayerNorm attributes
        ln_layers = [LayerNormalization]
        for layer in ln_layers:
            attrs = self.attribute_map.get(layer, [])
            attrs.append(ConfigurableAttribute('table_range_power2', default=0, description=descriptions.table_range_power2))
            attrs.append(ConfigurableAttribute('table_size', default=4096, description=descriptions.table_size))
            attrs.append(
                TypeAttribute(
                    'table',
                    default=FixedPrecisionType(
                        8, 5, signed=False, rounding_mode=RoundingMode.RND_CONV, saturation_mode=SaturationMode.SAT
                    ),
                    description=descriptions.table_type,
                )
            )
            attrs.append(
                TypeAttribute(
                    'accum',
                    default=FixedPrecisionType(
                        14, 4, signed=True, rounding_mode=RoundingMode.RND_CONV, saturation_mode=SaturationMode.SAT
                    ),
                    description=descriptions.accum_type,
                )
            )
            self.attribute_map[layer] = attrs

        # Add TimeStepLoopParallelism to TimeDistributed
        attrs = self.attribute_map.get(TimeDistributed, [])
        attrs.append(
            ChoiceAttribute(
                'time_step_loop_parallelism',
                choices=['Off', 'Unroll', 'Pipeline'],
                default='Off',
                description=descriptions.time_distributed_loop,
            )
        )
        self.attribute_map[TimeDistributed] = attrs

    def _register_flows(self):
        initializers = self._get_layer_initializers()
        init_flow = register_flow('init_layers', initializers, requires=['check_support'], backend=self.name)

        validation_passes = [
            'vitis:validate_conv_implementation',
            'vitis:validate_resource_strategy',
            'vitis:validate_resource_unrolled_strategy',
            'vitis:validate_std_cpp_types',
            'vitis:validate_streaming_snn',
        ]
        validation_flow = register_flow('validation', validation_passes, requires=[init_flow], backend=self.name)

        streaming_passes = [
            'vitis:inplace_stream_flatten',  # Inform downstream changed packsize in case of skipping flatten
            'vitis:reshape_stream',
            'vitis:clone_output',
            'vitis:insert_zero_padding_before_conv1d',
            'vitis:insert_zero_padding_before_conv2d',
            'vitis:broadcast_stream',
        ]
        streaming_flow = register_flow('streaming', streaming_passes, requires=[init_flow], backend=self.name)

        quantization_passes = [
            'vitis:merge_batch_norm_quantized_tanh',
            'vitis:quantize_dense_output',
            'fuse_consecutive_batch_normalization',
            'vitis:xnor_pooling',
            'insert_zero_padding_before_binary_conv',
            'binary_zero_padding',
            'update_quantized_tanh_thresholds',
            'validate_binary_input',
            'narrow_po2_exponents',
        ]
        quantization_flow = register_flow('quantization', quantization_passes, requires=[init_flow], backend=self.name)

        optimization_passes = [
            'vitis:sparse_graph_optimizer',
            'vitis:sparse_fix_input_precision',
            'vitis:remove_final_reshape',
            'vitis:optimize_pointwise_conv',
            'vitis:inplace_parallel_reshape',
            'vitis:inplace_stream_flatten',
            'vitis:skip_softmax',
            'vitis:fix_softmax_table_size',
            'infer_precision_types',
            'vitis:distributed_arithmetic_codegen',
            'vitis:distributed_arithmetic_einsum_codegen',
            'vitis:fuse_quantizer_into_d_a_layers',
            'vitis:process_fixed_point_quantizer_layer',
            'vitis:compact_prelu_weights',
        ]
        optimization_flow = register_flow('optimize', optimization_passes, requires=[init_flow], backend=self.name)

        fusion_passes = [
            'vitis:plan_dense_fusion',
            'vitis:substitute_unfused_strategy',
            'vitis:fold_activation_into_fused',
            'vitis:layout_fused_dot_weights',
            'vitis:validate_dense_fusion',
        ]
        fusion_flow = register_flow('fuse_dense', fusion_passes, requires=[init_flow], backend=self.name)

        specific_types = [
            'vitis:transform_types',
            'vitis:register_bram_weights',
            'vitis:generate_conv_streaming_instructions',
            'vitis:apply_resource_strategy',
            'vitis:generate_conv_im2col',
            'vitis:generate_unrolled_dense_resource',
            'vitis:set_pipeline_style',
            'vitis:d_a_latency_dense_template',
            'vitis:d_a_latency_conv_template',
            'vitis:d_a_combinational_template',
        ]
        specific_types_flow = register_flow('specific_types', specific_types, requires=[init_flow], backend=self.name)

        # After vitis:specific_types, so that the StreamingSNN code uses the final types
        streaming_snn_passes = ['vitis:generate_streaming_snn']
        streaming_snn_flow = register_flow(
            'streaming_snn', streaming_snn_passes, requires=[specific_types_flow], backend=self.name
        )

        external_parameters_passes = ['vitis:describe_external_parameters']
        external_parameters_flow = register_flow(
            'describe_external_parameters', external_parameters_passes, requires=[specific_types_flow], backend=self.name
        )

        templates = self._get_layer_templates()
        template_flow = register_flow('apply_templates', self._get_layer_templates, requires=[init_flow], backend=self.name)

        writer_passes = ['make_stamp', 'vitis:set_streaming_snn_interface', 'vitis:write_hls']
        self._writer_flow = register_flow('write', writer_passes, requires=['vitis:ip'], backend=self.name)

        # FIFO depth optimization: enlarge the FIFOs, write, synthesize and co-simulate, read the measured depths,
        # then write the optimized project once more
        profiling_passes = (
            ['vitis:fifo_depth_optimization']
            + writer_passes
            + ['vitis:fifo_depth_optimization_profile', 'vitis:fifo_depth_optimization_post']
        )
        profiling_flow = register_flow('fifo_depth_profiling', profiling_passes, requires=['vitis:ip'], backend=self.name)
        register_flow('fifo_depth_optimization', writer_passes, requires=[profiling_flow], backend=self.name)

        all_passes = get_backend_passes(self.name)

        extras = [
            # Ideally this should be empty
            opt_pass
            for opt_pass in all_passes
            if opt_pass
            not in initializers
            + validation_passes
            + streaming_passes
            + quantization_passes
            + optimization_passes
            + fusion_passes
            + specific_types
            + streaming_snn_passes
            + external_parameters_passes
            + templates
            + profiling_passes
        ]

        if len(extras) > 0:
            for opt in extras:
                warn(f'WARNING: Optimizer "{opt}" is not part of any flow and will not be executed.')

        ip_flow_requirements = [
            'optimize',
            init_flow,
            validation_flow,
            streaming_flow,
            quantization_flow,
            optimization_flow,
            fusion_flow,
            specific_types_flow,
            streaming_snn_flow,
            external_parameters_flow,
            template_flow,
        ]

        self._default_flow = register_flow('ip', None, requires=ip_flow_requirements, backend=self.name)

    def get_default_flow(self):
        return self._default_flow

    def get_writer_flow(self):
        return self._writer_flow

    def create_initial_config(
        self,
        part='xcvu13p-flga2577-2-e',
        clock_period=5,
        clock_uncertainty='27%',
        io_type='io_parallel',
        namespace=None,
        write_weights_txt=True,
        write_tar=False,
        write_emulation_constants=False,
        tb_output_stream='both',
        **_,
    ):
        """Create initial configuration of the Vitis backend.

        Args:
            part (str, optional): The FPGA part to be used. Defaults to 'xcvu13p-flga2577-2-e'.
            clock_period (int, optional): The clock period. Defaults to 5.
            clock_uncertainty (str, optional): The clock uncertainty. Defaults to 27%.
            io_type (str, optional): Type of implementation used. One of
                'io_parallel' or 'io_stream'. Defaults to 'io_parallel'.
            namespace (str, optional): If defined, place all generated code within a namespace. Defaults to None.
            write_weights_txt (bool, optional): If True, writes weights to .txt files which speeds up compilation.
                Defaults to True.
            write_tar (bool, optional): If True, compresses the output directory into a .tar.gz file. Defaults to False.
            write_emulation_constants (bool, optional): If True, write constants to define.h useful for emulation.
                Defaults to False.
            tb_output_stream (str, optional): Controls where to write the output. Options are 'stdout', 'file' and 'both'.
                Defaults to 'both'.

        Returns:
            dict: initial configuration.
        """
        config = {}

        config['Part'] = part if part is not None else 'xcvu13p-flga2577-2-e'
        config['ClockPeriod'] = clock_period if clock_period is not None else 5
        config['ClockUncertainty'] = clock_uncertainty if clock_uncertainty is not None else '27%'
        config['IOType'] = io_type if io_type is not None else 'io_parallel'
        config['HLSConfig'] = {}
        config['WriterConfig'] = {
            'Namespace': namespace,
            'WriteWeightsTxt': write_weights_txt,
            'WriteTar': write_tar,
            'TBOutputStream': tb_output_stream,
            'WriteEmulationConstants': write_emulation_constants,
        }

        return config

    def build(
        self,
        model,
        reset=False,
        csim=True,
        synth=True,
        cosim=False,
        validation=False,
        export=False,
        vsynth=False,
        fifo_opt=False,
        log_to_stdout=True,
        pnr=False,
    ):
        """Build the HLS project, running the steps that are enabled.

        Args:
            model (ModelGraph): The model to build.
            reset (bool, optional): Start a new HLS project, removing the previous one. Defaults to False.
            csim (bool, optional): Run C simulation. Defaults to True.
            synth (bool, optional): Run C synthesis. Defaults to True.
            cosim (bool, optional): Run C/RTL co-simulation. Defaults to False.
            validation (bool, optional): Compare the outputs of C simulation and co-simulation. Defaults to False.
            export (bool, optional): Export the design as an IP. Defaults to False.
            vsynth (bool, optional): Synthesize the generated Verilog with Vivado, out of context. If synthesis leaves
                the cascade input of a DSP unconnected (design rule DSPS-2), the design is synthesized again with
                ``-cascade_dsp tree``, which can change the resources. Defaults to False.
            fifo_opt (bool, optional): Set by the FIFO depth optimization flow. It does not change the build, the flow
                reads the depths that co-simulation records. Defaults to False.
            log_to_stdout (bool, optional): Print the output of the build. If False, it is written to
                build_stdout.log and build_stderr.log in the output directory. Defaults to True.
            pnr (bool, optional): Also place and route the design after Vivado synthesis, for the resources, timing
                and power after implementation. Vivado estimates the power from default switching activity, not
                from a simulation of the design, so most of the total can be the static power of the device.
                Implies ``vsynth``. Defaults to False.

        Returns:
            dict: The reports read from the project, see ``hls4ml.report.parse_vivado_report``.

        Raises:
            Exception: If vitis-run is not on PATH, or if a step of the build fails.
        """
        if 'linux' in sys.platform:
            found_vrun = os.system('command -v vitis-run > /dev/null') == 0
            if not found_vrun:
                raise Exception('Vitis installation not found. Make sure "vitis-run" is on PATH.')

        self._write_build_opts(
            model,
            reset=reset,
            csim=csim,
            synth=synth,
            cosim=cosim,
            validation=validation,
            export=export,
            vsynth=vsynth,
            fifo_opt=fifo_opt,
            pnr=pnr,
        )

        build_command = 'vitis-run --tcl build_prj.tcl --mode hls'

        output_dir = model.config.get_output_dir()
        stdout_log = os.path.join(output_dir, 'build_stdout.log')
        stderr_log = os.path.join(output_dir, 'build_stderr.log')

        stdout_target = None if log_to_stdout else open(stdout_log, 'w')
        stderr_target = None if log_to_stdout else open(stderr_log, 'w')

        try:
            process = subprocess.Popen(
                build_command, shell=True, cwd=output_dir, stdout=stdout_target, stderr=stderr_target, text=True
            )
            process.communicate()

            if process.returncode != 0:
                raise Exception(f'Build failed for {model.config.get_project_name()}. See logs for details.')
        finally:
            if not log_to_stdout:
                stdout_target.close()
                stderr_target.close()

        return parse_vivado_report(output_dir)

    def _write_build_opts(self, model, **build_opts):
        """Write the build options to build_opt.tcl, which build_prj.tcl reads.

        Running build_prj.tcl again without arguments then repeats the same build.

        Args:
            model (ModelGraph): The model being built.
            build_opts: The options, each a bool.
        """

        lines = ''.join(f'    {name:<10} {int(value)}\n' for name, value in build_opts.items())
        with open(os.path.join(model.config.get_output_dir(), 'build_opt.tcl'), 'w') as f:
            f.write('array set opt {\n' + lines + '}\n')

    @layer_optimizer(Layer)
    def init_base_layer(self, layer):
        reuse_factor = layer.model.config.get_reuse_factor(layer)
        layer.set_attr('reuse_factor', reuse_factor)

        target_cycles = layer.model.config.get_target_cycles(layer)
        layer.set_attr('target_cycles', target_cycles)

    @layer_optimizer(Dense)
    def init_dense(self, layer):
        index_t = IntegerPrecisionType(width=1, signed=False)
        if layer.model.config.is_resource_strategy(layer):
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_target_reuse_factor(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
            layer.set_attr('strategy', 'resource')
        elif layer.model.config.get_strategy(layer).lower() == 'resource_unrolled':
            use_resource_instead = False
            if layer.get_attr('reuse_factor', 1) == 1:
                print(
                    f'Unrolled resource strategy cannot be combined with reuse factor 1 in layer "{layer.name}". '
                    'Using "resource" strategy instead.'
                )
                use_resource_instead = True
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_target_reuse_factor(layer)
            if use_resource_instead:
                self.set_closest_reuse_factor(layer, n_in, n_out)
                layer.set_attr('strategy', 'resource')
            else:
                self.set_closest_reuse_factor(layer, n_in, n_out, include_max_rf=False)
                layer.set_attr('strategy', 'resource_unrolled')
        elif layer.model.config.get_strategy(layer).lower() in ('distributed_arithmetic', 'da'):
            layer.set_attr('strategy', 'distributed_arithmetic')
        elif layer.model.config.get_strategy(layer).lower() == 'fused':
            layer.set_attr('strategy', 'fused')
        else:
            layer.set_attr('strategy', 'latency')
        layer.set_attr('index_t', NamedType(f'layer{layer.index}_index', index_t))

    def _conv_resource_max_rf(self, layer, n_in):
        # The io_parallel Resource kernels of convolutions go through all inputs at least once per reuse cycle
        return n_in if layer.model.config.get_config_value('IOType') == 'io_parallel' else None

    # TODO consolidate these functions into a single `init_conv`
    @layer_optimizer(Conv1D)
    def init_conv1d(self, layer):
        if len(layer.weights['weight'].data.shape) == 2:  # This can happen if we assign weights of Dense layer to 1x1 Conv1D
            layer.weights['weight'].data = np.expand_dims(layer.weights['weight'].data, axis=(0, 1))

        if layer.model.config.is_resource_strategy(layer):
            layer.set_attr('strategy', 'resource')
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_target_reuse_factor(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out, max_rf=self._conv_resource_max_rf(layer, n_in))
        elif layer.model.config.get_strategy(layer).lower() == 'resource_unrolled':
            use_resource_instead = False
            if layer.get_attr('reuse_factor', 1) == 1:
                print(
                    f'Unrolled resource strategy cannot be combined with reuse factor 1 in layer "{layer.name}".'
                    'Using "resource" strategy instead.'
                )
                use_resource_instead = True
            elif layer.model.config.get_config_value('IOType') == 'io_parallel':
                print(
                    f'Unrolled resource strategy cannot be combined with io_parallel in layer "{layer.name}". '
                    'Using "resource" strategy instead.'
                )
                use_resource_instead = True
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_target_reuse_factor(layer)
            if use_resource_instead:
                self.set_closest_reuse_factor(layer, n_in, n_out, max_rf=self._conv_resource_max_rf(layer, n_in))
                layer.set_attr('strategy', 'resource')
            else:
                self.set_closest_reuse_factor(layer, n_in, n_out, include_max_rf=False)
                layer.set_attr('strategy', 'resource_unrolled')
        elif layer.model.config.get_strategy(layer).lower() in ('distributed_arithmetic', 'da'):
            layer.set_attr('strategy', 'distributed_arithmetic')
        else:
            layer.set_attr('strategy', 'latency')

        out_width = layer.get_output_variable().shape[0]

        chosen_pf = layer.get_attr('parallelization_factor')
        valid_pf = self.get_valid_conv_partition_splits(1, out_width)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            valid_pf_str = ','.join(map(str, valid_pf))
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}".'
                f'Using ParallelizationFactor={closest_pf} instead. Valid ParallelizationFactor(s): {valid_pf_str}.'
            )
        else:
            closest_pf = chosen_pf
        layer.set_attr('n_partitions', out_width // closest_pf)
        layer.set_attr('parallelization_factor', closest_pf)

    @layer_optimizer(Conv1DTranspose)
    def init_conv1d_transpose(self, layer):
        self._init_conv_transpose(layer)

    @layer_optimizer(Conv2DTranspose)
    def init_conv2d_transpose(self, layer):
        self._init_conv_transpose(layer)

    def _init_conv_transpose(self, layer):
        self._split_conv_transpose_kernel(layer)

        strategy = layer.model.config.get_strategy(layer).lower()
        if strategy == 'resource':
            layer.set_attr('strategy', 'resource')
            n_in, n_out = self.get_layer_mult_size(layer)
            # The kernel goes through all inputs at least once per reuse cycle
            valid_rf = [rf for rf in self.get_valid_reuse_factors(n_in, n_out) if rf <= n_in]
            chosen_rf = layer.get_attr('reuse_factor')
            if chosen_rf not in valid_rf:
                closest_rf = self.get_closest_reuse_factor(valid_rf, chosen_rf)
                print(
                    f'WARNING: Invalid ReuseFactor={chosen_rf} in layer "{layer.name}". '
                    f'Using ReuseFactor={closest_rf} instead. Valid ReuseFactor(s): {",".join(map(str, valid_rf))}.'
                )
                layer.set_attr('reuse_factor', closest_rf)
        else:
            layer.set_attr('strategy', 'latency')

        n_blocks_h = layer.get_attr('n_blocks_height', 1)
        n_blocks_w = layer.get_attr('n_blocks_width')
        chosen_pf = layer.get_attr('parallelization_factor')
        valid_pf = self.get_valid_conv_partition_splits(n_blocks_h, n_blocks_w)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}". '
                f'Using ParallelizationFactor={closest_pf} instead. '
                f'Valid ParallelizationFactor(s): {",".join(map(str, valid_pf))}.'
            )
        else:
            closest_pf = chosen_pf
        layer.set_attr('n_partitions', n_blocks_h * n_blocks_w // closest_pf)
        layer.set_attr('parallelization_factor', closest_pf)

    def _split_conv_transpose_kernel(self, layer):
        # The output is computed in blocks of stride positions, one block per input position. Kernel element t adds to
        # position t * dilation of a block, so it is in group (t * dilation) % stride and reads the input that is
        # (t * dilation) // stride positions before the block.
        axes = [('height', 'top'), ('width', 'left')] if isinstance(layer, Conv2DTranspose) else [('width', 'left')]
        axis_groups = []
        for axis, side in axes:
            stride = layer.get_attr(f'stride_{axis}')
            dilation = layer.get_attr(f'dilation_{axis}')
            crop = layer.get_attr(f'crop_{side}')
            groups = [[] for _ in range(stride)]
            for t in range(layer.get_attr(f'filt_{axis}')):
                groups[(t * dilation) % stride].append((t, (t * dilation) // stride))
            axis_groups.append(groups)
            first_block = crop // stride
            last_block = (crop + layer.get_attr(f'out_{axis}') - 1) // stride
            layer.set_attr(f'first_block_{axis}', first_block)
            layer.set_attr(f'n_blocks_{axis}', last_block - first_block + 1)

        # The weights become a matrix with a row for each input channel of each kernel element, ordered by group
        slot_groups, slot_shifts, slot_elements = [], [], []
        for group, group_axes in enumerate(itertools.product(*(range(len(groups)) for groups in axis_groups))):
            for elements in itertools.product(*(groups[g] for groups, g in zip(axis_groups, group_axes))):
                slot_groups.append(group)
                slot_shifts.append((0,) * (2 - len(axes)) + tuple(shift for _, shift in elements))
                slot_elements.append(tuple(t for t, _ in elements))
        layer.set_attr('slot_groups', tuple(slot_groups))
        layer.set_attr('slot_shifts', tuple(slot_shifts))
        layer.set_attr('n_buf', len(slot_elements) * layer.get_attr('n_chan'))

        weight = layer.weights['weight']
        weight.data = np.stack([weight.data[element].T for element in slot_elements]).reshape(-1, layer.get_attr('n_filt'))
        weight.shape = list(weight.data.shape)

    @layer_optimizer(SeparableConv1D)
    def init_sepconv1d(self, layer):
        if layer.model.config.is_resource_strategy(layer):
            layer.set_attr('strategy', 'resource')
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
        else:
            layer.set_attr('strategy', 'latency')

        out_width = layer.get_output_variable().shape[0]
        chosen_pf = layer.get_attr('parallelization_factor', 1)
        valid_pf = self.get_valid_conv_partition_splits(1, out_width)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            valid_pf_str = ','.join(map(str, valid_pf))
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}".'
                f'Using ParallelizationFactor={closest_pf} instead. Valid ParallelizationFactor(s): {valid_pf_str}.'
            )
        else:
            closest_pf = chosen_pf
        layer.set_attr('n_partitions', out_width // closest_pf)

        # Set the output type of the depthwise phase
        dw_out_precision, _ = layer.model.config.get_precision(layer, 'dw_output')
        dw_out_name = layer.name + '_dw_out_t'
        if layer.model.config.get_config_value('IOType') == 'io_stream':
            dw_output_t = PackedType(dw_out_name, dw_out_precision, layer.get_attr('n_chan'), n_pack=1)
        else:
            dw_output_t = NamedType(dw_out_name, dw_out_precision)
        layer.set_attr('dw_output_t', dw_output_t)

    @layer_optimizer(DepthwiseConv1D)
    def init_depconv1d(self, layer):
        if layer.model.config.is_resource_strategy(layer):
            layer.set_attr('strategy', 'resource')
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
        else:
            layer.set_attr('strategy', 'latency')

        out_width = layer.get_output_variable().shape[0]
        chosen_pf = layer.get_attr('parallelization_factor')
        valid_pf = self.get_valid_conv_partition_splits(1, out_width)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            valid_pf_str = ','.join(map(str, valid_pf))
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}".'
                f'Using ParallelizationFactor={closest_pf} instead. Valid ParallelizationFactor(s): {valid_pf_str}.'
            )
        else:
            closest_pf = chosen_pf
        layer.set_attr('n_partitions', out_width // closest_pf)

    @layer_optimizer(Conv2D)
    def init_conv2d(self, layer):
        if len(layer.weights['weight'].data.shape) == 2:  # This can happen if we assign weights of Dense layer to 1x1 Conv2D
            layer.weights['weight'].data = np.expand_dims(layer.weights['weight'].data, axis=(0, 1))

        if layer.model.config.is_resource_strategy(layer):
            layer.set_attr('strategy', 'resource')
            self.set_target_reuse_factor(layer)
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out, max_rf=self._conv_resource_max_rf(layer, n_in))
        elif layer.model.config.get_strategy(layer).lower() == 'resource_unrolled':
            use_resource_instead = False
            if layer.get_attr('reuse_factor', 1) == 1:
                print(
                    f'Unrolled resource strategy cannot be combined with reuse factor 1 in layer "{layer.name}". '
                    'Using "resource" strategy instead.'
                )
                use_resource_instead = True
            elif layer.model.config.get_config_value('IOType') == 'io_parallel':
                print(
                    f'Unrolled resource strategy cannot be combined with io_parallel in layer "{layer.name}". '
                    'Using "resource" strategy instead.'
                )
                use_resource_instead = True
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_target_reuse_factor(layer)
            if use_resource_instead:
                self.set_closest_reuse_factor(layer, n_in, n_out, max_rf=self._conv_resource_max_rf(layer, n_in))
                layer.set_attr('strategy', 'resource')
            else:
                self.set_closest_reuse_factor(layer, n_in, n_out, include_max_rf=False)
                layer.set_attr('strategy', 'resource_unrolled')
        elif layer.model.config.get_strategy(layer).lower() in ('distributed_arithmetic', 'da'):
            layer.set_attr('strategy', 'distributed_arithmetic')
        else:
            layer.set_attr('strategy', 'latency')

        out_height = layer.get_output_variable().shape[0]
        out_width = layer.get_output_variable().shape[1]

        chosen_pf = layer.get_attr('parallelization_factor')

        valid_pf = self.get_valid_conv_partition_splits(out_height, out_width)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            valid_pf_str = ','.join(map(str, valid_pf))
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}".'
                f'Using ParallelizationFactor={closest_pf} instead. Valid ParallelizationFactor(s): {valid_pf_str}.'
            )
        else:
            closest_pf = chosen_pf
        layer.set_attr('n_partitions', out_height * out_width // closest_pf)
        layer.set_attr('parallelization_factor', closest_pf)

    @layer_optimizer(SeparableConv2D)
    def init_sepconv2d(self, layer):
        if layer.model.config.is_resource_strategy(layer):
            layer.set_attr('strategy', 'resource')
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
        else:
            layer.set_attr('strategy', 'latency')

        out_height = layer.get_output_variable().shape[0]
        out_width = layer.get_output_variable().shape[1]
        chosen_pf = layer.get_attr('parallelization_factor', 1)
        valid_pf = self.get_valid_conv_partition_splits(out_height, out_width)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            valid_pf_str = ','.join(map(str, valid_pf))
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}".'
                f'Using ParallelizationFactor={closest_pf} instead. Valid ParallelizationFactor(s): {valid_pf_str}.'
            )
        else:
            closest_pf = chosen_pf

        layer.set_attr('n_partitions', out_height * out_width // closest_pf)

        # Set the output type of the depthwise phase
        dw_out_precision, _ = layer.model.config.get_precision(layer, 'dw_output')
        dw_out_name = layer.name + '_dw_out_t'
        if layer.model.config.get_config_value('IOType') == 'io_stream':
            dw_output_t = PackedType(dw_out_name, dw_out_precision, layer.get_attr('n_chan'), n_pack=1)
        else:
            dw_output_t = NamedType(dw_out_name, dw_out_precision)
        layer.set_attr('dw_output_t', dw_output_t)

    @layer_optimizer(DepthwiseConv2D)
    def init_depconv2d(self, layer):
        if layer.model.config.is_resource_strategy(layer):
            layer.set_attr('strategy', 'resource')
            n_in, n_out = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out)
        else:
            layer.set_attr('strategy', 'latency')

        out_height = layer.get_output_variable().shape[0]
        out_width = layer.get_output_variable().shape[1]
        chosen_pf = layer.get_attr('parallelization_factor')
        valid_pf = self.get_valid_conv_partition_splits(out_height, out_width)
        if chosen_pf not in valid_pf:
            closest_pf = self.get_closest_reuse_factor(valid_pf, chosen_pf)
            valid_pf_str = ','.join(map(str, valid_pf))
            print(
                f'WARNING: Invalid ParallelizationFactor={chosen_pf} in layer "{layer.name}".'
                f'Using ParallelizationFactor={closest_pf} instead. Valid ParallelizationFactor(s): {valid_pf_str}.'
            )
        else:
            closest_pf = chosen_pf
        layer.set_attr('n_partitions', out_height * out_width // closest_pf)

    @layer_optimizer(Embedding)
    def init_embed(self, layer):
        if layer.attributes['n_in'] is None:
            raise Exception('Input length of Embedding layer must be specified.')

    @layer_optimizer(PReLU)
    def compact_prelu_weights(self, node):
        """Store one PReLU weight per channel instead of one per element."""
        # io_parallel only, the io_stream kernel still indexes one weight per element
        if node.model.config.get_config_value('IOType') != 'io_parallel' or node.get_attr('n_filt') is not None:
            return

        var = node.get_weights('param')
        data = np.asarray(var.data)
        if data.size != np.prod(node.get_output_variable().shape):
            return
        channels = data.reshape(-1, data.shape[-1])
        if not np.all(channels == channels[0]):
            return
        compact = channels[0].copy()
        if np.all(compact == compact[0]):
            compact = compact[:1]

        var.data = compact
        var.shape = list(compact.shape)
        var.data_length = compact.size
        var.nzeros = int(np.sum(compact == 0))
        var.nonzeros = compact.size - var.nzeros
        node.set_attr('n_filt', compact.size)

    @layer_optimizer(Softmax)
    def init_softmax(self, layer):
        self.validate_softmax_axis(layer)

    def _set_recurrent_cell_schedule(self, layer, n_in, n_state, prefix=''):
        """Set the schedule of the cell of the Resource strategy (see nnet_recurrent.h) from the reuse factor, after
        replacing a reuse factor the cell cannot build with the closest one it can."""

        max_cycles = max(n_in, n_state)
        unit_par = [p for p in range(1, n_state + 1) if n_state % p == 0]
        valid_rf = sorted({n_state // p * cycles for p in unit_par for cycles in range(1, max_cycles + 1)})
        attribute = f'{prefix}reuse_factor'
        reuse_factor = layer.get_attr(attribute)
        if reuse_factor not in valid_rf:
            closest_rf = self.get_closest_reuse_factor(valid_rf, reuse_factor)
            direction = f' ({prefix[:-1]} direction)' if prefix else ''
            print(
                f'WARNING: Invalid ReuseFactor={reuse_factor} in layer "{layer.name}"{direction}. Using '
                f'ReuseFactor={closest_rf} instead. Valid ReuseFactor(s): {",".join(map(str, valid_rf))}.'
            )
            reuse_factor = closest_rf
            layer.set_attr(attribute, reuse_factor)

        n_unit_par = min(
            p for p in unit_par if reuse_factor % (n_state // p) == 0 and reuse_factor // (n_state // p) <= max_cycles
        )
        n_cycles = reuse_factor // (n_state // n_unit_par)
        layer.set_attr(f'{prefix}n_unit_par', n_unit_par)
        layer.set_attr(f'{prefix}n_cycles', n_cycles)
        layer.set_attr(f'{prefix}n_lanes_in', -(-n_in // n_cycles))
        layer.set_attr(f'{prefix}n_lanes_state', -(-n_state // n_cycles))

    def _init_recurrent(self, layer):
        """Setup shared by SimpleRNN, LSTM and GRU layers."""

        self._warn_removed_reuse_factors(layer, ['recurrent_reuse_factor'])

        reuse_factor = layer.model.config.get_reuse_factor(layer)
        layer.set_attr('recurrent_reuse_factor', reuse_factor)

        strategy = layer.model.config.get_strategy(layer).lower()
        if strategy == 'resource_unrolled' and layer.get_attr('reuse_factor', 1) == 1:
            print(
                f'Unrolled resource strategy cannot be combined with reuse factor 1 in layer "{layer.name}". '
                'Using "resource" strategy instead.'
            )
            strategy = 'resource'

        if strategy == 'resource':
            self._set_recurrent_cell_schedule(layer, layer.get_attr('n_in'), layer.get_attr('n_out'))
            layer.set_attr('recurrent_reuse_factor', layer.get_attr('reuse_factor'))
            layer.set_attr('strategy', 'resource')
        elif strategy == 'resource_unrolled':
            n_in, n_out, n_in_recr, n_out_recr = self.get_layer_mult_size(layer)
            self.set_closest_reuse_factor(layer, n_in, n_out, include_max_rf=False)
            self.set_closest_reuse_factor(
                layer, n_in_recr, n_out_recr, attribute='recurrent_reuse_factor', include_max_rf=False
            )
            layer.set_attr('strategy', 'resource_unrolled')
        else:
            layer.set_attr('strategy', 'latency')

        if layer.get_attr('strategy') == 'resource' and not layer.get_attr('static'):
            warn(
                f'Static set to False in layer "{layer.name}" has no effect with the "Resource" strategy, where one cell '
                'is always shared across time steps. Use the "Latency" strategy with "io_parallel" for one cell per '
                'time step.'
            )
            layer.set_attr('static', True)
        # In io_stream the time steps run one after another, so one cell is always shared
        elif layer.model.config.get_config_value('IOType') == 'io_stream' and not layer.get_attr('static'):
            warn(
                f'Static set to False in layer "{layer.name}" has no effect with "io_stream", where one cell is always '
                'shared across time steps. Use "io_parallel" for one cell per time step.'
            )
            layer.set_attr('static', True)

        layer.set_attr('index_t', NamedType(f'layer{layer.index}_index', IntegerPrecisionType(width=1, signed=False)))

    @layer_optimizer(SimpleRNN)
    def init_simple_rnn(self, layer):
        if 'recurrent_bias' not in layer.weights:
            layer.add_weights_variable(name='recurrent_bias', var_name='br{index}', data=np.zeros(layer.get_attr('n_out')))
        self._init_recurrent(layer)

    @layer_optimizer(LSTM)
    def init_lstm(self, layer):
        self._init_recurrent(layer)

    @layer_optimizer(GRU)
    def init_gru(self, layer):
        self._init_recurrent(layer)

    @layer_optimizer(TimeDistributed)
    def init_time_distributed(self, layer):
        loop_mode = layer.get_attr('time_step_loop_parallelism', 'off').lower()
        if loop_mode == 'unroll' and layer.model.config.get_config_value('IOType') == 'io_stream':
            warn(f'Cannot unroll time step loop in layer "{layer.name}" while using "io_stream".')
            loop_mode = 'off'
        layer.set_attr('time_step_loop_parallelism', loop_mode)

    @layer_optimizer(Bidirectional)
    def init_bidirectional(self, layer):
        if layer.model.config.get_strategy(layer).lower() == 'resource_unrolled':
            warn(
                f'Unrolled resource strategy is not supported in layer "{layer.name}" (Bidirectional). '
                'Using "resource" strategy instead.'
            )
            use_resource = True
        else:
            use_resource = layer.model.config.is_resource_strategy(layer)

        self._warn_removed_reuse_factors(
            layer, [f'{d}_{m}reuse_factor' for d in ('forward', 'backward') for m in ('', 'recurrent_')]
        )
        reuse_factor = layer.model.config.get_reuse_factor(layer)

        for d in ['forward', 'backward']:
            layer.set_attr(f'{d}_reuse_factor', reuse_factor)
            if use_resource:
                self._set_recurrent_cell_schedule(
                    layer, layer.get_attr('n_in'), layer.get_attr(f'{d}_n_states'), prefix=f'{d}_'
                )
            layer.set_attr(f'{d}_recurrent_reuse_factor', layer.get_attr(f'{d}_reuse_factor'))

        if use_resource and not layer.get_attr('static'):
            warn(
                f'Static set to False in layer "{layer.name}" has no effect with the "Resource" strategy, where one cell '
                'is always shared across time steps. Use the "Latency" strategy for one cell per time step.'
            )
            layer.set_attr('static', True)

        layer.set_attr('strategy', 'resource' if use_resource else 'latency')
        layer.set_attr('index_t', NamedType(f'layer{layer.index}_index', IntegerPrecisionType(width=1, signed=False)))

    @layer_optimizer(GarNet)
    def init_garnet(self, layer):
        reuse_factor = layer.attributes['reuse_factor']

        var_converter = VitisArrayVariableConverter(type_converter=HLSTypeConverter(precision_converter=APTypeConverter()))

        # A bit controversial but we are going to set the partitioning of the input here
        in_layer = layer.model.graph[layer.inputs[0]]
        in_var = layer.get_input_variable(layer.inputs[0])
        partition_factor = in_var.shape[1] * (in_var.shape[0] // reuse_factor)
        in_pragma = ('partition', 'cyclic', partition_factor)
        new_in_var = var_converter.convert(in_var, pragma=in_pragma)
        in_layer.set_attr(layer.inputs[0], new_in_var)

        if layer.attributes['collapse']:
            out_pragma = 'partition'
        else:
            partition_factor = layer._output_features * (layer.attributes['n_vertices'] // reuse_factor)
            out_pragma = ('partition', 'cyclic', partition_factor)

        out_name, out_var = next(iter(layer.variables.items()))
        new_out_var = var_converter.convert(out_var, pragma=out_pragma)

        layer.set_attr(out_name, new_out_var)

    @layer_optimizer(GarNetStack)
    def init_garnet_stack(self, layer):
        self.init_garnet(layer)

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

        layer.add_weights()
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

    def build_stitched_design(
        self,
        model,
        stitch_design=True,
        sim_stitched_design=False,
        export_stitched_design=False,
        graph_reports=None,
        simulation_input_data=None,
    ):
        nn_config = model.nn_config
        os.makedirs(nn_config['OutputDir'], exist_ok=True)
        stitched_design_dir = os.path.join(nn_config['OutputDir'], nn_config['StitchedProjectName'])
        if stitch_design:
            if os.path.exists(stitched_design_dir):
                shutil.rmtree(stitched_design_dir)
            os.makedirs(stitched_design_dir)

        spec = importlib.util.find_spec('hls4ml')
        hls4ml_path = os.path.dirname(spec.origin)
        ip_stitcher_path = os.path.join(hls4ml_path, 'templates/vitis/ip_stitcher.tcl')
        stdout_log = os.path.join(stitched_design_dir, 'stitcher_stdout.log')
        stderr_log = os.path.join(stitched_design_dir, 'stitcher_stderr.log')
        nn_config_path = os.path.join(stitched_design_dir, 'nn_config.json')
        testbench_path = os.path.join(stitched_design_dir, 'testbench.v')
        testbench_log_path = os.path.join(stitched_design_dir, 'testbench_log.csv')

        try:
            shutil.copy(ip_stitcher_path, stitched_design_dir)
        except Exception as e:
            print(f"Error: {e}. Cannot copy 'ip_stitcher.tcl' to {nn_config['StitchedProjectName']} folder.")

        # Verilog output bitwidths are rounded up and may differ from HLS output bitwidths
        if nn_config['outputs'][0]['pragma'] == 'stream':
            last_graph_project_path = os.path.join(
                model.graphs[-1].config.get_output_dir(), model.graphs[-1].config.get_project_dir()
            )
            annotate_axis_stream_widths(nn_config, last_graph_project_path)
        with open(nn_config_path, 'w') as file:
            json.dump(nn_config, file, indent=4)

        if sim_stitched_design:
            write_verilog_testbench(nn_config, testbench_path)
            tb_inputs = prepare_tb_inputs(simulation_input_data, nn_config['inputs'])
            model.write_tb_inputs(tb_inputs, stitched_design_dir)
            print('Verilog testbench and its input data were generated.')

        print('Running build process of stitched IP...\n')
        stitch_command = [
            'vivado',
            '-mode',
            'batch',
            '-nojournal',
            '-nolog',
            '-notrace',
            '-source',
            ip_stitcher_path,
            '-tclargs',
            f'stitch_design={int(stitch_design)}',
            f'sim_design={int(sim_stitched_design)}',
            f'export_design={int(export_stitched_design)}',
            f'stitch_project_name={nn_config["StitchedProjectName"]}',
            f'original_project_name={nn_config["OriginalProjectName"]}',
            'sim_verilog_file=testbench.v',
        ]

        with open(stdout_log, 'w') as stdout_file, open(stderr_log, 'w') as stderr_file:
            process = subprocess.Popen(
                stitch_command, cwd=stitched_design_dir, stdout=stdout_file, stderr=stderr_file, text=True, shell=False
            )
            process.communicate()
            if process.returncode != 0:
                raise Exception(f'Stitching failed for {nn_config["StitchedProjectName"]}. See logs for details.')

        stitched_report = {'StitchedDesignReport': {}}
        if stitch_design:
            stitched_report = aggregate_graph_reports(graph_reports)

        if sim_stitched_design:
            testbench_output = read_testbench_log(testbench_log_path, nn_config['outputs'])
            stitched_report['BehavSimResults'] = testbench_output['BehavSimResults']
            stitched_report['StitchedDesignReport']['BestLatency'] = testbench_output['BestLatency']
            stitched_report['StitchedDesignReport']['WorstLatency'] = testbench_output['WorstLatency']

        return stitched_report
