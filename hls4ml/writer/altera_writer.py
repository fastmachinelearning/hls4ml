import glob
import math
import os
import re
import tarfile
from collections import OrderedDict
from shutil import copyfile

import numpy as np
import yaml

from hls4ml.backends import get_backend
from hls4ml.backends.altera.passes.external_parameters import get_external_parameters, get_external_type
from hls4ml.model.layers import Softmax
from hls4ml.model.types import ExponentPrecisionType, ExponentWeightVariable
from hls4ml.utils.fixed_point_utils import FixedPointEmulator, ceil_log2, uint_to_binary
from hls4ml.utils.string_utils import convert_to_pascal_case
from hls4ml.writer.writers import Writer

config_filename = 'hls4ml_config.yml'


class AlteraWriter(Writer):
    def __make_dat_file(self, original_path, project_path):
        """
        Convert other input/output data types into a dat file, which is
        a text file with the falttened matrix printed out. Note that ' ' is
        assumed to be the delimiter.
        """

        # Take in data from current supported data files
        if original_path[-3:] == 'npy':
            data = np.load(original_path)
        else:
            raise Exception('Unsupported input/output data files.')

        # Faltten data, just keep first dimension
        data = data.reshape(data.shape[0], -1)

        def print_data(f):
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    f.write(str(data[i][j]) + ' ')
                f.write('\n')

        # Print out in dat file
        with open(project_path, 'w') as f:
            print_data(f)

    def get_max_reuse_factor(self, model):
        max_rf = 0
        for layer in model.get_layers():
            rf = int(layer.get_attr('reuse_factor'))
            if rf > max_rf:
                max_rf = rf
        return max_rf

    def print_array_to_cpp(self, var, layer, odir):
        """Write a weights array to C++ header files.

        Args:
            var (WeightVariable): Weight to write
            layer (Layer): Instance of the layer to which the weights belong
            odir (str): Output directory
        """
        with open(f'{odir}/src/firmware/weights/{var.name}.h', 'w') as h_file:
            # meta data
            h_file.write(f'//Numpy array shape {var.shape}\n')
            h_file.write(f'//Min {np.min(var.min):.12f}\n')
            h_file.write(f'//Max {np.max(var.max):.12f}\n')
            h_file.write(f'//Number of zeros {var.nzeros}\n')
            h_file.write('\n')

            h_file.write(f'#ifndef {var.name.upper()}_H_\n')
            h_file.write(f'#define {var.name.upper()}_H_\n')
            h_file.write('\n')

            if var.storage == 'external':
                # Every bank starts out with the parameters of the converted model. Like pipes, device_globals are
                # registered process-wide by name, so they go in the kernel namespace.
                h_file.write('#include "nnet_utils/nnet_external_parameters.h"\n\n')
                h_file.write(f'namespace {self._get_namespace(layer.model)} {{\n')
                if isinstance(var, ExponentWeightVariable):
                    # The constructor of the memory cannot take nested braces for the sign and exponent
                    values = ', '.join(f'{var.type.name}::value_type{v}' for v in var)
                else:
                    values = ', '.join(var)
                for i in range(layer.model.config.get_config_value('ParameterBanks', 1)):
                    h_file.write(
                        f'nnet::external_parameter_memory<{var.type.name}::value_type, {var.data_length}> '
                        f'{var.name}_bank{i}{{{values}}};\n'
                    )
                h_file.write('}\n')
                h_file.write('\n#endif\n')
                return

            rf = int(layer.get_attr('reuse_factor', 1))

            h_file.write(var.definition_cpp(rf) + ' = {{')

            # fill c++ array.
            # not including internal brackets for multidimensional case
            sep = ''
            for x in var:
                h_file.write(sep + x)
                sep = ', '
            h_file.write('}};\n')
            h_file.write('\n#endif\n')

    def _get_namespace(self, model):
        """Namespace for the kernel and pipe declarations. Without an explicit namespace, the project name is used,
        with the stamp appended for the default project name so that such models can be loaded into the same process.
        """
        namespace = model.config.get_writer_config().get('Namespace', None)
        if namespace is not None:
            return namespace
        project_name = model.config.get_project_name()
        if project_name == 'myproject':
            return f'{project_name}_{model.config.get_config_value("Stamp")}'
        return project_name

    @staticmethod
    def _get_interface_pipe_size(var):
        """Minimum capacity of an interface pipe. In io_stream, the host writes a whole input before reading any
        output, so the pipes must be able to buffer the full stream. In io_parallel, no buffering is needed.
        """
        if isinstance(var.pragma, tuple) and var.pragma[0] == 'stream':
            return var.pragma[1]
        return 0

    @staticmethod
    def _get_load_pipe_name(var):
        return f'{convert_to_pascal_case(var.name)}LoadPipe'

    @staticmethod
    def _get_traced_variables(model):
        """Layers and output variables that are sent to the host through trace pipes when tracing is enabled."""
        if not model.config.trace_output:
            return []
        traced = [
            (layer, var)
            for layer in model.get_layers()
            if layer.get_attr('function_cpp') and layer.get_attr('trace', False)
            for var in layer.get_variables()
        ]
        if model.config.get_config_value('IOType') == 'io_stream':
            for layer, _ in traced:
                if not layer.get_attr('task_sequence_cpp'):
                    raise NotImplementedError(f'Tracing layer {layer.name} is not supported in io_stream')
        return traced

    @staticmethod
    def _get_trace_pipe_name(var):
        return f'{convert_to_pascal_case(var.name)}TracePipe'

    @staticmethod
    def _get_trace_pipe_size(var):
        """In io_stream, a trace pipe holds the whole tensor so the kernel never waits for the host to read it"""
        if isinstance(var.pragma, tuple) and var.pragma[0] == 'stream':
            return np.prod(var.shape) // var.shape[-1]
        return 0

    @staticmethod
    def _get_pre_trace_pipe_name(var):
        """In io_stream, the traced layer writes to this pipe and a clone task copies it to the original and trace pipes"""
        return f'{convert_to_pascal_case(var.name)}PreTracePipe'

    def write_project_dir(self, model):
        """Write the base project directory

        Args:
            model (ModelGraph): the hls4ml model.
        """
        if not os.path.isdir(f'{model.config.get_output_dir()}/src/firmware/weights'):
            os.makedirs(f'{model.config.get_output_dir()}/src/firmware/weights')

    def write_project_cpp(self, model):
        """Write the main architecture source file (myproject.cpp)

        Args:
            model (ModelGraph): the hls4ml model.
        """
        project_name = model.config.get_project_name()
        namespace = self._get_namespace(model)

        filedir = os.path.dirname(os.path.abspath(__file__))
        with (
            open(os.path.join(filedir, '../templates/altera/firmware/myproject.cpp')) as f,
            open(f'{model.config.get_output_dir()}/src/firmware/{project_name}.cpp', 'w') as fout,
        ):
            model_inputs = model.get_input_variables()
            model_outputs = model.get_output_variables()
            model_brams = [var for var in model.get_weight_variables() if var.storage.lower() == 'bram']

            if len(model_brams) != 0:
                raise NotImplementedError('Weights on the interface is currently not supported')

            io_type = model.config.get_config_value('IOType')
            indent = '    '

            external = get_external_parameters(model)
            external_layers = [layer for layer in model.get_layers() if any(w in external for w in layer.get_weights())]
            banks = model.config.get_config_value('ParameterBanks', 1)

            for line in f.readlines():
                if 'mynamespace' in line:
                    newline = line.replace('mynamespace', namespace)
                # Add headers to weights and biases
                elif 'myproject' in line:
                    newline = line.replace('myproject', project_name)
                elif 'MyProject' in line:
                    newline = line.replace('MyProject', convert_to_pascal_case(project_name))

                # Altera pipes need to be declared and passed as template parameters
                elif '// hls-fpga-machine-learning insert inter-task pipes' in line:
                    newline = line
                    if io_type == 'io_stream':
                        for layer in model.get_layers():
                            vars = layer.get_variables()
                            for var in vars:
                                if var not in model_inputs and var not in model_outputs:
                                    newline += var.declare_cpp()
                        for w in external:
                            pipe = self._get_load_pipe_name(w)
                            newline += f'class {pipe}ID;\n'
                            newline += (
                                f'using {pipe} = sycl::ext::altera::experimental::pipe<{pipe}ID, parameter_word_t, 0>;\n'
                            )
                        traced = self._get_traced_variables(model)
                        if traced:
                            newline += '#ifdef HLS4ML_TRACE\n'
                            for _, var in traced:
                                pipe_name = self._get_pre_trace_pipe_name(var)
                                newline += f'class {pipe_name}ID;\n'
                                newline += (
                                    f'using {pipe_name} = sycl::ext::altera::experimental::pipe<{pipe_name}ID, '
                                    f'{var.type.name}, {var.pragma[-1]}>;\n'
                                )
                            newline += '#endif\n'
                    for w in external:
                        pipe = self._get_load_pipe_name(w) if io_type == 'io_stream' else 'ParameterLoadPipe'
                        bank_names = ', '.join(f'{w.name}_bank{i}' for i in range(banks))
                        newline += (
                            f'struct {get_external_type(w)} : nnet::external_parameter<{w.type.name}::value_type, '
                            f'{w.data_length}, {pipe}, {bank_names}> {{}};\n'
                        )

                # Read in inputs
                elif '// hls-fpga-machine-learning read in' in line:
                    newline = line
                    bank_arg = 'bank' if banks > 1 else '0'
                    for w in external:
                        newline += indent + f'const {get_external_type(w)} {w.name}{{{bank_arg}}};\n'
                    if external and io_type == 'io_parallel':
                        newline += indent + 'if (mode == nnet::mode_load_parameters) {\n'
                        for w in external:
                            newline += indent * 2 + f'{w.name}.load();\n'
                        newline += indent * 2 + 'return;\n'
                        newline += indent + '}\n'
                    if io_type == 'io_parallel':
                        for inp in model_inputs:
                            newline += indent + f'auto {inp.name} = {inp.pipe_name}::read();\n'
                    # for streaming we don't need to read it in

                # external banks are device_globals so they can only be defined in one translation unit,
                # rest of the weights are in parameters.h
                elif '// hls-fpga-machine-learning insert weights' in line:
                    newline = line
                    for w in external:
                        newline += f'#include "weights/{w.name}.h"\n'

                # Insert task sequences
                elif '// hls-fpga-machine-learning declare task sequences' in line:
                    newline = line
                    if io_type == 'io_stream':  # only need this for io_stream
                        traced = self._get_traced_variables(model)
                        for layer in model.get_layers():
                            ts = layer.get_attr('task_sequence_cpp')
                            if not ts:
                                continue
                            traced_vars = [var for traced_layer, var in traced if traced_layer is layer]
                            if not traced_vars:
                                newline += '    ' + ts + '\n'
                                continue
                            traced_ts = ts
                            for var in traced_vars:
                                traced_ts, n_renamed = re.subn(
                                    rf'\b{var.pipe_name}\b', self._get_pre_trace_pipe_name(var), traced_ts
                                )
                                if n_renamed != 1:
                                    raise RuntimeError(
                                        f'Cannot trace layer {layer.name}: expected pipe {var.pipe_name} once in "{ts}"'
                                    )
                            newline += '#ifdef HLS4ML_TRACE\n'
                            newline += '    ' + traced_ts + '\n'
                            for var in traced_vars:
                                newline += (
                                    f'    task_sequence<nnet::clone_stream<{self._get_pre_trace_pipe_name(var)}, '
                                    f'{var.pipe_name}, {self._get_trace_pipe_name(var)}, {var.size_cpp()}>> '
                                    f'{var.name}_trace;\n'
                                )
                            newline += '#else\n'
                            newline += '    ' + ts + '\n'
                            newline += '#endif\n'
                        if external:
                            newline += indent + 'if (mode == nnet::mode_load_parameters) {\n'
                            for layer in external_layers:
                                newline += indent * 2 + layer.get_attr('stream_function_cpp') + '\n'
                            for w in external:
                                newline += (
                                    indent * 2
                                    + f'nnet::forward_parameters<ParameterLoadPipe, {self._get_load_pipe_name(w)}, '
                                    + f'{w.data_length}>();\n'
                                )
                            newline += indent * 2 + 'return;\n'
                            newline += indent + '}\n'

                # Neural net instantiation
                elif '// hls-fpga-machine-learning insert layers' in line:
                    newline = line + '\n'
                    traced = self._get_traced_variables(model)
                    for layer in model.get_layers():
                        if io_type != 'io_stream':
                            vars = layer.get_variables()
                            for var in vars:
                                if var not in model_inputs:
                                    def_cpp = var.definition_cpp()
                                    if def_cpp is not None:
                                        newline += '    ' + def_cpp + ';\n'
                        func = (
                            layer.get_attr('function_cpp')
                            if io_type == 'io_parallel'
                            else layer.get_attr('stream_function_cpp')
                        )
                        if func:
                            newline += '    ' + func + '\n'
                            traced_vars = [var for traced_layer, var in traced if traced_layer is layer]
                            if traced_vars:
                                newline += '#ifdef HLS4ML_TRACE\n'
                                for var in traced_vars:
                                    if io_type == 'io_stream':
                                        newline += f'    {var.name}_trace.async();\n'
                                    else:
                                        newline += f'    {self._get_trace_pipe_name(var)}::write({var.name});\n'
                                newline += '#endif\n'

                # Write the output
                elif '// hls-fpga-machine-learning return' in line:
                    newline = line
                    if io_type == 'io_parallel':
                        for out in model_outputs:
                            newline += indent + f'{out.pipe_name}::write({out.name});\n'
                    # don't need to add anything in io_stream

                # Just copy line
                else:
                    newline = line

                fout.write(newline)

    def write_project_header(self, model):
        """Write the main architecture header file (myproject.h)

        Args:
            model (ModelGraph): the hls4ml model.
        """

        project_name = model.config.get_project_name()
        namespace = self._get_namespace(model)

        filedir = os.path.dirname(os.path.abspath(__file__))
        with (
            open(os.path.join(filedir, '../templates/altera/firmware/myproject.h')) as f,
            open(f'{model.config.get_output_dir()}/src/firmware/{project_name}.h', 'w') as fout,
        ):
            model_inputs = model.get_input_variables()
            model_outputs = model.get_output_variables()
            # model_brams = [var for var in model.get_weight_variables() if var.storage.lower() == 'bram']
            external = get_external_parameters(model)
            banks = model.config.get_config_value('ParameterBanks', 1)

            # io_parallel and io_stream instantiate the top-level function differently (io_stream not yet supported)
            # io_type = model.config.get_config_value('IOType')
            # indent = '    '
            # brams_str = ', \n'.join([indent + b.definition_cpp(as_reference=False) for b in model_brams])

            for line in f.readlines():
                if 'MYPROJECT' in line:
                    newline = line.replace('MYPROJECT', format(project_name.upper()))

                elif 'mynamespace' in line:
                    newline = line.replace('mynamespace', namespace)

                elif 'myproject' in line:
                    newline = line.replace('myproject', project_name)

                elif 'MyProject' in line:
                    newline = line.replace('MyProject', convert_to_pascal_case(project_name))

                # Declarations for the inputs. May need modification when io_stream is supported
                elif '// hls-fpga-machine-learning insert inputs' in line:
                    newline = line
                    for inp in model_inputs:
                        newline += inp.declare_cpp(pipe_min_size=self._get_interface_pipe_size(inp))

                # and declareations for the outputs
                elif '// hls-fpga-machine-learning insert outputs' in line:
                    newline = line
                    for out in model_outputs:
                        newline += out.declare_cpp(pipe_min_size=self._get_interface_pipe_size(out))
                    if external:
                        # One value per word, in the low bits. One-bit fixed-point types are emitted with two bits, and a
                        # power-of-two value has a sign bit besides its exponent.
                        word_width = max(
                            2,
                            max(
                                w.type.precision.width + isinstance(w.type.precision, ExponentPrecisionType)
                                for w in external
                            ),
                        )
                        newline += '\n'
                        newline += f'using parameter_word_t = ac_int<{word_width}, false>;\n'
                        newline += 'class ParameterLoadPipeID;\n'
                        newline += (
                            'using ParameterLoadPipe = sycl::ext::altera::experimental::pipe<ParameterLoadPipeID, '
                            'parameter_word_t, 0, PipeProps>;\n'
                        )

                elif '// hls-fpga-machine-learning insert kernel arguments' in line:
                    newline = ''
                    if external:
                        newline += '    int mode;\n'
                        if banks > 1:
                            newline += '    int bank;\n'

                elif '// hls-fpga-machine-learning insert trace pipes' in line:
                    newline = line
                    traced = self._get_traced_variables(model)
                    if traced:
                        newline += '#ifdef HLS4ML_TRACE\n'
                        for _, var in traced:
                            pipe_name = self._get_trace_pipe_name(var)
                            newline += f'class {pipe_name}ID;\n'
                            newline += (
                                f'using {pipe_name} = sycl::ext::altera::experimental::pipe<{pipe_name}ID, '
                                f'{var.type.name}, {self._get_trace_pipe_size(var)}, PipeProps>;\n'
                            )
                        newline += '#endif\n'

                # Simply copy line, if no inserts are required
                else:
                    newline = line

                fout.write(newline)

    def write_defines(self, model):
        """Write the C++ type definitions file (defines.h)

        Args:
            model (ModelGraph): the hls4ml model.
        """
        filedir = os.path.dirname(os.path.abspath(__file__))
        with (
            open(os.path.join(filedir, '../templates/altera/firmware/defines.h')) as f,
            open(f'{model.config.get_output_dir()}/src/firmware/defines.h', 'w') as fout,
        ):
            for line in f.readlines():
                if '// hls-fpga-machine-learning insert layer-precision' in line:
                    newline = line
                    all_precision = OrderedDict()
                    for layer in model.get_layers():
                        layer_precision = layer.get_layer_precision()
                        for type_name, type_var in layer_precision.items():
                            # Ensure that layer's types doesn't override existing types
                            # This can happen in case of InplaceVariable types
                            if type_name not in all_precision:
                                all_precision[type_name] = type_var
                    for used_type in all_precision.values():
                        newline += used_type.definition_cpp()

                else:
                    newline = line
                fout.write(newline)

    def write_parameters(self, model):
        """Write the C++ layer config file (parameters.h)

        Args:
            model (ModelGraph): the hls4ml model.
        """
        filedir = os.path.dirname(os.path.abspath(__file__))
        with (
            open(os.path.join(filedir, '../templates/altera/firmware/parameters.h')) as f,
            open(f'{model.config.get_output_dir()}/src/firmware/parameters.h', 'w') as fout,
        ):
            for line in f.readlines():
                if '// hls-fpga-machine-learning insert includes' in line:
                    newline = line
                    includes = set(sum((layer.get_attr('include_header', []) for layer in model.get_layers()), []))
                    if model.config.get_config_value('IOType') == 'io_stream' and self._get_traced_variables(model):
                        includes.add('nnet_utils/nnet_stream.h')  # for clone_stream
                    for include in sorted(includes):
                        newline += '#include "%s"\n' % include

                # some configs hold their weights so include them here, this also keeps them out of the bridge
                # external banks are in myproject.cpp
                elif '// hls-fpga-machine-learning insert weights' in line:
                    newline = line
                    model_brams = [var for var in model.get_weight_variables() if var.storage.lower() == 'bram']
                    for layer in model.get_layers():
                        for w in layer.get_weights():
                            if w not in model_brams and w.storage != 'external':
                                newline += f'#include "weights/{w.name}.h"\n'

                elif '// hls-fpga-machine-learning insert layer-config' in line:
                    newline = line
                    external = get_external_parameters(model)
                    if external:
                        # The layer configs name the types of external parameters, which are only defined with the kernel
                        namespace = self._get_namespace(model)
                        newline += f'namespace {namespace} {{\n'
                        for w in external:
                            newline += f'struct {get_external_type(w)};\n'
                        newline += '}\n'
                        newline += f'using namespace {namespace};\n\n'
                    for layer in model.get_layers():
                        config = layer.get_attr('config_cpp', None)
                        if config:
                            newline += config + '\n'

                elif '// hls-fpga-machine-learning insert softmax tables' in line:
                    newline = line
                    for layer in model.get_layers():
                        if isinstance(layer, Softmax):
                            newline += f'#include "nnet_utils/activation_tables/{layer.name}_exp_table.h"\n'
                            newline += f'#include "nnet_utils/activation_tables/{layer.name}_inv_table.h"\n'

                else:
                    newline = line
                fout.write(newline)

    def write_weights(self, model):
        """Write the weights into header files

        Args:
            model (ModelGraph): the hls4ml model.
        """
        for layer in model.get_layers():
            for weights in layer.get_weights():
                self.print_array_to_cpp(weights, layer, model.config.get_output_dir())

    def write_test_bench(self, model):
        """Write the testbench

        Args:
            model (ModelGraph): the hls4ml model.
        """
        # TODO - This function only works with one model input
        # (NOT one data point - it works as expected with multiple data points)

        # copy the exception handler
        filedir = os.path.dirname(os.path.abspath(__file__))
        srcpath = os.path.join(filedir, '../templates/altera/exception_handler.hpp')
        dstpath = f'{model.config.get_output_dir()}/src/exception_handler.hpp'
        copyfile(srcpath, dstpath)

        project_name = model.config.get_project_name()
        model_inputs = model.get_input_variables()
        model_outputs = model.get_output_variables()
        model_brams = [var for var in model.get_weight_variables() if var.storage.lower() == 'bram']

        if len(model_brams) != 0:
            raise NotImplementedError('Weights on the interface is currently not supported')

        if len(model_inputs) != 1 or len(model_outputs) != 1:
            print('The testbench supports only single input arrays and single output arrays.')
            print('Please modify it before using it.')

        if not os.path.exists(f'{model.config.get_output_dir()}/tb_data/'):
            os.mkdir(f'{model.config.get_output_dir()}/tb_data/')

        input_data = model.config.get_config_value('InputData')
        output_predictions = model.config.get_config_value('OutputPredictions')

        if input_data:
            if input_data[-3:] == 'dat':
                copyfile(input_data, f'{model.config.get_output_dir()}/tb_data/tb_input_features.dat')
            else:
                self.__make_dat_file(input_data, f'{model.config.get_output_dir()}/tb_data/tb_input_features.dat')

        if output_predictions:
            if output_predictions[-3:] == 'dat':
                copyfile(output_predictions, f'{model.config.get_output_dir()}/tb_data/tb_output_predictions.dat')
            else:
                self.__make_dat_file(
                    output_predictions, f'{model.config.get_output_dir()}/tb_data/tb_output_predictions.dat'
                )

        with (
            open(os.path.join(filedir, '../templates/altera/myproject_test.cpp')) as f,
            open(f'{model.config.get_output_dir()}/src/{project_name}_test.cpp', 'w') as fout,
        ):
            for line in f.readlines():
                indent = ' ' * (len(line) - len(line.lstrip(' ')))

                if 'myproject' in line:
                    newline = line.replace('myproject', project_name)
                elif 'MyProject' in line:
                    newline = line.replace('MyProject', convert_to_pascal_case(project_name))

                elif '// hls-fpga-machine-learning insert bram' in line:
                    newline = line
                    for bram in model_brams:
                        newline += f'#include "firmware/weights/{bram.name}.h"\n'
                elif '// hls-fpga-machine-learning insert zero' in line:
                    newline = line
                    inp = model_inputs[0]
                    newline += indent + f'float vals[{inp.size_cpp()}]; \n'
                    newline += indent + f'for (int j = 0 ; j < {inp.size_cpp()} ; j++) {{\n'
                    newline += indent + '    vals[j] = 0.0; \n'
                    newline += indent + '}\n'
                    newline += indent + f'nnet::convert_data<float, {inp.pipe_name}, {inp.size_cpp()}>(q, vals);\n'
                elif '// hls-fpga-machine-learning insert data' in line:
                    newline = line
                    inp = model_inputs[0]
                    newline += indent + f'float vals[{inp.size_cpp()}]; \n'
                    newline += indent + f'for (int j = 0 ; j < {inp.size_cpp()} ; j++) {{\n'
                    newline += indent + '    vals[j] = in[j]; \n'
                    newline += indent + '}\n'
                    newline += indent + f'nnet::convert_data<float, {inp.pipe_name}, {inp.size_cpp()}>(q, vals);\n'
                elif '// hls-fpga-machine-learning convert output' in line:
                    newline = line
                    out = model_outputs[0]
                    newline += indent + f'float outputs[{out.size_cpp()}];\n'
                    newline += indent + f'nnet::convert_data_back<{out.pipe_name}, float, {out.size_cpp()}>(q, outputs);\n'
                else:
                    newline = line

                fout.write(newline)

    def write_bridge(self, model):
        """Write the Python-C++ bridge (myproject_bridge.cpp)

        Args:
            model (ModelGraph): the hls4ml model.
        """
        project_name = model.config.get_project_name()
        stamp = model.config.get_config_value('Stamp')
        model_inputs = model.get_input_variables()
        model_outputs = model.get_output_variables()
        model_brams = [var for var in model.get_weight_variables() if var.storage.lower() == 'bram']
        # model brambs aren't actually supported yet
        external = get_external_parameters(model)
        banks = model.config.get_config_value('ParameterBanks', 1)
        kernel_cls = convert_to_pascal_case(project_name)

        # io_type = model.config.get_config_value('IOType')
        indent = '    '

        filedir = os.path.dirname(os.path.abspath(__file__))
        with (
            open(os.path.join(filedir, '../templates/altera/myproject_bridge.cpp')) as f,
            open(f'{model.config.get_output_dir()}/src/{project_name}_bridge.cpp', 'w') as fout,
        ):
            for line in f.readlines():
                if 'MYPROJECT' in line:
                    newline = line.replace('MYPROJECT', format(project_name.upper()))

                elif 'myproject' in line:
                    newline = line.replace('myproject', format(project_name))

                elif 'MyProject' in line:
                    newline = line.replace('MyProject', convert_to_pascal_case(project_name))

                elif '// hls-fpga-machine-learning insert bram' in line:
                    newline = line
                    for bram in model_brams:
                        newline += f'#include "firmware/weights/{bram.name}.h"\n'
                    if external:
                        newline += '#include "firmware/nnet_utils/nnet_external_parameters.h"\n'

                # Loading and inference share one queue, so that both use the same device_global parameter memories
                elif '// hls-fpga-machine-learning insert external parameters' in line:
                    newline = ''
                    if external:
                        newline += f'static int {project_name}_bank = 0;\n\n'
                        newline += f'static sycl::queue &{project_name}_queue() {{\n'
                        newline += indent + 'static sycl::queue q(sycl::ext::altera::fpga_emulator_selector_v, '
                        newline += 'fpga_tools::exception_handler,\n'
                        newline += indent * 5 + 'sycl::property::queue::enable_profiling{});\n'
                        newline += indent + 'return q;\n'
                        newline += '}\n\n'
                        newline += f'class {kernel_cls}ClassLoad_{stamp};\n\n'
                        newline += f'void {project_name}_load_parameters(int bank, double *values) {{\n'
                        newline += indent + f'sycl::queue &q = {project_name}_queue();\n'
                        bank_arg = ', bank' if banks > 1 else ''
                        newline += (
                            indent
                            + f'q.single_task<{kernel_cls}ClassLoad_{stamp}>'
                            + f'({kernel_cls}{{nnet::mode_load_parameters{bank_arg}}});\n'
                        )
                        offset = 0
                        for w in external:
                            newline += (
                                indent
                                + f'nnet::write_parameters<{w.type.name}::value_type, {w.data_length}, ParameterLoadPipe>'
                                + f'(q, values + {offset});\n'
                            )
                            offset += w.data_length
                        newline += indent + 'q.wait();\n'
                        newline += '}\n\n'
                        if banks > 1:
                            newline += f'void {project_name}_select_bank(int bank) {{ {project_name}_bank = bank; }}\n\n'

                elif external and 'static sycl::queue q(' in line:
                    newline = indent + f'sycl::queue &q = {project_name}_queue();\n'

                elif '// hls-fpga-machine-learning insert class def' in line:
                    dtype = line.split('#', 1)[1].strip()
                    newline = f'class {convert_to_pascal_case(project_name)}Class{dtype.capitalize()}_{stamp};\n'

                elif '// hls-fpga-machine-learning insert header' in line:
                    dtype = line.split('#', 1)[1].strip()
                    inputs_str = ', '.join([f'{dtype} {i.name}[{i.size_cpp()}]' for i in model_inputs])
                    outputs_str = ', '.join([f'{dtype} {o.name}[{o.size_cpp()}]' for o in model_outputs])

                    newline = ''
                    newline += indent + inputs_str + ',\n'
                    newline += indent + outputs_str + '\n'

                elif '// hls-fpga-machine-learning insert wrapper' in line:
                    dtype = line.split('#', 1)[1].strip()
                    newline = ''

                    if external:
                        bank_arg = f', {project_name}_bank' if banks > 1 else ''
                        kernel_args = f'nnet::mode_infer{bank_arg}'
                    else:
                        kernel_args = ''
                    newline += (
                        indent
                        + f'q.single_task<{convert_to_pascal_case(project_name)}Class{dtype.capitalize()}_{stamp}>'
                        + f'({convert_to_pascal_case(project_name)}{{{kernel_args}}});\n'
                    )

                    for i in model_inputs:
                        newline += indent + f'nnet::convert_data<{dtype}, {i.pipe_name}, {i.size_cpp()}>(q, {i.name});\n'

                    # In io_parallel the kernel writes the trace pipes in layer order before the outputs, so read them in
                    # that order. In io_stream both the trace pipes and the output pipes must hold a whole tensor (see
                    # _get_trace_pipe_size and _get_interface_pipe_size). Otherwise the kernel could block on a full pipe
                    # while the host waits for a different one.
                    traced = self._get_traced_variables(model)
                    if traced:
                        newline += '#ifdef HLS4ML_TRACE\n'
                        for layer, var in traced:
                            newline += (
                                indent + f'nnet::collect_trace_data<{self._get_trace_pipe_name(var)}, {dtype}, '
                                f'{var.size_cpp()}>(q, "{layer.name}");\n'
                            )
                        newline += '#endif\n'

                    for o in model_outputs:
                        newline += (
                            indent + f'nnet::convert_data_back<{o.pipe_name}, {dtype}, {o.size_cpp()}>(q, {o.name});\n'
                        )
                    newline += '\n'
                    newline += indent + 'q.wait();\n'

                elif '// hls-fpga-machine-learning insert trace_outputs' in line:
                    newline = ''
                    for layer, var in self._get_traced_variables(model):
                        newline += (
                            indent
                            + 'nnet::trace_outputs->insert(std::pair<std::string, void *>('
                            + f'"{layer.name}", (void *) malloc({var.size_cpp()} * element_size)));\n'
                        )

                else:
                    newline = line
                fout.write(newline)

    def write_build_script(self, model):
        """Write the build scripts (Makefile, build_lib.sh)

        Args:
            model (ModelGraph): the hls4ml model.
        """

        # Makefile
        filedir = os.path.dirname(os.path.abspath(__file__))
        device = model.config.get_config_value('Part')
        period = model.config.get_config_value('ClockPeriod')
        hyper = model.config.get_config_value('HyperoptHandshake')
        external = get_external_parameters(model)
        with (
            open(os.path.join(filedir, '../templates/altera/CMakeLists.txt')) as f,
            open(f'{model.config.get_output_dir()}/CMakeLists.txt', 'w') as fout,
        ):
            for template_line in f.readlines():
                line = template_line.replace('myproject', model.config.get_project_name())
                line = line.replace('mystamp', model.config.get_config_value('Stamp'))

                if 'set(FPGA_DEVICE' in line:
                    line = f'    set(FPGA_DEVICE "{device}")\n'

                if 'set(USER_FPGA_FLAGS' in line:
                    line += f'set(USER_FPGA_FLAGS -Xsclock={period}ns; ${{USER_FPGA_FLAGS}})\n'
                    if not hyper:
                        line += 'set(USER_FPGA_FLAGS -Xsoptimize=latency; ${USER_FPGA_FLAGS})\n'

                # Initializing the external parameter memories needs C++20, and the nesting depth must exceed the
                # number of initial values
                if 'set(USER_FLAGS' in line and external:
                    depth = max(256, max(w.data_length for w in external) + 1)
                    line += f'set(USER_FLAGS -std=c++20 -fbracket-depth={depth} ${{USER_FLAGS}})\n'
                if 'set(LIBRARY_COMPILE_FLAGS' in line and self._get_traced_variables(model):
                    line += 'list(APPEND LIBRARY_COMPILE_FLAGS -DHLS4ML_TRACE)\n'

                fout.write(line)

    def write_nnet_utils(self, model):
        """Copy the nnet_utils, AP types headers and any custom source to the project output directory

        Args:
            model (ModelGraph): the hls4ml model.
        """

        # nnet_utils
        filedir = os.path.dirname(os.path.abspath(__file__))

        srcpath = os.path.join(filedir, '../templates/altera/firmware/nnet_utils/')
        dstpath = f'{model.config.get_output_dir()}/src/firmware/nnet_utils/'

        if not os.path.exists(dstpath):
            os.mkdir(dstpath)

        headers = [os.path.basename(h) for h in glob.glob(srcpath + '*.h')]

        for h in headers:
            copyfile(srcpath + h, dstpath + h)

        # custom source
        filedir = os.path.dirname(os.path.abspath(__file__))

        custom_source = get_backend('Altera').get_custom_source()
        for dst, srcpath in custom_source.items():
            dstpath = f'{model.config.get_output_dir()}/src/firmware/{dst}'
            copyfile(srcpath, dstpath)

    def __get_table_size(self, model, activation, size_attr_name='table_size'):
        for layer in model.get_layers():
            if (
                layer.get_attr('activation') == activation or layer.get_attr('recurrent_activation') == activation
            ) and layer.get_attr(size_attr_name) is not None:
                return int(layer.get_attr(size_attr_name))
        return 1024

    def __get_table_header(self, table_name, table_size, table_type='table_t'):
        table_header = f'static const typename CONFIG_T::{table_type} {table_name}[{table_size}] = {{'
        return table_header

    def __write_elu_table(self, model, path):
        table_name = 'elu_table'
        table_size = self.__get_table_size(model, 'elu')

        h_file = open(f'{path}/{table_name}.tb', 'w')
        h_file.write(self.__get_table_header(table_name, table_size))

        sep = ''
        for i in range(table_size):
            in_val = -8.0 * i / float(table_size)
            real_val = np.exp(in_val) - 1.0
            h_file.write(sep + str(real_val))
            sep = ', '

        h_file.write('};\n')
        h_file.close()

    def __write_sigmoid_table(self, model, path):
        MAX_VALUE = 8
        MIN_VALUE = 0

        table_name = 'sigmoid_table'
        table_size = self.__get_table_size(model, 'sigmoid')

        h_file = open(f'{path}/{table_name}.tb', 'w')
        h_file.write(self.__get_table_header(table_name, table_size))

        sep = ''
        for i in range(int(table_size)):
            in_val = (
                i * (MAX_VALUE - MIN_VALUE) / float(table_size)
                + (MAX_VALUE - MIN_VALUE) / (float(table_size) * 2)
                + MIN_VALUE
            )
            real_val = 1.0 / (1 + np.exp(-in_val))
            if real_val >= 0.5:
                h_file.write(sep + str(real_val))
                sep = ', '

        h_file.write('};\n')
        h_file.close()

    def __write_tanh_table(self, model, path):
        MAX_VALUE = 4
        MIN_VALUE = 0

        table_name = 'tanh_table'
        table_size = self.__get_table_size(model, 'tanh')

        h_file = open(f'{path}/{table_name}.tb', 'w')
        h_file.write(self.__get_table_header(table_name, table_size))

        sep = ''
        for i in range(table_size):
            in_val = (
                i * (MAX_VALUE - MIN_VALUE) / float(table_size)
                + (MAX_VALUE - MIN_VALUE) / (float(table_size) * 2)
                + MIN_VALUE
            )
            real_val = np.tanh(in_val)
            if real_val >= 0:
                h_file.write(sep + str(real_val))
                sep = ', '

        h_file.write('};\n')
        h_file.close()

    def __write_softplus_table(self, model, path):
        table_name = 'softplus_table'
        table_size = self.__get_table_size(model, 'softplus')

        h_file = open(f'{path}/{table_name}.tb', 'w')
        h_file.write(self.__get_table_header(table_name, table_size))

        sep = ''
        for i in range(table_size):
            in_val = 2 * 8.0 * (i - float(table_size) / 2.0) / float(table_size)
            real_val = np.log(np.exp(in_val) + 1.0)
            h_file.write(sep + str(real_val))
            sep = ', '

        h_file.write('};\n')
        h_file.close()

    def __write_softsign_table(self, model, path):
        MAX_VALUE = 8
        MIN_VALUE = 0
        table_name = 'softsign_table'
        table_size = self.__get_table_size(model, 'softsign')

        h_file = open(f'{path}/{table_name}.tb', 'w')
        h_file.write(self.__get_table_header(table_name, table_size))

        sep = ''
        for i in range(table_size):
            in_val = (
                i * (MAX_VALUE - MIN_VALUE) / float(table_size)
                + (MAX_VALUE - MIN_VALUE) / (float(table_size) * 2)
                + MIN_VALUE
            )

            real_val = in_val / (np.fabs(in_val) + 1.0)
            if real_val >= 0:
                h_file.write(sep + str(real_val))
                sep = ', '

        h_file.write('};\n')
        h_file.close()

    def __write_selu_table(self, model, path):
        table_name = 'selu_table'
        table_size = self.__get_table_size(model, 'selu')

        h_file = open(f'{path}/{table_name}.tb', 'w')
        h_file.write(self.__get_table_header(table_name, table_size))

        sep = ''
        for i in range(table_size):
            in_val = -8.0 * i / float(table_size)
            real_val = 1.0507009873554804934193349852946 * (1.6732632423543772848170429916717 * (np.exp(in_val) - 1.0))
            h_file.write(sep + str(real_val))
            sep = ', '

        h_file.write('};\n')
        h_file.close()

    def __write_softmax_tables(self, model, path):
        for layer in model.get_layers():
            if not isinstance(layer, Softmax):
                continue

            implementation = layer.get_attr('implementation')

            for table_kind in ('exp', 'inv'):
                table_name = f'{layer.name}_{table_kind}_table'
                table_size = int(layer.get_attr(f'{table_kind}_table_size'))

                with open(f'{path}/{table_name}.h', 'w') as h_file:
                    h_file.write(f'#ifndef {table_name.upper()}_H_\n')
                    h_file.write(f'#define {table_name.upper()}_H_\n\n')
                    h_file.write(
                        f'static constexpr nnet::array<{layer.get_attr(f"{table_kind}_table_t").name},{table_size}> '
                        f'{table_name} = {{'
                    )

                    sep = ''
                    N = ceil_log2(table_size)

                    if implementation == 'stable':
                        ac_type = layer.get_attr('inp_norm_t' if table_kind == 'exp' else 'inv_inp_t')
                        fp_bits = ac_type.precision.integer + ac_type.precision.fractional
                        fp_integer = ac_type.precision.integer

                        # Guard mainly for development, this path is not meant to be taken as-is
                        if N > fp_bits:
                            raise Exception('Table size is bigger than what precision allows')

                        # The table input is non-negative, so its bits are read as unsigned. A bit-exact (HGQ) layer
                        # whose quantizer wraps keeps a sign bit instead, and its table has to follow it
                        fp_signed = ac_type.precision.signed and layer.get_attr('_bit_exact', False)
                        table_min = layer.get_attr(f'{table_kind}_table_t').precision.min
                        table_max = layer.get_attr(f'{table_kind}_table_t').precision.max
                        half_prec = 2.0 ** (fp_integer - N - 1) if N < fp_bits else 0.0

                        if table_kind == 'exp':
                            scale = (
                                layer.attributes['exp_scale']
                                if ('exp_scale' in layer.attributes and layer.attributes['exp_scale'] is not None)
                                else 1.0
                            )

                        for i in range(table_size):
                            # The index is the top N bits of the input
                            x = i * 2.0 ** (fp_integer - N)
                            if fp_signed and i >= table_size // 2:
                                x -= 2.0**fp_integer

                            if table_kind == 'exp':
                                # Bucket midpoint; (x_max - x) == 0 is handled exactly by the kernel
                                x += half_prec
                                # A wrapped (negative) input saturates the table; cap the argument so exp cannot overflow
                                real_val = math.exp(min(-(x * scale), 700.0))
                            else:
                                # No midpoint for a sum of exactly 1, when only the maximum contributes
                                if half_prec and x != 1.0:
                                    x += half_prec
                                real_val = 1.0 / x if x != 0 else table_max

                            real_val = min(max(real_val, table_min), table_max)

                            h_file.write(sep + str(real_val))
                            sep = ', '

                    elif implementation == 'latency':
                        if table_kind == 'exp':
                            ac_type = layer.get_input_variable().type
                        else:
                            ac_type = layer.get_attr('inv_inp_t')

                        fp_bits = ac_type.precision.integer + ac_type.precision.fractional
                        fp_integer = ac_type.precision.integer
                        fp_signed = ac_type.precision.signed

                        for i in range(table_size):
                            f = FixedPointEmulator(fp_bits, fp_integer, signed=fp_signed)
                            f.set_msb_bits(uint_to_binary(i, N))
                            real_val = f.exp_float() if table_kind == 'exp' else f.inv_float()
                            h_file.write(sep + str(real_val))
                            sep = ', '

                    elif implementation == 'argmax':
                        # Dummy values, argmax does not use the tables but the config still references them
                        h_file.write(', '.join(['0'] * table_size))

                    else:  # legacy
                        for i in range(table_size):
                            if table_kind == 'exp':
                                in_val = 2 * 8.0 * (i - float(table_size) / 2.0) / float(table_size)
                                real_val = np.exp(in_val)
                            else:
                                in_val = 64.0 * i / float(table_size)
                                real_val = 1.0 / in_val if in_val > 0.0 else 0

                            h_file.write(sep + str(real_val))
                            sep = ', '

                    h_file.write('};\n\n')
                    h_file.write('#endif')

    def write_activation_tables(self, model):
        """Write the lookup tables for activation functions

        Args:
            model (ModelGraph): the hls4ml model.
        """
        # Output path
        dstpath = f'{model.config.get_output_dir()}/src/firmware/nnet_utils/activation_tables'
        if not os.path.exists(dstpath):
            os.mkdir(dstpath)

        # Tables
        # TODO - Only write tables needed by model, not all of them
        self.__write_elu_table(model, dstpath)
        self.__write_sigmoid_table(model, dstpath)
        self.__write_tanh_table(model, dstpath)
        self.__write_softplus_table(model, dstpath)
        self.__write_softsign_table(model, dstpath)
        self.__write_selu_table(model, dstpath)
        self.__write_softmax_tables(model, dstpath)

    def write_generated_code(self, model):
        """Write the generated code (nnet_code_gen.h)

        Args:
            model (ModelGraph): the hls4ml model.
        """
        path = f'{model.config.get_output_dir()}/src/firmware/nnet_utils/nnet_code_gen.h'
        f = open(path)
        contents = f.readlines()
        f.close()
        f = open(path, 'w')
        namespace = model.config.get_writer_config().get('Namespace', None)

        for line in contents:
            if '// hls4ml insert code' in line:
                newline = line
                for layer in model.get_layers():
                    for generated_code in layer.code.values():
                        newline += str(generated_code)
            else:
                newline = line
            if namespace is not None:
                if 'namespace nnet' in newline:
                    newline = newline.replace('namespace nnet', f'namespace {namespace}')
            f.write(newline)
        f.close()

    def write_yml(self, model):
        """Write the config to the YAML file

        Args:
            model (ModelGraph): the hls4ml model.
        """

        def keras_model_representer(dumper, keras_model):
            model_path = model.config.get_output_dir() + '/keras_model.keras'
            keras_model.save(model_path)
            return dumper.represent_scalar('!keras_model', model_path)

        try:
            from tensorflow.keras import Model as KerasModel

            yaml.add_multi_representer(KerasModel, keras_model_representer)
        except Exception:
            pass

        class ConfigDumper(yaml.Dumper):
            pass

        # Tuples, such as the names of external parameters, would otherwise get a tag that yaml.safe_load rejects
        ConfigDumper.add_representer(tuple, yaml.Dumper.represent_list)

        with open(model.config.get_output_dir() + '/' + config_filename, 'w') as file:
            yaml.dump(model.config.config, file, Dumper=ConfigDumper)

    def write_tar(self, model):
        """Write the generated project as a .tar.gz archive

        Args:
            model (ModelGraph): the hls4ml model.
        """

        if model.config.get_writer_config().get('WriteTar', False):
            tar_path = model.config.get_output_dir() + '.tar.gz'
            if os.path.exists(tar_path):
                os.remove(tar_path)
            with tarfile.open(model.config.get_output_dir() + '.tar.gz', mode='w:gz') as archive:
                archive.add(model.config.get_output_dir(), recursive=True)

    def write_hls(self, model):
        self.write_project_dir(model)
        self.write_project_cpp(model)
        self.write_project_header(model)
        self.write_weights(model)
        self.write_defines(model)
        self.write_parameters(model)
        self.write_test_bench(model)
        self.write_bridge(model)
        self.write_build_script(model)
        self.write_nnet_utils(model)
        self.write_activation_tables(model)
        self.write_generated_code(model)
        self.write_yml(model)
        self.write_tar(model)
