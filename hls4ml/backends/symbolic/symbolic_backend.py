import os
import sys

from hls4ml.backends import FPGABackend
from hls4ml.model.flow import register_flow
from hls4ml.report import parse_vivado_report


class SymbolicExpressionBackend(FPGABackend):
    def __init__(self):
        super().__init__('SymbolicExpression')
        self._register_flows()

    def _register_flows(self):
        vivado_types = [
            'vivado:transform_types',
        ]
        vivado_types_flow = register_flow('specific_types', vivado_types, requires=None, backend=self.name)

        validation_passes = [
            'check_supported_features',
            'symbolicexpression:validate_user_lookup_table',
        ]
        validation_flow = register_flow('validation', validation_passes, requires=None, backend=self.name)

        template_flow = register_flow('apply_templates', self._get_layer_templates, requires=None, backend=self.name)

        writer_passes = ['make_stamp', 'symbolicexpression:write_hls']
        self._writer_flow = register_flow('write', writer_passes, requires=['vivado:ip'], backend=self.name)

        ip_flow_requirements = [vivado_types_flow, validation_flow, template_flow]
        ip_flow_requirements = list(filter(None, ip_flow_requirements))

        self._default_flow = register_flow('ip', None, requires=ip_flow_requirements, backend=self.name)

    def get_default_flow(self):
        return self._default_flow

    def get_writer_flow(self):
        return self._writer_flow

    def create_initial_config(
        self,
        part='xcvu9p-flga2577-2-e',
        clock_period=5,
        clock_uncertainty=None,
        io_type='io_parallel',
        compiler='vitis_hls',
        hls_include_path=None,
        hls_libs_path=None,
    ):
        config = {}

        config['Part'] = part if part is not None else 'xcvu13p-flga2577-2-e'
        config['ClockPeriod'] = clock_period if clock_period is not None else 5
        config['ClockUncertainty'] = clock_uncertainty
        config['IOType'] = io_type if io_type is not None else 'io_parallel'
        config['Compiler'] = compiler if compiler is not None else 'vitis_hls'
        if config['ClockUncertainty'] is None:
            if config['Compiler'] == 'vivado_hls':
                config['ClockUncertainty'] = '12.5%'
            else:
                config['ClockUncertainty'] = '27%'

        if not all([hls_include_path, hls_libs_path]):
            # Try to infer the include path from the compiler path
            binary = compiler
            bin_path = os.popen(f'command -v {binary}').read().strip()
            if not bin_path and compiler == 'vitis_hls':
                # Vitis 2025.1 and later have no vitis_hls, the files are next to vitis-run instead
                binary = 'vitis-run'
                bin_path = os.popen(f'command -v {binary}').read().strip()
            tool_path = '/opt/Xilinx/Vivado/2020.1' if compiler == 'vivado_hls' else '/opt/Xilinx/Vitis_HLS/2024.1'
            if hls_include_path is None:
                hls_include_path = bin_path.replace(f'/bin/{binary}', '/include')
                if not os.path.exists(hls_include_path + '/hls_math.h'):
                    raise Exception(
                        f'{compiler} header files not found. Make sure you pass the proper path '
                        f'to the "include" directory (for example "{tool_path}/include").'
                    )
            elif hls_include_path == '':
                print(
                    'No HLS include path provided, using HLS math functions from Python (i.e., predict()) will not work. '
                    'Consider using only LUT approximations.'
                )
            if hls_libs_path is None:
                hls_libs_path = bin_path.replace(f'/bin/{binary}', '/lnx64')
                if not os.path.exists(hls_libs_path + '/lib/csim/libhlsmc++-GCC46.so'):
                    raise Exception(
                        f'{compiler} libraries not found. Make sure you pass the proper path '
                        f'to the "lnx64" directory (for example "{tool_path}/lnx64").'
                    )
        config['HLSIncludePath'] = hls_include_path
        config['HLSLibsPath'] = hls_libs_path
        config['HLSConfig'] = {}

        return config

    def build(self, model, reset=False, csim=True, synth=True, cosim=False, validation=False, export=False, vsynth=False):
        compiler = model.config.get_config_value('Compiler')

        curr_dir = os.getcwd()
        os.chdir(model.config.get_output_dir())

        if compiler == 'vitis_hls':
            if 'linux' in sys.platform:
                found = os.system('command -v vitis-run > /dev/null') == 0
                if not found:
                    raise Exception('Vitis HLS installation not found. Make sure "vitis-run" is on PATH.')

            build_opts = (
                'array set opt {\n'
                f'    reset      {int(reset)}\n'
                f'    csim       {int(csim)}\n'
                f'    synth      {int(synth)}\n'
                f'    cosim      {int(cosim)}\n'
                f'    validation {int(validation)}\n'
                f'    export     {int(export)}\n'
                f'    vsynth     {int(vsynth)}\n'
                f'    fifo_opt   0\n'
                '}\n'
            )
            with open('build_opt.tcl', 'w') as f:
                f.write(build_opts)
            os.system('vitis-run --tcl build_prj.tcl --mode hls')
        else:
            if 'linux' in sys.platform:
                found = os.system('command -v vivado_hls > /dev/null')
                if found != 0:
                    raise Exception('Vivado HLS installation not found. Make sure "vivado_hls" is on PATH.')

            vivado_cmd = (
                f'vivado_hls -f build_prj.tcl "reset={reset} '
                f'csim={csim} '
                f'synth={synth} '
                f'cosim={cosim} '
                f'validation={validation} '
                f'export={export} '
                f'vsynth={vsynth}"'
            )
            os.system(vivado_cmd)

        os.chdir(curr_dir)

        return parse_vivado_report(model.config.get_output_dir())
