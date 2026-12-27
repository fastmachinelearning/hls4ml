import os

from hls4ml.backends import FPGABackend, get_backend
from hls4ml.model.flow import register_flow


class SymbolicExpressionBackend(FPGABackend):
    def __init__(self):
        super().__init__('SymbolicExpression')
        self._register_flows()

    def _register_flows(self):
        vitis_types = [
            'vitis:transform_types',
        ]
        vitis_types_flow = register_flow('specific_types', vitis_types, requires=None, backend=self.name)

        validation_passes = [
            'check_supported_features',
            'symbolicexpression:validate_user_lookup_table',
        ]
        validation_flow = register_flow('validation', validation_passes, requires=None, backend=self.name)

        template_flow = register_flow('apply_templates', self._get_layer_templates, requires=None, backend=self.name)

        writer_passes = ['make_stamp', 'symbolicexpression:write_hls']
        self._writer_flow = register_flow('write', writer_passes, requires=['vitis:ip'], backend=self.name)

        ip_flow_requirements = [vitis_types_flow, validation_flow, template_flow]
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
        hls_include_path=None,
        hls_libs_path=None,
    ):
        config = {}

        config['Part'] = part if part is not None else 'xcvu13p-flga2577-2-e'
        config['ClockPeriod'] = clock_period if clock_period is not None else 5
        config['ClockUncertainty'] = clock_uncertainty if clock_uncertainty is not None else '27%'
        config['IOType'] = io_type if io_type is not None else 'io_parallel'

        if not all([hls_include_path, hls_libs_path]):
            # Try to infer the include path from the location of Vitis HLS
            binary = 'vitis_hls'
            bin_path = os.popen(f'command -v {binary}').read().strip()
            if not bin_path:
                # Vitis 2025.1 and later have no vitis_hls, the files are next to vitis-run instead
                binary = 'vitis-run'
                bin_path = os.popen(f'command -v {binary}').read().strip()
            tool_path = '/opt/Xilinx/Vitis_HLS/2024.1'
            if hls_include_path is None:
                hls_include_path = bin_path.replace(f'/bin/{binary}', '/include')
                if not os.path.exists(hls_include_path + '/hls_math.h'):
                    raise Exception(
                        'Vitis HLS header files not found. Make sure you pass the proper path '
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
                        'Vitis HLS libraries not found. Make sure you pass the proper path '
                        f'to the "lnx64" directory (for example "{tool_path}/lnx64").'
                    )
        config['HLSIncludePath'] = hls_include_path
        config['HLSLibsPath'] = hls_libs_path
        config['HLSConfig'] = {}

        return config

    def build(self, model, **kwargs):
        """Build the project with Vitis HLS, as the Vitis backend does. See ``VitisBackend.build`` for the options."""
        return get_backend('Vitis').build(model, **kwargs)
