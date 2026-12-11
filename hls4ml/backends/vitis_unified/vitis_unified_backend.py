import os
import re
import subprocess
import sys
import warnings
from glob import glob
from shutil import rmtree

from hls4ml.backends import VitisBackend
from hls4ml.backends.vitis_unified.vitis_unified_config import VitisUnifiedConfig
from hls4ml.backends.vitis_unified.vitis_unified_validation import (
    load_supported_boards,
    memory_config,
    validate_config,
)
from hls4ml.model.flow import register_flow
from hls4ml.report import parse_vitis_unified_report


class VitisUnifiedBackend(VitisBackend):
    def __init__(self, name='VitisUnified'):
        super().__init__(name=name)

    def build(
        self,
        model,
        reset=False,
        csim=False,
        synth=False,
        cosim=False,
        validation=False,
        export=False,
        vsynth=False,
        fifo_opt=False,
        bitfile=False,
        log_to_stdout=True,
        vitis_fifo_sizing=False,
        pnr=False,
    ):
        for name, value in [('validation', validation), ('export', export)]:
            if value:
                warnings.warn(f'{name} is not supported by the VitisUnified backend and is ignored.', stacklevel=2)

        # Place and route runs after Vivado synthesis
        vsynth = vsynth or pnr

        if fifo_opt and not cosim:
            warnings.warn('fifo_opt requires cosim to be enabled; cosim will be run automatically.', stacklevel=2)
            cosim = True

        if vitis_fifo_sizing and not cosim:
            warnings.warn('vitis_fifo_sizing requires cosim to be enabled; cosim will be run automatically.', stacklevel=2)
            cosim = True

        if cosim and not synth:
            warnings.warn('cosim requires synth to be enabled; synth will be run automatically.', stacklevel=2)
            synth = True

        output_dir = model.config.get_output_dir()
        writer = model.config.backend.writer

        # Vivado synthesis reads the Verilog of an earlier C synthesis, unless reset deletes it
        verilog_dir = os.path.join(writer.get_vitis_hls_exec_dir(model), 'hls', 'syn', 'verilog')
        if vsynth and not synth and (reset or not os.path.isdir(verilog_dir)):
            warnings.warn('vsynth requires the Verilog written by synth; synth will be run automatically.', stacklevel=2)
            synth = True

        if reset:
            # Remove the HLS project and the linked design, and the reports read from them
            for path in [
                writer.get_vitis_hls_exec_dir(model),
                os.path.join(writer.get_vitis_linker_dir(model), '_x'),
                os.path.join(output_dir, 'final_reports'),
            ]:
                rmtree(path, ignore_errors=True)
            xclbin = os.path.join(writer.get_vitis_linker_dir(model), f'{model.config.get_project_name()}.xclbin')
            if os.path.isfile(xclbin):
                os.remove(xclbin)
            for pattern in ['vivado_synth*.rpt', 'vivado_impl*.rpt']:
                for report_file in glob(os.path.join(output_dir, pattern)):
                    os.remove(report_file)

        csim_cfg = 'hls_kernel_config_csim.cfg'
        cosim_cfg = 'hls_kernel_config_cosim_fifo_sizing.cfg' if vitis_fifo_sizing else 'hls_kernel_config_cosim.cfg'
        # build command
        csynth_cmd = f'v++ -c --mode hls --config {csim_cfg} --work_dir vitis_unified_project'
        # util template (used in csim/cosim/package)
        util_command = 'vitis-run --mode hls --{op} --config {configPath} --work_dir vitis_unified_project'

        # command for each configuration
        vitis_hls_dir = writer.get_vitis_hls_dir(model)
        package_cmd = util_command.format(op='package', configPath=csim_cfg)
        cosim_cmd = util_command.format(op='cosim', configPath=cosim_cfg)
        csim_cmd = util_command.format(op='csim', configPath=csim_cfg)

        kerlink_cmd = './link_system.sh'
        kerlink_cwd = writer.get_vitis_linker_dir(model)

        commands = []
        if synth:
            commands.append(('csynth', csynth_cmd, vitis_hls_dir))
            commands.append(('package', package_cmd, vitis_hls_dir))

        if csim:
            commands.append(('csim', csim_cmd, vitis_hls_dir))

        if cosim or fifo_opt:
            commands.append(('cosim', cosim_cmd, vitis_hls_dir))

        if vsynth:
            axi_mode = model.config.get_config_value('VitisUnifiedConfig')['axi_mode']
            vsynth_cmd = (
                'vivado -mode batch -source vivado_synth.tcl -tclargs '
                f'src={os.path.relpath(verilog_dir, output_dir)} '
                f'top={model.config.get_project_name()}_{axi_mode} '
                f'part={model.config.get_config_value("Part")} '
                f'clock_period={writer._get_clock_period_ns(model)} '
                f'pnr={int(pnr)}'
            )
            commands.append(('vsynth', vsynth_cmd, output_dir))

        if bitfile:
            commands.append(('kerlink', kerlink_cmd, kerlink_cwd))

        if 'linux' in sys.platform:
            # The tools each step runs; the link script runs v++, vivado and xclbinutil
            step_tools = {
                'csynth': ['v++'],
                'package': ['vitis-run'],
                'csim': ['vitis-run'],
                'cosim': ['vitis-run'],
                'vsynth': ['vivado'],
                'kerlink': ['v++', 'vivado', 'xclbinutil'],
            }
            tools = dict.fromkeys(tool for task_name, _, _ in commands for tool in step_tools[task_name])
            for tool in tools:
                if os.system(f'command -v {tool} > /dev/null') != 0:
                    raise Exception(f'Vitis installation not found. Make sure "{tool}" is on PATH.')
        if bitfile and not os.environ.get('XILINX_VITIS'):
            raise Exception('XILINX_VITIS is not set. Source the Vitis settings64.sh before building the bitfile.')
        if bitfile:
            unified_config = VitisUnifiedConfig(model.config, model.get_input_variables(), model.get_output_variables())
            if unified_config.get_platform_generator_tcl() is None:
                platform = os.path.expandvars(unified_config.get_platform_path())
                unset = re.search(r'\$\{(\w+)\}', platform)
                if unset:
                    raise Exception(f'{unset.group(1)} is not set, but the platform path is rooted at it: {platform}')
                if not os.path.exists(platform):
                    raise Exception(f'Platform not found at {platform}.')

        for task_name, command, cwd in commands:
            stdout_log = os.path.join(output_dir, f'{task_name}_stdout.log')
            stderr_log = os.path.join(output_dir, f'{task_name}_stderr.log')
            stdout_target = None if log_to_stdout else open(stdout_log, 'w')
            stderr_target = None if log_to_stdout else open(stderr_log, 'w')

            try:
                process = subprocess.Popen(
                    command, shell=True, cwd=cwd, stdout=stdout_target, stderr=stderr_target, text=True
                )
                process.communicate()

                if process.returncode != 0:
                    raise Exception(f'Build failed for {model.config.get_project_name()} during task "{task_name}".')
            finally:
                if not log_to_stdout:
                    stdout_target.close()
                    stderr_target.close()

        report = parse_vitis_unified_report(output_dir)
        if bitfile and report and 'KernelClockMHz' in report:
            requested = 1000 / writer._get_clock_period_ns(model)
            print(f'Kernel clock in the .xclbin: {report["KernelClockMHz"]} MHz (clock_period asks for {requested:.0f} MHz)')
        return report

    def create_initial_config(
        self,
        board='zcu102',
        part=None,
        platform=None,
        clock_period=5,
        clock_uncertainty=None,
        io_type='io_stream',
        driver='python',
        input_type='float',
        output_type='float',
        in_stream_buf_size=128,
        out_stream_buf_size=128,
        axi_mode='axi_master',
        kernel_slr=None,
        **kwargs,
    ):
        supported_boards = load_supported_boards()
        validate_config(board, axi_mode, driver, input_type, output_type, supported_boards, platform, part)
        part = part or supported_boards[board]['part']
        if platform is not None:
            platform = os.path.abspath(os.path.expanduser(platform))

        config = super().create_initial_config(
            part=part, clock_period=clock_period, clock_uncertainty=clock_uncertainty, io_type=io_type, **kwargs
        )

        config['VitisUnifiedConfig'] = {}
        config['VitisUnifiedConfig']['Board'] = board
        config['VitisUnifiedConfig']['Platform'] = platform
        config['VitisUnifiedConfig']['axi_mode'] = axi_mode
        config['VitisUnifiedConfig']['in_stream_buf_size'] = in_stream_buf_size
        config['VitisUnifiedConfig']['out_stream_buf_size'] = out_stream_buf_size
        if kernel_slr not in (None, False) and not re.fullmatch(r'SLR\d', str(kernel_slr)):
            raise Exception(f'kernel_slr must be an SLR name such as "SLR1", or False, not {kernel_slr!r}')
        memory = memory_config(supported_boards.get(board, {}))
        if kernel_slr and memory.get('type') == 'DDR' and kernel_slr not in memory.get('slr_banks', {}):
            raise Exception(f'board "{board}" has no DDR bank in {kernel_slr}, use one of {list(memory["slr_banks"])}')
        config['VitisUnifiedConfig']['KernelSLR'] = kernel_slr

        config['VitisUnifiedConfig']['Driver'] = driver
        config['VitisUnifiedConfig']['InputDtype'] = input_type  # float, double or ap_fixed<a,b>
        config['VitisUnifiedConfig']['OutputDtype'] = output_type  # float, double or ap_fixed<a,b>

        if io_type != 'io_stream':
            raise Exception('io_type must be io_stream')

        return config

    def get_default_flow(self):
        return self._default_flow

    def get_writer_flow(self):
        return self._writer_flow

    def _register_flows(self):
        validation_passes = ['vitisunified:validate_config', 'vitisunified:validate_bram_weights']
        self._default_flow = register_flow('ip', validation_passes, requires=['vitis:ip'], backend=self.name)

        writer_passes = ['make_stamp', 'vitisunified:write_hls']
        self._writer_flow = register_flow('write', writer_passes, requires=[self._default_flow], backend=self.name)

        profiling_passes = (
            ['vitisunified:fifo_depth_optimization']
            + writer_passes
            + ['vitisunified:fifo_depth_optimization_profile', 'vitisunified:fifo_depth_optimization_post']
        )
        profiling_flow = register_flow(
            'fifo_depth_profiling', profiling_passes, requires=[self._default_flow], backend=self.name
        )
        register_flow('fifo_depth_optimization', writer_passes, requires=[profiling_flow], backend=self.name)

        advisor_passes = ['vitisunified:fifo_depth_optimization_advisor'] + writer_passes
        register_flow('fifo_depth_optimization_advisor', advisor_passes, requires=[self._default_flow], backend=self.name)
