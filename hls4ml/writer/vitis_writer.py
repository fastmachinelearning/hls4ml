import glob
import os
from pathlib import Path
from shutil import copy, copyfile

from hls4ml.model.external_parameters import ExternalParameterManifest
from hls4ml.writer.vivado_writer import VivadoWriter


class VitisWriter(VivadoWriter):
    def __init__(self):
        super().__init__()

    def write_nnet_utils_overrides(self, model):
        ###################
        # nnet_utils
        ###################

        filedir = os.path.dirname(os.path.abspath(__file__))

        srcpath = os.path.join(filedir, '../templates/vitis/nnet_utils/')
        dstpath = f'{model.config.get_output_dir()}/firmware/nnet_utils/'

        headers = [os.path.basename(h) for h in glob.glob(srcpath + '*.h')]

        for h in headers:
            copy(srcpath + h, dstpath + h)

    def write_external_parameter_manifest(self, model):
        manifest = ExternalParameterManifest.from_model(model)
        if manifest.parameters:
            manifest.save(model.config.get_output_dir())

    def _bram_pragmas(self, brams):
        # one INTERFACE pragma per port: Vitis ignores the whole pragma if one of its ports is an array of size 1
        return [f'#pragma HLS INTERFACE bram port={b}' for b in brams] + [f'#pragma HLS STABLE variable={b}' for b in brams]

    def write_board_script_override(self, model):
        """
        Write the tcl scripts and kernel sources to create a Vitis IPI
        """

        ###################
        # project.tcl
        ###################

        prj_tcl_file = Path(f'{model.config.get_output_dir()}/project.tcl')
        with open(prj_tcl_file) as f:
            prj_tcl_contents = f.readlines()
            for line_num, line in enumerate(prj_tcl_contents):
                if 'set backend' in line:
                    prj_tcl_contents[line_num] = 'set backend "vitis"\n'
                if 'set clock_uncertainty' in line:
                    prj_tcl_contents[line_num] = 'set clock_uncertainty {}\n'.format(
                        model.config.get_config_value('ClockUncertainty', '27%')
                    )

        with open(prj_tcl_file, 'w') as f:
            f.writelines(prj_tcl_contents)

    def write_build_opts(self, model):
        filedir = Path(__file__).parent

        # build_opt.tcl
        srcpath = (filedir / '../templates/vitis/build_opt.tcl').resolve()
        dstpath = f'{model.config.get_output_dir()}/build_opt.tcl'
        copyfile(srcpath, dstpath)

    def write_build_prj_override(self, model):
        filedir = Path(__file__).parent

        # build_prj.tcl
        srcpath = (filedir / '../templates/vitis/build_prj.tcl').resolve()
        dstpath = f'{model.config.get_output_dir()}/build_prj.tcl'
        copyfile(srcpath, dstpath)

    def write_hls(self, model):
        """
        Write the HLS project. Calls the steps from VivadoWriter, adapted for Vitis
        """
        super().write_hls(model)
        self.write_external_parameter_manifest(model)
        self.write_nnet_utils_overrides(model)
        self.write_board_script_override(model)
        self.write_build_prj_override(model)
        self.write_build_opts(model)
        self.write_tar(model)
