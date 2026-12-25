#!/usr/bin/env python

import argparse
import os
import sys
import warnings

import yaml

import hls4ml

config_filename = 'hls4ml_config.yml'

hls4ml_description = """

        ╔╧╧╧╗────o
    hls ║ 4 ║ ml   - Machine learning inference in FPGAs
   o────╚╤╤╤╝
"""


def main():
    warnings.warn(
        'The hls4ml command line interface is deprecated and will be removed after hls4ml 1.4.0, together with the '
        'Keras 2 frontend and the Vivado backend. Use the Python API instead.',
        FutureWarning,
        stacklevel=2,
    )

    parser = argparse.ArgumentParser(description=hls4ml_description, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers()

    config_parser = subparsers.add_parser('config', help='Create a conversion configuration file')
    convert_parser = subparsers.add_parser('convert', help='Convert Keras or ONNX model to HLS')
    build_parser = subparsers.add_parser('build', help='Build generated HLS project')
    report_parser = subparsers.add_parser('report', help='Show synthesis report of an HLS project')

    config_parser.add_argument(
        '-m',
        '--model',
        help='Model file to convert (Keras .h5 or .json file, ONNX .onnx file, or TensorFlow .pb file)',
        default=None,
    )
    config_parser.add_argument(
        '-w', '--weights', help='Optional weights file (if Keras .json file is provided))', default=None
    )
    config_parser.add_argument('-p', '--project', help='Project name', default='myproject')
    config_parser.add_argument('-d', '--dir', help='Project output directory', default='my-hls-test')
    config_parser.add_argument('-f', '--fpga', help='FPGA part', default='xcvu13p-flga2577-2-e')
    config_parser.add_argument('-bo', '--board', help='Board used.', default='pynq-z2')
    config_parser.add_argument('-ba', '--backend', help='Backend to use (e.g. Vitis, VivadoAccelerator)', default='Vitis')
    config_parser.add_argument('-c', '--clock', help='Clock frequency (ns)', type=int, default=5)
    config_parser.add_argument(
        '-g', '--granularity', help='Granularity of configuration. One of "model", "type" or "name"', default='model'
    )
    config_parser.add_argument('-x', '--precision', help='Default precision', default='ap_fixed<16,6>')
    config_parser.add_argument('-r', '--reuse-factor', help='Default reuse factor', type=int, default=1)
    config_parser.add_argument('-o', '--output', help='Output file name', default=None)
    config_parser.set_defaults(func=_config)

    convert_parser.add_argument('-c', '--config', help='Configuration file', default=None)
    convert_parser.set_defaults(func=_convert)

    build_parser.add_argument('-p', '--project', help='Project directory', default=None)
    build_parser.add_argument(
        '-l', '--list-options', help='List available build options for a given project', action='store_true', default=False
    )
    build_parser.set_defaults(func=_build)

    report_parser.add_argument('-p', '--project', help='Project directory', default=None)
    report_parser.add_argument(
        '-l', '--list-options', help='List available report options for a given project', action='store_true', default=False
    )
    report_parser.set_defaults(func=_report)

    parser.add_argument('--version', action='version', version=f'%(prog)s {hls4ml.__version__}')

    args, extra_args = parser.parse_known_args()
    if hasattr(args, 'func'):
        args.func(args, extra_args)
    else:
        print(hls4ml_description)
        parser.print_usage()


def _get_custom_objects():
    custom_objects = {}
    try:
        from qkeras.utils import _add_supported_quantized_objects

        _add_supported_quantized_objects(custom_objects)
    except ImportError:
        pass
    return custom_objects


def _config(args, extra_args):
    if args.model is None:
        print('Model file (-m or --model) must be provided.')
        sys.exit(1)

    config = hls4ml.utils.config.create_config(
        backend=args.backend,
        output_dir=args.dir,
        project_name=args.project,
        part=args.fpga,
        board=args.board,
        clock_period=args.clock,
        write_tar=True,
    )

    if args.model.endswith('.h5'):
        import keras

        config['KerasH5'] = args.model
        keras_model = keras.models.load_model(args.model, custom_objects=_get_custom_objects())
        config['HLSConfig'] = hls4ml.utils.config_from_keras_model(
            keras_model,
            granularity=args.granularity,
            default_precision=args.precision,
            default_reuse_factor=args.reuse_factor,
        )
    elif args.model.endswith('.json'):
        if args.weights is None:
            print('Weights file (-w or --weights) must be provided when parsing from JSON file.')
            sys.exit(1)
        import keras

        config['KerasJson'] = args.model
        config['KerasH5'] = args.weights
        with open(args.model) as json_file:
            keras_model = keras.models.model_from_json(json_file.read(), custom_objects=_get_custom_objects())
        keras_model.load_weights(args.weights)
        config['HLSConfig'] = hls4ml.utils.config_from_keras_model(
            keras_model,
            granularity=args.granularity,
            default_precision=args.precision,
            default_reuse_factor=args.reuse_factor,
        )
    elif args.model.endswith('.onnx'):
        print('Creating configuration for ONNX models is not supported yet.')
        sys.exit(1)
    elif args.model.endswith('.pb'):
        print('Creating configuration for Tensorflow models is not supported yet.')
        sys.exit(1)

    if args.output is not None:
        outname = args.output
        if not outname.endswith('.yml'):
            outname += '.yml'
        print(f'Writing config to {outname}')
        with open(outname, 'w') as outfile:
            yaml.dump(config, outfile, default_flow_style=False, sort_keys=False)
    else:
        print('Config output:')
        yaml.dump(config, sys.stdout, default_flow_style=False, sort_keys=False)


def _convert(args, extra_args):
    model = hls4ml.converters.convert_from_config(args.config)

    if model is not None:
        model.write()


def _build(args, extra_args):
    if args.project is None:
        print('Project directory (-p or --project) must be provided.')
        sys.exit(1)

    try:
        yamlConfig = hls4ml.converters.parse_yaml_config(args.project + '/' + config_filename)
    except Exception:
        print(f'Project configuration file not found in "{args.project}".')
        sys.exit(1)

    backend_map = {}
    backend_map['vivado'] = _build_vivado
    backend_map['vitis'] = _build_vitis

    backend = yamlConfig.get('Backend')

    if backend.lower() in backend_map:
        backend_map[backend.lower()](args, extra_args)
    else:
        print(f'Backend {backend} does not support building projects.')


def _parse_build_options(args, extra_args):
    build_parser = argparse.ArgumentParser(prog=f'hls4ml build -p {args.project}', add_help=False)
    build_parser.add_argument('-c', '--simulation', help='Run C simulation', action='store_true', default=False)
    build_parser.add_argument('-s', '--synthesis', help='Run C/RTL synthesis', action='store_true', default=False)
    build_parser.add_argument('-r', '--co-simulation', help='Run C/RTL co-simulation', action='store_true', default=False)
    build_parser.add_argument('-v', '--validation', help='Run C/RTL validation', action='store_true', default=False)
    build_parser.add_argument('-e', '--export', help='Export IP (implies -s)', action='store_true', default=False)
    # -l is taken by --list-options of hls4ml build
    build_parser.add_argument(
        '--vivado-synthesis', help='Run Vivado synthesis (implies -s)', action='store_true', default=False
    )
    build_parser.add_argument(
        '--pnr',
        help='Run Vivado place and route after Vivado synthesis (implies --vivado-synthesis)',
        action='store_true',
        default=False,
    )
    build_parser.add_argument(
        '-a',
        '--all',
        help='Run C simulation, C/RTL synthesis, C/RTL co-simulation and Vivado synthesis',
        action='store_true',
    )
    build_parser.add_argument('--reset', help='Remove any previous builds', action='store_true', default=False)

    if args.list_options:
        build_parser.print_help()
        sys.exit(0)

    build_args = build_parser.parse_args(extra_args)

    opts = {
        'reset': build_args.reset,
        'csim': build_args.simulation,
        'synth': build_args.synthesis,
        'cosim': build_args.co_simulation,
        'validation': build_args.validation,
        'export': build_args.export,
        'vsynth': build_args.vivado_synthesis,
        'fifo_opt': False,
        'pnr': build_args.pnr,
    }
    if build_args.all:
        opts.update(csim=True, synth=True, cosim=True, validation=True, export=True, vsynth=True)

    return {name: int(value) for name, value in opts.items()}


def _build_vivado(args, extra_args):
    opts = _parse_build_options(args, extra_args)

    # Check if vivado_hls is available
    if 'linux' in sys.platform or 'darwin' in sys.platform:
        found = os.system('command -v vivado_hls > /dev/null')
        if found != 0:
            print('Vivado HLS installation not found. Make sure "vivado_hls" is on PATH.')
            sys.exit(1)

    # Every option is given, so none is taken from the build_opt.tcl left by an earlier build() from Python
    tcl_args = ' '.join(f'{name}={value}' for name, value in opts.items())
    os.system(f'cd {args.project} && vivado_hls -f build_prj.tcl "{tcl_args}"')


def _build_vitis(args, extra_args):
    opts = _parse_build_options(args, extra_args)

    # Check if vitis-run is available
    if 'linux' in sys.platform or 'darwin' in sys.platform:
        found = os.system('command -v vitis-run > /dev/null')
        if found != 0:
            print('Vitis installation not found. Make sure "vitis-run" is on PATH.')
            sys.exit(1)

    # vitis-run passes no arguments to the script, so the options go to the build_opt.tcl that build_prj.tcl reads
    lines = ''.join(f'    {name:<10} {value}\n' for name, value in opts.items())
    with open(os.path.join(args.project, 'build_opt.tcl'), 'w') as f:
        f.write('array set opt {\n' + lines + '}\n')

    os.system(f'cd {args.project} && vitis-run --tcl build_prj.tcl --mode hls')


def _report(args, extra_args):
    if args.project is None:
        print('Project directory (-p or --project) must be provided.')
        sys.exit(1)

    try:
        yamlConfig = hls4ml.converters.parse_yaml_config(args.project + '/' + config_filename)
    except Exception:
        print(f'Project configuration file not found in "{args.project}".')
        sys.exit(1)

    backend_map = {}
    backend_map['vivado'] = _report_vivado
    backend_map['vitis'] = _report_vivado

    backend = yamlConfig.get('Backend')

    if backend.lower() in backend_map:
        backend_map[backend.lower()](args, extra_args)
    else:
        print(f'Backend {backend} does not support reading reports.')


def _report_vivado(args, extra_args):
    vivado_parser = argparse.ArgumentParser(prog=f'hls4ml report -p {args.project}', add_help=False)
    vivado_parser.add_argument('-f', '--full', help='Show full report', action='store_true', default=False)

    if args.list_options:
        vivado_parser.print_help()
    else:
        vivado_args = vivado_parser.parse_args(extra_args)
        hls4ml.report.read_vivado_report(args.project, vivado_args.full)


if __name__ == '__main__':
    main()
