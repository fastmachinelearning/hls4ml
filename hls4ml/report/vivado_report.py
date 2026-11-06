import os
import re
import sys
import xml.etree.ElementTree as ET


def read_vivado_report(hls_dir, full_report=False):
    if not os.path.exists(hls_dir):
        print(f'Path {hls_dir} does not exist. Exiting.')
        return

    prj_dir = None
    top_func_name = None

    if os.path.isfile(hls_dir + '/project.tcl'):
        prj_dir, top_func_name, _ = _parse_project_script(hls_dir)

    if prj_dir is None or top_func_name is None:
        print('Unable to read project data. Exiting.')
        return

    sln_dir = hls_dir + '/' + prj_dir
    if not os.path.exists(sln_dir):
        print(f'Project {prj_dir} does not exist. Rerun "hls4ml build -p {hls_dir}".')
        return

    solutions = _find_solutions(sln_dir)
    print(f'Found {len(solutions)} solution(s) in {sln_dir}.')

    for sln in solutions:
        print(f'Reports for solution "{sln}":\n')
        _find_reports(sln_dir + '/' + sln, top_func_name, full_report)


def _parse_project_script(path):
    prj_dir = None
    top_func_name = None

    project_path = path + '/project.tcl'

    with open(project_path) as f:
        for line in f.readlines():
            if 'set project_name' in line:
                top_func_name = line.split('"')[-2]
                prj_dir = top_func_name + '_prj'
            if 'set backend' in line:
                backend_name = line.split('"')[-2]

    if 'accelerator' in backend_name:
        top_func_name += '_axi'

    return prj_dir, top_func_name, backend_name


def _find_solutions(sln_dir):
    solutions = []

    if os.path.isfile(sln_dir + '/vivado_hls.app'):
        sln_file = 'vivado_hls.app'
    elif os.path.isfile(sln_dir + '/hls.app'):
        sln_file = 'hls.app'
    else:
        return solutions

    with open(sln_dir + '/' + sln_file) as f:
        # Get rid of namespaces (workaround to support two types of vivado_hls.app files)
        xmlstring = re.sub(' xmlns="[^"]+"', '', f.read(), count=1)

    root = ET.fromstring(xmlstring)
    for sln_tag in root.findall('solutions/solution'):
        sln_name = sln_tag.get('name')
        if sln_name is not None and os.path.isdir(sln_dir + '/' + sln_name):
            solutions.append(sln_name)

    return solutions


class RtlPort:
    """One RTL port of the synthesized top, as listed in ``<top>_csynth.xml``.

    ``bits`` is the physical width of the port. For a BRAM interface that is the
    power-of-two-byte width HLS rounds up to; the logical data width is only in
    the textual report (see ``InterfaceSummary.bram``).
    """

    def __init__(self, name, object_name, protocol, direction, bits, attribute=None):
        self.name = name
        self.object = object_name
        self.protocol = protocol
        self.dir = direction
        self.bits = bits
        self.attribute = attribute

    def __repr__(self):
        return f'RtlPort({self.name}, {self.object}, {self.protocol}, {self.dir}, {self.bits})'


class BramGeometry:
    """One BRAM interface of the top as the textual report describes it: the logical
    data width (not the rounded-up RTL port) and the address width."""

    def __init__(self, data_width, addr_width):
        self.data_width = data_width
        self.addr_width = addr_width

    def __eq__(self, other):
        return isinstance(other, BramGeometry) and (self.data_width, self.addr_width) == (other.data_width, other.addr_width)

    def __repr__(self):
        return f'BramGeometry(data_width={self.data_width}, addr_width={self.addr_width})'


class InterfaceSummary:
    """The HW interface of a synthesized top: every RTL port, the block-level
    control protocol, and the geometry of each BRAM interface."""

    def __init__(self, ports, control, bram, solution=None):
        self.ports = list(ports)
        self.control = control
        self.bram = dict(bram)  # 'w2_PORTA' -> BramGeometry
        self.solution = solution

    def port(self, name):
        return next((p for p in self.ports if p.name == name), None)

    def ports_of(self, object_name):
        return [p for p in self.ports if p.object == object_name]


def _parse_interface_xml(xml_file):
    root = ET.parse(xml_file).getroot()
    summary = root.find('./InterfaceSummary')
    if summary is None:
        raise ValueError(f'{xml_file} has no InterfaceSummary')
    ports, controls = [], set()
    for entry in summary.findall('./RtlPorts'):
        field = {child.tag: (child.text or '').strip() for child in entry}
        port = RtlPort(
            field['name'], field['Object'], field['IOProtocol'], field['Dir'], int(field['Bits']), field.get('Attribute')
        )
        ports.append(port)
        if field.get('Type') == 'return value':
            controls.add(port.protocol)
    if len(controls) > 1:
        raise ValueError(f'{xml_file}: block-level control ports disagree on the protocol: {sorted(controls)}')
    return ports, controls.pop() if controls else None


def _parse_bram_table(rpt_file):
    """The ``* BRAM`` table of the textual report: interface -> BramGeometry.

    The logical data width is the one interface fact the XML does not carry (its
    ``Bits`` is the physical, rounded-up port width), so this table is read from text.
    """
    geometry = {}
    with open(rpt_file) as f:
        text = f.read()
    section = re.search(r'^\* BRAM\n(.*?)\n\n', text, re.S | re.M)
    if section is None:
        return geometry
    for line in section.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(cells) == 3 and cells[1].isdigit() and cells[2].isdigit():
            geometry[cells[0]] = BramGeometry(int(cells[1]), int(cells[2]))
    return geometry


def parse_interface_summary(hls_dir, solution=None):
    """Read the synthesized top's HW interface from the C synthesis reports.

    Returns an ``InterfaceSummary``. ``solution`` names the solution to read
    (default: the project's first); pass it when other artifacts, such as the
    exported RTL, are taken from a specific one. Raises ``FileNotFoundError`` if
    the project or that solution has not been synthesized.
    """
    prj_dir, top_func_name, _ = _parse_project_script(hls_dir)
    sln_dir = os.path.join(hls_dir, prj_dir)
    solutions = _find_solutions(sln_dir)
    if not solutions:
        raise FileNotFoundError(f'no solution in {sln_dir}; run build(synth=True) first')
    if solution is None:
        solution = solutions[0]
    elif solution not in solutions:
        raise FileNotFoundError(f'no solution {solution!r} in {sln_dir}; found {solutions}')
    report_dir = os.path.join(sln_dir, solution, 'syn', 'report')
    xml_file = os.path.join(report_dir, f'{top_func_name}_csynth.xml')
    rpt_file = os.path.join(report_dir, 'csynth.rpt')  # the solution report carries the HW interface tables
    if not os.path.isfile(xml_file):
        raise FileNotFoundError(f'no C synthesis report at {xml_file}; run build(synth=True) first')
    ports, control = _parse_interface_xml(xml_file)
    bram = _parse_bram_table(rpt_file) if os.path.isfile(rpt_file) else {}
    return InterfaceSummary(ports, control, bram, solution)


def _find_reports(sln_dir, top_func_name, full_report=False):
    csim_file = sln_dir + f'/csim/report/{top_func_name}_csim.log'
    if os.path.isfile(csim_file):
        _show_csim_report(csim_file)
    else:
        print('C simulation report not found.')

    syn_file = sln_dir + f'/syn/report/{top_func_name}_csynth.rpt'
    if os.path.isfile(syn_file):
        _show_synth_report(syn_file, full_report)
    else:
        print('Synthesis report not found.')

    cosim_file = sln_dir + f'/sim/report/{top_func_name}_cosim.rpt'
    if os.path.isfile(cosim_file):
        _show_cosim_report(cosim_file)
    else:
        print('Co-simulation report not found.')


def _show_csim_report(csim_file):
    with open(csim_file) as f:
        print('C SIMULATION RESULT:')
        print(f.read())


def _show_synth_report(synth_file, full_report=False):
    with open(synth_file) as f:
        print('SYNTHESIS REPORT:')
        for line in f.readlines()[2:]:
            if not full_report and '* DSP48' in line:
                break
            print(line, end='')


def _show_cosim_report(cosim_file):
    with open(cosim_file) as f:
        print('CO-SIMULATION RESULT:')
        print(f.read())


def _get_abs_and_percentage_values(unparsed_cell):
    return int(unparsed_cell.split('(')[0]), float(unparsed_cell.split('(')[1].replace('%', '').replace(')', ''))


def _parse_csynth_xml(syn_file):
    c_synth_report = {}
    root = ET.parse(syn_file).getroot()

    # Performance
    perf_node = root.find('./PerformanceEstimates')
    c_synth_report['TargetClockPeriod'] = root.find('./UserAssignments/TargetClockPeriod').text
    c_synth_report['EstimatedClockPeriod'] = perf_node.find('./SummaryOfTimingAnalysis/EstimatedClockPeriod').text
    c_synth_report['BestLatency'] = perf_node.find('./SummaryOfOverallLatency/Best-caseLatency').text
    c_synth_report['WorstLatency'] = perf_node.find('./SummaryOfOverallLatency/Worst-caseLatency').text
    c_synth_report['IntervalMin'] = perf_node.find('./SummaryOfOverallLatency/Interval-min').text
    c_synth_report['IntervalMax'] = perf_node.find('./SummaryOfOverallLatency/Interval-max').text
    # Area
    area_node = root.find('./AreaEstimates')
    for child in area_node.find('./Resources'):
        # DSPs are called 'DSP48E' in Vivado and just 'DSP' in Vitis. Overriding here to have consistent keys
        if child.tag == 'DSP48E':
            child.tag = 'DSP'
        c_synth_report[child.tag] = child.text
    for child in area_node.find('./AvailableResources'):
        if child.tag == 'DSP48E':
            child.tag = 'DSP'
        c_synth_report['Available' + child.tag] = child.text
    return c_synth_report


def _parse_cosim_rpt(cosim_file):
    cosim_report = {}
    with open(cosim_file) as f:
        for line in f.readlines():
            if re.search('VHDL', line) or re.search('Verilog', line):
                result = line[1:].split()  # [1:] skips the leading '|'
                result = [res[:-1] if res[-1] == '|' else res for res in result]
                # RTL, Status, Latency-min, Latency-avg, Latency-max, Interval-min, Interval-avg, Interval-max
                if result[1] == 'NA':
                    continue
                else:
                    cosim_report['RTL'] = result[0]
                    cosim_report['Status'] = result[1]
                    cosim_report['LatencyMin'] = result[2]
                    cosim_report['LatencyMax'] = result[4]
                    cosim_report['IntervalMin'] = result[5]
                    cosim_report['IntervalMax'] = result[7]
    return cosim_report


# Rows of a Vivado utilization report that hold each resource. The names depend on the device family: 7-series parts
# use 'Slice LUTs' and 'Slice Registers', UltraScale and UltraScale+ parts use 'CLB LUTs' and 'CLB Registers', and
# Versal parts use 'CLB LUTs', 'Registers' and 'DSP Slices'.
_vivado_utilization_rows = {
    'LUT': ('Slice LUTs', 'CLB LUTs'),
    'FF': ('Slice Registers', 'CLB Registers', 'Registers'),
    'BRAM_18K': ('Block RAM Tile',),
    'URAM': ('URAM',),
    'DSP48E': ('DSPs', 'DSP Slices'),
}


def _parse_vivado_utilization(util_file):
    """Read the resources used from a report written by Vivado's report_utilization.

    Only the first row with a given name is read, because later tables of the report, such as the ones for each SLR,
    repeat the names. A resource the report has no row for, such as URAM on a device without it, is left out. Vivado
    counts block RAM in tiles of 36 Kb; it is returned in blocks of 18 Kb, the unit of the C synthesis report.
    """

    report = {}
    with open(util_file) as f:
        for line in f:
            cells = line.split('|')
            if len(cells) < 3:
                continue
            # After synthesis, Vivado marks the LUT row with '*' because the number is an estimate
            row_name = cells[1].strip().rstrip('*').rstrip()
            for key, row_names in _vivado_utilization_rows.items():
                if key not in report and row_name in row_names:
                    value = cells[2].strip()
                    try:
                        count = float(value)
                    except ValueError:
                        continue
                    report[key] = f'{count * 2:g}' if key == 'BRAM_18K' else value
    return report


def _parse_vivado_timing_summary(timing_file):
    """Read the design timing summary from a report written by Vivado's report_timing_summary.

    Returns the worst and total negative slack for setup (WNS, TNS) and hold (WHS, THS), and the worst and total pulse
    width slack (WPWS, TPWS), in ns. A value Vivado did not compute, as for a design without a clock, is left out.
    """

    columns = {0: 'WNS', 1: 'TNS', 4: 'WHS', 5: 'THS', 8: 'WPWS', 9: 'TPWS'}
    with open(timing_file) as f:
        lines = f.readlines()
    report = {}
    for i, line in enumerate(lines):
        if line.split()[:1] == ['WNS(ns)']:
            # The header is followed by a line of dashes, then the values
            values = lines[i + 2].split() if i + 2 < len(lines) else []
            for column, key in columns.items():
                try:
                    report[key] = float(values[column])
                except (IndexError, ValueError):
                    pass
            break
    return report


def _parse_vivado_power(power_file):
    """Read the dynamic, static and total on-chip power, in W, from a report written by Vivado's report_power.

    Vivado estimates the power from default switching activity, not from a simulation of the design, so for a small
    design on a large device most of the total is the static power of the device.
    """

    rows = {
        'Dynamic (W)': 'DynamicPower',
        'Device Static (W)': 'StaticPower',
        'Total On-Chip Power (W)': 'TotalPower',
    }
    power = {}
    with open(power_file) as f:
        for line in f:
            cells = line.split('|')
            if len(cells) < 3 or cells[1].strip() not in rows or rows[cells[1].strip()] in power:
                continue
            try:
                power[rows[cells[1].strip()]] = float(cells[2].split()[0])
            except (IndexError, ValueError):
                pass
    # The report lists the total first
    return {key: power[key] for key in rows.values() if key in power}


def _parse_vivado_synth_reports(hls_dir, stage):
    """Read the reports that vivado_synth.tcl writes for one stage, 'vivado_synth' or 'vivado_impl'.

    Returns the resources from the utilization report together with the slack and, after place and route, the power.
    Returns None if the utilization report does not exist.
    """

    util_file = os.path.join(hls_dir, f'{stage}.rpt')
    if not os.path.isfile(util_file):
        return None
    report = _parse_vivado_utilization(util_file)
    for suffix, parse in [('timing', _parse_vivado_timing_summary), ('power', _parse_vivado_power)]:
        report_file = os.path.join(hls_dir, f'{stage}_{suffix}.rpt')
        if os.path.isfile(report_file):
            report.update(parse(report_file))
    return report


def parse_vivado_report(hls_dir):
    if not os.path.exists(hls_dir):
        print(f'Path {hls_dir} does not exist. Exiting.')
        return

    prj_dir = None
    top_func_name = None
    backend_name = None

    if os.path.isfile(hls_dir + '/project.tcl'):
        prj_dir, top_func_name, backend_name = _parse_project_script(hls_dir)

    if prj_dir is None or top_func_name is None:
        print('Unable to read project data. Exiting.')
        return

    sln_dir = hls_dir + '/' + prj_dir
    if not os.path.exists(sln_dir):
        print(f'Project {prj_dir} does not exist. Rerun "hls4ml build -p {hls_dir}".')
        return

    solutions = _find_solutions(sln_dir)
    if len(solutions) > 1:
        print(f'WARNING: Found {len(solutions)} solution(s) in {sln_dir}. Using the first solution.')

    report = {}

    sim_file = hls_dir + '/tb_data/csim_results.log'
    if os.path.isfile(sim_file):
        csim_results = []
        with open(sim_file) as f:
            for line in f.readlines():
                csim_results.append([r for r in line.split()])
        report['CSimResults'] = csim_results

    sim_file = hls_dir + '/tb_data/rtl_cosim_results.log'
    if os.path.isfile(sim_file):
        cosim_results = []
        with open(sim_file) as f:
            for line in f.readlines():
                cosim_results.append([r for r in line.split()])
        report['CosimResults'] = cosim_results

    syn_file = sln_dir + '/' + solutions[0] + f'/syn/report/{top_func_name}_csynth.xml'
    if os.path.isfile(syn_file):
        report['CSynthesisReport'] = _parse_csynth_xml(syn_file)
    else:
        print('CSynthesis report not found.')

    vivado_synth_report = _parse_vivado_synth_reports(hls_dir, 'vivado_synth')
    if vivado_synth_report is not None:
        report['VivadoSynthReport'] = vivado_synth_report
    else:
        print('Vivado synthesis report not found.')

    vivado_impl_report = _parse_vivado_synth_reports(hls_dir, 'vivado_impl')
    if vivado_impl_report is not None:
        report['VivadoImplReport'] = vivado_impl_report

    cosim_file = sln_dir + '/' + solutions[0] + f'/sim/report/{top_func_name}_cosim.rpt'
    if os.path.isfile(cosim_file):
        report['CosimReport'] = _parse_cosim_rpt(cosim_file)
    else:
        print('Cosim report not found.')

    if os.path.isfile(cosim_file):
        transaction_file = (
            sln_dir
            + '/'
            + solutions[0]
            + '/sim/'
            + report['CosimReport']['RTL'].lower()
            + '/'
            + top_func_name
            + '.performance.result.transaction.xml'
        )
        if os.path.isfile(transaction_file):
            cosim_transactions = {
                'InitiationInterval': {'max': 0, 'min': sys.maxsize, 'avg': 0.0},
                'Latency': {'max': 0, 'min': sys.maxsize, 'avg': 0.0},
            }
            with open(transaction_file) as f:
                i = 1
                for line in f.readlines():
                    if re.search('transaction', line):
                        result = line.split()
                        # update min
                        if result[3] != 'x':
                            cosim_transactions['InitiationInterval']['min'] = (
                                int(result[3])
                                if int(result[3]) < cosim_transactions['InitiationInterval']['min']
                                else cosim_transactions['InitiationInterval']['min']
                            )
                        cosim_transactions['Latency']['min'] = (
                            int(result[2])
                            if int(result[2]) < cosim_transactions['Latency']['min']
                            else cosim_transactions['Latency']['min']
                        )
                        # update max
                        if result[3] != 'x':
                            cosim_transactions['InitiationInterval']['max'] = (
                                int(result[3])
                                if int(result[3]) > cosim_transactions['InitiationInterval']['max']
                                else cosim_transactions['InitiationInterval']['max']
                            )
                        cosim_transactions['Latency']['max'] = (
                            int(result[2])
                            if int(result[2]) > cosim_transactions['Latency']['max']
                            else cosim_transactions['Latency']['max']
                        )
                        # update avg
                        if result[3] != 'x':
                            cosim_transactions['InitiationInterval']['avg'] = cosim_transactions['InitiationInterval'][
                                'avg'
                            ] + float((int(result[3]) - cosim_transactions['InitiationInterval']['avg']) / i)
                        cosim_transactions['Latency']['avg'] = cosim_transactions['Latency']['avg'] + float(
                            (int(result[2]) - cosim_transactions['Latency']['avg']) / i
                        )
                        i += 1

            report['CosimReport']['LatencyMin'] = cosim_transactions['Latency']['min']
            report['CosimReport']['LatencyMax'] = cosim_transactions['Latency']['max']
            report['CosimReport']['LatencyAvg'] = cosim_transactions['Latency']['avg']

            report['CosimReport']['IntervalMin'] = cosim_transactions['InitiationInterval']['min']
            report['CosimReport']['IntervalMax'] = cosim_transactions['InitiationInterval']['max']
            report['CosimReport']['IntervalAvg'] = cosim_transactions['InitiationInterval']['avg']

    util_rpt_file = hls_dir + '/util.rpt'
    if os.path.isfile(util_rpt_file):
        implementation_report = {}
        with open(util_rpt_file) as f:
            for line in f.readlines():
                if re.search(r'\(top\)', line):
                    # Total LUTs | Logic LUTs | LUTRAMs | SRLs | FFs | RAMB36 | RAMB18 (|   URAM   )| DSP48 Blocks
                    # skipping the first 2 unnecessary cells with [:2]
                    results = [_get_abs_and_percentage_values(elem) for elem in line.replace('|', '').split()[2:]]
                    implementation_report['TotLUTs'] = results[0][0]
                    implementation_report['TotLUTs%'] = results[0][1]

                    implementation_report['LogicLUTs'] = results[1][0]
                    implementation_report['LogicLUTs%'] = results[1][1]

                    implementation_report['LUTRAMs'] = results[2][0]
                    implementation_report['LUTRAMs%'] = results[2][1]

                    implementation_report['SRLs'] = results[3][0]
                    implementation_report['SRLs%'] = results[3][1]

                    implementation_report['FFs'] = results[4][0]
                    implementation_report['FFs%'] = results[4][1]

                    implementation_report['RAMB36s'] = results[5][0]
                    implementation_report['RAMB36s%'] = results[5][1]

                    implementation_report['RAMB18s'] = results[6][0]
                    implementation_report['RAMB18s%'] = results[6][1]

                    if len(results) == 9:
                        implementation_report['URAMs'] = results[7][0]
                        implementation_report['URAMs%'] = results[7][1]

                        implementation_report['DSPs'] = results[8][0]
                        implementation_report['DSPs%'] = results[8][1]
                    else:
                        implementation_report['DSPs'] = results[7][0]
                        implementation_report['DSPs%'] = results[7][1]
        report['ImplementationReport'] = implementation_report
    elif 'accelerator' in backend_name:
        print('Implementation report not found.')

    project_name = prj_dir.removesuffix('_prj')
    timing_report_file = (
        f'{hls_dir}/{project_name}_vivado_accelerator/project_1.runs/impl_1/design_1_wrapper_timing_summary_routed.rpt'
    )
    if os.path.isfile(timing_report_file):
        report['TimingReport'] = _parse_vivado_timing_summary(timing_report_file)
    elif 'accelerator' in backend_name:
        print('Timing report not found.')
    return report


def print_vivado_report(report_dict):
    if _is_running_in_notebook():
        _print_ipython_report(report_dict)
    else:
        _print_str_report(report_dict)


def _print_ipython_report(report_dict):
    from IPython.display import HTML, display

    html = '<html>\n' + _table_css + '<div class="hls4ml">'
    body = _make_report_body(report_dict, _make_html_table_template, _make_html_header)
    html += body + '\n</div>\n</html>'
    display(HTML(html))


def _print_str_report(report_dict):
    body = _make_report_body(report_dict, _make_str_table_template, _make_str_header)
    print(body)


def _is_running_in_notebook():
    try:
        from IPython import get_ipython

        shell = get_ipython().__class__.__name__
        if shell == 'ZMQInteractiveShell':
            return True  # Jupyter notebook or qtconsole
        elif shell == 'TerminalInteractiveShell':
            return False  # Terminal running IPython
        else:
            return False  # Other type (?)
    except ImportError:
        return False  # IPython is not installed


_table_css = """
<style>
.hls4ml {
    font-family: Tahoma, Geneva, sans-serif;
}
.hls4ml h3 {
    font-size: 15px;
    font-weight: 600;
    color: #54585d;
}
.hls4ml table {
    border-collapse: collapse;
    display: inline-block;
    padding: 2px;
}
.hls4ml table td {
    text-align: left;
    padding: 10px;
}
.hls4ml table td:nth-child(2) {
    text-align: right;
}
.hls4ml table thead td {
    background-color: #54585d;
    color: #ffffff;
    font-weight: bold;
    font-size: 11px;
    border: 1px solid #54585d;
}
.hls4ml table tbody td {
    color: #636363;
    border: 1px solid #dddfe1;
    font-size: 11px;
}
.hls4ml table tbody tr {
    background-color: #f9fafb;
}
.hls4ml table tbody tr:nth-child(odd) {
    background-color: #ffffff;
}
</style>
"""

_table_base_template = """
<table>
    <thead>
        <tr>
            <td colspan=2>{table_header}</td>
        </tr>
    </thead>
    <tbody>
{table_rows}
    </tbody>
</table>
"""

_row_base_template = '        <tr><td>{row_title}</td><td>{{{row_key}}}</td>'


def _make_html_table_template(table_header, row_templates):
    table_rows = '\n'.join(
        [_row_base_template.format(row_title=row_title, row_key=row_key) for row_title, row_key in row_templates.items()]
    )
    return _table_base_template.format(table_header=table_header, table_rows=table_rows)


def _make_str_table_template(table_header, row_templates):
    len_title = 0
    for row_title in row_templates.keys():
        if len(row_title) > len_title:
            len_title = len(row_title)
    head = f'\n - {table_header}:\n'
    table_rows = '\n'.join(
        ['    ' + f'{row_title}:'.ljust(len_title + 1) + f' {{{row_key}}}' for row_title, row_key in row_templates.items()]
    )
    return head + table_rows + '\n'


def _make_html_header(report_header):
    return f'<h3>{report_header}:</h3>'


def _make_str_header(report_header):
    sep = '=' * 54 + '\n'
    return '\n' + sep + '== ' + report_header + '\n' + sep


def _convert_cycles_to_time(n_cycles, clock_period):
    time_in_ns = n_cycles * clock_period
    if time_in_ns < 1000:
        return str(time_in_ns) + ' ns'

    time_in_us = time_in_ns / 1000
    if time_in_us < 1000:
        return str(time_in_us) + ' \u00b5s'

    time_in_ms = time_in_us / 1000
    if time_in_ms < 1000:
        return str(time_in_ms) + ' ms'

    time_in_s = time_in_ms / 1000
    if time_in_s < 1000:
        return str(time_in_s) + ' s'


def _format_latency(cycles, clock_period):
    # Vitis HLS reports 'undef' when the latency depends on a value known only at run time, such as the batch size of
    # a VitisUnified kernel
    if not str(cycles).isdigit():
        return cycles
    return f'{cycles} ({_convert_cycles_to_time(int(cycles), clock_period)})'


def _make_vivado_tables(vivado_report, make_table_template, titles=('Resource utilization', 'Timing', 'Power')):
    """Make the resource, timing and power tables of a report read by _parse_vivado_synth_reports."""

    area_rows = {
        'BRAM_18K': 'BRAM_18K',
        'DSP48E': 'DSP48E',
        'FF': 'FF',
        'LUT': 'LUT',
        'URAM': 'URAM',
    }
    timing_rows = {
        'Worst Negative Slack (WNS)': 'WNS',
        'Total Negative Slack (TNS)': 'TNS',
        'Worst Hold Slack (WHS)': 'WHS',
        'Total Hold Slack (THS)': 'THS',
    }
    power_rows = {
        'Dynamic (W)': 'DynamicPower',
        'Device Static (W)': 'StaticPower',
        'Total On-Chip Power (W)': 'TotalPower',
    }

    tables = make_table_template(titles[0], area_rows)
    for title, candidate_rows in [(titles[1], timing_rows), (titles[2], power_rows)]:
        rows = {row_title: key for row_title, key in candidate_rows.items() if key in vivado_report}
        if rows:
            tables += make_table_template(title, rows)

    params = {
        key: vivado_report.get(key, 'N/A') for key in [*area_rows.values(), *timing_rows.values(), *power_rows.values()]
    }
    return tables.format(**params)


def _make_report_body(report_dict, make_table_template, make_header_template):
    body = ''

    if 'CSynthesisReport' in report_dict:
        body += make_header_template('C Synthesis report')
        perf_rows = {
            'Best-case latency': 'best_latency',
            'Worst-case latency': 'worst_latency',
            'Interval Min': 'interval_min',
            'Interval Max': 'interval_max',
            'Estimated Clock Period': 'estimated_clock',
        }
        area_rows = {
            'BRAM_18K': 'bram',
            'DSP': 'dsp',
            'FF': 'ff',
            'LUT': 'lut',
            'URAM': 'uram',
        }
        body += make_table_template('Performance estimates', perf_rows)
        body += make_table_template('Resource estimates', area_rows)

        csynth_report = report_dict['CSynthesisReport']
        target_clock = float(csynth_report['TargetClockPeriod'])
        bram = int(csynth_report['BRAM_18K'])
        avail_bram = int(csynth_report['AvailableBRAM_18K'])
        dsp = int(csynth_report['DSP'])
        avail_dsp = int(csynth_report['AvailableDSP'])
        ff = int(csynth_report['FF'])
        avail_ff = int(csynth_report['AvailableFF'])
        lut = int(csynth_report['LUT'])
        avail_lut = int(csynth_report['AvailableLUT'])
        if 'URAM' in csynth_report:
            uram = int(csynth_report['URAM'])
            avail_uram = int(csynth_report['AvailableURAM'])

        params = {}

        params['best_latency'] = _format_latency(csynth_report['BestLatency'], target_clock)
        params['worst_latency'] = _format_latency(csynth_report['WorstLatency'], target_clock)
        params['interval_min'] = csynth_report['IntervalMin']
        params['interval_max'] = csynth_report['IntervalMax']
        params['estimated_clock'] = csynth_report['EstimatedClockPeriod']

        params['bram'] = str(bram) + ' / ' + str(avail_bram) + ' (' + str(round(bram / avail_bram * 100, 1)) + '%)'
        params['dsp'] = str(dsp) + ' / ' + str(avail_dsp) + ' (' + str(round(dsp / avail_dsp * 100, 1)) + '%)'
        params['ff'] = str(ff) + ' / ' + str(avail_ff) + ' (' + str(round(ff / avail_ff * 100, 1)) + '%)'
        params['lut'] = str(lut) + ' / ' + str(avail_lut) + ' (' + str(round(lut / avail_lut * 100, 1)) + '%)'
        if 'URAM' in csynth_report and avail_uram > 0:
            params['uram'] = str(uram) + ' / ' + str(avail_uram) + ' (' + str(round(uram / avail_uram * 100, 1)) + '%)'
        else:
            params['uram'] = 'N/A'

        body = body.format(**params)

    if 'VivadoSynthReport' in report_dict:
        body += make_header_template('Vivado Synthesis report')
        body += _make_vivado_tables(report_dict['VivadoSynthReport'], make_table_template)

    if 'VivadoImplReport' in report_dict:
        body += make_header_template('Vivado Place and Route report')
        body += _make_vivado_tables(report_dict['VivadoImplReport'], make_table_template)

    if 'BitfileReport' in report_dict:
        body += make_header_template('Bitfile report')
        titles = ('Kernel resource utilization', 'Timing of the whole design', 'Power of the whole device')
        body += _make_vivado_tables(report_dict['BitfileReport'], make_table_template, titles)

    if 'CosimReport' in report_dict:
        body += make_header_template('Co-Simulation report')
        perf_rows = {
            'Status': 'status',
            'Best-case latency': 'best_latency',
            'Worst-case latency': 'worst_latency',
            'Interval Min': 'interval_min',
            'Interval Max': 'interval_max',
        }
        body += make_table_template('Performance', perf_rows)

        cosim_report = report_dict['CosimReport']

        params = {}
        params['status'] = cosim_report['Status']
        params['best_latency'] = cosim_report['LatencyMin']
        params['worst_latency'] = cosim_report['LatencyMax']
        params['interval_min'] = cosim_report['IntervalMin']
        params['interval_max'] = cosim_report['IntervalMax']

        body = body.format(**params)

    if 'ImplementationReport' in report_dict:
        body += make_header_template('Implementation report')
        area_rows = {
            'Total LUTs': 'lut',
            'Logic LUTs': 'logiclut',
            'LUTRAM': 'lutram',
            'SRLs': 'srl',
            'FF': 'ff',
            'RAMB18': 'bram18',
            'RAMB36': 'bram36',
            'DSP': 'dsp',
            'URAM': 'uram',
        }
        body += make_table_template('Resource utilization', area_rows)

        impl_report = report_dict['ImplementationReport']

        params = {}
        params['lut'] = f'{impl_report["TotLUTs"]} ({impl_report["TotLUTs%"]}%)'
        params['logiclut'] = f'{impl_report["LogicLUTs"]} ({impl_report["LogicLUTs%"]}%)'
        params['lutram'] = f'{impl_report["LUTRAMs"]} ({impl_report["LUTRAMs%"]}%)'
        params['srl'] = f'{impl_report["SRLs"]} ({impl_report["SRLs%"]}%)'
        params['ff'] = f'{impl_report["FFs"]} ({impl_report["FFs%"]}%)'
        params['bram18'] = f'{impl_report["RAMB18s"]} ({impl_report["RAMB18s%"]}%)'
        params['bram36'] = f'{impl_report["RAMB36s"]} ({impl_report["RAMB36s%"]}%)'
        params['dsp'] = f'{impl_report["DSPs"]} ({impl_report["DSPs%"]}%)'
        if 'URAMs' in impl_report:
            params['uram'] = f'{impl_report["URAMs"]} ({impl_report["URAMs%"]}%)'
        else:
            params['uram'] = 'N/A'

        body = body.format(**params)

    if 'TimingReport' in report_dict:
        body += make_header_template('Timing report')
        perf_rows = {
            'Worst Negative Slack (WNS)': 'wns',
            'Total Negative Slack (TNS)': 'tns',
            'Worst Hold Slack (WHS)': 'whs',
            'Total Hold Slack (THS)': 'ths',
            'Worst Pulse Width Slack (WPWS)': 'wpws',
            'Total Pulse Width Slack (TPWS)': 'tpws',
        }
        body += make_table_template('Timing', perf_rows)

        timing_report = report_dict['TimingReport']

        params = {}
        params['wns'] = round(timing_report['WNS'], 2)
        params['tns'] = round(timing_report['TNS'], 2)
        params['whs'] = round(timing_report['WHS'], 2)
        params['ths'] = round(timing_report['THS'], 2)
        params['wpws'] = round(timing_report['WPWS'], 2)
        params['tpws'] = round(timing_report['TPWS'], 2)

        body = body.format(**params)

    return body


def aggregate_graph_reports(graph_reports):
    """
    Aggregate the build results of each subgraph into a single dictionary.
    """

    if graph_reports is None or len(graph_reports) == 0:
        return {}

    keys_to_sum = ['BRAM_18K', 'DSP', 'FF', 'LUT', 'URAM']
    first_subgraph = next(iter(graph_reports))
    reportChoice = 'CSynthesisReport' if 'VivadoSynthReport' not in graph_reports[first_subgraph] else 'VivadoSynthReport'
    base_report = graph_reports[first_subgraph][reportChoice]
    csynth_report = graph_reports[first_subgraph].get('CSynthesisReport', base_report)

    final_report = {
        'TargetClockPeriod': csynth_report.get('TargetClockPeriod', 'N/A'),
        'EstimatedClockPeriod': float(csynth_report.get('EstimatedClockPeriod', float('inf'))),
        'BestLatency': 'N/A',
        'WorstLatency': 'N/A',
    }

    final_report['AvailableBRAM_18K'] = csynth_report.get('AvailableBRAM_18K', 'N/A')
    final_report['AvailableDSP'] = csynth_report.get('AvailableDSP', 'N/A')
    final_report['AvailableFF'] = csynth_report.get('AvailableFF', 'N/A')
    final_report['AvailableLUT'] = csynth_report.get('AvailableLUT', 'N/A')
    final_report['AvailableURAM'] = csynth_report.get('AvailableURAM', 'N/A')

    for k in keys_to_sum:
        final_report[k] = 0.0

    for data in graph_reports.values():
        # The clock period is estimated by C synthesis only, so it is not in VivadoSynthReport
        est_cp = float(data.get('CSynthesisReport', {}).get('EstimatedClockPeriod', float('inf')))
        if est_cp > final_report['EstimatedClockPeriod']:
            final_report['EstimatedClockPeriod'] = est_cp

        report = data.get(reportChoice, {})
        for k in keys_to_sum:
            final_report[k] += float(report.get(k, '0'))
            # VivadoSynthReport names the DSP count DSP48E
            if k == 'DSP':
                final_report[k] += float(report.get('DSP48E', '0'))

    final_report['EstimatedClockPeriod'] = f'{final_report["EstimatedClockPeriod"]:.3f}'
    for k in keys_to_sum:
        final_report[k] = str(final_report[k])

    return {'StitchedDesignReport': final_report}
