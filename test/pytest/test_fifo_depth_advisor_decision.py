"""Tests for how ``vitisunified:fifo_depth_optimization_advisor`` selects and applies FIFO depths.

They need neither Vitis, LightningSim nor FIFO-Advisor: ``fifo_advisor.main`` and ``fifo_advisor.opt_env`` are replaced
by stand-ins that follow FIFO-Advisor bc49e72 (``collect_baseline_results`` returns the default assignment and every
searched FIFO at depth 2; ``is_pareto_efficient_simple`` keeps the first of equal-cost points), and ``LSEnv`` is a toy
whose latency and BRAM come from a cost function. ``transform`` and ``sweep.analyze_solution`` are the real ones.
"""

import json
import math
import sys
import types
import warnings

import pytest
from tensorflow.keras.layers import Activation, Dense, Input
from tensorflow.keras.models import Sequential

import hls4ml
from hls4ml.backends.vitis_unified.passes import fifo_depth_optimization_advisor as advisor_mod
from hls4ml.backends.vitis_unified.passes.fifo_advisor import hls_app, ls_compat, sweep

ADVISOR_FLOW = 'vitisunified:fifo_depth_optimization_advisor'
INTER = ['layer2_out', 'layer3_out', 'layer4_out', 'layer5_out']
WRAPPER = [('stream_in0_x', 256, 128), ('stream_out0_layer6_out', 320, 128)]


class EvalResult:
    def __init__(self, fifo_sizes, deadlock, latency, bram_usage_total):
        self.fifo_sizes = fifo_sizes
        self.deadlock = deadlock
        self.latency = latency
        self.bram_usage_total = bram_usage_total


class Fifo:
    def __init__(self, fifo_id, name, width):
        self.id, self.name, self.width = fifo_id, name, width


class ToyEnv:
    """``spec`` is ``[(name, width, default_depth)]``; ``cost(depth_by_name)`` returns ``(latency or None, bram)``."""

    def __init__(self, spec, cost):
        self.fifos = [Fifo(i, name, width) for i, (name, width, _) in enumerate(spec)]
        self.num_fifos = len(self.fifos)
        self.fifo_sizes_base = {i: depth for i, (_, _, depth) in enumerate(spec)}
        self.names = {i: name for i, (name, _, _) in enumerate(spec)}
        self.cost = cost
        self.trace_base = types.SimpleNamespace(compiled=types.SimpleNamespace(get_fifo_design_space=lambda ids, w: [2]))

    def eval_solution_single(self, x):
        full = {**self.fifo_sizes_base, **x}
        latency, bram = self.cost({self.names[i]: d for i, d in full.items()})
        return EvalResult(x, latency is None, latency, None if latency is None else bram)

    def eval_solution_parallel(self, xs):
        return [self.eval_solution_single(x) for x in xs]

    def eval_solution_default(self):
        return self.eval_solution_single(dict(self.fifo_sizes_base))


def collect_baseline_results(env):
    return [env.eval_solution_default(), env.eval_solution_single({f.id: 2 for f in env.fifos})]


def is_pareto_efficient_simple(results):
    costs = [(math.inf, math.inf) if r.deadlock else (r.latency, r.bram_usage_total) for r in results]
    efficient = [True] * len(costs)
    for i, c in enumerate(costs):
        if efficient[i]:
            for j, cj in enumerate(costs):
                if efficient[j]:
                    efficient[j] = any(a < b for a, b in zip(cj, c))
            efficient[i] = True
    return efficient


def fixed_points(points):
    """A solver that proposes the given named depth assignments."""

    class Solver:
        def __init__(self, env):
            self.env = env

        def solve(self):
            ids = {f.name: f.id for f in self.env.fifos}
            return self.env.eval_solution_parallel([{ids[n]: d for n, d in p.items() if n in ids} for p in points])

    return Solver


@pytest.fixture
def run_advisor(tmp_path, monkeypatch, capsys):
    """Convert the Dense chain and run the advisor pass on a toy trace; return the result."""

    def run(spec, cost, *, proposals=(), selection='min_bram', start_depth=None, env_error=None):
        env = ToyEnv(spec, cost)

        def make_env(path):
            if env_error is not None:
                raise env_error
            return env

        main = types.ModuleType('fifo_advisor.main')
        main.collect_baseline_results = collect_baseline_results
        main.fifo_id_to_name_map_from_env = lambda e: {f.id: f.name for f in e.fifos}
        opt_env = types.ModuleType('fifo_advisor.opt_env')
        opt_env.LSEnv = make_env
        opt_env.is_pareto_efficient_simple = is_pareto_efficient_simple
        monkeypatch.setitem(sys.modules, 'fifo_advisor', types.ModuleType('fifo_advisor'))
        monkeypatch.setitem(sys.modules, 'fifo_advisor.main', main)
        monkeypatch.setitem(sys.modules, 'fifo_advisor.opt_env', opt_env)
        monkeypatch.setattr(sweep, '_solver_classes', lambda: {'heuristic': fixed_points(proposals)})
        monkeypatch.setattr(ls_compat, 'install', lambda: None)
        monkeypatch.setattr(hls_app, 'generate', lambda *a, **k: None)
        monkeypatch.setattr(hls_app, 'verify', lambda *a, **k: (True, True, 1))
        real_find_spec = advisor_mod.importlib.util.find_spec
        monkeypatch.setattr(
            advisor_mod.importlib.util,
            'find_spec',
            lambda name, *a, **k: object() if name in ('lightningsim', 'fifo_advisor') else real_find_spec(name, *a, **k),
        )

        keras_model = Sequential(
            [
                Input((16,), name='x'),
                Dense(32, name='fc1'),
                Activation('relu', name='relu1'),
                Dense(32, name='fc2'),
                Activation('relu', name='relu2'),
                Dense(5, name='fc3'),
            ]
        )
        config = hls4ml.utils.config_from_keras_model(keras_model, granularity='name', backend='VitisUnified')
        hls_model = hls4ml.converters.convert_from_keras_model(
            keras_model,
            hls_config=config,
            output_dir=str(tmp_path),
            project_name='myproject',
            backend='VitisUnified',
            part='xczu9eg-ffvb1156-2-e',
            io_type='io_stream',
            axi_mode='axi_master',
        )
        streams = {v.name: v for v in hls_model.output_vars.values() if 'StreamVariable' in str(type(v)) and v.pragma}
        if start_depth is not None:
            for name in INTER:
                streams[name].pragma = ('stream', start_depth)
        monkeypatch.setattr(hls_model, 'write', lambda *a, **k: None)
        monkeypatch.setattr(hls_model, 'build', lambda *a, **k: None)

        opt = hls4ml.model.optimizer.get_optimizer(ADVISOR_FLOW)
        opt.configure(selection=selection, solvers=('heuristic',))
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                opt.transform(hls_model)
        finally:
            opt.configure(selection='min_bram', solvers=advisor_mod._KNOWN_SOLVERS)

        with open(tmp_path / 'fifo_depths.json') as f:
            depths_file = json.load(f)
        return types.SimpleNamespace(
            depths={name: streams[name].pragma[1] for name in INTER},
            depths_file=depths_file,
            stdout=capsys.readouterr().out,
            warnings=[str(w.message) for w in caught],
        )

    return run


def spec(default_depth=1, names=INTER, width=512):
    return [(name, width, default_depth) for name in names] + WRAPPER


def test_depth2_better_than_depth1_defaults_is_applied(run_advisor):
    # Every inter-layer FIFO deeper than 1 removes a 20-cycle stall; no inter-layer FIFO uses BRAM.
    def cost(d):
        return 200 - 20 * sum(d[n] >= 2 for n in INTER), 33

    result = run_advisor(spec(), cost)
    assert 'already optimal' not in result.stdout
    assert result.depths == dict.fromkeys(INTER, 2)


def test_min_latency_selection_is_applied(run_advisor):
    # A deeper layer3_out saves another 30 cycles at the cost of one BRAM; min_latency should take it.
    def cost(d):
        deep = d['layer3_out'] >= 64
        return 200 - 20 * sum(d[n] >= 2 for n in INTER) - 30 * deep, 33 + deep

    deeper = dict.fromkeys(INTER, 2) | {'layer3_out': 64}
    result = run_advisor(spec(), cost, proposals=[deeper], selection='min_latency')
    assert result.depths == deeper


def test_deadlocking_start_gives_clear_error(run_advisor):
    # LSEnv simulates the generated depths in its constructor and raises when they deadlock (seen with Vitis 2025.1 on
    # the skip-connection CNN with every stream at depth 2), so the pass never reaches its own deadlock handling.
    with pytest.raises(RuntimeError, match='deadlocks at its current FIFO depths'):
        run_advisor(spec(), lambda d: (100, 33), env_error=ValueError('deadlock detected'))


def test_fifo_without_traced_width_is_reported(run_advisor):
    # A FIFO written only with constants gets width 0 from the patched trace, so its BRAM is never counted.
    def cost(d):
        return 74, 33

    result = run_advisor(spec(width=0), cost)
    assert any('no width was traced' in w and 'layer4_out' in w for w in result.warnings), result.warnings


def test_stream_missing_from_trace_is_reported(run_advisor):
    # layer4_out does not appear in the trace; it should keep its depth, be reported and stay in fifo_depths.json.
    def cost(d):
        return 200 - 20 * sum(d.get(n, 1) >= 2 for n in INTER), 33

    result = run_advisor(spec(names=[n for n in INTER if n != 'layer4_out']), cost)
    assert result.depths['layer4_out'] == 1
    assert any('layer4_out' in w for w in result.warnings), result.warnings
    # the model's input and output are function arguments, never FIFOs in the trace
    assert not any("'x'" in w or 'layer6_out' in w for w in result.warnings), result.warnings
    assert result.depths_file['layer4_out'] == {'initial': 1, 'optimized': 1}


def test_tie_with_defaults_keeps_defaults(run_advisor):
    # Depth 2 is no better than the depth-1 defaults, so nothing should change.
    def cost(d):
        return 74, 33

    result = run_advisor(spec(), cost)
    assert result.depths == dict.fromkeys(INTER, 1)


def test_analyze_solution_front_and_selection(monkeypatch):
    def cost(d):
        lat = 200 - 20 * sum(d[n] >= 2 for n in INTER) - (30 if d['layer3_out'] >= 64 else 0)
        return lat, 33 + (d['layer3_out'] >= 64)

    env = ToyEnv(spec(), cost)
    main = types.ModuleType('fifo_advisor.main')
    main.collect_baseline_results = collect_baseline_results
    main.fifo_id_to_name_map_from_env = lambda e: {f.id: f.name for f in e.fifos}
    opt_env = types.ModuleType('fifo_advisor.opt_env')
    opt_env.LSEnv = lambda path: env
    opt_env.is_pareto_efficient_simple = is_pareto_efficient_simple
    monkeypatch.setitem(sys.modules, 'fifo_advisor', types.ModuleType('fifo_advisor'))
    monkeypatch.setitem(sys.modules, 'fifo_advisor.main', main)
    monkeypatch.setitem(sys.modules, 'fifo_advisor.opt_env', opt_env)
    deeper = dict.fromkeys(INTER, 2) | {'layer3_out': 64}
    dup = dict.fromkeys(INTER, 2)
    monkeypatch.setattr(sweep, '_solver_classes', lambda: {'heuristic': fixed_points([deeper, dup])})

    kwargs = dict(solvers=('heuristic',), restrict_names=set(INTER), retrace=False, verbose=False)
    by_bram = sweep.analyze_solution('unused', selection='min_bram', **kwargs)
    assert [(p['latency'], p['bram']) for p in by_bram.front] == [(120, 33), (90, 34)]
    assert by_bram.front[0]['found_by'] == ['baseline', 'heuristic']
    assert by_bram.depths == dict.fromkeys(INTER, 2)

    env.__init__(spec(), cost)
    by_latency = sweep.analyze_solution('unused', selection='min_latency', **kwargs)
    assert by_latency.depths == deeper

    env.__init__(spec(), cost)
    custom = sweep.analyze_solution('unused', selection=lambda front: front[-1], **kwargs)
    assert custom.winner['latency'] == 90
