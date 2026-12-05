import json
import numpy as np
import pytest
from control.map2_runtime import SpeedCommand, effective_config
from control.map2_offline import destination, overrides, dynamics


def test_corrected_velocity_interface_reaches_target_under_servo_lag():
    dt = .05
    corrected = SpeedCommand(3., .5, 2., dt)
    speed, old_speed = 0., 0.
    for _ in range(240):
        acceleration = .5 if speed < 3. else 0.
        command = corrected.step(acceleration, speed, dt)
        speed += (command-speed)*dt/.3
        # Same optimizer acceleration interpreted through the previous one-step state interface.
        old_command = min(old_speed+.5*dt, 3.)
        old_speed += (old_command-old_speed)*dt/.3
    assert speed > 2.8
    assert old_speed < 1.1


def test_overrides_reject_unused_and_nonfinite_settings():
    for value in ['unknown=1', 'q_n=NaN', 'horizon_nodes=2.5', 'dt=0', 'q_n=-1', 'nlp_solver_type="wrong"']:
        with pytest.raises(ValueError):
            overrides([value])
    assert overrides(['q_n=200'])['q_n'] == 200


def test_exclusive_artifact_directory(tmp_path):
    path = tmp_path/'result'
    destination(path, ['test'])
    assert json.loads((path/'manifest.json').read_text())['schema'] == 1
    with pytest.raises(FileExistsError):
        destination(path, ['test'])


def test_bicycle_equilibrium_has_no_free_sideways_velocity():
    cfg = effective_config({})
    kappa = .4
    state = [0., 0., 0., 2., np.arctan(cfg['wheelbase']*kappa)]
    assert dynamics(state, 0., 0., kappa, cfg['wheelbase']) == pytest.approx([2., 0., 0., 0., 0.])


def test_trace_reader_is_lazy_and_keeps_partial_tail_explicit(tmp_path):
    from control.map2_offline import trace_records
    path = tmp_path/'partial.jsonl'
    path.write_text('{"kind":"header"}\n{"kind":"solve"}\n{"unfinished":')
    records = trace_records(path)
    assert next(records)['kind'] == 'header'
    assert next(records)['kind'] == 'solve'
    with pytest.raises(json.JSONDecodeError):
        next(records)


def test_bicycle_replay_adapter_uses_shared_checkpoint_selection(tmp_path, monkeypatch):
    from control.map2_runtime import SolveTrace, source_hashes
    from control.map2_offline import replay

    class RecordedSolver:
        def __init__(self, config):
            self.config = config

        def restore(self, checkpoint):
            self.checkpoint = checkpoint

        def solve(self, x0, parameters, references):
            return None, np.array([[self.checkpoint]]), np.array([x0]), 0

        def diagnostics(self, residuals=False):
            return {'recomputed': residuals}

    monkeypatch.setattr('control.map2_bicycle.BicycleMPC', RecordedSolver)
    path = tmp_path/'trace.jsonl'
    with SolveTrace(path, {}) as trace:
        for index in range(3):
            trace.write({'kind': 'solve', 'warm_start': index, 'x0': [index],
                         'parameters': [], 'references': [], 'status': 0,
                         'controls': [[index]], 'states': [[index]]})
    result = replay(path, tmp_path/'replay', skip=1, limit=1)
    assert result['passed'] and result['solves'] == 1
    assert result['checks'][0]['solve_index'] == 1
    manifest = json.loads((tmp_path/'replay/manifest.json').read_text())
    assert manifest['environment']['sources'] == source_hashes()
    assert (tmp_path/'replay/source/offline.py').is_file()
