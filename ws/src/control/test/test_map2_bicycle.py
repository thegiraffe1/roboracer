"""Real acados feasibility regressions; run with /opt/map2_venv/bin/python3."""
import importlib.util
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec('acados_template') is None or importlib.util.find_spec('casadi') is None,
    reason='requires the isolated MAP2 acados environment')


def test_bicycle_predictions_have_only_achievable_controls():
    from control.map2_bicycle import BicycleMPC
    config = {'horizon_nodes': 20, 'dt': .05, 'wheelbase': .33,
              'steering_rate': 2., 'max_steering_angle': .524, 'v_x_min': .1}
    solver = BicycleMPC(config)
    for curvature in (0., .3, -.3):
        solver._last_x = solver._last_u = None
        initial = np.array([0., .05, .05, .2, 0.])
        for _ in range(3):
            command, controls, states, status = solver.solve(
                initial, np.tile([curvature, .4, .4], (20, 1)), np.full(20, .4))
            assert status == 0
            assert np.isfinite(states).all()
            assert controls.shape == (20, 2)  # acceleration and steering rate, no lateral actuator
            assert np.all(controls[:, 0] <= .5 + 1e-5)
            assert np.all(controls[:, 0] >= -2. - 1e-5)
            assert np.max(np.abs(controls[:, 1])) <= 2. + 1e-5
            assert np.max(np.abs(states[:, 4])) <= .524 + 1e-5
            assert np.min(states[:, 3]) >= -1e-5
            assert command[1] == 0.
            assert command[0] <= initial[3] + .5 * .05 + 1e-5


def test_full_warm_start_trace_replay(tmp_path):
    from control.map2_bicycle import BicycleMPC
    from control.map2_runtime import SolveTrace
    from control.map2_offline import replay
    solver = BicycleMPC({'horizon_nodes': 10, 'dt': .05})
    path = tmp_path/'trace.jsonl'
    trace = SolveTrace(path, solver.config)
    for _ in range(5):
        state = np.array([0., .02, .01, .5, .02])
        params = np.tile([.2, .4, .4], (10, 1));refs = np.full(10, 2.)
        warm = solver.snapshot()
        _, controls, states, status = solver.solve(state, params, refs)
        trace.write({'kind': 'solve', 'x0': state, 'parameters': params,
                     'references': refs, 'warm_start': warm, 'status': status,
                     'controls': controls, 'states': states})
    trace.close()
    result = replay(path, tmp_path/'replay')
    assert result['solves'] == 5
    assert result['passed']
