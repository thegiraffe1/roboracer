import json
import numpy as np
import pytest
from control.map2_runtime import SpeedCommand, stage_preview, SolveTrace
from control.map2_vendor.mpc_map2_core import Map2Profile


def test_acceleration_accumulates_instead_of_reanchoring_to_measurement():
    command = SpeedCommand(3., .5, 2., .05)
    values = [command.step(.5, 1., .05) for _ in range(80)]
    assert values[-1] > 1.3  # legacy translation returned 1.025 every cycle
    assert np.max(np.diff([0., *values])) <= .025 + 1e-12


def test_slew_saturation_noise_and_rearm():
    command = SpeedCommand(.6, .5, 2., .05)
    values = [command.step(.5, 100. if k % 2 else 0., .05) for k in range(100)]
    diff = np.diff([0., *values])
    assert diff.max() <= .025 + 1e-12 and diff.min() >= -.1 - 1e-12
    assert max(values) <= .6 and min(values) >= 0
    command.reset()
    assert command.step(.5, 100., 20.) == pytest.approx(.025)
    for _ in range(30):
        command.step(-2., 0., .05)
    assert command.value == 0.


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_nonfinite_command_rejected(bad):
    with pytest.raises(ValueError):
        SpeedCommand(3., .5, 2., .05).step(bad, 1., .05)


def test_preview_uses_achievable_distance_and_preserves_stop_reference():
    p = Map2Profile(np.array([0., 1., 10.]), np.array([4., 4., 4.]),
                    np.array([0., 1., 1.]), np.zeros(3), np.ones(3), np.ones(3))
    cfg = {'horizon_nodes': 20, 'dt': .05, 'max_acceleration': .5, 'max_deceleration': 2.}
    params, refs = stage_preview(p, 0., cfg)
    assert params[-1, 0] < .25  # desired-speed schedule previously sampled almost 4 m ahead
    assert refs == pytest.approx(np.full(20, 4.))
    p.speed_mps[:] = 0.
    _, refs = stage_preview(p, 0., cfg)
    assert refs == pytest.approx(np.zeros(20))


def test_trace_exclusive_finite_versioned(tmp_path):
    path = tmp_path/'trace.jsonl'
    trace = SolveTrace(path, {'dt': .05})
    trace.write({'kind': 'solve', 'x0': np.zeros(5)})
    trace.close()
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert rows[0]['schema'] == 1 and len(rows[0]['sources']) == 5
    assert rows[1]['x0'] == [0.] * 5
    with pytest.raises(FileExistsError):
        SolveTrace(path, {})
