"""Managed MPC tuning maps declared parameters; no ROS graph is created."""
import pytest
from benchmark.collector.config import resolve


def config():
    return {'experiment': {'map': 'synthetic'}, 'components': {
        'localization': {'type': 'mcl'}, 'controller': {'type': 'map2', 'params': {}}}}


def test_managed_mpc_tuning_and_trace_parameters():
    result = resolve(config(), ['components.controller.params.q_n=0',
                                'components.controller.params.horizon_nodes=40',
                                'components.controller.params.command_tracking_gain=0.5',
                                'components.controller.params.nlp_solver_type=SQP',
                                'components.controller.params.solve_trace_path=/tmp/exclusive.jsonl'])
    params = result['components']['controller']['params']
    assert params['q_n'] == 0. and type(params['q_n']) is float
    assert params['horizon_nodes'] == 40
    assert params['nlp_solver_type'] == 'SQP'


@pytest.mark.parametrize('override', ['horizon_nodes=1', 'horizon_nodes=2.5', 'q_n=-1',
                                     'dt=0', 'nlp_solver_type=unsupported',
                                     'solve_trace_path=3', 'qp_solver_iter_max=0'])
def test_bad_managed_mpc_tuning_rejected(override):
    with pytest.raises(ValueError):
        resolve(config(), ['components.controller.params.'+override])
