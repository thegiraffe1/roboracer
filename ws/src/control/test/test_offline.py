"""Shared infrastructure runs without ROS, acados or a particular controller."""
import hashlib
import json

import numpy as np
import pytest

from control.offline import TraceWriter, destination, digest, replay_records, trace_records


def test_artifacts_are_exclusive_and_snapshot_explicit_sources(tmp_path):
    source = tmp_path/'controller.py'
    source.write_text('source snapshot\n')
    out = destination(tmp_path/'run', ['example'], {'seed': 42}, {'controller.py': source})
    assert (out/'source/controller.py').read_bytes() == source.read_bytes()
    assert digest(source) == hashlib.sha256(source.read_bytes()).hexdigest()
    assert json.loads((out/'manifest.json').read_text())['environment'] == {'seed': 42}
    with pytest.raises(FileExistsError):
        destination(out, [], {})
    with pytest.raises(ValueError):
        destination(tmp_path/'unsafe', [], {}, {'../source': source})


def test_trace_is_versioned_finite_and_exclusive(tmp_path):
    path = tmp_path/'trace.jsonl'
    with TraceWriter(path, {'controller': 'example', 'config': {'gain': 2}}) as trace:
        trace.write({'kind': 'step', 'input': np.zeros(2), 'output': np.float64(2)})
        with pytest.raises(ValueError):
            trace.write({'invalid': float('nan')})
    rows = list(trace_records(path))
    assert rows[0]['schema'] == 1
    assert rows[1]['input'] == [0., 0.]
    with pytest.raises(FileExistsError):
        TraceWriter(path, {})


@pytest.mark.parametrize('stateful', [False, True])
def test_replay_supports_stateless_and_checkpointed_controllers(tmp_path, stateful):
    # A proportional controller and an accumulator use the same trace/selection
    # infrastructure with different adapter semantics and record payloads.
    path = tmp_path/'trace.jsonl'
    with TraceWriter(path, {'controller': 'accumulator' if stateful else 'proportional'}) as trace:
        for step in range(3):
            trace.write({'kind': 'step', 'input': 2, 'checkpoint': step,
                         'output': step+2 if stateful else 4})
    with path.open('a') as stream:
        stream.write('{"unfinished":')
    rows = trace_records(path)
    next(rows)

    def evaluate(row):
        actual = row['checkpoint']+row['input'] if stateful else 2*row['input']
        return {'passed': actual == row['output']}

    checks = list(replay_records(rows, evaluate, skip=1, limit=2, kind='step'))
    assert checks == [{'solve_index': 1, 'passed': True}, {'solve_index': 2, 'passed': True}]
    with pytest.raises(json.JSONDecodeError):
        next(rows)
    rows.close()


@pytest.mark.parametrize('skip,limit', [(-1, None), (0, 0), (False, 1)])
def test_invalid_replay_selection_rejected(skip, limit):
    with pytest.raises(ValueError):
        list(replay_records([], lambda row: {}, skip=skip, limit=limit))
