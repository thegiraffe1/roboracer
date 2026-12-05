# Shared offline testing infrastructure

`control.offline` contains ROS-independent artifact directories, source snapshots,
SHA-256 hashing, finite JSON serialization, versioned JSONL traces and streaming
replay selection. It imports neither a controller nor a solver. This commit can
be cherry-picked independently of the bicycle MPC implementation.

Adapters supply configuration, numerical/source provenance, input/output records,
checkpoint restoration and output comparison. A trace never imports executable
code or chooses an adapter. For example, a pure pursuit adapter can record a path,
pose and lookahead, then compare steering without loading an MPC solver.

```python
from control.offline import TraceWriter, trace_records, replay_records

with TraceWriter("new-trace.jsonl", {"controller": "example", "config": {}}) as trace:
    trace.write({"kind": "step", "input": 2, "output": 4})

rows = trace_records("new-trace.jsonl")
header = next(rows)
# Check adapter identity/configuration/provenance before invoking your controller.
checks = list(replay_records(rows, lambda row: {
    "passed": 2 * row["input"] == row["output"]
}, kind="step"))
rows.close()
```

Directories and traces are exclusive. Choose new paths for each trial. A truncated
JSON tail raises an error if consumed; a replay limit stops before consuming it.
Line buffering is not per-record fsync. Source snapshots should include licenses.
Adapters remain responsible for provenance compatibility, seeds, input validity,
safe topic selection, metrics and the distinction between a synthetic plant,
reconstructed historical inputs and exact execution replay.

Run `python3 -m pytest ws/src/control/test/test_offline.py -q` with the control
source directory on `PYTHONPATH`. Tests exercise both stateless and checkpointed
controller callbacks without ROS or acados.
