"""Controller-independent offline artifacts, traces and replay iteration.

No ROS or controller imports. Callers supply provenance, source files and the
replay callback explicitly; traces never select or import executable adapters.
"""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def dump(path, value):
    Path(path).write_text(json.dumps(value, default=json_value, indent=2, allow_nan=False)+'\n')


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            value.update(block)
    return value.hexdigest()


def destination(path, command, environment, sources=None):
    """Create an exclusive artifact directory with explicit provenance and sources.

    Source keys are flat snapshot filenames; values are source paths. Copy license
    files alongside third-party snapshots. Environment collection belongs to the
    adapter so this module has no solver, simulator or host-path assumptions.
    """
    sources = sources or {}
    if any(Path(name).name != name or name in ('', '.', '..') for name in sources):
        raise ValueError('source snapshot names must be flat filenames')
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    dump(path/'manifest.json', {'schema': 1, 'command': command, 'environment': environment})
    if sources:
        source = path/'source'
        source.mkdir()
        for name, origin in sources.items():
            shutil.copyfile(origin, source/name)
    return path


class TraceWriter:
    """Exclusive JSONL trace with a versioned, adapter-supplied header.

    Rejects nonfinite numeric values. Line buffering does not guarantee fsync;
    an interrupted write can leave an incomplete final record.
    """
    def __init__(self, path, metadata):
        header = {**metadata, 'kind': 'header', 'schema': 1}
        encoded = json.dumps(header, default=json_value, allow_nan=False)
        self.stream = Path(path).open('x', buffering=1)
        self.stream.write(encoded+'\n')

    def write(self, record):
        self.stream.write(json.dumps(record, default=json_value, allow_nan=False)+'\n')

    def close(self):
        self.stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *exception):
        self.close()


def trace_records(path):
    """Stream records; report malformed/partial JSON instead of silently dropping it."""
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def replay_records(records, evaluate, skip=0, limit=None, kind='solve'):
    """Evaluate selected records through an explicitly supplied controller adapter.

    The adapter restores controller state, invokes it and compares outputs. This
    iterator handles selection only: indices count matching records, and reaching
    the limit never consumes another record (including an interrupted tail).
    """
    if type(skip) is not int or skip < 0:
        raise ValueError('skip must be a nonnegative integer')
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError('limit must be a positive integer')
    index, count = -1, 0
    for row in records:
        if row.get('kind') != kind:
            continue
        index += 1
        if index < skip:
            continue
        yield {'solve_index': index, **evaluate(row)}
        count += 1
        if limit is not None and count >= limit:
            return
