"""Unprivileged rear-wheel positions/rates, independent of transport elapsed time."""
import base64
import json
import math


class EncoderSamples:
    """Validate coherent native samples; repeated physics samples are never restamped."""

    def __init__(self, max_age=0.5):
        self.max_age = max_age
        self.session = None
        self.sequence = -1
        self.physics_time = None

    def decode(self, raw):
        if not isinstance(raw, str) or len(raw) > 8192:
            raise ValueError('missing or oversized encoder sample')
        if raw.startswith('base64:'):
            raw = base64.b64decode(raw[7:], validate=True).decode('utf-8')
        data = json.loads(raw)
        if not isinstance(data, dict) or data.get('schema_version') != 1:
            raise ValueError('unsupported encoder sample schema')
        session, sequence = data.get('session_id'), data.get('sample_sequence')
        if not isinstance(session, str) or not 1 <= len(session) <= 64:
            raise ValueError('invalid encoder session')
        if type(sequence) is not int or sequence < 0:
            raise ValueError('invalid encoder sequence')
        def finite(value):
            return type(value) in (int, float) and math.isfinite(value)
        age, physics = data.get('sample_age_s'), data.get('physics_time_s')
        if not finite(age) or not 0 <= age <= self.max_age or not finite(physics) or physics < 0:
            raise ValueError('invalid or stale encoder acquisition')
        for key in ('position_rad', 'velocity_rad_s'):
            values = data.get(key)
            if not isinstance(values, list) or len(values) != 2 or not all(finite(v) for v in values):
                raise ValueError('expected two finite encoder '+key)
        if session == self.session:
            if sequence <= self.sequence:
                return None
            if physics <= self.physics_time:
                return None
        self.session, self.sequence, self.physics_time = session, sequence, physics
        return data
