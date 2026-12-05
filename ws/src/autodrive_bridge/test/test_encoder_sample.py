import base64
import json
import math

import pytest
from autodrive_bridge.encoder_sample import EncoderSamples


def encoded(**changes):
    data = dict(schema_version=1, session_id='sensor-session', sample_sequence=1,
                physics_time_s=1., sample_age_s=.01,
                position_rad=[1., 2.], velocity_rad_s=[3., 4.])
    data.update(changes)
    return json.dumps(data)


def test_native_packet_is_independent_of_privileged_data():
    decoder = EncoderSamples()
    value = 'base64:' + base64.b64encode(encoded().encode()).decode()
    assert decoder.decode(value)['velocity_rad_s'] == [3., 4.]


def test_repeated_source_is_not_restamped_and_physics_pause_is_not_fresh():
    decoder = EncoderSamples()
    assert decoder.decode(encoded())
    assert decoder.decode(encoded()) is None
    assert decoder.decode(encoded(sample_sequence=2)) is None
    assert decoder.decode(encoded(sample_sequence=3, physics_time_s=1.001))


def test_new_sensor_session_can_restart_its_clock():
    decoder = EncoderSamples()
    decoder.decode(encoded())
    assert decoder.decode(encoded(session_id='restarted', physics_time_s=0.))


@pytest.mark.parametrize('changes', [
    dict(sample_age_s=.501), dict(sample_age_s=-1),
    dict(velocity_rad_s=[math.nan, 1.]), dict(velocity_rad_s=[math.inf, 1.]),
    dict(position_rad=[1.]), dict(physics_time_s=math.inf), dict(sample_sequence=True),
    dict(session_id=''), dict(schema_version=2),
])
def test_bad_sample_does_not_poison_next_good_sample(changes):
    decoder = EncoderSamples()
    with pytest.raises(ValueError):
        decoder.decode(encoded(**changes))
    assert decoder.decode(encoded())


@pytest.mark.parametrize('raw', [None, 'null', '{', 'base64:!!!!', 'x' * 8193])
def test_missing_or_malformed_samples_are_rejected(raw):
    with pytest.raises((ValueError, TypeError)):
        EncoderSamples().decode(raw)
