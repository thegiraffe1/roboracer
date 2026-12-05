"""Offline model contract with the actual ROS callback, no ROS participants."""
from types import SimpleNamespace
import numpy as np
import pytest
from pathlib import Path
import yaml
pytest.importorskip('rclpy')
from rclpy.time import Time
from ackermann_msgs.msg import AckermannDriveStamped
from autodrive_bridge.adapter import Adapter
from control.map2_runtime import AdapterSpeedLoop


def test_offline_speed_loop_matches_production_adapter():
    messages = []
    clock = [1_000_000_000]
    node = SimpleNamespace(guard=SimpleNamespace(ok=True), integral=0., v_cmd=0.,
                           last_ctrl_t=None, vx=0., cmd_timeout=.5, unstick=False,
                           max_accel=2.5, max_decel=6.9, i_max=1., kff=.04,
                           kp=.006, kp_brake=.03, ki=.006, max_throttle=1., max_steer=.524)
    # Catch configuration drift as well as changes to the callback equations.
    configured = yaml.safe_load((Path(__file__).resolve().parents[2]/'autodrive_bridge/config/adapter.yaml').read_text())['adapter']['ros__parameters']
    for attr, key in {'max_accel': 'max_acceleration', 'max_decel': 'max_deceleration',
                      'kff': 'speed_kff', 'kp': 'speed_kp', 'kp_brake': 'speed_kp_brake',
                      'ki': 'speed_ki', 'i_max': 'speed_i_max', 'cmd_timeout': 'cmd_timeout',
                      'max_throttle': 'max_throttle'}.items():
        setattr(node, attr, configured[key])
    node.get_clock = lambda: SimpleNamespace(now=lambda: Time(nanoseconds=clock[0]))
    node.throttle_pub = SimpleNamespace(publish=lambda m: messages.append(m.data))
    node.steer_pub = SimpleNamespace(publish=lambda m: None)
    model = AdapterSpeedLoop()
    rng = np.random.default_rng(42)
    for k in range(100):
        dt = .6 if k == 50 else .05
        clock[0] += round(dt*1e9)
        requested = 0. if k > 80 else float(rng.uniform(0., 3.))
        node.vx = float(rng.uniform(0., 3.)) if k < 95 else 0.
        msg = AckermannDriveStamped();msg.drive.speed = requested
        Adapter.drive_cb(node, msg)
        assert model.step(requested, node.vx, dt) == pytest.approx(messages[-1], abs=1e-7)
        assert model.v_cmd == pytest.approx(node.v_cmd)
        assert model.integral == pytest.approx(node.integral)
