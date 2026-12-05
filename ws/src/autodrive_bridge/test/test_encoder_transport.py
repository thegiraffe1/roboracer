"""Actual DDS delivery of coherent rates, isolated by the bridge fixture's domain 97."""
import json
import time

from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter

from autodrive_bridge.fast_bridge import FastBridge
from autodrive_bridge.wheel_odom import WheelOdom
from test_fast_bridge import FRAME


def test_rates_reach_odometry_without_transport_differentiation():
    bridge = FastBridge()
    bridge.wheel_speed_source = 'encoder_velocity'
    odom = WheelOdom(parameter_overrides=[
        Parameter('wheel_speed_source', value='encoder_velocity'),
        Parameter('use_imu_yaw_rate', value=False),
    ])
    observer = Node('encoder_rate_observer')
    received = []
    observer.create_subscription(Odometry, '/odom', received.append, 10)
    executor = SingleThreadedExecutor()
    for node in [bridge.node, odom, observer]:
        executor.add_node(node)

    def spin(seconds):
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            executor.spin_once(timeout_sec=.01)

    try:
        spin(2.5)  # DDS matching and the real duplicate guard's startup hold.
        for i in range(8):
            data = dict(schema_version=1, session_id='dds-sensor', sample_sequence=i,
                        physics_time_s=10 + i * .01, sample_age_s=.001,
                        position_rad=[i * .01 / .0585] * 2, velocity_rad_s=[1. / .0585] * 2)
            frame = dict(FRAME, **{'V1 Wheel Encoders': json.dumps(data)})
            bridge.on_frame(frame)
            spin(.1)  # Ten times slower delivery than the sensor's physics clock.
        assert received
        assert abs(received[-1].twist.twist.linear.x - 1.) < 1e-9
        assert abs(odom.dist - .07) < 1e-9
        before = len(received)
        for _ in range(4):
            bridge.on_frame(frame)
            spin(.1)
        assert len(received) == before  # Duplicate acquisition gets no fresh /odom stamp.
    finally:
        executor.shutdown()
        for node in [observer, odom, bridge.node]:
            node.destroy_node()
