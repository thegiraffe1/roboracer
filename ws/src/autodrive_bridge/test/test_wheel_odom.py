import math
import pytest
from builtin_interfaces.msg import Time
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32
from rclpy.parameter import Parameter

from autodrive_bridge.wheel_odom import WheelOdom, reset_jump

R = 0.0585   # wheel_radius default


def stamp(t):
    return Time(sec=int(t), nanosec=int(round((t - int(t)) * 1e9)))


def frame(node, t, dist, gyro=None):
    """One sim frame: both encoders at `dist` metres of travel, then (unless None) the IMU."""
    for cb in (node.left_cb, node.right_cb):
        js = JointState()
        js.header.stamp = stamp(t)
        js.position = [dist / R]
        cb(js)
    if gyro is not None:
        imu = Imu()
        imu.header.stamp = stamp(t)
        imu.angular_velocity.z = gyro
        node.imu_cb(imu)


@pytest.fixture
def node():
    n = WheelOdom()
    yield n
    n.destroy_node()


def test_reset_jump():
    assert reset_jump((0.0, 0.0, 0.0), (0.01, -1.0 / R, -1.0 / R), R, 30.0)      # 1 m back in 10 ms
    assert not reset_jump((0.0, 0.0, 0.0), (0.01, 0.1 / R, 0.1 / R), R, 30.0)    # 10 m/s
    # bunched frames: wall-clock stamps 1 ms apart, a normal frame's travel
    assert not reset_jump((0.0, 0.0, 0.0), (0.001, 0.11 / R, 0.11 / R), R, 30.0)


def test_sim_steering_feedback_is_radians(node):
    node.use_imu = False  # exercise the bicycle-model fallback
    node.steering_cb(Float32(data=0.2))
    frame(node, 1.0, 0.0)
    frame(node, 1.1, node.wheelbase)
    assert node.yaw == pytest.approx(math.tan(0.2))


def test_short_drive_reset_not_integrated(node):
    # 1 m in 100 frames, then a reset: no IMU in the reset frames, encoders back to the start
    for i in range(101):
        frame(node, 1.0 + 0.01 * i, 0.01 * i, gyro=0.0)
    x = node.x
    assert x == pytest.approx(1.0)
    frame(node, 2.01, 1.01)
    frame(node, 2.02, 0.0)
    frame(node, 2.03, 0.0)
    frame(node, 2.04, 0.0, gyro=0.0)
    assert node.x == pytest.approx(x)   # pose continues from where it was, no jump back
    frame(node, 2.05, 0.01, gyro=0.0)
    assert node.x == pytest.approx(x + 0.01)


def test_gyro_gap_capped(node):
    frame(node, 1.0, 0.0, gyro=2.0)
    frame(node, 1.5, 0.1, gyro=2.0)     # 0.5 s stall at 2 rad/s
    assert node.yaw == pytest.approx(2.0 * node.max_gyro_dt)


def test_distance_heading_is_independent_of_transport_clock(node):
    node.use_imu = False
    node.steering_cb(Float32(data=.2))
    frame(node, 1., 0.)
    frame(node, 3., .1, gyro=2.)
    assert node.yaw == pytest.approx(.1 * math.tan(.2) / node.wheelbase)


class Messages:
    def __init__(self):
        self.messages = []

    def publish(self, msg):
        self.messages.append(msg)


@pytest.fixture
def rate_node():
    node = WheelOdom(parameter_overrides=[
        Parameter('wheel_speed_source', value='encoder_velocity'),
        Parameter('use_imu_yaw_rate', value=False),
    ])
    node.odom_pub = Messages()
    node.guard.ok = True
    yield node
    node.destroy_node()


def encoder_frame(node, t, distance, speed=1.):
    msg = JointState()
    msg.header.stamp = stamp(t)
    msg.header.frame_id = 'base_link'
    msg.name = ['left_encoder', 'right_encoder']
    msg.position = [distance / R, distance / R]
    msg.velocity = [speed / R, speed / R]
    node.encoders_cb(msg)
    return msg


@pytest.mark.parametrize('ratio', [1., .5, .1])
def test_encoder_rate_speed_survives_slow_physics(rate_node, ratio):
    node = rate_node
    node.steering_cb(Float32(data=.2))
    for i in range(10):
        encoder_frame(node, 1 + i * .1, i * .1 * ratio)
    odom = node.odom_pub.messages[-1]
    assert odom.twist.twist.linear.x == pytest.approx(1.)
    assert node.dist == pytest.approx(.9 * ratio)
    assert node.yaw == pytest.approx(node.dist * math.tan(.2) / node.wheelbase)
    assert odom.header.stamp == stamp(1.9)


def test_encoder_rate_handles_reverse_and_unequal_wheels(rate_node):
    node = rate_node
    encoder_frame(node, 1., 0., -1.)
    msg = encoder_frame(node, 1.1, -.1, -1.)
    msg.header.stamp = stamp(1.2)
    msg.velocity = [-1.5 / R, -.5 / R]
    node.encoders_cb(msg)
    assert node.odom_pub.messages[-1].twist.twist.linear.x == pytest.approx(-1.)


@pytest.mark.parametrize('bad', [math.nan, math.inf, 1000.])
def test_invalid_rates_withhold_odom(rate_node, bad):
    node = rate_node
    encoder_frame(node, 1., 0.)
    msg = JointState()
    msg.header.stamp = stamp(1.1)
    msg.header.frame_id = 'base_link'
    msg.name = ['left_encoder', 'right_encoder']
    msg.position = [.1 / R, .1 / R]
    msg.velocity = [bad, bad]
    node.encoders_cb(msg)
    assert not node.odom_pub.messages


def test_duplicate_or_old_rate_header_cannot_move_pose(rate_node):
    node = rate_node
    encoder_frame(node, 1., 0.)
    encoder_frame(node, 1.1, .1)
    count, x = len(node.odom_pub.messages), node.x
    encoder_frame(node, 1.1, .2)
    encoder_frame(node, 1., .3)
    assert node.x == x and len(node.odom_pub.messages) == count


def test_opposite_nonphysical_rates_cannot_cancel_into_valid_speed(rate_node):
    node = rate_node
    encoder_frame(node, 1., 0.)
    msg = JointState()
    msg.header.stamp = stamp(1.1)
    msg.header.frame_id = 'base_link'
    msg.name = ['left_encoder', 'right_encoder']
    msg.position = [0., 0.]
    msg.velocity = [10000., -10000.]
    node.encoders_cb(msg)
    assert not node.odom_pub.messages


def test_source_gap_references_encoders_before_resuming(rate_node):
    node = rate_node
    encoder_frame(node, 1., 0.)
    encoder_frame(node, 1.1, .1)
    x, count = node.x, len(node.odom_pub.messages)
    encoder_frame(node, 3., 5.)
    assert node.x == x and len(node.odom_pub.messages) == count
    encoder_frame(node, 3.1, 5.1)
    assert node.x == pytest.approx(x + .1)
