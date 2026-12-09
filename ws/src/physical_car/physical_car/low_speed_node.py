"""Interactive physical-car experiment through the existing joystick command gate."""
import csv
import hashlib
from dataclasses import asdict
import json
import math
from pathlib import Path
import select
import signal
import sys
import time
from datetime import datetime, timezone

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rcl_interfaces.srv import GetParameters
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from ackermann_msgs.msg import AckermannDriveStamped
from sensor_msgs.msg import Joy, LaserScan
from std_srvs.srv import Trigger
from vesc_msgs.msg import VescStateStamped
import yaml

from .authorization import Authorization
from .low_speed import Experiment, Settings
from .profile import validate_profile


class LowSpeedNode(Node):
    def __init__(self, **kwargs):
        super().__init__('low_speed_experiment', **kwargs)
        p = self.declare_parameter
        if self.get_parameter('use_sim_time').value:
            raise ValueError('physical low-speed experiment requires wall time')
        profile_path = Path(p('profile', '').value)
        profile = yaml.safe_load(profile_path.read_text())
        validate_profile(profile)
        hardware = profile['/**']['ros__parameters']
        if hardware['speed_to_erpm_offset'] != 0.0:
            raise ValueError('experiment requires zero ERPM at zero speed; review converter offset')
        self.gain = hardware['speed_to_erpm_gain']
        defaults = Settings()
        values = {key: p(key, list(value) if key == 'speeds' else value).value
                  for key, value in asdict(defaults).items()}
        values['speeds'] = tuple(values['speeds'])
        self.experiment = Experiment(Settings(**values))
        if self.experiment.settings.max_speed > hardware['speed_limit']:
            raise ValueError('max_speed exceeds hardware profile speed_limit')
        self.timeout = p('input_timeout_s', 0.15).value
        self.clearance = p('front_clearance_m', 1.0).value
        self.max_current = p('max_motor_current_a', 15.0).value
        self.max_temp = p('max_temperature_c', 60.0).value
        self.note = p('condition_notes', '').value
        if any(not math.isfinite(v) or v <= 0 for v in (
                self.timeout, self.clearance, self.max_current, self.max_temp)):
            raise ValueError('input timeout, clearance and electrical limits must be positive')
        if self.timeout > self.experiment.settings.max_sample_gap_s:
            raise ValueError('input_timeout_s must not exceed max_sample_gap_s')
        self.joy_logic = Authorization(joy_timeout=min(hardware['joy_timeout'], self.timeout))
        self.expected = {
            'physical_command_gate': {'speed_limit': hardware['speed_limit']},
            'ackermann_to_vesc': {'speed_to_erpm_gain': self.gain, 'speed_to_erpm_offset': 0.0},
            'vesc_driver': {'speed_only': True, 'command_timeout': profile['vesc_driver']['ros__parameters']['command_timeout']}}
        self.hardware_clients = {name: self.create_client(GetParameters, f'/{name}/get_parameters')
                                 for name in self.expected}
        self.checks, self.pending_start = {}, False
        self.core_seen = self.scan_seen = None
        self.stamps = {}
        self.invalid = {}
        self.front = None
        self.quit_requested = False
        self.previous_tick = time.monotonic()
        self.prompt_key = None
        self.event_index = 0
        self.graph_error = 'waiting for graph discovery'
        self.next_graph_check = 0.0
        self.pub = self.create_publisher(AckermannDriveStamped, '/drive', 1)
        self.create_subscription(VescStateStamped, '/sensors/core', self.core_cb, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Joy, '/joy', self.joy_cb, qos_profile_sensor_data)
        self.create_subscription(AckermannDriveStamped, '/ackermann_cmd', self.gated_cb, 10)
        self.gated_seen, self.gated_speed = None, None
        root = Path(p('output_root', 'benchmark_runs/runs').value).expanduser()
        run_id = 'low-speed-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        self.output = root/run_id
        self.output.mkdir(parents=True, exist_ok=False)
        self.events_file = (self.output/'events.jsonl').open('x')
        self.samples_file = (self.output/'telemetry.csv').open('x', newline='')
        self.samples_writer = csv.writer(self.samples_file)
        self.samples_writer.writerow(['receipt_monotonic_s', 'source_stamp_ns', 'erpm', 'wheel_speed_mps',
                                     'current_motor_a', 'voltage_v', 'temp_fet_c', 'temp_motor_c',
                                     'duty_cycle', 'tachometer', 'fault_code'])
        self.commands_file = (self.output/'commands.csv').open('x', newline='')
        self.commands_writer = csv.writer(self.commands_file)
        self.commands_writer.writerow(['receipt_monotonic_s', 'source', 'speed_mps', 'steering_rad', 'state'])
        (self.output/'metadata.json').write_text(json.dumps({
            'schema_version': 1, 'profile': profile, 'settings': values, 'condition_notes': self.note,
            'source_sha256': {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                              for name in ('low_speed.py', 'low_speed_node.py')},
            'profile_path': str(profile_path.resolve()), 'front_clearance_m': self.clearance,
            'max_motor_current_a': self.max_current, 'max_temperature_c': self.max_temp,
            'input_timeout_s': self.timeout, 'feedback_is_primary': True}, indent=2, allow_nan=False))
        self.create_service(Trigger, '/low_speed/start', self.start_cb)
        self.create_service(Trigger, '/low_speed/stop', self.stop_cb)
        self.create_timer(0.02, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info(f'Artifacts: {self.output.resolve()}')
        self.get_logger().info('Commands: start, stop, note <text>, quit; grades follow rest. Hold ONLY joystick button 5.')

    def fresh_stamp(self, key, msg):
        stamp = msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
        age = (self.get_clock().now().nanoseconds-stamp)*1e-9
        future_tolerance = 0.005 if key == 'scan' else 0.0
        if not -future_tolerance <= age < self.timeout or stamp <= self.stamps.get(key, 0):
        # if not 0 <= age < self.timeout or stamp <= self.stamps.get(key, 0):
            self.invalidate(key, 'stale, duplicate, future or regressed source stamp')
            return False
        self.stamps[key] = stamp
        self.invalid.pop(key, None)
        return True

    def invalidate(self, key, reason):
        self.invalid[key] = reason
        if self.experiment.state in ('rest', 'running', 'stopping'):
            self.experiment.abort(time.monotonic(), f'{key}: {reason}')

    def core_cb(self, msg):
        now = time.monotonic()
        if not self.fresh_stamp('core', msg):
            return
        s = msg.state
        values = (s.speed, s.current_motor, s.voltage_input, s.temp_fet, s.temp_motor, s.duty_cycle)
        if not all(math.isfinite(v) for v in values):
            self.invalidate('core', 'nonfinite VESC telemetry')
            return
        self.core_seen = now
        speed = s.speed/self.gain  # deliberately bypass vesc_to_odom's 0.05 m/s deadband
        self.experiment.observe(now, speed)
        self.samples_writer.writerow([now, self.stamps['core'], s.speed, speed, s.current_motor,
                                      s.voltage_input, s.temp_fet, s.temp_motor, s.duty_cycle,
                                      s.displacement, s.fault_code])
        fault = None
        if s.fault_code:
            fault = f'VESC fault {s.fault_code}'
        elif abs(s.current_motor) > self.max_current:
            fault = 'motor current limit exceeded'
        elif max(s.temp_fet, s.temp_motor) > self.max_temp:
            fault = 'temperature limit exceeded'
        elif abs(speed) > self.experiment.settings.max_speed*1.25:
            fault = 'measured wheel speed exceeds experiment bound'
        if fault:
            self.invalidate('core', fault)

    def scan_cb(self, msg):
        if not self.fresh_stamp('scan', msg):
            return
        if (msg.header.frame_id != 'laser' or not msg.ranges or
                not all(math.isfinite(v) for v in (msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max))
                or msg.angle_increment == 0 or not 0 <= msg.range_min < msg.range_max):
            self.invalidate('scan', 'invalid laser geometry/frame')
            return
        rays = [r for i, r in enumerate(msg.ranges)
                if abs(math.atan2(math.sin(msg.angle_min+i*msg.angle_increment),
                                  math.cos(msg.angle_min+i*msg.angle_increment))) <= math.pi/6]
        # Unknown/out-of-range returns cannot establish a clear corridor.
        if not rays or any(not math.isfinite(r) or not msg.range_min <= r <= msg.range_max for r in rays):
            self.invalidate('scan', 'front scan sector unavailable')
            return
        self.front, self.scan_seen = min(rays), time.monotonic()

    def joy_cb(self, msg):
        if not self.fresh_stamp('joy', msg):
            self.joy_logic.stop()
            return
        age = (self.get_clock().now().nanoseconds-self.stamps['joy'])*1e-9
        self.joy_logic.joystick(msg.axes, msg.buttons, time.monotonic()-age)

    def gated_cb(self, msg):
        if self.fresh_stamp('gate', msg):
            self.gated_speed, self.gated_seen = msg.drive.speed, time.monotonic()
            if (not all(math.isfinite(v) for v in (self.gated_speed, msg.drive.steering_angle))
                    or abs(msg.drive.steering_angle) > 1e-6):
                self.invalidate('gate', 'unexpected gated command')
            self.commands_writer.writerow([self.gated_seen, 'gate', msg.drive.speed,
                                           msg.drive.steering_angle, self.experiment.state])

    def graph_check(self):
        owners = {'/drive': 'low_speed_experiment', '/ackermann_cmd': 'physical_command_gate',
                  '/commands/motor/speed': 'ackermann_to_vesc',
                  '/commands/servo/position': 'ackermann_to_vesc', '/sensors/core': 'vesc_driver'}
        for topic, name in owners.items():
            infos = self.get_publishers_info_by_topic(topic)
            if len(infos) != 1 or infos[0].node_name != name or infos[0].node_namespace != '/':
                return f'expected sole {name} publisher on {topic}'
        names = self.get_node_names()
        if len(names) != len(set(names)) or any('benchmark' in n or n in (
                'fast_bridge', 'adapter', 'wheel_odom', 'pure_pursuit', 'map') for n in names):
            return 'duplicate nodes or incompatible controller/simulator/benchmark stack'
        return None

    def health_error(self, now):
        if self.graph_error:
            return self.graph_error
        if self.invalid:
            return str(self.invalid)
        for seen, label in ((self.core_seen, 'VESC telemetry'), (self.scan_seen, 'scan'),
                            (self.gated_seen, 'command gate')):
            if seen is None or not 0 <= now-seen < self.timeout:
                return f'{label} missing/stale'
        if self.front < self.clearance:
            return 'front clearance below bound'
        if (self.experiment.state == 'running' and now-self.experiment.since > self.timeout and
                abs(self.gated_speed-self.experiment.command) > 1e-5):
            return 'gate output does not match experiment command'
        joy = self.joy_logic.joy
        if joy is None or joy[1] != 'auto' or not 0 <= now-joy[0] < self.joy_logic.joy_timeout:
            return 'hold only fresh joystick button 5; release aborts the trial'
        return None

    def request_start(self):
        if self.experiment.state != 'ready' or self.pending_start:
            return False, 'not ready; finish feedback or create a new run after an abort'
        error = self.health_error(time.monotonic())
        if error:
            return False, error
        self.checks = {}
        for name, client in self.hardware_clients.items():
            if not client.service_is_ready():
                return False, f'parameter service unavailable: {name}'
            self.checks[name] = client.call_async(GetParameters.Request(names=list(self.expected[name])))
        self.pending_start = True
        self.start_requested = time.monotonic()
        return True, 'checking applied hardware parameters; keep car at rest and lane clear'

    def start_cb(self, request, response):
        response.success, response.message = self.request_start()
        return response

    def stop_cb(self, request, response):
        self.pending_start = False
        self.experiment.abort(time.monotonic(), 'operator stop')
        response.success, response.message = True, 'stopping; release deadman if intervention needed'
        return response

    def poll_parameters(self, now):
        if self.pending_start and now-self.start_requested > 2.0:
            self.pending_start = False
            self.get_logger().error('hardware parameter check timed out; start refused')
        if not self.pending_start or not all(f.done() for f in self.checks.values()):
            return
        self.pending_start = False
        snapshot = {}
        try:
            for name, future in self.checks.items():
                values = future.result().values
                expected = self.expected[name]
                if len(values) != len(expected):
                    raise ValueError(f'parameter response length: {name}')
                snapshot[name] = {}
                for (key, value), actual in zip(expected.items(), values):
                    if isinstance(value, bool):
                        match, observed = actual.type == 1 and actual.bool_value == value, actual.bool_value
                    else:
                        observed = actual.double_value
                        match = actual.type == 3 and math.isclose(observed, value, rel_tol=1e-9, abs_tol=1e-9)
                    snapshot[name][key] = observed
                    if not match:
                        raise ValueError(f'applied parameter mismatch: {name}.{key}')
            error = self.health_error(now)
            if error:
                raise ValueError(error)
        except Exception as error:
            self.get_logger().error(str(error))
            return
        self.experiment.event(now, 'applied_parameter_check', parameters=snapshot)
        self.experiment.start(now)

    def publish(self, speed, record=True):
        # Leave competing stacks untouched, including on shutdown.
        if self.count_publishers('/drive') != 1:
            return
        msg = AckermannDriveStamped()
        msg.header.frame_id = 'base_link'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.drive.speed = speed if math.isfinite(speed) and 0 <= speed <= self.experiment.settings.max_speed else 0.0
        self.pub.publish(msg)
        if record:
            self.commands_writer.writerow([time.monotonic(), 'requested', msg.drive.speed, 0.0, self.experiment.state])

    def tick(self):
        now = time.monotonic()
        active = self.experiment.state in ('rest', 'running', 'stopping')
        if now >= self.next_graph_check:
            self.graph_error = self.graph_check()
            self.next_graph_check = now+0.1
        if active:
            error = self.health_error(now)
            if now-self.previous_tick > self.timeout:
                error = 'experiment callback stalled'
            if error:
                self.experiment.abort(now, error)
        self.previous_tick = now
        self.poll_parameters(now)
        self.publish(self.experiment.tick(now))
        self.persist()
        self.prompt()

    def persist(self):
        events = self.experiment.events
        if self.event_index != len(events):
            for event in events[self.event_index:]:
                self.events_file.write(json.dumps(event, allow_nan=False)+'\n')
            self.event_index = len(events)
            for f in (self.events_file, self.samples_file, self.commands_file):
                f.flush()
            temporary = self.output/'summary.tmp'
            temporary.write_text(json.dumps(self.experiment.summary(), indent=2, allow_nan=False))
            temporary.replace(self.output/'summary.json')

    def prompt(self):
        e = self.experiment
        key = (e.state, e.sequence, len(e.pending), e.since)
        if key == self.prompt_key:
            return
        self.prompt_key = key
        if e.state == 'ready':
            text = 'Confirm stationary car and clear lane, hold ONLY button 5, then enter start.'
        elif e.state == 'running':
            text = f'OBSERVE {e.command:.3f} m/s'+(' (smooth baseline)' if e.baseline else '')
        elif e.state == 'feedback':
            r = e.pending[0]
            choices = 'moved / no_movement / unsure' if e.settings.mode == 'breakaway' else 'smooth / jerky / intermittent / stalled / unsure'
            text = (f'Confirm car is stationary. Grade {r["speed_mps"]:.3f} m/s'
                    f'{" baseline" if r["baseline"] else ""}: {choices}. Add notes after the grade.')
        elif e.state in ('done', 'aborted'):
            text = f'{e.state.upper()}: {e.reason or "feedback complete"}. Repeated zeros continue; enter quit.'
        else:
            text = e.state.upper()+'; zero command' if e.command == 0 else e.state.upper()
        print(text, flush=True)

    def line(self, line):
        words = line.strip().split(maxsplit=1)
        if not words:
            return
        command = words[0].lower()
        if command == 'start':
            ok, message = self.request_start()
            print(message, flush=True)
        elif command in ('stop', 'quit'):
            self.pending_start = False
            self.experiment.abort(time.monotonic(), 'operator '+command)
            self.quit_requested = command == 'quit'
        elif command == 'note' and len(words) > 1:
            self.experiment.event(time.monotonic(), 'operator_note', note=words[1],
                                  state=self.experiment.state, speed_mps=self.experiment.command)
        elif not self.experiment.feedback(time.monotonic(), command, words[1] if len(words) > 1 else ''):
            print('Feedback accepted only after rest, using one of the displayed grades.', flush=True)

    def close(self):
        self.experiment.abort(time.monotonic(), 'process shutdown')
        for _ in range(25):
            self.publish(0.0, record=False)
            time.sleep(0.02)
        self.experiment.event(time.monotonic(), 'process_shutdown',
                              rest_confirmed=self.experiment.state in ('ready', 'feedback', 'done', 'aborted') and
                              self.experiment.still_since is not None)
        self.persist()
        # Always save the terminal state, even if the last transition had no event.
        (self.output/'summary.json').write_text(json.dumps(self.experiment.summary(), indent=2, allow_nan=False))
        for f in (self.events_file, self.samples_file, self.commands_file):
            f.close()
        # Finalized raw collections are immutable; further analysis belongs elsewhere.
        for path in self.output.iterdir():
            path.chmod(0o444)
        self.output.chmod(0o555)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    node = None
    try:
        node = LowSpeedNode()
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.02)
            if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line:
                    node.line('quit')
                else:
                    node.line(line)
            if node.quit_requested and node.experiment.state in ('ready', 'done', 'aborted'):
                break
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
