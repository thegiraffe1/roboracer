"""ROS-independent command integration, bounded geometry preview and solve traces."""
import hashlib
import importlib.metadata
import os
import platform
import subprocess
from pathlib import Path
import math
import numpy as np

from control.offline import TraceWriter, json_value


DEFAULT_CONFIG = {
    'horizon_nodes': 20, 'dt': .05, 'v_x_min': .1, 'v_x_max': 3.,
    'wheelbase': .33, 'max_steering_angle': .524, 'steering_rate': 2.,
    'max_acceleration': .5, 'max_deceleration': 2.,
    'q_n': 100., 'q_dphi': 30., 'q_v': 10., 'acceleration_cost': 1.,
    'steering_cost': 1., 'steering_rate_cost': 4., 'rho': 500.,
    'terminal_weight': 1., 'command_tracking_gain': 1.,
    'nlp_solver_type': 'SQP_RTI', 'nlp_solver_max_iter': 20, 'qp_solver_iter_max': 50,
}


def effective_config(supplied):
    if set(supplied) - set(DEFAULT_CONFIG):
        raise ValueError('unknown MPC settings: '+str(sorted(set(supplied)-set(DEFAULT_CONFIG))))
    cfg = {**DEFAULT_CONFIG, **supplied}
    if cfg['nlp_solver_type'] not in ('SQP_RTI', 'SQP'):
        raise ValueError('unsupported NLP solver')
    for key, value in cfg.items():
        if key == 'nlp_solver_type':
            continue
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError('nonfinite/non-numeric setting: '+key)
        if key in ('horizon_nodes', 'nlp_solver_max_iter', 'qp_solver_iter_max'):
            if type(value) is not int or value < (2 if key == 'horizon_nodes' else 1):
                raise ValueError('invalid integer setting: '+key)
        if key in ('q_n', 'q_dphi', 'q_v', 'acceleration_cost', 'steering_cost',
                   'steering_rate_cost', 'rho', 'terminal_weight', 'command_tracking_gain'):
            if value < 0:
                raise ValueError('negative weight: '+key)
        elif value <= 0:
            raise ValueError('nonpositive setting: '+key)
    if cfg['v_x_min'] >= cfg['v_x_max'] or cfg['v_x_max'] > 30.:
        raise ValueError('speed bounds outside model coverage')
    return cfg


class SpeedCommand:
    """Integrate acceleration into a slew-limited velocity target with tracking anti-windup.

    Tracking feedback bleeds accumulated target error, never resets to a noisy
    measured speed. Failure/re-arm starts from a zero command. Time is bounded
    to one control period so a scheduling pause cannot create a command jump.
    """
    def __init__(self, max_speed, acceleration, deceleration, period, tracking_gain=1.0):
        vals = [max_speed, acceleration, deceleration, period, tracking_gain]
        if not all(math.isfinite(v) for v in vals) or min(vals[:4]) <= 0 or tracking_gain < 0:
            raise ValueError('invalid speed command limits')
        self.max_speed, self.acceleration, self.deceleration = vals[:3]
        self.period, self.tracking_gain = vals[3:]
        self.value = 0.0

    def reset(self):
        self.value = 0.0

    def step(self, acceleration, measured_speed, elapsed):
        if not all(math.isfinite(v) for v in (acceleration, measured_speed, elapsed)) or elapsed <= 0:
            raise ValueError('invalid longitudinal command input')
        dt = min(elapsed, self.period)
        correction = self.tracking_gain * (max(0., measured_speed) - self.value)
        rate = np.clip(acceleration + correction, -self.deceleration, self.acceleration)
        self.value = float(np.clip(self.value + rate * dt, 0., self.max_speed))
        return self.value


def stage_preview(profile, measured_speed, config):
    """Freeze geometry along a nominal acceleration-limited preview, not desired speed jumps.

    This remains an approximate space/time schedule: curvature is a stage
    parameter, not a symbolic function of the optimizer's progress state.
    """
    count, dt = config['horizon_nodes'], config['dt']
    speed = max(0., float(measured_speed))
    distance = 0.
    params, refs = [], []
    for _ in range(count):
        ref, curvature, _, left, right = profile.sample(distance)
        refs.append(max(0., ref))
        params.append([curvature, max(left, .05), max(right, .05)])
        next_speed = speed + float(np.clip(ref-speed, -config['max_deceleration']*dt,
                                          config['max_acceleration']*dt))
        distance += .5 * (speed + next_speed) * dt
        speed = max(0., next_speed)
    return np.asarray(params), np.asarray(refs)


def source_hashes():
    root = Path(__file__).parent
    return {name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in
            ('map2_runtime.py', 'map2_bicycle.py', 'map2_node.py', 'map2.py', 'offline.py')}


def numerical_environment():
    versions = {'python': platform.python_version(), 'numpy': np.__version__}
    for name in ('casadi', 'acados_template'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    root = Path(os.environ.get('ACADOS_SOURCE_DIR', '/opt/acados'))
    try:
        versions['acados_commit'] = subprocess.run(
            ['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True,
            text=True, check=False, timeout=2).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        versions['acados_commit'] = None
    return versions


class SolveTrace(TraceWriter):
    """Bicycle-specific provenance on the shared controller trace format."""
    def __init__(self, path, config):
        super().__init__(path, {'controller': 'kinematic_bicycle', 'config': config,
                               'sources': source_hashes(), 'numerics': numerical_environment()})


class AdapterSpeedLoop:
    """Offline mirror of adapter.drive_cb's finite forward-speed PI/ramp branch.

    Contract-tested against the production callback. Motor/drag response is not
    identified by this mirror and must be supplied by an explicit plant model.
    """
    def __init__(self):
        self.v_cmd = self.integral = 0.
        self.first = True

    def step(self, requested, measured, elapsed):
        if not all(math.isfinite(v) for v in (requested, measured, elapsed)) or elapsed <= 0:
            raise ValueError('invalid speed-loop sample')
        if self.first or elapsed > .5:
            self.integral = 0.
            self.v_cmd = max(0., measured)
            dt = .02
        else:
            dt = min(.1, elapsed)
        self.first = False
        rate = 2.5 if requested > self.v_cmd else 6.9
        self.v_cmd += float(np.clip(requested-self.v_cmd, -rate*dt, rate*dt))
        error = self.v_cmd-measured
        if abs(requested) < 1e-3 and abs(measured) < .05:
            self.integral = self.v_cmd = 0.
            return 0.
        self.integral = float(np.clip(self.integral+error*dt, -1., 1.))
        return float(np.clip(.04*self.v_cmd+(.006 if error >= 0 else .03)*error+.006*self.integral, -1., 1.))
