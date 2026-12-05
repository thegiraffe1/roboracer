"""Reproducible offline MPC lab. No ROS publishers, graph discovery or simulator commands.

Synthetic closed loops test assumptions, not collision-free AutoDRIVE laps.
Recorded-input reconstructions are distinct from exact solve-trace replay.
"""
import argparse
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import numpy as np

from control.map2_runtime import (DEFAULT_CONFIG, SpeedCommand, SolveTrace, AdapterSpeedLoop, effective_config,
                                  json_value, source_hashes, stage_preview, numerical_environment)
from control.map2_vendor.mpc_map2_core import Map2Profile, build_stage_parameters
from control.offline import destination as artifact_destination
from control.offline import dump, digest, trace_records, replay_records


def environment():
    versions = {}
    for name in ('numpy', 'scipy', 'casadi', 'acados_template'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    acados = Path(os.environ.get('ACADOS_SOURCE_DIR', '/opt/acados'))
    rev = subprocess.run(['git', '-C', str(acados), 'rev-parse', 'HEAD'],
                         capture_output=True, text=True, check=False).stdout.strip()
    libs = {name: digest(acados/'lib'/name) for name in ('libacados.so', 'libhpipm.so', 'libblasfeo.so')
            if (acados/'lib'/name).is_file()}
    return {'python': sys.version, 'platform': platform.platform(), 'versions': versions,
            'acados_commit': rev, 'libraries': libs, 'sources': source_hashes(),
            'lab_sha256': digest(__file__)}


def destination(path, command):
    root = Path(__file__).parent
    sources = {name: root/name for name in [*source_hashes(), 'map2_offline.py']}
    sources.update({'mpc_map2_core.py': root/'map2_vendor/mpc_map2_core.py',
                    'VENDOR_LICENSE': root/'map2_vendor/LICENSE'})
    return artifact_destination(path, command, environment(), sources)


def overrides(values, defaults=None):
    cfg = dict(DEFAULT_CONFIG if defaults is None else defaults)
    for expression in values:
        key, sep, raw = expression.partition('=')
        if not sep or key not in cfg:
            raise ValueError('unknown override: '+expression)
        cfg[key] = json.loads(raw)
    return effective_config(cfg)


def profile(curvature, speed, change=False, margin=.4):
    distances = np.linspace(0., 100., 1001)
    kappa = curvature*np.sin(distances*1.2) if change else np.full(len(distances), curvature)
    return Map2Profile(distances, np.full(len(distances), speed), kappa,
                       np.zeros(len(distances)), np.full(len(distances), margin),
                       np.full(len(distances), margin))


def dynamics(state, acceleration, steering_rate, curvature, wheelbase):
    _, n, heading, speed, steer = state
    den = 1.-curvature*n
    if abs(den) < .2:
        raise ValueError('synthetic plant near-singular Frenet frame')
    progress = speed*math.cos(heading)/den
    return np.array([progress, speed*math.sin(heading),
                     speed*math.tan(steer)/wheelbase-curvature*progress,
                     acceleration, steering_rate])


PLANT = {'speed_tau': .3, 'steer_tau': .1, 'delay_s': 0., 'steer_gain': 1.,
         'speed_noise': 0., 'heading_bias': 0., 'physics_ratio': 1.,
         'lateral_limit': 6.9, 'spike_every': 0, 'pose_age_s': 0., 'drive_mode': 'servo'}


def synthetic(solver, config, out, steps=200, seed=42, curvature=0., target=3.,
              legacy=False, plant=None, preview='feasible', varying=False):
    """Deterministic lagged bicycle plant; generic speed servo, NOT calibrated AutoDRIVE.

    Includes delay, measurement noise, clock-rate mismatch and a lateral limit.
    A speed servo is intentional: this probes the velocity interface independently
    of a particular torque calibration. Native simulator ground truth is never read.
    """
    plant = {**PLANT, **(plant or {})}
    if set(plant)-set(PLANT):
        raise ValueError('unknown plant settings')
    if plant['drive_mode'] not in ('servo', 'adapter_pi'):
        raise ValueError('unknown drive mode')
    if min(plant['speed_tau'], plant['steer_tau'], plant['physics_ratio'], plant['lateral_limit']) <= 0:
        raise ValueError('nonpositive plant timing/coverage')
    from control.map2_bicycle import BicycleMPC
    solver.reset()
    rng = np.random.default_rng(seed)
    command = SpeedCommand(config['v_x_max'], config['max_acceleration'],
                           config['max_deceleration'], config['dt'], config['command_tracking_gain'])
    state = np.array([0., .08 if curvature else 0., .03 if curvature else 0., 0., 0.])
    history = [state.copy()]
    pending = [(0., 0.)] * max(0, int(round(plant['delay_s']/config['dt'])))
    last_steer = 0.
    inner_loop = AdapterSpeedLoop()
    records = []
    trace = SolveTrace(out/'solves.jsonl', config)
    dt = config['dt']
    for step in range(steps):
        delayed_index = max(0, len(history)-1-int(round(plant['pose_age_s']/dt)))
        sensed = history[delayed_index]
        measured = max(0., state[3]*plant['physics_ratio']+rng.normal(0., plant['speed_noise']))
        if plant['spike_every'] and step and step % int(plant['spike_every']) == 0:
            measured += 2.
        local = profile(curvature, target, varying)
        if varying:
            # Shift the geometry origin to the observed progress.
            local.curvature_radpm = curvature*np.sin((local.distance_m+sensed[0])*1.2)
        if preview == 'legacy':
            parameters, refs, _ = build_stage_parameters(local, measured, config['horizon_nodes'], dt, config['v_x_min'])
        else:
            parameters, refs = stage_preview(local, measured, config)
        x0 = np.array([0., sensed[1], sensed[2]+plant['heading_bias'], measured, last_steer])
        before = solver.snapshot()
        started = time.perf_counter()
        u, controls, states, status = solver.solve(x0, parameters, refs)
        elapsed = time.perf_counter()-started
        diagnostics = solver.diagnostics(residuals=True)
        trace.write({'kind': 'solve', 'x0': x0, 'parameters': parameters, 'references': refs,
                     'warm_start': before, 'status': status, 'controls': controls, 'states': states,
                     'diagnostics': diagnostics})
        if status:
            command.reset(); last_steer = 0.; speed_request = 0.
        else:
            speed_request = min(config['v_x_max'], u[0]) if legacy else command.step(controls[0, 0], measured, dt)
            last_steer = float(np.clip(states[1, 4], -config['max_steering_angle'], config['max_steering_angle']))
        longitudinal = (inner_loop.step(speed_request, measured, dt)
                        if plant['drive_mode'] == 'adapter_pi' else speed_request)
        pending.append((longitudinal, last_steer))
        applied_speed, applied_steer = pending.pop(0)
        # Servo acceleration bounds represent a chosen plant assumption, independent of the MPC bounds.
        motor_target = 25.*applied_speed if plant['drive_mode'] == 'adapter_pi' else applied_speed
        accel = float(np.clip((motor_target-state[3])/plant['speed_tau'], -6.9, 2.5))
        steer_rate = float(np.clip((applied_steer*plant['steer_gain']-state[4])/plant['steer_tau'], -2., 2.))
        kappa = curvature*math.sin(state[0]*1.2) if varying else curvature
        try:
            dx = dynamics(state, accel, steer_rate, kappa, config['wheelbase'])
        except ValueError:
            break
        # Simple evaluation-only slip surrogate: cap achievable yaw acceleration demand.
        requested_yaw = state[3]*math.tan(state[4])/config['wheelbase']
        achievable_yaw = np.clip(requested_yaw, -plant['lateral_limit']/max(state[3], .1),
                                 plant['lateral_limit']/max(state[3], .1))
        dx[2] += achievable_yaw-requested_yaw
        state = state + dx*dt*plant['physics_ratio']
        state[3] = max(0., state[3]); state[4] = np.clip(state[4], -.524, .524)
        history.append(state.copy())
        records.append({'t': step*dt, 'state': state.copy(), 'measured': measured,
                        'speed_request': speed_request, 'steer_request': last_steer, 'inner_output': longitudinal,
                        'status': status, 'elapsed_s': elapsed, 'diagnostics': diagnostics,
                        'predicted_lateral_accel_max': float(np.max(np.abs(states[:, 3]**2*np.tan(states[:, 4])/config['wheelbase'])))})
        if abs(state[1]) > 2. or abs(state[2]) > math.pi/2:
            break
    trace.close()
    times = [r['elapsed_s'] for r in records]
    result = {'seed': seed, 'steps_requested': steps, 'steps_completed': len(records),
              'duration_s': len(records)*dt, 'final_speed': float(state[3]),
              'max_lateral_error': max([abs(r['state'][1]) for r in records], default=0.),
              'rms_lateral_error': float(np.sqrt(np.mean([r['state'][1]**2 for r in records]))) if records else None,
              'solver_failures': sum(r['status'] != 0 for r in records),
              'python_solve_p95_s': float(np.percentile(times, 95)) if times else None,
              'deadline_exceedances': sum(v > dt for v in times),
              'config': config, 'plant': plant, 'legacy': legacy, 'preview': preview,
              'curvature': curvature, 'varying': varying, 'target': target}
    tail = records[len(records)//2:]
    result.update(tail_rms_lateral_error=float(np.sqrt(np.mean([r['state'][1]**2 for r in tail]))) if tail else None,
                  speed_iae=float(sum(abs(r['state'][3]-target)*dt for r in records)),
                  first_90pct_s=next((r['t'] for r in records if r['state'][3] >= .9*target), None),
                  left_reference_corridor=any(abs(r['state'][1]) > .4 for r in records),
                  predicted_lateral_accel_max=max((r['predicted_lateral_accel_max'] for r in records), default=0.))
    dump(out/'trajectory.json', records);dump(out/'result.json', result)
    return result


def suite(output, steps=200, seed=42):
    out = destination(output, sys.argv)
    configs = {}
    results = []
    cases = [('straight_legacy', {}, {}, 0., 3., True, 'feasible', False),
             ('straight_corrected', {}, {}, 0., 3., False, 'feasible', False),
             ('curve_base', {}, {}, .3, 3., False, 'feasible', False),
             ('varying_feasible', {}, {}, .5, 3., False, 'feasible', True),
             ('varying_legacy_preview', {}, {}, .5, 3., False, 'legacy', True)]
    for legacy in (True, False):
        for noisy in (False, True):
            plant = {'drive_mode': 'adapter_pi', 'speed_noise': .2 if noisy else 0.,
                     'spike_every': 20 if noisy else 0}
            cases.append((f'adapter_pi_{"legacy" if legacy else "corrected"}_{"noise" if noisy else "clean"}',
                          {}, plant, 0., 3., legacy, 'feasible', False))
    for key, values in [('q_n', [10., 1000.]), ('q_dphi', [3., 300.]), ('q_v', [1., 100.]),
                        ('steering_rate_cost', [.4, 40.]), ('acceleration_cost', [.1, 10.]),
                        ('terminal_weight', [0., 10.]), ('horizon_nodes', [10, 40]),
                        ('command_tracking_gain', [0., 2.]), ('v_x_min', [.02, .5]), ('dt', [.025, .1])]:
        for value in values:
            cases.append((f'{key}_{value}', {key: value}, {}, .3, 3., False, 'feasible', False))
    for key, values in [('delay_s', [.15, .3]), ('steer_gain', [.6, 1.4]),
                        ('speed_tau', [1.]), ('physics_ratio', [.25]),
                        ('heading_bias', [.1]), ('speed_noise', [.2]),
                        ('spike_every', [20]), ('pose_age_s', [.2])]:
        for value in values:
            cases.append((f'plant_{key}_{value}', {}, {key: value}, .3, 3., False, 'feasible', False))
    for target in (2., 4., 6.):
        cases.append((f'tight_speed_{target}', {}, {}, 1., target, False, 'feasible', False))
    cases.append(('full_sqp', {'nlp_solver_type': 'SQP'}, {}, .3, 3., False, 'feasible', False))
    from control.map2_bicycle import BicycleMPC
    for name, change, plant, curvature, target, legacy, preview, varying in cases:
        config = effective_config({**change, 'v_x_max': max(target, 3.)})
        key = json.dumps(config, sort_keys=True)
        if key not in configs:
            configs[key] = BicycleMPC(config)
        path = out/name;path.mkdir()
        print('Experiment:', name, flush=True)
        try:
            result = synthetic(configs[key], config, path, round(steps*.05/config['dt']), seed, curvature,
                               target, legacy, plant, preview, varying)
        except Exception as exc:
            result = {'error': str(exc), 'config': config, 'plant': plant}
            dump(path/'result.json', result)
        results.append({'name': name, **result})
        dump(out/'results.json', results)
    return out


def replay(trace_path, output, tolerance=1e-6, limit=None, allow_source_mismatch=False, skip=0):
    out = destination(output, sys.argv)
    rows = trace_records(trace_path)
    header = next(rows)
    if header.get('kind') != 'header' or header.get('schema') != 1:
        raise ValueError('unsupported solve trace')
    mismatch = header.get('sources') != source_hashes()
    numerics_match = header.get('numerics') == numerical_environment()
    if not numerics_match:
        raise ValueError('numerical versions differ or trace lacks numerical provenance; use the recorded environment')
    if mismatch and not allow_source_mismatch:
        raise ValueError('source hashes differ; use explicit --allow-source-mismatch for counterfactual replay')
    from control.map2_bicycle import BicycleMPC
    solver = BicycleMPC(header['config'])
    def evaluate(row):
        solver.restore(row['warm_start'])
        _, controls, states, status = solver.solve(row['x0'], row['parameters'], row['references'])
        error = float(np.max(np.abs(np.asarray(row['states'])-states)))
        control_error = float(np.max(np.abs(np.asarray(row['controls'])-controls))) if controls is not None else None
        return {'status': status, 'expected_status': row['status'], 'state_error': error,
                'control_error': control_error, 'diagnostics': solver.diagnostics(residuals=True),
                'passed': status == row['status'] and error <= tolerance and
                (control_error is None or control_error <= tolerance)}

    checks = list(replay_records(rows, evaluate, skip=skip, limit=limit))
    rows.close()
    result = {'trace_sha256': digest(trace_path), 'source_mismatch': mismatch,
              'tolerance': tolerance, 'skip': skip, 'numerics_match': numerics_match, 'solves': len(checks),
              'passed': bool(checks) and all(c['passed'] for c in checks), 'checks': checks}
    dump(out/'result.json', result)
    return result


def extract(run_path, output, stride=10, limit=100):
    """Reconstruct frozen solve inputs using exact sensor timestamp pairs.

    Last steering is a recording-order command proxy. Timer invocation and
    consumed samples are unobserved in old bags. This is NOT exact live replay.
    Only car-available pose/odom and requested-drive topics are read.
    """
    import rosbag2_py
    import yaml
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from control.map2 import Reference
    out = destination(output, sys.argv);run = Path(run_path)
    meta = json.loads((run/'metadata.json').read_text())
    if meta.get('status') not in ('completed', 'aborted', 'stopped', 'recovered_incomplete'):
        raise ValueError('requires a finalized run')
    resolved = meta.get('resolved_parameters', {}).get('map2_node', {}).get('/map2_node', {}).get('ros__parameters', {})
    config = effective_config({key: value for key, value in resolved.items() if key in DEFAULT_CONFIG})
    component = meta['config']['components']['controller']['params']
    config['v_x_max'] = component.get('max_speed', 3.)
    reference = Reference(np.loadtxt(run/'assets/raceline.csv', delimiter=';'),
                          component.get('speed_scale', .5), 30., .4)
    info = yaml.safe_load((run/'bag/metadata.yaml').read_text())['rosbag2_bagfile_information']
    bag_files = [run/'bag'/name for name in info['relative_file_paths']]
    hashes = {str(p.relative_to(run)): digest(p) for p in
              [run/'metadata.json', run/'bag/metadata.yaml', run/'assets/raceline.csv', *bag_files]}
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(run/'bag'), storage_id=info['storage_identifier']),
                rosbag2_py.ConverterOptions('', ''))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    selected = {'/localized_pose', '/odom', '/benchmark/requested_drive'}
    odom, poses, drives = {}, [], []
    window = meta['measurement'];lo = window.get('start_recorded_ns', 0);hi = window.get('end_recorded_ns', 2**63-1)
    while reader.has_next():
        topic, data, recorded = reader.read_next()
        if topic not in selected or not lo <= recorded <= hi:
            continue
        msg = deserialize_message(data, types[topic])
        stamp = msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        if topic == '/odom':
            odom.setdefault(stamp, []).append(msg)
        elif topic == '/localized_pose':
            poses.append((stamp, recorded, msg))
        else:
            drives.append((recorded, msg.drive.steering_angle))
    cases = [];rejected = 0;seen = set();drive_index = 0
    drives.sort()
    for stamp, recorded, msg in poses:
        if stamp in seen or len(odom.get(stamp, [])) != 1:
            rejected += 1;continue
        seen.add(stamp);o = odom[stamp][0]
        q = msg.pose.orientation;p = msg.pose.position
        if (stamp <= 0 or msg.header.frame_id != 'map' or o.child_frame_id != 'base_link'
                or not np.isfinite([p.x, p.y, q.x, q.y, q.z, q.w, o.twist.twist.linear.x]).all()
                or abs(np.linalg.norm([q.x, q.y, q.z, q.w])-1.) > .1):
            rejected += 1;continue
        yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
        try:
            state, progress = reference.project(p.x, p.y, yaw, .5)
        except ValueError:
            rejected += 1;continue
        while drive_index+1 < len(drives) and drives[drive_index+1][0] <= recorded:
            drive_index += 1
        steer = drives[drive_index][1] if drives and drives[drive_index][0] <= recorded else 0.
        if (len(seen)-1) % stride:
            continue
        prof = reference.profile(progress)
        cases.append({'source_ns': stamp, 'recorded_ns': recorded,
                      'x0': np.r_[state, max(0., o.twist.twist.linear.x), steer],
                      'profile': prof.__dict__})
        if len(cases) >= limit:
            break
    dump(out/'cases.json', {'schema': 1, 'origin': 'reconstructed sensor cases; not live solve replay',
                           'config': config, 'profile_before_cap': True, 'run': str(run), 'hashes': hashes,
                           'topics_read': sorted(selected), 'rejected': rejected,
                           'stride': stride, 'cases': cases})
    return out


def solve_cases(dataset, output, changes=(), preview='feasible'):
    out = destination(output, sys.argv)
    data = json.loads(Path(dataset).read_text())
    config = overrides(changes, data['config'])
    if not data.get('profile_before_cap') and config['v_x_max'] != data['config']['v_x_max']:
        raise ValueError('old dataset already clipped speeds; re-extract before changing the speed cap')
    from control.map2_bicycle import BicycleMPC
    solver = BicycleMPC(config);trace = SolveTrace(out/'solves.jsonl', config)
    results = []
    for case in data['cases']:
        p = Map2Profile(**{key: np.asarray(value) for key, value in case['profile'].items()})
        p.speed_mps = np.clip(p.speed_mps, 0., config['v_x_max'])
        state = np.asarray(case['x0'])
        if preview == 'legacy':
            params, refs, _ = build_stage_parameters(p, state[3], config['horizon_nodes'], config['dt'], config['v_x_min'])
        else:
            params, refs = stage_preview(p, state[3], config)
        solver.reset()  # old runs do not contain the actual optimizer history
        before = solver.snapshot();_, controls, states, status = solver.solve(state, params, refs)
        diagnostics = solver.diagnostics(residuals=True)
        trace.write({'kind': 'solve', 'x0': state, 'parameters': params, 'references': refs,
                     'warm_start': before, 'status': status, 'controls': controls,
                     'states': states, 'diagnostics': diagnostics})
        results.append({'source_ns': case['source_ns'], 'status': status, 'diagnostics': diagnostics,
                        'first_control': controls[0] if controls is not None else None,
                        'predicted_max_offset': float(np.max(np.abs(states[:, 1])))})
    trace.close();dump(out/'result.json', {'origin': data['origin'], 'dataset_sha256': digest(dataset),
                                         'config': config, 'preview': preview, 'results': results})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    exp = sub.add_parser('experiment');exp.add_argument('--steps', type=int, default=200)
    exp.add_argument('--seed', type=int, default=42);exp.add_argument('--curvature', type=float, default=.3)
    exp.add_argument('--target', type=float, default=3.);exp.add_argument('--legacy', action='store_true')
    exp.add_argument('--plant', type=json.loads, default={});exp.add_argument('--set', action='append', default=[])
    sweep = sub.add_parser('sweep');sweep.add_argument('--steps', type=int, default=200);sweep.add_argument('--seed', type=int, default=42)
    rep = sub.add_parser('replay');rep.add_argument('--trace', required=True);rep.add_argument('--limit', type=int);rep.add_argument('--skip', type=int, default=0)
    rep.add_argument('--tolerance', type=float, default=1e-6);rep.add_argument('--allow-source-mismatch', action='store_true')
    ext = sub.add_parser('extract');ext.add_argument('--run', required=True);ext.add_argument('--stride', type=int, default=10);ext.add_argument('--limit', type=int, default=100)
    cases = sub.add_parser('solve-cases');cases.add_argument('--dataset', required=True);cases.add_argument('--set', action='append', default=[])
    cases.add_argument('--preview', choices=['feasible', 'legacy'], default='feasible')
    for child in (exp, sweep, rep, ext, cases):
        child.add_argument('--output', required=True)
    args = parser.parse_args(argv)
    for key in ('steps', 'stride', 'limit', 'tolerance'):
        value = getattr(args, key, None)
        if value is not None and value <= 0:
            parser.error(key+' must be positive')
    if getattr(args, 'skip', 0) < 0:
        parser.error('skip must be nonnegative')
    if args.action == 'sweep':
        suite(args.output, args.steps, args.seed)
    elif args.action == 'experiment':
        cfg = overrides(args.set);out = destination(args.output, sys.argv)
        from control.map2_bicycle import BicycleMPC
        synthetic(BicycleMPC(cfg), cfg, out, args.steps, args.seed, args.curvature, args.target, args.legacy, args.plant)
    elif args.action == 'replay':
        result = replay(args.trace, args.output, args.tolerance, args.limit, args.allow_source_mismatch, args.skip)
        if not result['passed']:
            return 2
    elif args.action == 'extract':
        extract(args.run, args.output, args.stride, args.limit)
    else:
        solve_cases(args.dataset, args.output, args.set, args.preview)
    print('Artifacts:', Path(args.output).resolve())
    return 0


if __name__ == '__main__':
    sys.exit(main())
