"""Explicit managed mappings to existing nodes and localization launch files."""
import os
import shlex

from .topics import REQUESTED


def controller_parameters(config, vehicle, raceline):
    component = config['components']['controller']
    return {**vehicle, **component['params'], 'track': config['experiment']['map'],
            'raceline_path': str(raceline), 'pose_topic': '/localized_pose', 'use_sim_time': True}


def managed_commands(config, controller_file):
    localizer = config['components']['localization']
    local = ['ros2', 'launch', 'perception',
             'mcl.launch.py' if localizer['type'] == 'mcl' else 'localization.launch.py',
             'track:='+config['experiment']['map'], 'use_sim_time:=true']
    local += [f'{key}:={value}' for key, value in localizer['params'].items()]
    kind = config['components']['controller']['type']
    controller = ['ros2', 'run']
    if kind == 'map2':
        acados = os.environ.get('ACADOS_SOURCE_DIR', '/opt/acados')
        prefix = ['env', 'ACADOS_SOURCE_DIR='+acados,
                  'LD_LIBRARY_PATH='+os.path.join(acados, 'lib')+os.pathsep+os.environ.get('LD_LIBRARY_PATH', ''),
                  '/opt/map2_venv/bin/python3']
        controller += ['--prefix', shlex.join(prefix)]
    controller += ['control', controller_node(kind),
                  '--ros-args', '--params-file', str(controller_file), '-r', '/drive:='+REQUESTED]
    return local, controller


def controller_node(kind):
    return {'map': 'map_node', 'pure_pursuit': 'pure_pursuit_node', 'map2': 'map2_node'}.get(kind, 'pure_pursuit_node')
