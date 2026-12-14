"""Editable-package, isolated-process and existing-entry compatibility checks."""

import ast
from contextlib import contextmanager
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from realman_rl_simtoreal.common.paths import PROJECT_ROOT as ROOT


SCRIPT_PATHS = {'train_ppo_tabletop_cartesian':'train/train_ppo_tabletop_cartesian.py',
 'evaluate_ppo_tabletop_cartesian':'evaluate/evaluate_ppo_tabletop_cartesian.py',
 'render_ppo_tabletop_cartesian':'demos/render_ppo_tabletop_cartesian.py',
 'move_to_observation_pose':'demos/move_to_observation_pose.py',
 'train_ppo_reach': 'train/train_ppo_reach.py',
 'grasp_real_cube': 'deploy/grasp_real_cube.py',
 'evaluate_ppo_reach': 'evaluate/evaluate_ppo_reach.py',
 'evaluate_reach_baselines': 'evaluate/evaluate_reach_baselines.py',
 'view_robot': 'demos/view_robot.py',
 'control_joints': 'demos/control_joints.py',
 'control_ee': 'demos/control_ee.py',
 'demo_gripper': 'demos/demo_gripper.py',
 'build_dynamics_model': 'models/build_dynamics_model.py',
 'build_gripper_model': 'models/build_gripper_model.py',
 'build_grasp_scene': 'models/build_grasp_scene.py',
 'inspect_model': 'models/inspect_model.py',
 'compare_controllers': 'diagnostics/compare_controllers.py',
 'compare_fk': 'diagnostics/compare_fk.py',
 'compare_ik': 'diagnostics/compare_ik.py',
 'smoke_reach_env': 'diagnostics/smoke_reach_env.py',
 'plot_ppo_training': 'plots/plot_ppo_training.py',
 'run_grasp_contact_cases': 'demos/run_grasp_contact_cases.py',
 'probe_reach_env': 'diagnostics/probe_reach_env.py'}


class PackageTests(unittest.TestCase):
    def run_code(self, code):
        with tempfile.TemporaryDirectory(prefix="realman-import-") as directory:
            env = dict(os.environ, PYTHONPATH="/nonexistent/ros/python")
            result = subprocess.run([sys.executable, "-I", "-c", code], cwd=directory,
                                    env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        return result

    def test_package_initializers_are_lightweight(self):
        self.run_code('''
import sys
import realman_rl_simtoreal as package
import realman_rl_simtoreal.simulation
import realman_rl_simtoreal.hardware.vendor
import realman_rl_simtoreal.tasks
import realman_rl_simtoreal.rl
import realman_rl_simtoreal.rl.algorithms
import realman_rl_simtoreal.rl.common
import realman_rl_simtoreal.rl.policies
import realman_rl_simtoreal.robot.model
import realman_rl_simtoreal.robot.control
import realman_rl_simtoreal.robot.perception
import realman_rl_simtoreal.common.monitoring
import realman_rl_simtoreal.common
import realman_rl_simtoreal.evaluation
import realman_rl_simtoreal.apps.cli
import realman_rl_simtoreal.apps.training
import realman_rl_simtoreal.apps.visualization
import realman_rl_simtoreal.hardware
import realman_rl_simtoreal.apps.deployment
import realman_rl_simtoreal.tasks.reach
import realman_rl_simtoreal.tasks.grasp
import realman_rl_simtoreal.tasks.insertion
import realman_rl_simtoreal.simulation.physics
import realman_rl_simtoreal.simulation.motion
import realman_rl_simtoreal.simulation.devices
import realman_rl_simtoreal.simulation.runtime
assert '/src/realman_rl_simtoreal/' in package.__file__
assert not any(n in sys.modules for n in ('mujoco','glfw','Robotic_Arm','torch','stable_baselines3'))
''')

    def test_core_import_and_resources_under_isolated_python(self):
        self.run_code('''
import os,sys
os.environ.pop('PYGLFW_LIBRARY_VARIANT',None)
before=os.environ.get('PYGLFW_LIBRARY_VARIANT')
from realman_rl_simtoreal.common.paths import PROJECT_ROOT, DEFAULT_SCENE, DEFAULT_URDF
from realman_rl_simtoreal.simulation.physics.model import load_model, initialize
from realman_rl_simtoreal.robot.control.kinematics import Kinematics
assert sys.flags.isolated and '/nonexistent/ros/python' not in sys.path
assert DEFAULT_SCENE.is_file() and DEFAULT_URDF.is_file()
assert (PROJECT_ROOT/'pyproject.toml').is_file()
for enabled in (False,True):
    model,jids,aids=load_model(gravity_compensation=enabled)
    data=initialize(model); kin=Kinematics(model)
    assert (model.nq,model.nv,model.nu)==(6,6,6) and data.time==0
    assert kin.solve_ik(kin.home_position+[.005,0,0],kin.home_q).success
assert os.environ.get('PYGLFW_LIBRARY_VARIANT')==before
assert 'mujoco.viewer' not in sys.modules and 'Robotic_Arm' not in sys.modules
assert not any(n in sys.modules for n in ('control_joints','control_ee','kinematics'))
''')

    def test_simulation_and_adapter_imports_with_sdk_blocked(self):
        self.run_code('''
import importlib.abc,sys
class BlockSDK(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='Robotic_Arm' or fullname.startswith('Robotic_Arm.'):
            raise ModuleNotFoundError('SDK deliberately unavailable')
sys.meta_path.insert(0,BlockSDK())
from realman_rl_simtoreal.simulation.physics.model import load_model,initialize
from realman_rl_simtoreal.simulation.physics.joint_control import run_segment
from realman_rl_simtoreal.robot.control.kinematics import Kinematics
from realman_rl_simtoreal.simulation.motion.traditional_ee_control import check_motion
from realman_rl_simtoreal.hardware.vendor.realman_fk import RealManFK,SDKUnavailable
from realman_rl_simtoreal.hardware.vendor.realman_ik import RealManIK
model,jids,aids=load_model(gravity_compensation=True)
data=initialize(model); kin=Kinematics(model)
target=kin.home_position+[.005,0,0]
result=kin.solve_ik(target,kin.home_q)
assert result.success
check_motion(model,data,jids,aids,kin,result,target)
run_segment(model,data,jids,aids,kin.home_q,'SDK absent',ramp=0,hold=.02)
assert data.time>0
for constructor in (lambda:RealManFK(),lambda:RealManIK(kin.limits)):
    try: constructor()
    except SDKUnavailable: pass
    else: raise AssertionError('SDK constructor must report unavailability')
''')

    def test_metadata_uses_existing_dependency_files_and_optional_sdk(self):
        def requirements(name):
            return {line.strip() for line in (ROOT/name).read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith('#')}
        installed = metadata.metadata('realman_rl_simtoreal')
        self.assertEqual(installed['Version'], '0.1.0')
        self.assertEqual(installed['Requires-Python'], '>=3.11')
        requires = installed.get_all('Requires-Dist')
        self.assertEqual({r for r in requires if ';' not in r}, requirements('requirements.txt'))
        all_optional = [r for r in requires if ';' in r]
        extras = {
            'vendor': requirements('requirements-vendor.txt'),
            'rl': requirements('requirements-rl.txt'),
            'vision': requirements('requirements-vision.txt'),
            'hardware': (requirements('requirements-hardware.txt') | requirements('requirements-vendor.txt')
                         | requirements('requirements-vision.txt')),
        }
        self.assertEqual(set(installed.get_all('Provides-Extra')), set(extras))
        expected_optional = {
            (requirement, f'extra == "{name}"') for name, values in extras.items() for requirement in values
        }
        self.assertEqual({tuple(piece.strip() for piece in row.split(';', 1)) for row in all_optional},
                         expected_optional)
        self.assertEqual(len(all_optional), len(expected_optional))
        direct = json.loads(metadata.distribution('realman_rl_simtoreal').read_text('direct_url.json'))
        self.assertTrue(direct['dir_info']['editable'])
        from setuptools import find_packages
        discovered = set(find_packages(where=str(ROOT/'src'), include=['realman_rl_simtoreal*']))
        self.assertEqual({name.split('.')[1] for name in discovered if '.' in name},
                         {'apps', 'common', 'evaluation', 'hardware', 'rl', 'robot', 'simulation', 'tasks'})
        for suffix in ('tasks.reach', 'tasks.grasp', 'tasks.insertion',
                       'simulation.physics', 'simulation.motion', 'simulation.devices', 'simulation.runtime',
                       'rl.algorithms', 'rl.policies', 'rl.common', 'robot.model', 'robot.control',
                       'robot.perception', 'common.monitoring', 'hardware.vendor',
                       'apps.cli', 'apps.training', 'apps.visualization', 'apps.deployment'):
            self.assertIn('realman_rl_simtoreal.'+suffix, discovered)

    def test_canonical_import_graph_has_no_scripts_or_cycles(self):
        package = ROOT/'src/realman_rl_simtoreal'
        modules = {}
        for path in package.rglob('*.py'):
            parts = list(path.relative_to(package.parent).with_suffix('').parts)
            if parts[-1]=='__init__': parts.pop()
            modules['.'.join(parts)] = path
        edges = {name:set() for name in modules}
        for name,path in modules.items():
            current_package = name if path.name=='__init__.py' else name.rpartition('.')[0]
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.Import):
                    imports = [a.name for a in node.names]
                elif isinstance(node,ast.ImportFrom):
                    base = util.resolve_name('.'*node.level+(node.module or ''),current_package) if node.level else node.module
                    imports = [base]+[base+'.'+a.name for a in node.names]
                else:
                    continue
                self.assertFalse(any(n=='scripts' or n.startswith('scripts.') for n in imports))
                self.assertFalse(any(n == 'experiments' or n.startswith(('experiments.', 'realman_rl_simtoreal.experiments'))
                                     for n in imports))
                if '.tasks.' in name:
                    self.assertFalse(any(n.startswith(('realman_rl_simtoreal.rl',
                                                       'realman_rl_simtoreal.imitation',
                                                       'realman_rl_simtoreal.evaluation')) for n in imports))
                if '.evaluation.' in name:
                    self.assertFalse(any(n.startswith(('torch','stable_baselines3',
                        'realman_rl_simtoreal.rl.algorithms','realman_rl_simtoreal.rl.policies',
                        'realman_rl_simtoreal.rl.ppo','realman_rl_simtoreal.rl.sac',
                        'realman_rl_simtoreal.imitation')) for n in imports))
                if '.rl.common.' in name:
                    self.assertFalse(any(n.startswith(('realman_rl_simtoreal.evaluation.reach',
                        'realman_rl_simtoreal.evaluation.grasp_lift')) for n in imports))
                if '.rl.common.' in name or name=='realman_rl_simtoreal.rl.algorithms.ppo_reach':
                    self.assertFalse(any(n.startswith(('realman_rl_simtoreal.rl.sac',
                                                       'realman_rl_simtoreal.imitation')) for n in imports))
                if name.startswith(('realman_rl_simtoreal.simulation.', 'realman_rl_simtoreal.tasks.',
                                    'realman_rl_simtoreal.evaluation.')):
                    self.assertFalse(any(n.startswith('realman_rl_simtoreal.apps') for n in imports))
                if '.hardware.' in name or '.simulation.' in name or '.tasks.' in name:
                    self.assertFalse(any(n.startswith('realman_rl_simtoreal.apps.deployment') for n in imports))
                if '.hardware.' in name:
                    self.assertFalse(any(n.startswith(('realman_rl_simtoreal.rl',
                        'realman_rl_simtoreal.tasks','realman_rl_simtoreal.common.monitoring')) for n in imports))
                if '.simulation.' in name or '.tasks.' in name:
                    self.assertFalse(any(n.startswith('realman_rl_simtoreal.hardware') for n in imports))
                if '.simulation.' in name:
                    self.assertFalse(any(n.startswith(('realman_rl_simtoreal.rl','realman_rl_simtoreal.imitation',
                                                       'realman_rl_simtoreal.tasks','realman_rl_simtoreal.evaluation'))
                                         for n in imports))
                    # MuJoCo loads scene paths but does not use logging or experiment helpers.
                    for n in imports:
                        if n.startswith('realman_rl_simtoreal.common.'):
                            self.assertTrue(n.startswith('realman_rl_simtoreal.common.paths'), n)
                edges[name].update(n for n in imports if n in modules)
        done,visiting=set(),set()
        def visit(name):
            self.assertNotIn(name,visiting,'Circular package import')
            if name in done:return
            visiting.add(name)
            for dep in edges[name]:visit(dep)
            visiting.remove(name);done.add(name)
        for name in edges:visit(name)
        for path in [*package.rglob('*.py'), *(ROOT/'scripts').rglob('*.py'),
                     *(ROOT/'tools').glob('*.py'), *(ROOT/'tests').glob('*.py')]:
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute):
                    self.assertFalse(ast.unparse(node.func).startswith('sys.path.'),str(path))
        for old in ('kinematics.py','realman_fk.py','realman_ik.py'):
            self.assertFalse((ROOT/'scripts'/old).exists())
        self.assertFalse((package/'experiments').exists())
        for old in ('rl/common/evaluation.py','rl/common/baselines.py',
                    'rl/common/metrics.py','rl/grasp_lift.py'):
            self.assertFalse((package/old).exists())
        self.assertFalse(list((ROOT/'scripts').glob('*.py')))

    def test_existing_argparse_entries_help_from_other_directory(self):
        # Builders have no argparse interface and are exercised by byte-for-byte asset tests.
        script_paths = {name: ROOT/'scripts'/path for name, path in SCRIPT_PATHS.items()
                        if not name.startswith('build_')}
        # Include every actual argparse/shared-CLI entry, including later task additions.
        for path in (ROOT/'scripts').rglob('*.py'):
            imports = [node for node in ast.walk(ast.parse(path.read_text()))
                       if isinstance(node, (ast.Import, ast.ImportFrom))]
            if any((isinstance(node, ast.Import) and any(a.name=='argparse' for a in node.names))
                   or (isinstance(node, ast.ImportFrom) and
                       (node.module=='argparse' or (node.module or '').endswith('cli.tabletop_cartesian')))
                   for node in imports):
                script_paths[path.stem] = path
        script_paths.update((path.stem, path) for path in (ROOT/'tools').glob('*.py'))
        for name,script_path in sorted(script_paths.items()):
            if name in ('train_ppo_reach','evaluate_ppo_reach','probe_reach_env') and util.find_spec('stable_baselines3') is None:
                continue
            if name.startswith('plot_') and util.find_spec('matplotlib') is None:
                continue
            with self.subTest(script=name):
                result = subprocess.run([sys.executable,'-I',str(script_path),'--help'],
                                        cwd='/tmp',capture_output=True,text=True,timeout=30)
                self.assertEqual(result.returncode,0,result.stderr)
                self.assertIn('usage:',result.stdout)

    def test_cli_failure_and_argument_exit_semantics(self):
        cases = [('inspect_model',['--model','/tmp/realman-missing.urdf'],1),
                 ('control_joints',['--duration','1'],2),('control_ee',['--duration','1'],2),
                 ('compare_fk',['--model','/tmp/realman-missing.xml'],1),
                 ('compare_ik',['--model','/tmp/realman-missing.xml'],1)]
        for name,args,code in cases:
            with self.subTest(script=name):
                result=subprocess.run([sys.executable,'-I',str(ROOT/'scripts'/SCRIPT_PATHS[name]),*args],
                                      cwd='/tmp',capture_output=True,text=True,timeout=30)
                self.assertEqual(result.returncode,code,result.stdout+result.stderr)

    def test_static_viewer_missing_display_fails_clearly(self):
        env={k:v for k,v in os.environ.items() if k not in ('DISPLAY','WAYLAND_DISPLAY')}
        result=subprocess.run([sys.executable,'-I',str(ROOT/'scripts/demos/view_robot.py'),'--duration','1'],
                              cwd='/tmp',env=env,capture_output=True,text=True,timeout=15)
        self.assertEqual(result.returncode,1)
        self.assertIn('No desktop display',result.stderr)

    def test_viewer_backend_defaults_and_explicit_preference(self):
        from realman_rl_simtoreal.apps.visualization.viewer import configure_backend
        with patch.dict(os.environ,{'DISPLAY':':0'},clear=True):
            configure_backend()
            self.assertEqual(os.environ['PYGLFW_LIBRARY_VARIANT'],'x11')
        with patch.dict(os.environ,{'DISPLAY':':0','PYGLFW_LIBRARY_VARIANT':'wayland'},clear=True):
            configure_backend()
            self.assertEqual(os.environ['PYGLFW_LIBRARY_VARIANT'],'wayland')

    def test_viewer_threads_are_joined_on_normal_and_exceptional_exit(self):
        import mujoco
        from realman_rl_simtoreal.apps.visualization.viewer import passive_viewer
        handle=object()
        @contextmanager
        def launch(*args):
            yield handle
        fake=SimpleNamespace(launch_passive=launch)
        for exceptional in (False,True):
            existing,worker=Mock(),Mock()
            with (patch.dict(sys.modules,{'mujoco.viewer':fake}),
                  patch.object(mujoco,'viewer',fake,create=True),
                  patch('realman_rl_simtoreal.apps.visualization.viewer.threading.enumerate',side_effect=[[existing],[existing,worker]])):
                try:
                    with passive_viewer(None,None) as viewer:
                        self.assertIs(viewer,handle)
                        if exceptional:raise InterruptedError('Viewer closed')
                except InterruptedError:
                    self.assertTrue(exceptional)
            worker.join.assert_called_once_with()
            existing.join.assert_not_called()


if __name__=='__main__':
    unittest.main(verbosity=2)
