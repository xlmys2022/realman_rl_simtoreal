"""RML63II-6FB 三个任务共用的项目路径和现场测量参数。"""

import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / 'configs'
MODELS = ROOT / 'models'
REAL_DATA = ROOT / 'real_data'
CALIBRATION = REAL_DATA / 'calibration'
DEFAULT_CALIBRATION = CALIBRATION / 'calibration.20261127.json'
DEFAULT_SCENE = ROOT / 'assets/robots/rml63/scene.xml'
TABLETOP_SCENE = ROOT / 'assets/scenes/tabletop_cartesian_realman.xml'
INSERTION_SCENE = ROOT / 'assets/scenes/insertion.xml'
ROBOT_MODEL = 'RML63II-6FB'


def file_sha256(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def settings(task):
    return json.loads((CONFIGS / f'{task}.json').read_text())


_device = json.loads((CALIBRATION / 'device.json').read_text())
REALMAN_HARDWARE = SimpleNamespace(**_device['hardware'])
REALMAN_TABLETOP = SimpleNamespace(**_device['installation'])
_cam = REALMAN_TABLETOP
_cam.camera_intrinsics = (
    (_cam.camera_fx_px, 0.0, _cam.camera_cx_px),
    (0.0, _cam.camera_fy_px, _cam.camera_cy_px),
    (0.0, 0.0, 1.0),
)
