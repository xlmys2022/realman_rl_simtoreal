"""Paths for the supported source-checkout editable installation.

Assets are deliberately kept in the repository, not bundled in a wheel. Keep
the checkout available after installation. No path depends on the working dir.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ROBOT_ASSETS = PROJECT_ROOT / "assets/robots/rml63"
ROBOT_MODEL = "RML63II-6FB"  # 对应已核实的实机本体构型，不含模拟腕部附件。
UPSTREAM_URDF = ROBOT_ASSETS / "upstream/urdf" / f"{ROBOT_MODEL}.urdf"
DEFAULT_SCENE = ROBOT_ASSETS / "scene.xml"
DEFAULT_URDF = ROBOT_ASSETS / "rml63_mujoco.urdf"
CONFIGS = PROJECT_ROOT / "configs"
EXPERIMENTS = PROJECT_ROOT / "experiments"
OUTPUTS = PROJECT_ROOT / "outputs"
GRIPPER_ASSETS = PROJECT_ROOT / "assets/grippers/eg2_4c2"
GRIPPER_SCENE = GRIPPER_ASSETS / "rml63_eg2_4c2.xml"
GRASP_CONTACT_SCENE = PROJECT_ROOT / "assets/scenes/grasp_contact.xml"
TABLETOP_PICK_SCENE = PROJECT_ROOT / "assets/scenes/tabletop_pick.xml"
TABLETOP_CARTESIAN_SCENE = PROJECT_ROOT / "assets/scenes/tabletop_cartesian.xml"
TABLETOP_CARTESIAN_REALMAN_SCENE = PROJECT_ROOT / "assets/scenes/tabletop_cartesian_realman.xml"
INSERTION_SCENE = PROJECT_ROOT / "assets/scenes/insertion.xml"
