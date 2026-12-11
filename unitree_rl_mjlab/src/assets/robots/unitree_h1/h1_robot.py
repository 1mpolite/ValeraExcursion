"""Position-controlled Unitree H1 for mjlab velocity tasks."""

import xml.etree.ElementTree as ET

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from .h1_constants import H1_XML


def get_spec() -> mujoco.MjSpec:
  """Adapt the vendor model in memory, keeping its standalone scene intact."""
  root = ET.parse(H1_XML).getroot()
  compiler = root.find("compiler")
  compiler.set("meshdir", str(H1_XML.parent / compiler.attrib["meshdir"]))
  world = root.find("worldbody")
  world.remove(world.find("body[@name='not_use_body']"))
  # mjlab supplies its own position actuators and matching reset keyframe.
  root.remove(root.find("actuator"))
  root.remove(root.find("keyframe"))
  sensors = root.find("sensor")
  sensors.clear()
  ET.SubElement(sensors, "gyro", name="imu_ang_vel", site="imu")
  ET.SubElement(sensors, "velocimeter", name="imu_lin_vel", site="imu")
  ET.SubElement(sensors, "subtreeangmom", name="root_angmom", body="pelvis")

  for side in ("left", "right"):
    ankle = world.find(f".//body[@name='{side}_ankle_link']")
    ankle.find("geom[@class='collision']").set("name", f"{side}_foot_collision")
    # Center of the underside of the H1 ankle collision mesh, in meters.
    ET.SubElement(ankle, "site", name=f"{side}_foot", pos="0.05 0 -0.07")
  return mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))


def get_h1_robot_cfg() -> EntityCfg:
  """Build a fresh H1 with separate position targets for all 19 real joints."""
  actuators = (
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_hip_(yaw|roll|pitch)_joint", "torso_joint"),
      stiffness=98.7, damping=6.3, effort_limit=200.0,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_knee_joint",),
      stiffness=157.7, damping=10.1, effort_limit=300.0,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_ankle_joint", ".*_shoulder_(pitch|roll)_joint"),
      stiffness=19.7, damping=1.3, effort_limit=40.0,
    ),
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_shoulder_yaw_joint", ".*_elbow_joint"),
      stiffness=7.9, damping=0.5, effort_limit=18.0,
    ),
  )
  return EntityCfg(
    spec_fn=get_spec,
    init_state=EntityCfg.InitialStateCfg(
      pos=(0, 0, 0.98),
      joint_pos={".*_hip_pitch_joint": -0.4, ".*_knee_joint": 0.8, ".*_ankle_joint": -0.4},
      joint_vel={".*": 0.0},
    ),
    articulation=EntityArticulationInfoCfg(
      actuators=actuators, soft_joint_pos_limit_factor=0.9,
    ),
  )
