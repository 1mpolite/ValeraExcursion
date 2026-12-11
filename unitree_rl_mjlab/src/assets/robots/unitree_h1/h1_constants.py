"""Модель Unitree H1 и группы суставов для управления в симуляции."""

from pathlib import Path

H1_XML = Path(__file__).parent / "xmls" / "h1.xml"

# Эти 11 суставов будут получать команды от модели ходьбы.
H1_WALK_JOINTS = (
    "left_hip_yaw_joint",
    "left_hip_roll_joint",
    "left_hip_pitch_joint",
    "left_knee_joint",
    "left_ankle_joint",
    "right_hip_yaw_joint",
    "right_hip_roll_joint",
    "right_hip_pitch_joint",
    "right_knee_joint",
    "right_ankle_joint",
    "torso_joint",
)

# Эти 8 суставов оставляем для отдельного управления руками.
H1_ARM_JOINTS = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
)
