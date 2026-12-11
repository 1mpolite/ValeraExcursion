"""Показ объекта на модели H1. Угол влево положительный, вправо отрицательный."""

import argparse
from io import StringIO
from pathlib import Path
import subprocess
import threading
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
SCENE = PROJECT.parent / "unitree_rl_mjlab/src/assets/robots/unitree_h1/xmls/scene.xml"
PLANNER = PROJECT / ".cache/h1_gestures/h1_point"
# Такие же столбцы возвращает h1_point --preview после времени в секундах.
JOINTS = ["torso_joint"] + [
    f"{side}_{joint}_joint" for side in ("right", "left")
    for joint in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
]


def preview(angle, second_angle=None):
    angles = (angle,) if second_angle is None else (angle, second_angle)
    mode = "--preview" if second_angle is None else "--compare"
    output = subprocess.check_output([PLANNER, mode, *map(str, angles)], text=True)
    frames = np.loadtxt(StringIO(output))
    times = frames[:, 0]
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    indices = [model.joint(name).qposadr.item() for name in JOINTS]
    # Метка висит перед кистью на высоте предплечья в позе показа.
    markers = []
    for bearing_deg in angles:
        target = subprocess.check_output([PLANNER, "--plan", str(bearing_deg)], text=True)
        data.qpos[indices] = np.fromstring(target, sep=" ")
        mujoco.mj_forward(model, data)
        side = "left" if bearing_deg > 0 else "right"
        elbow = data.body(f"{side}_elbow_link_ball_hand").xpos
        bearing = np.deg2rad(bearing_deg)
        markers.append(elbow + 0.75 * np.array([np.cos(bearing), np.sin(bearing), 0.]))
    data.qpos[indices] = frames[0, 1:]
    mujoco.mj_forward(model, data)
    replay = threading.Event()

    def key_pressed(key):
        if key == glfw.KEY_ENTER:
            replay.set()

    with mujoco.viewer.launch_passive(model, data, key_callback=key_pressed) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0., 0., 1.15)
            viewer.cam.distance = 3.2
            viewer.cam.azimuth = 165 if second_angle is not None else angle + (-115 if angle > 0 else 115)
            viewer.cam.elevation = -12
            scene = viewer.user_scn
            colors = ((1., 0.55, 0.05, 1.), (0.1, 0.7, 1., 1.))
            for index, marker in enumerate(markers):
                mujoco.mjv_initGeom(scene.geoms[index], mujoco.mjtGeom.mjGEOM_SPHERE,
                                    np.full(3, 0.055), marker, np.eye(3).ravel(),
                                    np.array(colors[index], dtype=np.float32))
            scene.ngeom = len(markers)
        print("Нажмите Enter в окне MuJoCo для начала показа.", flush=True)
        started = None
        while viewer.is_running():
            if replay.is_set():
                replay.clear()
                if started is None:
                    started = time.monotonic()
            if started is not None:
                elapsed = time.monotonic() - started
                with viewer.lock():
                    data.qpos[indices] = [np.interp(elapsed, times, column)
                                          for column in frames[:, 1:].T]
                    mujoco.mj_forward(model, data)
                if elapsed >= times[-1]:
                    started = None
            viewer.sync()
            time.sleep(1 / 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--angle", type=float, default=-30, help="Угол к объекту в градусах")
    group.add_argument("--compare", type=float, nargs=2, metavar=("ПЕРВЫЙ", "ВТОРОЙ"),
                       help="Углы к двум объектам в порядке упоминания")
    args = parser.parse_args()
    angles = args.compare or [args.angle]
    if any(not -180 <= angle <= 180 for angle in angles):
        parser.error("укажите углы от -180 до 180")
    if not PLANNER.is_file():
        parser.error("соберите планировщик из корня проекта: cmake -S h1_gestures "
                     "-B .cache/h1_gestures && cmake --build .cache/h1_gestures --target h1_point")
    preview(*angles)
