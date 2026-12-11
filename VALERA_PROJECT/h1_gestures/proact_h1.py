"""Кинематический просмотр движений ProAct на H1 в MuJoCo."""

import argparse
import os
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


PROACT = Path(__file__).resolve().parents[2] / "ProAct"
SCENE = Path(os.environ.get("VALERA_H1_SCENE", PROACT / "data/robots/h1/scene.xml"))
G1 = PROACT / "src/assets/g1/scene_empty_coll.xml"
CLIP = PROACT / "runtime/gpu-validation/client-artifacts/motion_data/motion_3.csv"
FPS = 30


ARM_PARTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
G1_AXES = dict(zip((*ARM_PARTS, "wrist_roll", "wrist_pitch", "wrist_yaw"), "YXZYXYZ"))
SIDES = ("left", "right")


def bvh_joint_radians(angles):
    """ProAct отдаёт BVH в градусах, его готовый motion_*.csv уже в радианах."""
    columns = {f"{side}_{part}_{axis}rotation": f"{side}_{part}_joint"
               for side in SIDES for part, axis in G1_AXES.items()}
    return np.deg2rad(angles[list(columns)].rename(columns=columns))


def frames_for_speech(angles, count, has_text, *, last_chunk=False, window_frames=None):
    """Укладывает цельный смысловой жест в речь; у аудио удаляет хвост тишины."""
    end = len(angles) - 1
    if has_text and len(angles) != window_frames:
        # В последнем окне оставляем до 0,4 с на завершение самого жеста
        # после звука. Внутренние окна сохраняют привязку к аудио.
        if last_chunk:
            count += min(12, max(0, len(angles) - count))
        at = np.linspace(0, end, count) if count > 1 else np.array([end / 2])
    else:
        # У дорожки той же длительности, что аудиоокно, кадр уже привязан
        # к сэмплам. Сжать дополненную нулями пару секунд в короткое слово
        # означало бы сдвинуть акценты и ускорить движение рук.
        tail = min(12, max(0, len(angles) - count)) if has_text and last_chunk else 0
        at = np.minimum(np.arange(count + tail), end)
    samples = np.arange(len(angles))
    return pd.DataFrame({name: np.interp(at, samples, angles[name]) for name in angles})


class GesturePlayback:
    """Непрерывная поза рук для проигрывания, смены фраз и возврата в покой."""

    def __init__(self, home):
        self.home = home.copy()
        self.drive = home.copy()
        self.middle = home.copy()
        self.position = home.copy()
        self.frames = None
        self.updated = None

    def play(self, frames, speech_seconds, now, *, origin=None):
        position = self.sample(now)
        start = now if origin is None else origin
        self.entry_curve = self._remaining_motion(now, start) if self.frames is not None else None
        self.entry_pose = position
        self.started = start
        self.speech_end = self.started + speech_seconds
        self.update_track(frames)

    def update_track(self, frames):
        """Добавленные кадры используют те же часы, позу и скорость рук."""
        self.frames = gaussian_filter1d(frames.astype(float), 0.85, axis=0, mode="nearest")
        self.curve = (PchipInterpolator(np.arange(len(frames)), self.frames, axis=0)
                      if len(frames) > 1 else None)
        self._set_release(self.started + len(frames) / FPS, self.frames[-1])

    def _remaining_motion(self, now, start):
        # Пока открывается выход звука и вступает новый жест, предыдущая
        # рука продолжает прежнюю траекторию, в том числе при длинной паузе.
        end = min(max(now, start) + 0.14, self.release_at + self.release_seconds)
        if end <= now:
            return None
        times = np.linspace(now, end, max(2, int(np.ceil((end-now) * FPS)) + 1))
        return PchipInterpolator(times, [self._target(t) for t in times], axis=0)

    def sync(self, origin, now):
        """Убирает уход часов по измерениям ALSA, сохраняя непрерывность позы."""
        if self.frames is None or now >= self.speech_end:
            return
        self.sample(now)
        correction = float(np.clip(origin - self.started, -0.02, 0.02))
        self.started += correction
        self.speech_end += correction
        self.release_at += correction

    def _set_release(self, at, pose):
        self.release_at = at
        self.release_pose = pose.copy()
        distance = np.max(np.abs(pose - self.home))
        # Высоко поднятой руке нужно больше времени, чем небольшому акценту.
        self.release_seconds = 0.42 + 0.48 * distance

    def stop(self, now, *, interrupted=False):
        # Обычный stop от aplay означает конец звука. Последние кадры жеста
        # и его возврат идут по собственному времени. При перебивании тормозим.
        if self.frames is not None and (interrupted or now < self.speech_end - 1 / FPS):
            pose = self.sample(now)
            self.speech_end = now
            self._set_release(now, pose)

    def _target(self, now):
        if now >= self.release_at:
            t = min(1., (now - self.release_at) / self.release_seconds)
            # Плавный разгон и торможение с нулевой скоростью на обоих концах.
            blend = t**3 * (10 + t * (-15 + 6*t))
            return self.release_pose + blend * (self.home - self.release_pose)
        elapsed = max(0., now - self.started)
        # Два фильтра по 28 мс задерживают медленные движения примерно на 50 мс.
        # Кадры известны заранее, поэтому компенсируем задержку на самой дорожке.
        frame = min((elapsed + 0.048) * FPS, len(self.frames) - 1)
        pose = self.curve(frame) if self.curve is not None else self.frames[0]
        if elapsed >= 0.14:
            return pose
        t = min(1., elapsed / 0.14)
        weight = t**3 * (10 + t * (-15 + 6*t))
        previous = self.entry_pose
        if self.entry_curve is not None:
            previous = self.entry_curve(np.clip(now, self.entry_curve.x[0], self.entry_curve.x[-1]))
        return previous + weight * (pose - previous)

    def sample(self, now):
        if self.frames is None or now >= self.release_at + self.release_seconds + 1.0:
            self.frames = None
            self.drive[:] = self.middle[:] = self.position[:] = self.home
        elif now > self.updated:
            elapsed = now - self.updated
            steps = max(1, int(np.ceil(elapsed * 120)))
            dt = elapsed / steps
            alpha = -np.expm1(-dt / 0.028)
            max_delta = 5.0 * dt  # радианы за шаг для каждого сустава симулятора
            for step in range(1, steps + 1):
                target = self._target(self.updated + step * dt)
                self.drive += np.clip(target - self.drive, -max_delta, max_delta)
                self.middle += np.clip(alpha * (self.drive - self.middle), -max_delta, max_delta)
                self.position += np.clip(alpha * (self.middle - self.position), -max_delta, max_delta)
        self.updated = now
        return self.position.copy()


class ArmFit:
    """Сопоставляет локоть и край ладони G1 с локтем и концом руки H1."""

    def __init__(self, side, g1_data, h1, h1_data):
        self.model, self.data = h1, h1_data
        self.shoulder = h1_data.body(f"{side}_shoulder_pitch_link")
        self.elbow = h1_data.body(f"{side}_elbow_link_ball_hand")
        self.src_shoulder = g1_data.body(f"{side}_shoulder_pitch_link")
        self.src_elbow = g1_data.body(f"{side}_elbow_link")
        self.src_wrist = g1_data.body(f"{side}_wrist_yaw_link")
        # Край ладони передаёт в том числе взмах запястья. Центр шаровой
        # кисти H1 взят из геометрии elbow_link_ball_hand в системе локтя.
        self.palm_point = np.array([0.1192, 0.0046 if side == "left" else -0.0046, 0.0285])
        self.ball = np.array([0.291, 0., -0.019])
        joints = [h1.joint(f"{side}_{part}_joint") for part in ARM_PARTS]
        self.q = [j.qposadr.item() for j in joints]
        self.dof = [j.dofadr.item() for j in joints]
        self.limits = np.array([j.range for j in joints]).T
        self.src_rest = self.source_links()
        self.rest = np.array([self.elbow.xpos - self.shoulder.xpos,
                              self.elbow.xmat.reshape(3, 3) @ self.ball])
        self.scale = np.linalg.norm(self.rest, axis=1) / np.linalg.norm(self.src_rest, axis=1)
        self.jac_elbow = np.zeros((3, h1.nv))
        self.jac_ball = np.zeros((3, h1.nv))

    def source_links(self):
        palm = self.src_wrist.xpos + self.src_wrist.xmat.reshape(3, 3) @ self.palm_point
        return np.array([self.src_elbow.xpos - self.src_shoulder.xpos, palm - self.src_elbow.xpos])

    def fit(self, previous, reference):
        upper, forearm = self.rest + (self.source_links() - self.src_rest) * self.scale[:, None]
        elbow_goal = self.shoulder.xpos + upper
        ball_goal = elbow_goal + forearm
        # Небольшие штрафы в метрах на радиан выбирают плавную позу при
        # нескольких близких решениях, особенно для почти прямой руки.
        def residual(q):
            self.data.qpos[self.q] = q
            mujoco.mj_kinematics(self.model, self.data)
            point = self.elbow.xpos + self.elbow.xmat.reshape(3, 3) @ self.ball
            return np.r_[0.7 * (self.elbow.xpos - elbow_goal), point - ball_goal,
                         0.018 * (q - reference), 0.012 * (q - previous)]

        def jacobian(q):
            self.data.qpos[self.q] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_comPos(self.model, self.data)
            point = self.elbow.xpos + self.elbow.xmat.reshape(3, 3) @ self.ball
            mujoco.mj_jac(self.model, self.data, self.jac_elbow, None, self.elbow.xpos, self.elbow.id)
            mujoco.mj_jac(self.model, self.data, self.jac_ball, None, point, self.elbow.id)
            return np.vstack((0.7 * self.jac_elbow[:, self.dof], self.jac_ball[:, self.dof],
                              0.018 * np.eye(4), 0.012 * np.eye(4)))

        return least_squares(residual, previous, jac=jacobian, bounds=self.limits,
                             max_nfev=12, gtol=1e-6).x


class H1Arms:
    def __init__(self):
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.model.key("home").id)
        mujoco.mj_forward(self.model, self.data)
        self.g1 = mujoco.MjModel.from_xml_path(str(G1))
        self.source = mujoco.MjData(self.g1)
        mujoco.mj_kinematics(self.g1, self.source)
        # Отдельное состояние для кинематики: просмотрщик рисует в другом потоке.
        work = mujoco.MjData(self.model)
        work.qpos[:] = self.data.qpos
        mujoco.mj_kinematics(self.model, work)
        self.arms = [ArmFit(side, self.source, self.model, work) for side in SIDES]
        self.joints = [f"{side}_{part}_joint" for side in SIDES for part in ARM_PARTS]
        self.source_joints = [f"{side}_{part}_joint" for side in SIDES for part in G1_AXES]
        self.source_indices = [self.g1.joint(name).qposadr.item() for name in self.source_joints]
        self.indices = [self.model.joint(name).qposadr.item() for name in self.joints]
        self.home = self.data.qpos[self.indices].copy()

    def convert(self, angles, previous=None):
        """Переносит кадры в радианах с учётом длины рук и границ суставов H1."""
        # Старые записи содержат только плечи и локти; запястья в них нейтральны.
        missing = [name for name in self.joints if name not in angles]
        if missing:
            raise ValueError(f"В траектории отсутствуют суставы: {', '.join(missing)}")
        source = angles.reindex(columns=self.source_joints, fill_value=0.).to_numpy(dtype=float)
        if not len(source) or not np.isfinite(source).all():
            raise ValueError("Пустая траектория или некорректные углы")
        seed = self.home if previous is None else previous
        frames = []
        for row in source:
            self.source.qpos[self.source_indices] = row
            mujoco.mj_kinematics(self.g1, self.source)
            seed = np.concatenate([arm.fit(seed[i*4:i*4+4], row[i*7:i*7+4])
                                   for i, arm in enumerate(self.arms)])
            frames.append(seed)
        return np.stack(frames)

    def show(self, pose):
        self.data.qpos[self.indices] = pose
        mujoco.mj_forward(self.model, self.data)


def view(arms, current_pose):
    with mujoco.viewer.launch_passive(arms.model, arms.data) as viewer:
        with viewer.lock():
            viewer.cam.azimuth = 165
            viewer.cam.elevation = -8
            viewer.cam.distance = 2.8
            viewer.cam.lookat[:] = (0., 0., 1.15)
        print("Окно симуляции H1 открыто.", flush=True)
        deadline = time.monotonic()
        while viewer.is_running():
            with viewer.lock():
                arms.show(current_pose())
            viewer.sync()
            deadline += 1 / 60
            now = time.monotonic()
            deadline = max(deadline, now)
            time.sleep(deadline - now)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=CLIP)
    args = parser.parse_args()
    arms = H1Arms()
    frames = arms.convert(pd.read_csv(args.csv))
    playback = GesturePlayback(arms.home)

    def preview_pose():
        now = time.monotonic()
        if playback.frames is None:
            playback.play(frames, len(frames) / FPS, now)
        return playback.sample(now)

    view(arms, preview_pose)
