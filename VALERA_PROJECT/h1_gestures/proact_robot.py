"""Доставка текущей позы ProAct на оригинальный H1 через одно SSH-соединение."""

import os
import subprocess
import sys

import numpy as np


def robot_frame(state):
    pose = state.robot_pose()
    if pose is None:
        return b"IDLE\n"
    offsets = np.asarray(pose) - state.arms.home
    if offsets.shape != (8,) or not np.isfinite(offsets).all():
        raise ValueError("Недопустимый кадр рук ProAct")
    # H1Arms: левая, правая. Исполнитель H1: правая, левая, по четыре сустава.
    ordered = np.concatenate((offsets[4:], offsets[:4]))
    return ("ARMS " + " ".join(f"{q:.6f}" for q in ordered) + "\n").encode("ascii")


def drive_robot(state):
    command = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
               "-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=2",
               "-o", "ServerAliveCountMax=2", f"unitree@{os.getenv('VALERA_H1_HOST', '192.168.1.196')}",
               "exec flock -n ~/valera/proact/arms.lock ~/valera/proact/build/h1_point --proact eth0"]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as ssh:
        try:
            ready = False
            for line in ssh.stdout:
                if line.rstrip() != b"NEXT":
                    print(line.decode(errors="replace").rstrip(), file=sys.stderr)
                    continue
                if not ready:
                    print("H1 подключён. Жду синхронизации с озвучкой Валеры.", flush=True)
                    ready = True
                # На каждый запрос робота отдаём только актуальную позу.
                ssh.stdin.write(robot_frame(state))
                ssh.stdin.flush()
        finally:
            ssh.stdin.close()
            try:
                ssh.wait(timeout=2)
            except subprocess.TimeoutExpired:
                ssh.kill()
        raise RuntimeError(f"Соединение с исполнителем H1 завершено ({ssh.wait()})")
