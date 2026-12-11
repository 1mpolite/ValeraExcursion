"""Локальный мост между озвучкой Валеры, ProAct и окном MuJoCo H1."""

import argparse
import base64
import io
import json
import os
import sys
import threading
import time
import uuid
import wave
from contextlib import closing
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import requests
from websockets.sync.client import connect

from proact_h1 import FPS, PROACT, GesturePlayback, H1Arms, bvh_joint_radians, frames_for_speech, view

sys.path.insert(0, str(PROACT / "src/client"))
import realtime_client as client


SERVER = os.environ.get("PROACT_SERVER_URL", "http://127.0.0.1:32568").rstrip("/")
UID = "valera-h1-simulation"


@dataclass(eq=False)
class MotionTurn:
    duration: float
    leading: float
    token: str = field(default_factory=lambda: uuid.uuid4().hex)
    ready: threading.Event = field(default_factory=threading.Event)
    cancelled: threading.Event = field(default_factory=threading.Event)
    poses: np.ndarray | None = None
    error: Exception | None = None


class ConversationMotion:
    def __init__(self, arms):
        self.arms = arms
        self.generate_lock = threading.Lock()
        self.lock = threading.Lock()
        self.pending = None
        self.active = None
        self.last_sync = 0.
        self.playback = GesturePlayback(arms.home)
        self.session = requests.Session()
        self.session.trust_env = False

    def send(self, role, content):
        res = self.session.post(SERVER + "/api/v1/stream", headers={"uid": UID},
                                json={"messages": [{"role": role, "content": [content]}]},
                                timeout=10)
        res.raise_for_status()

    def generate(self, pcm, rate, cue, cancelled):
        previous = None
        self.session.post(SERVER + "/api/v1/set_zero_time", timeout=5).raise_for_status()
        url = client._build_ws_url(SERVER, "/ws/motion", UID)
        with connect(url, proxy=None, max_size=8_000_000, open_timeout=5) as ws:
            self.send("system", {"type": "slow_thinking", "slow_thinking": {
                "clip_texts": {"intent": cue, "pose": "Standing in place", "motion": cue},
                "motivation_score": 4, "motion_length": 2, "timestamp_ms": int(time.time()*1000)}})
            for index, start in enumerate(range(0, len(pcm), rate * 4), 1):
                if cancelled.is_set():
                    return
                piece = pcm[start:start + rate * 4]
                wav = io.BytesIO()
                with wave.open(wav, "wb") as w:
                    w.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    w.writeframes(piece.ljust(rate * 4, b"\0"))
                self.send("assistant", {"type":"input_audio", "input_audio":{
                    "data": base64.b64encode(wav.getvalue()).decode(), "format":"wav",
                    "speaker":"assistant", "sample_rate":rate, "turn":1, "index":index,
                    "offset_ms":(index-1)*2000}})
                deadline = time.monotonic() + 15
                while True:
                    packet = json.loads(ws.recv(timeout=max(0., deadline-time.monotonic())))
                    data = packet.get("data") or {}
                    if packet.get("type") == "motion" and data.get("id") == UID and data.get("audio_id") == index:
                        break
                motion = client._decode_motion_b64(data["motion_b64"])
                has_text = bool(data.get("have_text"))
                angles, _ = client.visualize_and_write_no_gt(motion, "/tmp", index, has_text)
                end_frame = round(FPS * (start + len(piece)) / (rate * 2))
                count = end_frame - round(FPS * start / (rate * 2))
                if count or previous is None:
                    track = frames_for_speech(bvh_joint_radians(angles), max(1, count), has_text,
                                              last_chunk=start + len(piece) == len(pcm),
                                              window_frames=2 * FPS)
                    poses = self.arms.convert(track, previous)
                    previous = poses[-1]
                    yield poses

    def prepare(self, pcm, rate, cue):
        nonzero = np.flatnonzero(np.frombuffer(pcm, dtype="<i2"))
        first, end = (int(nonzero[0]), int(nonzero[-1]) + 1) if nonzero.size else (0, len(pcm)//2)
        turn = MotionTurn((end-first) / rate, first / rate)
        with self.lock:
            if self.pending is not None:
                self.pending.cancelled.set()
                self.pending.ready.set()
            self.pending = turn

        def produce():
            try:
                # Один UID и один решатель кинематики на все реплики.
                with self.generate_lock:
                    if turn.cancelled.is_set():
                        return
                    with closing(self.generate(pcm[2*first:2*end], rate, cue, turn.cancelled)) as chunks:
                        for poses in chunks:
                            with self.lock:
                                if turn.cancelled.is_set():
                                    break
                                turn.poses = poses if turn.poses is None else np.concatenate((turn.poses, poses))
                                if self.active is turn:
                                    self.playback.update_track(turn.poses)
                                turn.ready.set()
            except Exception as exc:
                turn.error = exc
                print(f"Генерация жеста прервалась: {exc}", file=sys.stderr, flush=True)
            finally:
                turn.ready.set()

        if nonzero.size:
            threading.Thread(target=produce, daemon=True).start()
        else:
            turn.poses = self.arms.home[None, :]
            turn.ready.set()
        turn.ready.wait(timeout=20)
        with self.lock:
            if turn.poses is None or turn.cancelled.is_set():
                turn.cancelled.set()
                if self.pending is turn:
                    self.pending = None
                raise RuntimeError("Первое окно жеста недоступно") from turn.error
        return turn.token

    def pose(self):
        with self.lock:
            return self.playback.sample(time.monotonic())

    def robot_pose(self):
        with self.lock:
            now = time.monotonic()
            if self.active and now - self.last_sync > 0.8:
                # Голосовой процесс исчез. Просроченный token больше не запустит руки.
                self.active.cancelled.set()
                self.active = None
                self.playback.stop(now, interrupted=True)
            pose = self.playback.sample(now)
            return pose if self.playback.frames is not None else None

    def command(self, operation, token, origin=None):
        with self.lock:
            now = time.monotonic()
            if operation == "sync" and (origin is None or not np.isfinite(origin)):
                return False
            if self.pending and token == self.pending.token:
                turn = self.pending
                if operation in {"cancel", "finish"}:
                    turn.cancelled.set()
                    self.pending = None
                    return True
                if operation in {"play", "sync"} and turn.poses is not None:
                    self.last_sync = now
                    if self.active:
                        self.active.cancelled.set()
                    start = now if origin is None else origin
                    self.playback.play(turn.poses, turn.duration, now, origin=start + turn.leading)
                    self.active, self.pending = turn, None
                    return True
            if self.active and token == self.active.token and operation in {"play", "sync", "stop", "cancel", "finish"}:
                if operation == "sync":
                    self.last_sync = now
                    self.playback.sync(origin + self.active.leading, now)
                elif operation != "play":
                    self.active.cancelled.set()
                    if operation != "finish":
                        self.playback.stop(now, interrupted=operation == "cancel")
                    self.active = None
                return True
            return False


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        state = self.server.motion
        try:
            if self.server.physical and (self.headers.get("X-Valera-Output") != "physical-h1"
                                         or self.path.startswith("/play/")):
                return self.send_error(403)
            if self.path == "/prepare":
                rate = int(self.headers["X-Sample-Rate"])
                length = int(self.headers["Content-Length"])
                if not 8000 <= rate <= 96000 or not 0 < length <= rate * 2 * 120 or length % 2:
                    return self.send_error(400)
                self.connection.settimeout(10)
                pcm = self.rfile.read(length)
                if len(pcm) != length:
                    return self.send_error(400)
                result = state.prepare(pcm, rate, self.headers.get("X-Cue", "Explain to a visitor")).encode()
            else:
                operation, _, token = self.path.lstrip("/").partition("/")
                origin = float(self.headers["X-Audio-Origin"]) if operation == "sync" else None
                if not token or not state.command(operation, token, origin):
                    return self.send_error(404)
                result = b"OK"
            self.send_response(200)
            self.send_header("Content-Length", str(len(result)))
            self.end_headers()
            self.wfile.write(result)
        except Exception as exc:
            print(f"Ошибка моста H1: {exc}", file=sys.stderr, flush=True)
            self.send_error(503)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Выход движений ProAct для H1")
    parser.add_argument("--robot", action="store_true", help="Передавать движения на физический H1 по SSH")
    args = parser.parse_args()
    if args.robot:
        UID = "valera-h1-robot"
    arms = H1Arms()
    state = ConversationMotion(arms)
    if args.robot:
        try:
            response = state.session.get(SERVER + "/api/v1/health", timeout=3)
            response.raise_for_status()
            if response.json().get("status") != "OK":
                raise ValueError("генератор не подтвердил готовность")
        except (requests.RequestException, ValueError) as exc:
            parser.exit(1, f"ProAct по адресу {SERVER} недоступен: {exc}. "
                           "Проверьте PROACT_SERVER_URL и порт генератора.\n")
        print(f"Генератор ProAct отвечает: {SERVER}", flush=True)
    client._load_motion_assets()
    with ThreadingHTTPServer(("127.0.0.1", 32570 if args.robot else 32569), Handler) as http:
        http.motion = state
        http.physical = args.robot
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            if args.robot:
                from proact_robot import drive_robot
                drive_robot(state)
            else:
                view(arms, state.pose)
        finally:
            http.shutdown()
