"""Просмотр приветствия и приглашения Валеры со звуком в MuJoCo."""

import argparse
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import wave

import glfw
import mujoco
import mujoco.viewer
import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
SCENE = PROJECT.parent / "unitree_rl_mjlab/src/assets/robots/unitree_h1/xmls/scene.xml"
RECORDING = Path(__file__).with_name("zdravstvuyte.csv")
GREETING = "Здравствуйте!"
INVITATION = "В общем, обратите внимание."
INVITATION_RECORDING = Path(__file__).with_name("invitation.csv")


def greeting_start(samples, rate):
    # Тишина для включения колонок в начале WAV не должна запускать руку.
    level = np.max(np.abs(samples))
    voiced = np.flatnonzero(np.abs(samples) > level * 0.015)
    if not voiced.size:
        raise ValueError("в записи фразы только тишина")
    return max(0., voiced[0] / rate - 0.025)


def load_greeting(wav_path, phrase=GREETING):
    if wav_path:
        with wave.open(str(wav_path), "rb") as audio:
            if audio.getsampwidth() != 2 or audio.getnchannels() != 1:
                raise ValueError("для --wav нужен монофайл PCM 16 бит")
            return (np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
                    .astype(float) / 32768., audio.getframerate())

    import torch

    rate = 24000
    torch.set_num_threads(2)
    model = torch.package.PackageImporter(str(PROJECT / "model.pt")).load_pickle("tts_models", "model")
    with torch.inference_mode():
        return model.apply_tts(text=phrase, speaker="eugene", sample_rate=rate).numpy(), rate


def preview(wav_path, start, recording=RECORDING, phrase=GREETING):
    frames = np.genfromtxt(recording, names=True, delimiter=",")
    times = frames["time_ms"] / 1000
    tracks = {name.removesuffix("_offset_rad"): frames[name] for name in frames.dtype.names[1:]}
    print(f"«{phrase}» — жест длится {times[-1]:.2f} с.", flush=True)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    indices = [model.joint(name).qposadr.item() for name in tracks]
    home = data.qpos[indices].copy()
    replay = threading.Event()

    def key_pressed(key):
        if key == glfw.KEY_ENTER:
            replay.set()

    with mujoco.viewer.launch_passive(model, data, key_callback=key_pressed) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (0., 0., 1.25)
            viewer.cam.azimuth = 165
            viewer.cam.elevation = -8
            viewer.cam.distance = 2.8
        print("Нажмите Enter в окне MuJoCo, чтобы услышать фразу и увидеть жест.", flush=True)
        player = None
        started = None
        try:
            while viewer.is_running():
                if replay.is_set():
                    replay.clear()
                    if player is None and started is None:
                        player = subprocess.Popen(["aplay", "-q", str(wav_path)])
                        started = time.monotonic()
                if started is not None:
                    elapsed = time.monotonic() - started - start
                    with viewer.lock():
                        offsets = [np.interp(elapsed, times, track) for track in tracks.values()]
                        data.qpos[indices] = home + offsets
                        mujoco.mj_forward(model, data)
                    if elapsed >= times[-1]:
                        started = None
                if player is not None and player.poll() is not None:
                    if player.returncode:
                        raise RuntimeError(f"aplay завершился с кодом {player.returncode}")
                    player = None
                viewer.sync()
                time.sleep(1 / 60)
        finally:
            if player is not None:
                player.terminate()
                player.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--phrase", choices=[GREETING], help="Официальное приветствие голосом Silero")
    source.add_argument("--wav", type=Path, help="Своя запись фразы «Здравствуйте!»")
    source.add_argument("--invite", nargs="?", const=INVITATION, metavar="ФРАЗА",
                        help="Предпросмотр двуручного жеста внимания под выбранную фразу")
    args = parser.parse_args()
    phrase = args.invite if args.invite is not None else GREETING
    recording = INVITATION_RECORDING if args.invite is not None else RECORDING
    if not phrase.strip():
        parser.error("укажите непустую фразу для озвучки")
    samples, rate = load_greeting(args.wav, phrase)
    if not samples.size:
        parser.error("запись фразы пустая")
    start = greeting_start(samples, rate)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "greeting.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
            audio.writeframes((np.clip(samples, -1., 1.) * 32767).astype("<i2").tobytes())
        preview(path, start, recording, phrase)


if __name__ == "__main__":
    main()
