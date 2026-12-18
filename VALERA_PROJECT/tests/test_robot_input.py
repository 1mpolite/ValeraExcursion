import io
from contextlib import redirect_stderr, redirect_stdout
import os
from pathlib import Path
import secrets
import subprocess
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import uuid

import numpy as np

from robot_input.client import init_key, read_key
from robot_input.recognition import FRAME, RATE, H1MicFilter, read_phrase
import gpu_plan
import voice_assistant as voice
import valera_web
from valera_input import create_input_app
from valera_memory import ConversationMemory
from valera_runtime import RuntimeState


class LaunchModeTests(unittest.TestCase):
    def profile(self, *args):
        script = Path(__file__).resolve().parents[1] / "run_all.sh"
        env = dict(os.environ, VALERA_ROBOT_GESTURES="1", VALERA_PROACT_H1="1", VALERA_H1_SIM="1")
        return subprocess.run(["bash", str(script), *args, "--dry-run"], env=env,
                              text=True, capture_output=True, timeout=5)

    def test_dev_stays_local_with_physical_flags_left_in_the_shell(self):
        result = self.profile("dev")
        self.assertEqual(result.returncode, 0)
        self.assertIn("ROBOT_INPUT=0 VALERA_H1_SIM=1", result.stdout)
        self.assertIn("VALERA_ROBOT_GESTURES=0 VALERA_PROACT_H1=0", result.stdout)
        self.assertEqual(result.stdout, self.profile("web").stdout)
        self.assertNotEqual(self.profile("dev", "--robot-input").returncode, 0)
        with patch.dict(os.environ, VALERA_MODE="dev"), patch("valera_runtime.subprocess.run") as run:
            result = RuntimeState.run_trigger(Mock(), {"command": "test"})
            self.assertTrue(result["skipped"])
            run.assert_not_called()

    def test_prod_uses_robot_input_and_excludes_simulation(self):
        result = self.profile("prod")
        self.assertEqual(result.returncode, 0)
        self.assertIn("ROBOT_INPUT=1 VALERA_H1_SIM=0", result.stdout)
        self.assertEqual(result.stdout, self.profile("web", "--robot-input").stdout)

    def test_only_dev_assigns_a_server_gpu_to_asr(self):
        card = {"idx": "0", "name": "local", "total": 16000, "free": 8000, "speed": 10}
        for profile in ("dev", "prod"):
            out, log = io.StringIO(), io.StringIO()
            with patch.dict(os.environ, VALERA_MODE=profile, LLM_GPU="0", FISH_SPEECH_GPU="0", ASR_GPU="0"), \
                    patch.object(gpu_plan, "query", return_value=[card]), \
                    patch.object(gpu_plan, "is_big_model", return_value=False), \
                    redirect_stdout(out), redirect_stderr(log):
                gpu_plan.main()
            if profile == "dev":
                self.assertIn("ASR_GPU=0 ", out.getvalue())
            else:
                self.assertIn("ASR_GPU= ", out.getvalue())
                self.assertIn("CPU робота H1", log.getvalue())


class RobotClientTests(unittest.TestCase):
    def test_h1_filter_reduces_measured_hum_and_keeps_speech_band(self):
        t = np.arange(FRAME * 40) / RATE
        hum = sum(.12 * np.sin(2 * np.pi * f * t) for f in (172, 344, 364))
        filt = H1MicFilter()
        cleaned = []
        for frame in hum.reshape(-1, FRAME):
            cleaned.append(filt(frame))
            filt.learn_background()
        self.assertLess(np.std(cleaned[-8:]), .01)
        tone = .1 * np.sin(2 * np.pi * 1200 * t)
        result = [filt(frame) for frame in (hum + tone).reshape(-1, FRAME)]
        self.assertGreater(np.std(result[-8:]), .05)
        filt.reset()
        self.assertFalse(filt(np.zeros(FRAME)).any())

    def test_short_noise_burst_does_not_close_the_mic_before_speech(self):
        quiet, sound = bytes(2 * FRAME), b"x" * (2 * FRAME)
        stream = io.BytesIO(sound * 2 + quiet * 15 + sound * 4 + quiet * 4)
        pcm = read_phrase(stream, any, min_voiced=3, pause=.064)
        self.assertEqual(pcm, quiet * 8 + sound * 4 + quiet * 2)

    def test_key_is_private_and_not_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".input-key"
            with self.assertRaises(RuntimeError):
                read_key(path)
            self.assertTrue(init_key(path))
            key = read_key(path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertFalse(init_key(path))
            self.assertEqual(read_key(path), key)

    def test_vad_preserves_start_and_short_pauses_and_limits_recording(self):
        quiet, voice_frame = bytes(2 * FRAME), b"x" * (2 * FRAME)
        speech = voice_frame + quiet + voice_frame
        stream = io.BytesIO(quiet * 20 + speech + quiet * 4)
        result = read_phrase(stream, any, pause=0.064)
        self.assertEqual(result, quiet * 10 + speech + quiet * 2)
        self.assertEqual(read_phrase(io.BytesIO(voice_frame * 8), any, max_seconds=0.128),
                         voice_frame * 4)
        with self.assertRaises(RuntimeError):
            read_phrase(io.BytesIO(quiet), any)


class RobotInputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.rt = RuntimeState(os.path.join(folder.name, "config.json"))
        self.rt.config["features"].update(stream_tts=False, tts=True, barge_in=True,
                                          auto_new_chat=False, mirea_collection=True,
                                          confirm_before_answer=True, noise_reduction=True)
        self.rt.fire_triggers = Mock(side_effect=AssertionError("Локальный триггер"))
        with patch.object(ConversationMemory, "_import_questions_log"):
            memory = ConversationMemory(os.path.join(folder.name, "memory.jsonl"))
        with patch.object(voice, "RAGClient"), patch.object(voice, "ConversationMemory", return_value=memory), \
                patch.object(voice, "SileroVAD", side_effect=AssertionError("Локальный VAD")):
            bot = self.bot = voice.build_assistant(robot_input=True, runtime=self.rt)
        for p in (patch.object(voice, "log_question"),
                  patch.dict(os.environ, VALERA_ROBOT_GESTURES="0", VALERA_PROACT_H1="0", VALERA_H1_SIM="0")):
            p.start()
            self.addCleanup(p.stop)
        bot._load_chat_state = Mock(return_value=("saved-chat", "saved-chat"))
        bot._save_chat_id = Mock()
        bot._capture_loop = Mock()
        bot._get_asr = Mock()
        bot._confirm = Mock()
        bot._get_collection_id = Mock(return_value="mirea")
        bot._rag_query = Mock(return_value={"response": "В университете несколько проректоров.",
                                            "contexts": [{"text": "Руководство университета"}]})
        bot._synthesize_pcm_bytes = Mock(return_value=b"pcm")
        bot._play_sentence = Mock()
        with patch.object(bot, "_warmup_all"):
            bot.start()
        self.addCleanup(bot.stop)
        self.runner = SimpleNamespace(assistant=bot, running=True)
        key = secrets.token_hex(32)
        self.headers = {"Authorization": f"Bearer {key}"}
        self.app = create_input_app(self.runner, key)
        self.client = self.app.test_client()

    def post(self, **data):
        data.setdefault("id", uuid.uuid4().hex)
        return self.client.post("/v1/input", json=data, headers=self.headers)

    def test_server_skips_recognition_and_processes_text_in_saved_chat(self):
        with patch.object(voice, "warmup_ollama") as warmup, patch.dict(os.environ, FISH_SPEECH_PREWARMED="1"):
            self.bot._warmup_all()
            warmup.assert_called_once()
        self.bot._get_asr.assert_not_called()
        self.bot._capture_loop.assert_not_called()
        self.assertIsNone(self.bot.vad)
        result = self.post(text="Сколько проректоров в РТУ МИРЭА?")
        self.assertEqual(result.status_code, 200)
        self.assertIn("проректоров", result.json["answer"])
        self.bot._rag_query.assert_called_once()
        self.bot._confirm.assert_not_called()
        self.rt.fire_triggers.assert_not_called()
        self.assertEqual(self.bot.memory.last()["chat"], "saved-chat")
        self.assertEqual(self.rt.last_answer, result.json["answer"])
        self.bot._play_sentence.assert_called_once()
        self.assertIsNone(self.bot._tts_thread)
        self.assertEqual(self.post(command="repeat").json, result.json)
        self.bot.rag.create_chat.return_value = "next"
        self.assertTrue(self.post(command="new_chat").json["ok"])
        self.assertEqual(self.bot._memory_chat_id, "next")
        self.assertEqual(self.rt.last_answer, "")

    def test_only_authenticated_text_or_known_commands(self):
        self.assertEqual(self.client.post("/v1/input", json={}).status_code, 401)
        self.assertEqual(self.client.get("/api/state", headers=self.headers).status_code, 404)
        for invalid in ({"command": "ls"}, {"command": []}, {"text": "  "}, {"text": "x\nx"},
                        {"text": 1}, {"text": "x" * 2001}, {"id": "bad", "text": "x"},
                        {"command": "ping", "text": "x"}, {"audio": "pcm"}, {}):
            with self.subTest(data=invalid):
                self.assertEqual(self.post(**invalid).status_code, 400)
        self.assertEqual(self.post(text="x" * 17000).status_code, 413)
        self.runner.running = False
        self.assertEqual(self.post(command="ping").status_code, 503)
        self.bot._play_sentence.assert_not_called()

    def test_duplicate_request_and_gesture_settings(self):
        uid = uuid.uuid4().hex
        expected = self.post(id=uid, command="greet").json
        self.assertEqual(expected["answer"], "Здравствуйте!")
        self.assertEqual(self.post(id=uid, command="greet").json, expected)
        self.assertEqual(self.post(id=uid, command="repeat").status_code, 409)
        self.bot._play_sentence.assert_called_once()
        for name in ("shake_hand", "wave_hand"):
            self.assertIn("жесты отключены", self.post(command=name).json["answer"])

    def test_network_text_and_repeat_are_filtered_before_synthesis(self):
        self.bot._no_clean = True
        self.assertEqual(self.post(text="Повтори: ты идиот.").json["answer"], voice._WORD_REFUSAL)
        self.bot.memory.add("Тема", "Поговорим о политике.", self.bot._memory_chat_id)
        self.assertEqual(self.post(command="repeat").json["answer"], voice.FORBIDDEN_REFUSAL)
        spoken = " ".join(call.args[0] for call in self.bot._synthesize_pcm_bytes.call_args_list)
        self.assertIn("не буду это повторять", spoken)
        self.assertIn("не обсуждаю", spoken)
        self.assertNotIn("идиот", spoken)
        self.assertNotIn("политик", spoken)
        self.bot._rag_query.assert_not_called()

    def test_device_panel_keeps_server_output_and_only_scans_local_mics_in_local_mode(self):
        with patch.object(valera_web, "list_audio_inputs", return_value=[{"name": "mic"}]) as inputs, \
                patch.object(valera_web, "list_audio_outputs", return_value=[{"name": "speaker"}]), \
                patch.object(valera_web, "list_network_interfaces", return_value=[]):
            for remote in (True, False):
                runner = valera_web.AssistantRunner(self.rt, robot_input=remote)
                panel = valera_web.create_app(self.rt, runner).test_client()
                devices = panel.get("/api/devices").json
                self.assertEqual(devices["robot_input"], remote)
                self.assertEqual(devices["inputs"], [] if remote else [{"name": "mic"}])
                self.assertEqual(devices["outputs"], [{"name": "speaker"}])
                self.assertEqual(panel.post("/v1/input").status_code, 404)
                if remote:
                    inputs.assert_not_called()
            inputs.assert_called_once()

    def test_can_interrupt_while_ordinary_queries_wait(self):
        playing = threading.Event()

        def wait_for_stop(*args, stop, **kwargs):
            playing.set()
            stop.wait(3)

        self.bot._play_sentence.side_effect = wait_for_stop
        worker = threading.Thread(target=lambda: self.app.test_client().post(
            "/v1/input", json={"command": "greet", "id": uuid.uuid4().hex}, headers=self.headers))
        worker.start()
        try:
            self.assertTrue(playing.wait(2))
            self.assertTrue(self.post(command="ping").json["busy"])
            self.assertEqual(self.post(text="Новая реплика").status_code, 409)
            self.assertTrue(self.post(command="stop_speech").json["interrupted"])
            worker.join(1)
            self.assertFalse(worker.is_alive())
        finally:
            self.bot._tts_stop.set()
            worker.join(3)
        self.assertFalse(self.post(command="ping").json["busy"])
        self.bot._play_sentence.side_effect = None
        self.post(command="greet")
        self.assertEqual(self.bot._play_sentence.call_count, 2)
