import os
import subprocess
import sys
import threading
import time
import unittest
from unittest.mock import Mock, call, patch

import gesture_runner
import valera_gestures as gestures
import voice_assistant as voice


class GestureTests(unittest.TestCase):
    def test_long_pcm_survives_interrupt_poll_without_losing_bytes(self):
        # Читатель начинает работать после первого таймаута опроса.
        original_popen = subprocess.Popen
        data = bytes(range(256)) * 2048
        reader = ("import sys,time; time.sleep(.2); "
                  "assert sys.stdin.buffer.read() == bytes(range(256)) * 2048")
        def delayed_reader(cmd, **kwargs):
            return original_popen([sys.executable, "-c", reader], **kwargs)

        with patch.object(voice, "resolve_output_device", return_value="default"), \
                patch.object(voice.subprocess, "Popen", side_effect=delayed_reader):
            started = time.monotonic()
            self.assertTrue(voice.play_audio(data, cancelled=lambda: time.monotonic() - started > 3))
            self.assertLess(time.monotonic() - started, 2.9)

    def test_both_bridges_prepare_one_ahead_and_cancel_pending_on_interrupt(self):
        for physical in (False, True):
            with self.subTest(physical=physical):
                self._check_prefetch(physical)

    def _check_prefetch(self, physical):
        endpoint = voice._H1_ENDPOINT if physical else voice._SIM_ENDPOINT
        for interrupt in (False, True):
            bot = object.__new__(voice.VoiceAssistant)
            bot._interrupt_tts = False
            synthesized = threading.Event()
            second_ready = threading.Event()
            third_ready = threading.Event()
            prepared, played, calls, overlap = [], [], [], []

            def synth(text, *args):
                if text == "Второе.":
                    synthesized.set()
                return text.encode()

            def request(url, **kwargs):
                path = url.removeprefix(endpoint + "/")
                calls.append(path)
                if path == "prepare":
                    prepared.append(kwargs["data"])
                    if len(prepared) == 2:
                        second_ready.set()
                    if len(prepared) == 3:
                        third_ready.set()
                return Mock(text=str(len(prepared)))

            def clocked(data, rate, device, report, cancelled):
                played.append(data)
                if len(played) == 1:
                    overlap.append(synthesized.wait(1))
                report(time.monotonic())
                if len(played) == 1:
                    overlap.append(second_ready.wait(1))
                    bot._interrupt_tts = interrupt
                elif len(played) == 2:
                    overlap.append(third_ready.wait(1))
                return not cancelled()

            bot._synthesize_pcm_bytes = synth
            with self.subTest(interrupt=interrupt), patch.dict(os.environ, VALERA_H1_SIM=str(int(not physical)),
                                                               VALERA_PROACT_H1=str(int(physical))), \
                    patch.object(voice.requests, "Session") as sessions, \
                    patch.object(voice, "resolve_output_device", return_value="default"), \
                    patch("h1_gestures.sim_audio.play_clocked_pcm", side_effect=clocked), \
                    patch.object(voice, "play_audio") as replay:
                sessions.return_value.__enter__.return_value.post.side_effect = request
                bot._stream_sentences(["Первое.", "Второе.", "Третье."], "valera")
                if physical:
                    sessions.return_value.headers.__setitem__.assert_called_with("X-Valera-Output", "physical-h1")
                else:
                    sessions.return_value.headers.__setitem__.assert_not_called()
                self.assertEqual(overlap, [True] * (2 if interrupt else 3))
                self.assertEqual(calls[:3], ["prepare", "sync/1", "prepare"])
                self.assertEqual(played, prepared[:1] if interrupt else prepared)
                if interrupt:
                    self.assertEqual(calls[3:], ["cancel/1", "cancel/2"])
                else:
                    self.assertEqual(calls[3:], ["finish/1", "sync/2", "prepare", "finish/2", "sync/3", "finish/3"])
                replay.assert_not_called()

    def test_progressive_speech_shares_pcm_and_does_not_restart_the_motion(self):
        bot = object.__new__(voice.VoiceAssistant)
        bot._interrupt_tts = False
        bot._tts_emotion = None
        raw = b"\x10\x08" * (voice.TTS_SAMPLE_RATE * 6)
        text = "В лаборатории студенты программируют мобильных роботов."
        playing = threading.Event()
        published = threading.Event()
        calls, audio, motion = [], [], []

        def synthesize(text, **kwargs):
            kwargs["progress"](raw[:len(raw)//2])
            if not playing.wait(1):
                raise TimeoutError("Не начали проигрывать первое окно")
            kwargs["progress"](raw)
            return raw

        def request(url, **kwargs):
            path = url.removeprefix(voice._H1_ENDPOINT + "/")
            calls.append(path)
            if "data" in kwargs:
                motion.append(kwargs["data"])
                if kwargs["headers"]["X-Valera-More"] == "0":
                    published.set()
            return Mock(text="one")

        def clocked(data, rate, device, report, cancelled):
            report(time.monotonic())
            playing.set()
            audio.extend(data)
            return published.wait(1)

        bot._fish_pcm = synthesize
        with patch.dict(os.environ, VALERA_PROACT_H1="1", VALERA_H1_SIM="0", VALERA_ROBOT_GESTURES="0"), \
                patch.object(voice.requests, "Session") as sessions, \
                patch.object(voice, "resolve_output_device", return_value="default"), \
                patch("h1_gestures.sim_audio.play_clocked_pcm", side_effect=clocked), \
                patch.object(voice, "play_audio") as replay:
            sessions.return_value.__enter__.return_value.post.side_effect = request
            bot._stream_sentences([text], "valera", progressive=True)
            replay.assert_not_called()
        self.assertTrue(published.is_set())
        self.assertEqual(calls.count("prepare"), 1)
        self.assertEqual(calls.count("sync/one"), 1)
        self.assertEqual(calls[-1], "finish/one")
        self.assertEqual(b"".join(audio), voice.leading_silence_bytes() + voice.sentence_cadence(raw, "."))
        self.assertEqual(b"".join(motion), b"".join(audio))

    def test_cancel_during_prepare_discards_late_token_without_playback(self):
        bot = object.__new__(voice.VoiceAssistant)
        bot._interrupt_tts = False
        bot._synthesize_pcm_bytes = Mock(return_value=b"pcm")
        bot._play_sentence = Mock()
        stop, waiting, release, cancelled = (threading.Event() for _ in range(4))

        def request(url, **kwargs):
            if url.endswith("/prepare"):
                waiting.set()
                release.wait(2)
            if url.endswith("/cancel/late"):
                cancelled.set()
            return Mock(text="late")

        with patch.dict(os.environ, VALERA_PROACT_H1="1", VALERA_H1_SIM="0"), \
                patch.object(voice.requests, "Session") as sessions:
            sessions.return_value.__enter__.return_value.post.side_effect = request
            player = threading.Thread(target=bot._stream_sentences, args=(["Текст."], "valera"),
                                      kwargs={"stop": stop}, daemon=True)
            player.start()
            try:
                self.assertTrue(waiting.wait(1))
                stop.set()
                player.join(0.5)
                self.assertFalse(player.is_alive())
            finally:
                release.set()
            self.assertTrue(cancelled.wait(1))
            bot._play_sentence.assert_not_called()

    def test_aplay_fallback_keeps_the_prepared_motion(self):
        from h1_gestures.sim_audio import PlaybackError
        with patch.dict(os.environ, VALERA_H1_SIM="1"), patch.object(voice.requests, "Session") as sessions, \
                patch("h1_gestures.sim_audio.play_clocked_pcm", side_effect=PlaybackError("plugin", False)), \
                patch.object(voice, "play_audio") as aplay:
            sim = sessions.return_value.__enter__.return_value
            sim.post.return_value.text = "gesture"
            def play(pcm, *, sample_rate, on_start, cancelled):
                on_start(20.)
                return True
            aplay.side_effect = play
            self.assertTrue(voice.play_reply_audio(bytes(100), "Здравствуйте!", True, lambda: False))
            self.assertEqual([c.args[0].split(":32569/")[1] for c in sim.post.call_args_list],
                             ["prepare", "sync/gesture", "finish/gesture"])

    def test_simulation_uses_output_clock_and_distinguishes_finish_from_cancel(self):
        pcm = bytes(9600)
        for completed in (True, False):
            with self.subTest(completed=completed), patch.dict(os.environ, VALERA_H1_SIM="1"), \
                    patch.object(voice.requests, "Session") as sessions, \
                    patch.object(voice, "resolve_output_device", return_value="default"), \
                    patch.object(voice, "play_audio") as replay, \
                    patch("h1_gestures.sim_audio.play_clocked_pcm") as play:
                sim = sessions.return_value.__enter__.return_value
                sim.post.return_value.text = "phrase"
                def clocked(data, rate, device, report, cancelled):
                    self.assertIs(data, pcm)
                    self.assertEqual(rate, voice.FISH_SAMPLE_RATE)
                    report(1234.125)
                    return completed
                play.side_effect = clocked
                self.assertTrue(voice.play_reply_audio(pcm, "Здравствуйте!", True, lambda: False))
                calls = sim.post.call_args_list
                self.assertEqual(calls[0].kwargs["headers"]["X-Sample-Rate"], str(voice.FISH_SAMPLE_RATE))
                self.assertEqual([c.args[0].split(":32569/")[1] for c in calls],
                                 ["prepare", "sync/phrase", ("finish" if completed else "cancel") + "/phrase"])
                self.assertEqual(calls[1].kwargs["headers"]["X-Audio-Origin"], "1234.125")
                replay.assert_not_called()

    def test_fish_chunks_reach_simulation_as_one_phrase(self):
        bot = object.__new__(voice.VoiceAssistant)
        bot._interrupt_tts = False
        phrase = "Здравствуйте!"
        with patch.dict(os.environ, VALERA_H1_SIM="1", VALERA_ROBOT_GESTURES="1"), \
                patch.object(voice, "handle_reply_gesture") as physical, \
                patch.object(voice, "play_reply_audio", return_value=True) as play:
            bot._play_sentence(phrase, iter([b"\x01", b"\x00"]), "valera", None, set())
        self.assertEqual(play.call_args.args[:3], (voice.leading_silence_bytes() + b"\x01\x00", phrase, True))
        physical.assert_not_called()

    def test_wave_on_valeras_own_greeting(self):
        self.assertEqual(gestures.choose_gesture("Здравствуйте!", first_phrase=True), "greeting")
        for phrase in ("Привет!", "Добрый день!", "Слово «Здравствуйте» пишется с буквы З."):
            self.assertIsNone(gestures.choose_gesture(phrase, first_phrase=True))
        self.assertIsNone(gestures.choose_gesture("Здравствуйте!", first_phrase=False))

    def test_attention_cues_are_addressed_to_the_listener(self):
        for phrase in ("В общем, обратите внимание.", "Тут есть важный момент.",
                       "Обратите внимание на сроки подачи документов.", "Главное — помнить о сроках.",
                       "Заметьте, оба решения возможны.", "Посмотрите, пожалуйста."):
            self.assertEqual(gestures.choose_gesture(phrase, first_phrase=False), "speech_emphasis", phrase)
        for phrase in ("Обратите внимание на полигон Луна.", "Посмотрите на этот стенд.",
                       "Мы изучаем внимание человека.", "Экскурсовод сказал: «Обратите внимание».",
                       "Не стоит подчёркивать это.", "В общем, экскурсия закончена."):
            self.assertIsNone(gestures.choose_gesture(phrase, first_phrase=True), phrase)

    def test_object_priority_and_sequence_during_speech(self):
        bot = object.__new__(voice.VoiceAssistant)
        bot._memory_chat_id = "guest"
        bot._interrupt_tts = False
        bot.memory = Mock()
        bot.memory.polygon_discussion.return_value = (["Город", "Луна"], ["Луна"])
        directions = {"Город": ("left", 30), "Луна": ("right", -40)}
        bot.memory.polygon_direction.side_effect = lambda chat, name: directions[name]
        with patch.dict(os.environ, VALERA_ROBOT_GESTURES="1"), \
                patch.object(gestures, "_start_overlay", return_value=True) as overlay, \
                patch.object(voice, "play_audio", return_value=True):
            def speak(phrase, sent):
                bot._play_sentence(phrase, b"pcm", "test", None, sent)
            sent = set()
            speak("Обратите внимание на полигон Луна.", sent)
            speak("Посмотрите на него.", sent)
            self.assertEqual([x.args[0] for x in overlay.call_args_list], ["point_polygon -40.0"])
            speak("Взгляните на этот стенд «Марс».", sent)
            speak("Обратите внимание на неизвестный стенд.", sent)
            self.assertEqual(overlay.call_count, 1)
            speak("Перед вами Луна и Город.", set())
            self.assertEqual(overlay.call_args.args[0], "point_sequence -40.0 30.0")
            speak("Здесь есть важный момент.", sent)
            speak("Важно помнить о сроках.", sent)
            speak("Здравствуйте!", sent)
            self.assertEqual([x.args[0] for x in overlay.call_args_list[-2:]], ["speech_emphasis", "greeting"])

    def test_handshake_is_an_offer(self):
        for phrase in ("Давайте пожмем руки!", "Пожмём руки?", "Пожму вам руку.",
                       "Давайте обменяемся рукопожатием.", "Можно пожать вам руку?"):
            with self.subTest(phrase=phrase):
                self.assertEqual(gestures.choose_gesture(phrase, first_phrase=False), "shake_hand")
        for phrase in ("Слово «рукопожатие» означает приветствие.", "Он сказал: «Пожмём руки?»",
                       "Мы не пожмём руки.", "Пожмём руки или просто помашем — решите позже."):
            self.assertIsNone(gestures.choose_gesture(phrase, first_phrase=True))

    def test_timed_to_second_sentence_and_not_repeated_on_fallback(self):
        for parallel in (True, False):
            bot = object.__new__(voice.VoiceAssistant)
            bot._tts_speaker = "test"
            bot._interrupt_tts = False
            bot._synthesize_pcm_bytes = lambda text, *args: text.encode()
            bot.runtime = Mock()
            bot.runtime.feature.side_effect = lambda name, **kwargs: name == "tts"
            bot._speak_whole_fallback = Mock()
            events = []

            def play(pcm, **kwargs):
                pcm = pcm.lstrip(b"\0")
                events.append(pcm.decode())
                return pcm.decode() != "Пожмём руки?"

            with self.subTest(parallel=parallel), patch.object(voice, "get_fish_speech_client") as fish, \
                    patch.object(voice, "play_audio", side_effect=play), \
                    patch.object(voice, "resolve_output_device", return_value="default"), \
                    patch.object(voice, "TTS_PARALLEL_SENTENCES", parallel), \
                    patch.dict(os.environ, VALERA_ROBOT_GESTURES="1"), \
                    patch.object(gestures, "start_gesture", side_effect=events.append):
                fish.return_value.synthesize.side_effect = lambda phrase, **kw: phrase.encode()
                bot._speak("Рад знакомству! Пожмём руки?")
                self.assertEqual(events[:3], ["Рад знакомству!", "shake_hand", "Пожмём руки?"])
                self.assertEqual(events.count("shake_hand"), 1)

    def test_command_on_each_side(self):
        with patch.object(gestures.subprocess, "run", return_value=Mock(returncode=0)) as run:
            for name in ("shake_hand", "wave_hand"):
                self.assertTrue(gestures.send_gesture(name))
                self.assertEqual(run.call_args.args[0][-1], f"python3 ~/valera/gesture_runner.py {name}")
            self.assertFalse(gestures.send_gesture("other"))
            self.assertEqual(run.call_count, 2)
            for name in ("shake_hand", "wave_hand"):
                self.assertEqual(gesture_runner.main([name]), 0)
                client = gesture_runner.Path.home() / "unitree_sdk2/build/bin/h1_loco_client"
                self.assertEqual(run.call_args, call([str(client), "--network_interface=eth0", "--" + name]))

    def test_point_handoff_and_repeated_playback(self):
        bot = object.__new__(voice.VoiceAssistant)
        bot._interrupt_tts = False
        sent = set()
        events = []
        targets = {"Луна": -30, "Город": 0}
        with patch.dict(os.environ, VALERA_ROBOT_GESTURES="1"), \
                patch.object(voice, "start_polygon_gesture", side_effect=lambda a, _: events.append(a) or True), \
                patch.object(voice, "play_audio", side_effect=lambda pcm, **kw: events.append(pcm) or True):
            for phrase in ("Конечно.", "Полигон «Луна» справа.", "Полигон «Луна» справа.", "Полигон «Город» прямо."):
                bot._play_sentence(phrase, b"pcm", "test", None, sent, polygon_show=targets)
        first = voice.leading_silence_bytes() + b"pcm"
        self.assertEqual(events, [first, -30, first, first, 0, first])

    def test_point_protocol_locally(self):
        # A local child plays the robot side of the handshake; no network or motors.
        commands = []
        script = 'import sys; print("READY", flush=True); sys.exit(0 if input() == "GO" else 1)'
        def fake_ssh(remote):
            commands.append(remote)
            return [sys.executable, "-c", script]
        with patch.object(gestures, "_ssh_command", side_effect=fake_ssh):
            for angle in (-30, 0):
                self.assertTrue(gestures.start_polygon_gesture(angle, lambda: False))
        deadline = time.monotonic() + 2
        while gestures.gesture_busy() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertFalse(gestures.gesture_busy())
        self.assertEqual(commands, [f"exec python3 ~/valera/gesture_runner.py point_polygon {v}" for v in ("-30.0", "0.0")])

    def test_point_errors_release_lock(self):
        with patch.object(gestures.subprocess, "Popen", side_effect=OSError("offline")) as ssh:
            for invalid in ("30; echo no", float("nan"), 181, True):
                self.assertFalse(gestures.start_polygon_gesture(invalid, lambda: False))
            self.assertFalse(gestures.start_polygon_gesture(30, lambda: True))
            ssh.assert_not_called()
            self.assertFalse(gestures.start_polygon_gesture(30, lambda: False))
            self.assertFalse(gestures.gesture_busy())
        with patch.object(gestures, "_ssh_command", return_value=[sys.executable, "-c", "pass"]):
            self.assertFalse(gestures.start_polygon_gesture(30, lambda: False))
            self.assertFalse(gestures.gesture_busy())

    def test_runner_forwards_signed_degrees_and_read_only_probe(self):
        executable = gesture_runner.Path(gesture_runner.__file__).resolve().parent / "h1_gestures/build/h1_point"
        # A real execv never returns.
        with patch.object(gesture_runner.os, "execv", side_effect=SystemExit) as execute:
            for args, forwarded in ((["point_polygon", "-50"], ["eth0", "-50.0"]),
                                    (["point_sequence", "20", "-30"], ["--points", "20.0,-30.0"]),
                                    (["greeting"], ["--clip", "greeting"]),
                                    (["speech_emphasis"], ["--clip", "speech_emphasis"]),
                                    (["probe_point"], ["--probe", "eth0"])):
                with self.assertRaises(SystemExit):
                    gesture_runner.main(args)
                execute.assert_called_with(executable, [str(executable), *forwarded])
