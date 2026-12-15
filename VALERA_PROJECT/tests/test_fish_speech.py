import array
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fish_speech_service.client import FishSpeechClient, FishSpeechError, SAMPLE_RATE
from fish_speech_service.pcm_check import check_pcm


def tone_pcm():
    samples = array.array("h", (int(1200 * math.sin(i / 17)) for i in range(SAMPLE_RATE // 3)))
    if __import__("sys").byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


class Resp:
    ok = True
    content = b""
    def __init__(self, chunks=(), status=200, text=""):
        self.chunks = chunks
        self.content = b"".join(chunks)
        self.status_code = status
        self.ok = status == 200
        self.text = text
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def close(self):
        pass
    def iter_content(self, chunk_size):
        yield from self.chunks


class TestFish(unittest.TestCase):
    def test_long_sentence_limits_decode_memory_without_truncating_speech(self):
        client = FishSpeechClient()
        text = "У нас в университете много разных направлений. " * 8
        sound = tone_pcm()
        with patch.object(client._session, "post", return_value=Resp([sound])) as post:
            self.assertEqual(client.synthesize(text), sound)
        post.assert_called_once()
        fields = post.call_args.kwargs["files"]
        self.assertEqual(fields["text"][1], text.strip())
        params = json.loads(fields["params"][1])
        self.assertFalse(params["chunked"])
        self.assertGreater(params["max_new_tokens"], 212)
        self.assertEqual(params["stream_decode_stride_frames"] + params["codec_decode_context_frames"]
                         + params["stream_holdback_frames"], 96)

    def test_decode_error_retries_once_with_smaller_window_and_caches_success(self):
        client = FishSpeechClient()
        sound = tone_pcm()
        responses = [Resp(status=500, text="Codec decode failed"), Resp([sound])]
        with tempfile.TemporaryDirectory() as folder, \
                patch("fish_speech_service.client.VOICE_DIR", Path(folder)), \
                patch.object(client._session, "post", side_effect=responses) as post:
            (Path(folder) / "valera.s2voice").touch()
            for _ in range(2):
                self.assertEqual(client.synthesize("Вопросы?", emotion={"fish_tag": "friendly"},
                                                   use_cache=True), sound)
        self.assertEqual(post.call_count, 2)
        first, retry = [c.kwargs["files"] for c in post.call_args_list]
        self.assertEqual(first["text"][1], "[friendly] Вопросы?")
        for key in ("text", "voice", "voice_dir"):
            self.assertEqual(first[key], retry[key])
        p, q = (json.loads(f["params"][1]) for f in (first, retry))
        self.assertLess(q["stream_decode_stride_frames"], p["stream_decode_stride_frames"])
        self.assertLess(q["codec_decode_context_frames"], p["codec_decode_context_frames"])

    def test_persistent_or_unrelated_failure_has_a_finite_request_count(self):
        client = FishSpeechClient()
        for status, error, attempts in ((500, "Codec decode failed", 2), (500, "Other failure", 1),
                                        (503, "Unknown service", 1), (400, "Bad request", 1)):
            with self.subTest(error=error), \
                    patch.object(client._session, "post", return_value=Resp(status=status, text=error)) as post:
                with self.assertRaisesRegex(FishSpeechError, error):
                    client.synthesize("Расскажите о поступлении.")
                self.assertEqual(post.call_count, attempts)

    @patch("fish_speech_service.client.time.sleep")
    def test_busy_server_waits_only_for_a_bounded_time(self, sleep):
        busy = Resp(status=503, text="Server busy processing another synthesis request.")
        client = FishSpeechClient()
        sound = tone_pcm()
        with patch.object(client._session, "post", side_effect=[busy, Resp([sound])]) as post:
            self.assertEqual(client.synthesize("Валера"), sound)
            self.assertEqual(post.call_count, 2)
            sleep.assert_called_once()
        sleep.reset_mock()
        with patch.object(client._session, "post", return_value=busy):
            with self.assertRaisesRegex(FishSpeechError, "503"):
                client.synthesize("Валера")
        self.assertLessEqual(sum(c.args[0] for c in sleep.call_args_list), 9.0)

    def test_tone(self):
        self.assertGreater(check_pcm(tone_pcm())["rms"], 100)
    def test_empty_short_silent_and_odd(self):
        for pcm in (b"", b"\0"*44100, b"x"*9999, b"\x00\x01"):
            with self.subTest(pcm_size=len(pcm)), self.assertRaises(ValueError):
                check_pcm(pcm)
    def test_http_success_without_speech_is_error(self):
        client = FishSpeechClient()
        for data in (b"", b"\0"*44100):
            with patch.object(client._session, "post", return_value=Resp([data])):
                with self.assertRaises(FishSpeechError):
                    client.synthesize("Здравствуйте.")
                with self.assertRaises(FishSpeechError):
                    b"".join(client.stream("Здравствуйте."))
    def test_stream_keeps_sample_boundary(self):
        client = FishSpeechClient()
        sound = tone_pcm()
        with patch.object(client._session, "post", return_value=Resp([sound[:271], sound[271:1000], sound[1000:]])):
            chunks = list(client.stream("Здравствуйте."))
        self.assertEqual(b"".join(chunks), sound)
        self.assertTrue(all(len(x) % 2 == 0 for x in chunks))
