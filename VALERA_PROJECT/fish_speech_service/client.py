"""Client for the local Fish Speech S2 C++ server."""

from __future__ import annotations

import json
import os
import socket
import threading
from pathlib import Path
from typing import Iterator, Optional

import requests


BASE_URL = os.getenv("FISH_SPEECH_URL", "http://127.0.0.1:3030").rstrip("/")
VOICE_DIR = Path(os.path.expanduser(os.getenv(
    "FISH_SPEECH_VOICE_DIR", str(Path(__file__).resolve().parent / "voices"),
)))
SAMPLE_RATE = int(os.getenv("FISH_SPEECH_SAMPLE_RATE", "44100"))
TIMEOUT = (2.0, float(os.getenv("FISH_SPEECH_TIMEOUT", "180")))


class FishSpeechError(RuntimeError):
    pass


class FishSpeechClient:
    """One local S2 service, configured to clone the owner's reference voice."""

    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.trust_env = False
        self._lock = threading.Lock()

    def is_up(self) -> bool:
        """The native server starts listening only after its model is loaded."""
        try:
            from urllib.parse import urlparse
            parsed = urlparse(self.base_url)
            with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 3030), timeout=0.4):
                return True
        except (OSError, ValueError):
            return False

    @staticmethod
    def _text(text: str, emotion: Optional[dict]) -> str:
        text = (text or "").strip()
        if not text:
            raise FishSpeechError("Пустой текст для синтеза")
        tag = str((emotion or {}).get("fish_tag") or "").strip().strip("[]")
        return f"[{tag}] {text}" if tag else text

    @staticmethod
    def _params(text: str, *, streaming: bool) -> str:
        params = {
            "stream": True,
            "chunked": bool(streaming),
            "low_latency": bool(streaming),
            "stream_start_buffer_ms": 180,
            # Re-decoding the codec for every frame is prohibitively slow.
            # Buffered sentences decode once, at the end of generation.
            "stream_decode_stride_frames": 4 if streaming else 2048,
            "stream_holdback_frames": 8 if streaming else 0,
            "output_format": "pcm_s16le",
            "max_new_tokens": min(2048, max(256, len(text) * 4)),
            "verbose": False,
        }
        return json.dumps(params)

    def _request_args(self, text: str, emotion: Optional[dict], *, streaming: bool):
        clean_text = self._text(text, emotion)
        data = {
            "text": clean_text,
            "voice": "valera",
            "voice_dir": str(VOICE_DIR),
            "params": self._params(clean_text, streaming=streaming),
        }
        return data

    @staticmethod
    def _multipart(data: dict):
        # s2.cpp parses multipart/form-data fields only; requests' default
        # application/x-www-form-urlencoded body is rejected with HTTP 400.
        return {key: (None, value) for key, value in data.items()}

    def stream(self, text: str, emotion: Optional[dict] = None) -> Iterator[bytes]:
        """Yield mono PCM16 chunks while Fish Speech is synthesizing."""
        with self._lock:
            data = self._request_args(text, emotion, streaming=True)
            try:
                with self._session.post(
                    f"{self.base_url}/generate", files=self._multipart(data),
                    stream=True, timeout=TIMEOUT,
                ) as response:
                    if not response.ok:
                        detail = response.text[:500]
                        raise FishSpeechError(f"Fish Speech ответил HTTP {response.status_code}: {detail}")
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            yield chunk
            except requests.RequestException as exc:
                raise FishSpeechError(f"Ошибка соединения с Fish Speech: {exc}") from exc

    def synthesize(self, text: str, speaker: Optional[str] = None, sample_rate: int = SAMPLE_RATE,
                   speed: float = 1.0, emotion: Optional[dict] = None) -> Optional[bytes]:
        """Return a complete PCM16 response for callers that need a finite buffer."""
        del speaker, sample_rate, speed  # S2 uses the owner's reference and codec-native rate.
        with self._lock:
            data = self._request_args(text, emotion, streaming=False)
            try:
                response = self._session.post(
                    f"{self.base_url}/generate", files=self._multipart(data), timeout=TIMEOUT,
                )
                if not response.ok:
                    raise FishSpeechError(f"Fish Speech ответил HTTP {response.status_code}: {response.text[:500]}")
                if not response.content or len(response.content) % 2:
                    raise FishSpeechError("Fish Speech вернул слишком короткое аудио")
                return response.content
            except requests.RequestException as exc:
                raise FishSpeechError(f"Ошибка соединения с Fish Speech: {exc}") from exc
            finally:
                response.close() if "response" in locals() else None


_client: Optional[FishSpeechClient] = None


def get_fish_speech_client() -> FishSpeechClient:
    global _client
    if _client is None:
        _client = FishSpeechClient()
    return _client
