"""Client for the local Fish Speech S2 C++ server."""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterator, Optional

import requests

from fish_speech_service.pcm_check import check_pcm


logger = logging.getLogger(__name__)
BASE_URL = os.getenv("FISH_SPEECH_URL", "http://127.0.0.1:3030").rstrip("/")
VOICE_DIR = Path(os.path.expanduser(os.getenv(
    "FISH_SPEECH_VOICE_DIR", str(Path(__file__).resolve().parent / "voices"),
)))
SAMPLE_RATE = int(os.getenv("FISH_SPEECH_SAMPLE_RATE", "44100"))
TIMEOUT = (2.0, float(os.getenv("FISH_SPEECH_TIMEOUT", "180")))
PCM_CACHE_ENTRIES = 64
PCM_CACHE_MAX_ENTRY_BYTES = 1024 * 1024
# s2.cpp принимает один запрос. При занятости ждём суммарно не больше 9 с.
BUSY_DELAYS = (0.2, 0.4, 0.8, 1.6, 2.0, 2.0, 2.0)


class FishSpeechError(RuntimeError):
    pass


class FishSpeechClient:
    """One local S2 service, configured to clone the owner's reference voice."""

    def __init__(self, base_url: str = BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._session = requests.Session()
        self._session.trust_env = False
        self._lock = threading.Lock()
        self._pcm_cache = OrderedDict()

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
    def _params(text: str, *, streaming: bool, low_memory: bool = False) -> str:
        # В s2.cpp окно декодера включает новые кадры, историю и отложенный
        # хвост. Ограничиваем все три, иначе история по умолчанию (144 кадра)
        # сама может исчерпать память GPU при одновременной работе с ProAct.
        stride, context = (32, 16) if low_memory else (64, 24)
        params = {
            "stream": True,
            "chunked": bool(streaming),
            "low_latency": bool(streaming),
            "stream_start_buffer_ms": 180,
            # Буферизованный HTTP-ответ остаётся единым даже для нескольких окон.
            # У длинных фраз больше запас звука и меньше вызовов декодера.
            "stream_decode_stride_frames": (43 if len(text) > 125 else 22) if streaming else stride,
            "codec_decode_context_frames": context,
            "stream_holdback_frames": 8,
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
                    received = 0
                    tail = b""
                    head = bytearray()
                    for chunk in response.iter_content(chunk_size=8192):
                        if not chunk:
                            continue
                        chunk = tail + chunk
                        tail = chunk[len(chunk) // 2 * 2:]
                        chunk = chunk[:len(chunk) // 2 * 2]
                        received += len(chunk)
                        if len(head) < SAMPLE_RATE * 2:
                            head.extend(chunk)
                        if chunk:
                            yield chunk
                    if tail:
                        raise FishSpeechError("Fish Speech оборвал PCM16 на середине сэмпла")
                    try:
                        if not received:
                            raise ValueError("Fish Speech вернул пустой поток")
                        check_pcm(head, SAMPLE_RATE)
                    except ValueError as exc:
                        raise FishSpeechError(str(exc)) from exc
            except requests.RequestException as exc:
                raise FishSpeechError(f"Ошибка соединения с Fish Speech: {exc}") from exc

    def _buffered_pcm(self, data: dict, on_pcm=None) -> bytes:
        # Повтор допустим только до начала воспроизведения. При потоковой
        # выдаче PCM повтор запроса мог бы продублировать уже произнесённые слова.
        waits = iter(BUSY_DELAYS)
        low_memory = False
        while True:
            with self._session.post(
                f"{self.base_url}/generate", files=self._multipart(data), timeout=TIMEOUT,
                stream=on_pcm is not None,
            ) as response:
                if response.ok:
                    if on_pcm is not None and not low_memory:
                        pcm = bytearray()
                        for chunk in response.iter_content(chunk_size=16384):
                            pcm.extend(chunk)
                            if on_pcm(pcm) is False:
                                # Запись уже перебили. Незавершённое аудио не кэшируем.
                                raise FishSpeechError("Синтез отменён")
                        return bytes(pcm)
                    return response.content
                status = response.status_code
                detail = response.text[:500]
            if status == 500 and "Codec decode failed" in detail and not low_memory:
                logger.warning("Сбой декодера Fish Speech. Повторяю фразу с меньшим окном.")
                low_memory = True
                data = {**data, "params": self._params(data["text"], streaming=False, low_memory=True)}
                continue
            if status == 503 and "Server busy processing another synthesis request" in detail:
                delay = next(waits, None)
                if delay is not None:
                    time.sleep(delay)
                    continue
            raise FishSpeechError(f"Fish Speech ответил HTTP {status}: {detail}")

    def synthesize(self, text: str, speaker: Optional[str] = None, sample_rate: int = SAMPLE_RATE,
                   speed: float = 1.0, emotion: Optional[dict] = None, *,
                   use_cache: bool = False, on_pcm=None) -> Optional[bytes]:
        """Return a complete PCM16 response for callers that need a finite buffer."""
        del speaker, sample_rate, speed  # S2 uses the owner's reference and codec-native rate.
        with self._lock:
            data = self._request_args(text, emotion, streaming=on_pcm is not None)
            cache_key = None
            if use_cache:
                # The request text already includes the Fish Speech emotion tag.
                profile = Path(data["voice_dir"]) / f'{data["voice"]}.s2voice'
                try:
                    info = profile.stat()
                except OSError:
                    pass
                else:
                    cache_key = (
                        self.base_url, str(profile.resolve()), info.st_ino,
                        info.st_mtime_ns, info.st_size, data["text"], SAMPLE_RATE,
                    )
                    if cache_key in self._pcm_cache:
                        self._pcm_cache.move_to_end(cache_key)
                        return self._pcm_cache[cache_key]
            try:
                pcm = self._buffered_pcm(data, on_pcm)
                try:
                    check_pcm(pcm, SAMPLE_RATE)
                except ValueError as exc:
                    raise FishSpeechError(str(exc)) from exc
                if cache_key is not None and len(pcm) <= PCM_CACHE_MAX_ENTRY_BYTES:
                    self._pcm_cache[cache_key] = pcm
                    if len(self._pcm_cache) > PCM_CACHE_ENTRIES:
                        self._pcm_cache.popitem(last=False)
                return pcm
            except requests.RequestException as exc:
                raise FishSpeechError(f"Ошибка соединения с Fish Speech: {exc}") from exc


_client: Optional[FishSpeechClient] = None


def get_fish_speech_client() -> FishSpeechClient:
    global _client
    if _client is None:
        _client = FishSpeechClient()
    return _client
