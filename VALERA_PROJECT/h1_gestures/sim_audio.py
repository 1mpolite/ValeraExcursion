"""Звук симуляции H1. Время первого сэмпла измеряется на выбранном выходе ALSA."""

import errno
import os
import sysconfig
import time
from functools import lru_cache
from pathlib import Path

PCM_PLAYBACK = 0
RW_INTERLEAVED = 3
PREPARED = 2
RUNNING = 3


def configure_alsa_plugins():
    # У Conda есть libasound, но плагин выбранного системного выхода PipeWire
    # установлен дистрибутивом. Сохраняем явно заданный каталог пользователя.
    multiarch = sysconfig.get_config_var("MULTIARCH") or ""
    for folder in (Path("/usr/lib") / multiarch / "alsa-lib", Path("/usr/lib64/alsa-lib")):
        if (folder / "libasound_module_pcm_pipewire.so").is_file():
            os.environ.setdefault("ALSA_PLUGIN_DIR", str(folder))
            break


@lru_cache(maxsize=1)
def _alsa():
    from cffi import FFI
    configure_alsa_plugins()
    ffi = FFI()
    ffi.cdef("""
        typedef struct _snd_pcm snd_pcm_t;
        int snd_pcm_open(snd_pcm_t **, const char *, int, int);
        int snd_pcm_set_params(snd_pcm_t *, int, int, unsigned, unsigned, int, unsigned);
        int snd_pcm_format_value(const char *);
        long snd_pcm_writei(snd_pcm_t *, const void *, unsigned long);
        int snd_pcm_delay(snd_pcm_t *, long *);
        int snd_pcm_state(snd_pcm_t *);
        int snd_pcm_start(snd_pcm_t *);
        int snd_pcm_recover(snd_pcm_t *, int, int);
        int snd_pcm_drop(snd_pcm_t *);
        int snd_pcm_drain(snd_pcm_t *);
        int snd_pcm_close(snd_pcm_t *);
        const char *snd_strerror(int);
    """)
    return ffi, ffi.dlopen("libasound.so.2")


class PlaybackError(RuntimeError):
    def __init__(self, message, started):
        super().__init__(message)
        self.started = started


def play_clocked_pcm(pcm, rate, device, report_clock, cancelled):
    """Передаёт начало дорожки по CLOCK_MONOTONIC. False означает перебивание."""
    ffi, alsa = _alsa()
    output = ffi.new("snd_pcm_t **")
    written = 0

    def check(code):
        if code < 0:
            raise PlaybackError(ffi.string(alsa.snd_strerror(code)).decode(), written > 0)

    check(alsa.snd_pcm_open(output, device.encode(), PCM_PLAYBACK, 0))
    handle = output[0]
    try:
        # S16_LE, RW_INTERLEAVED, моно. Малый буфер ограничивает время отмены.
        check(alsa.snd_pcm_set_params(handle, alsa.snd_pcm_format_value(b"S16_LE"),
                                      RW_INTERLEAVED, 1, rate, 1, 80000))
        # Один дескриптор и счётчик сэмплов на всю фразу, включая её продолжение.
        blocks = iter((pcm,)) if isinstance(pcm, (bytes, bytearray)) else iter(pcm)
        delay = ffi.new("long *")
        offset = total = 0
        next_report = 0.
        recoveries = 0
        while True:
            if cancelled():
                return False
            if written == total:
                block = next(blocks, None)
                if block is None:
                    break
                if not block or len(block) % 2:
                    raise PlaybackError("Неверный размер блока PCM16", written > 0)
                buf = ffi.from_buffer("const char[]", block)
                offset = written
                total += len(block) // 2
            count = min(total - written, rate // 50)
            n = alsa.snd_pcm_writei(handle, buf + 2 * (written - offset), count)
            if n == -errno.EINTR:
                continue
            if n < 0:
                check(alsa.snd_pcm_recover(handle, n, 1))
                recoveries += 1
                if recoveries > 3:
                    check(n)
                next_report = 0.
                continue
            if n == 0:
                raise PlaybackError("ALSA не приняла сэмплы", written > 0)
            written += n
            recoveries = 0
            # В том числе запускаем фразы короче порога автозапуска ALSA.
            if alsa.snd_pcm_state(handle) == PREPARED and (written >= rate // 25 or written == total):
                check(alsa.snd_pcm_start(handle))
            if alsa.snd_pcm_state(handle) == RUNNING and time.monotonic() >= next_report:
                if alsa.snd_pcm_delay(handle, delay) == 0:
                    measured = time.monotonic()
                    report_clock(measured - (written - delay[0]) / rate)
                    next_report = measured + 0.1
                elif not next_report:
                    # Отдельные плагины ALSA не сообщают задержку. Отсчёт
                    # тогда начинается при подтверждённом запуске устройства.
                    measured = time.monotonic()
                    report_clock(measured - (written - min(written, rate // 25)) / rate)
                    next_report = measured + 0.1
        if cancelled():
            return False
        check(alsa.snd_pcm_drain(handle))
        return not cancelled()
    finally:
        alsa.snd_pcm_drop(handle)
        alsa.snd_pcm_close(handle)
