"""Захват и распознавание на H1. В сетевом режиме сервер не загружает модели речи."""
from __future__ import annotations

import subprocess
from collections import deque
from pathlib import Path

RATE = 16000
FRAME = 512


def load_asr(device: str):
    from kairos_asr import KairosASR
    from kairos_asr.utils.vad_utils import SileroVAD as KairosVAD
    from silero_vad import (VADIterator, collect_chunks, get_speech_timestamps,
                            load_silero_vad, read_audio, save_audio)

    def local_vad():
        # Kairos по умолчанию обращается к torch.hub даже при наличии кэша.
        return load_silero_vad().eval(), (get_speech_timestamps, save_audio, read_audio,
                                          VADIterator, collect_chunks)

    KairosVAD.get_silero_model = staticmethod(local_vad)
    models = Path(__file__).resolve().with_name("models")
    return KairosASR(device=device, model_path=str(models) if models.is_dir() else None)


class H1MicFilter:
    """Подавляет гул, измеренный на Fifine, и стационарный фон помещения."""

    def __init__(self):
        import numpy as np
        from scipy import signal

        # У этого H1 основные пики фона приходятся на 172, 344 и 364 Гц.
        self.sos = np.vstack([
            signal.butter(3, 105, "highpass", fs=RATE, output="sos"),
            signal.butter(4, (153, 192), "bandstop", fs=RATE, output="sos"),
            signal.butter(4, (317, 388), "bandstop", fs=RATE, output="sos"),
        ])
        self.window = np.hanning(2 * FRAME + 1)[:-1]
        self.history = deque(maxlen=90)
        self.floor = None
        self.reset()

    def reset(self):
        """На границе реплик сохраняем оценку фона, но не остатки звука."""
        import numpy as np

        self.state = np.zeros((len(self.sos), 2))
        self.previous = np.zeros(FRAME)
        self.tail = np.zeros(FRAME)

    def __call__(self, data):
        import numpy as np
        from scipy.signal import sosfilt

        current, self.state = sosfilt(self.sos, data, zi=self.state)
        # Половинное перекрытие окон убирает щелчки между блоками по 32 мс.
        spectrum = np.fft.rfft(self.window * np.concatenate((self.previous, current)))
        self.previous = current
        mag = np.abs(spectrum)
        if self.floor is not None:
            spectrum *= np.maximum(0.05, 1 - 1.8 * self.floor / (mag + 1e-7))
        block = np.fft.irfft(spectrum)
        result = block[:FRAME] + self.tail
        self.tail = block[FRAME:]
        self.magnitude = mag
        return result.astype(np.float32)

    def learn_background(self):
        """Обновляем профиль только во время пауз, чтобы не вычитать голос."""
        import numpy as np

        self.history.append(self.magnitude)
        if len(self.history) >= 9:
            self.floor = np.quantile(self.history, 0.25, axis=0)


def read_phrase(stream, is_speech, *, pause=0.75, max_seconds=25, min_voiced=1):
    """Моно PCM16. Сохраняем начало фразы и паузы между словами."""
    lead = deque(maxlen=10)
    frames = []
    silent = 0
    voiced_run = 0
    while True:
        frame = stream.read(FRAME * 2)
        if len(frame) != FRAME * 2:
            raise RuntimeError("Микрофон прервал запись. Проверьте устройство arecord.")
        voiced = is_speech(frame)
        if not frames:
            voiced_run = voiced_run + 1 if voiced else 0
            if voiced_run < min_voiced:
                lead.append(frame)
                continue
            frames.extend(lead)
        frames.append(frame)
        silent = 0 if voiced else silent + 1
        if silent * FRAME >= pause * RATE or len(frames) * FRAME >= max_seconds * RATE:
            return b"".join(frames)


def listen(device: str, threshold: float, pause: float, *, levels=False, reduce_hum=False):
    """Следующий захват начинается только после ответа сервера. Эхо в очередь не попадает."""
    import numpy as np
    import torch
    from silero_vad import load_silero_vad

    asr = load_asr("cpu")
    vad = load_silero_vad(onnx=True)
    mic_filter = H1MicFilter() if reduce_hum else None

    def samples(data):
        return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0

    def is_speech(frame):
        data = samples(frame)
        if mic_filter is not None:
            data = mic_filter(data)
            processed.append(data)
        probability = vad(torch.from_numpy(data).unsqueeze(0), RATE).item()
        if mic_filter is not None and probability < 0.1:
            mic_filter.learn_background()
        if levels:
            window.append((np.mean(data ** 2), np.max(np.abs(data)), probability))
            if len(window) * FRAME >= 2 * RATE:
                energy, peak, scores = zip(*window)
                rms_db = 10 * np.log10(max(1e-10, np.mean(energy)))
                print(f"Микрофон {rms_db:.1f} dBFS, пик {max(peak):.3f}, "
                      f"Silero {max(scores):.3f} / {threshold:.2f}", flush=True)
                window.clear()
        return probability > threshold

    command = ["arecord", "-q", "-D", device, "-t", "raw", "-f", "S16_LE",
               "-c", "1", "-r", str(RATE)]
    while True:
        vad.reset_states()
        if mic_filter is not None:
            mic_filter.reset()
        # Совпадает с пределом read_phrase. До начала речи память не растёт.
        processed = deque(maxlen=(25 * RATE + FRAME - 1) // FRAME)
        window = []
        print("Слушаю…", flush=True)
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as mic:
            try:
                pcm = read_phrase(mic.stdout, is_speech, pause=pause, min_voiced=3)
            except RuntimeError as exc:
                reason = mic.stderr.read(1024).decode(errors="replace").strip()
                raise RuntimeError(f"{exc} {reason}") from exc
            finally:
                mic.terminate()
        if levels:
            print(f"Речь {len(pcm) / (2 * RATE):.2f} с, распознаю…", flush=True)
        audio = samples(pcm) if mic_filter is None else np.concatenate(processed)[-len(pcm) // 2:]
        # Реплика уже выделена Silero. Повторный VAD Kairos отбрасывал
        # тихие и короткие фразы из-за более высокого порога.
        result = asr.transcribe_chunk(audio_array=audio, sample_rate=RATE, use_vad=False)
        if result.full_text.strip():
            yield result.full_text.strip()
        elif levels:
            print("Kairos вернул пустой текст.", flush=True)
