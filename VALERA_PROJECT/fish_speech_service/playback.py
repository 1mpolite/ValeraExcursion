"""Один непрерывный звук для двух независимых читателей — ALSA и ProAct."""
import threading
import time

from fish_speech_service.pcm_check import check_pcm


class SpeechBuffer:
    """Публикует готовые двухсекундные окна, оставляет конец для интонации."""

    def __init__(self, rate, publish, gain, cancelled):
        self.rate = rate
        self.publish = publish
        self.gain = gain
        self.cancelled = cancelled
        self.started = time.monotonic()
        self.condition = threading.Condition()
        self.windows = []
        self.sent = 0
        self.done = False
        self.failed = False
        self.disabled = False

    def progress(self, raw):
        """Вызывается синтезатором с растущим PCM16, до возврата всей фразы."""
        if self.cancelled():
            return False
        if self.disabled:
            return
        size = 4 * self.rate
        offset = self.sent
        # После старта звуку не нужно ждать целое окно ProAct.
        if offset:
            size = self.rate // 4 * 2
        # Последние 0,5 с ещё могут измениться при обработке интонации.
        if len(raw) < offset + size + self.rate:
            return
        if not offset:
            # Если GPU занят и звук не успевает, сохраняем буферизацию целой фразы.
            # Декодер удерживает восемь кадров (~0,37 с) до следующей порции.
            # HTTP может нарезать одну порцию на несколько частей, поэтому
            # повторяем оценку по мере накопления, пока ещё ничего не сыграно.
            if time.monotonic() - self.started > 1.15 * (len(raw) / (2 * self.rate) + 0.4):
                return
            try:
                check_pcm(raw[:size], self.rate)
            except ValueError:
                self.disabled = True
                return
        end = offset + size if not offset else (len(raw) - self.rate) // 2 * 2
        window = self.gain(bytes(raw[offset:end]))
        with self.condition:
            self.windows.append(window)
            self.sent = end
            self.condition.notify_all()
        if not offset:
            self.publish(self)

    def finish(self, pcm):
        """Передаёт обработанный хвост ровно один раз, включая случай ошибки."""
        with self.condition:
            if self.windows:
                tail = pcm[self.sent:] if pcm else b""
                if tail:
                    self.windows.append(tail)
                self.failed = not tail
            self.done = True
            self.condition.notify_all()

    def chunks(self, start=0):
        """У каждого потребителя своя позиция. Перебивание останавливает обоих."""
        index = start
        while not self.cancelled():
            with self.condition:
                if index == len(self.windows):
                    if self.done:
                        return
                    self.condition.wait(0.05)
                    continue
                chunk = self.windows[index]
                last = self.done and index + 1 == len(self.windows)
            yield chunk, last
            index += 1

    def motion_tail(self):
        """После первого окна мост принимает полные пары секунд и финальный остаток."""
        size = self.rate * 4
        pending = bytearray()
        for data, last in self.chunks(start=1):
            pending.extend(data)
            while len(pending) >= size:
                yield bytes(pending[:size]), last and len(pending) == size
                del pending[:size]
            if last and pending:
                yield bytes(pending), True
