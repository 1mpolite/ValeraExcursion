"""Проверка конца фразы и предложенной темы по тексту после паузы VAD.

Ollama нужна только для составления или разбора свободного плана обсуждения.
"""
from __future__ import annotations

import json
import os
import re

import requests

# Модель по умолчанию при использовании PhraseGate отдельно от VoiceAssistant.
DEFAULT_MODEL = os.getenv("GATE_MODEL", "llama3.2:3b")

# Сколько ждём продолжения незаконченной фразы, прежде чем обработать как есть.
DEFAULT_WAIT_SEC = float(os.getenv("GATE_WAIT_SEC", "2.0"))

# Висячие на конце слова — явный признак обрыва (ASR часто теряет «?»).
# Быстрая предпроверка без вызова модели: дешевле и надёжнее на очевидных
# «…и», «…про», «…потому что».
_DANGLING_RE = re.compile(
    r"(?i)(?:^|\s)(?:и|или|но|а|да\s+и|который|которая|которое|которые|"
    r"потому\s+что|так\s+что|чтобы|если|когда|пока|на|в|во|с|со|по|про|о|об|"
    r"у|к|ко|без|для|из|от|до|над|под|за|между|через|ну|вот|э-э|эм|мм|типа|"
    r"как-то|так\s+сказать|это\s+самое|то\s+есть|и\s+такое)$"
)


# «А когда?» и «Ну, пока!» — законченные реплики даже без знака в конце.
_COMPLETE_SHORT_RE = re.compile(
    r"(?i)(?:(?:а|ну|и|тогда|ладно|давай)[,\s]+)*(?:когда|пока(?:-пока)?|и|а|ну)"
)
_OFFER_RE = re.compile(
    r"(?ix)^(?:"
    r"(?:(?:вы\s+)?хотите[,\s]+(?:я\s+)?)?"
    r"(?:расскажу|рассказать|узнать|услышать|поговорим|поговорить|обсудим|обсудить)"
    r"(?:\s+(?:вам|подробнее|больше|ещ[её])){0,3}\s+(?:(?:о|об|про)\s+)?"
    r"|(?:давайте\s+)?(?:перейд[её]м|переходим)\s+к\s+(?:осмотру\s+)?"
    r"|(?:а\s+)?(?:теперь|далее|дальше)\s+расскажу\s+(?:о|об|про)\s+"
    r")(?P<topic>.{2,100})$"
)


def _post_chat(ollama_url: str, model: str, prompt: str, max_tokens: int,
               timeout: float, *, response_format=None) -> str:
    """
    Один служебный запрос к локальной модели через ``/api/chat``.

    Тело собираем ``json.dumps(..., ensure_ascii=False)`` — кириллица уходит
    в UTF-8 без раздувания в ``\\uXXXX``. ``think: false`` безвреден для
    llama3.2 (у неё нет режима размышлений) и обязателен для Gemma/Qwen.
    """
    # Не меняем размещение основной модели ради разбора плана.
    options = {"num_predict": max_tokens, "temperature": 0.1}
    if model.startswith("llama3.2:"):
        options.update(num_gpu=0, num_ctx=1024)
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Ты выполняешь служебную проверку диалога. Соблюдай заданный формат ответа."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "think": False,
        "keep_alive": -1,  # держим в памяти между вызовами
        "options": options,
    }
    if response_format is not None:
        payload["format"] = response_format
    resp = requests.post(
        f"{ollama_url}/api/chat",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        timeout=timeout,
    )
    if resp.status_code != 200:
        return ""
    data = resp.json()
    return ((data.get("message") or {}).get("content") or "").strip()


class PhraseGate:
    def __init__(self, ollama_url: str = "http://localhost:11434",
                 model: str = DEFAULT_MODEL,
                 wait_sec: float = DEFAULT_WAIT_SEC,
                 timeout: float = 10.0,
                 enabled: bool = True):
        self.ollama_url = ollama_url
        self.model = model
        self.wait_sec = wait_sec
        self.timeout = timeout
        self.enabled = enabled

    def is_complete(self, text: str) -> dict:
        """После паузы VAD ждём только при явном обрыве фразы."""
        if not self.enabled:
            return {"complete": True, "reason": "гейт выключен"}
        tail = (text or "").strip().rstrip(" \t\n.,!?…:;—«»\"")
        if _DANGLING_RE.search(tail) and not _COMPLETE_SHORT_RE.fullmatch(tail):
            return {"complete": False, "reason": "незавершённый оборот"}
        return {"complete": True, "reason": "пауза после фразы"}

    def discussion_items(self, text: str, *, plan: bool = False) -> tuple[str, ...]:
        """Извлекает предложенный порядок произвольных тем из слов собеседников."""
        if not self.enabled or not text:
            return ()
        instruction = ("Если гость назвал пункты, сохрани его порядок и формулировки. Иначе "
                       "составь краткий план объяснения названной темы из двух-пяти пунктов. "
                       "Каждый пункт должен быть названием аспекта темы. Факты и цифры не добавляй."
                       if plan else "Выдели пункты одного предложенного перечисления по порядку. "
                       "Скопируй названия дословно из текста. Если списка нет, верни [].")
        prompt = instruction + "\nВерни только JSON-массив строк.\nТекст: " + text
        try:
            schema = {"type": "array", "items": {"type": "string"}, "maxItems": 15}
            items = json.loads(_post_chat(self.ollama_url, self.model, prompt, 180,
                                          self.timeout, response_format=schema))
        except (ValueError, requests.RequestException):
            return ()
        if not isinstance(items, list) or not 2 <= len(items) <= 15:
            return ()
        position = 0
        labels = []
        for label in items:
            if not isinstance(label, str) or not 1 < len(label.strip()) <= 90:
                return ()
            label = label.strip()
            start = text.casefold().find(label.casefold(), position)
            if start < 0 and not plan:
                return ()
            position = start + len(label)
            if label not in labels:
                labels.append(label)
        return tuple(labels) if len(labels) >= 2 else ()

    def detect_offered_topic(self, answer: str) -> str:
        """Для «давай» берём только явное предложение из последней фразы."""
        if not self.enabled or not answer:
            return ""
        clean = re.sub(r"\s*\[эмоция:[^\]]*\]", "", answer, flags=re.I).strip()
        last = re.split(r"(?<=[.!?…])\s+", clean)[-1].rstrip(" .!?…")
        match = _OFFER_RE.fullmatch(last)
        if not match:
            return ""
        topic = re.sub(r"\s+(?:подробнее|побольше)$", "", match["topic"].strip(), flags=re.I)
        if topic and (topic[0], topic[-1]) in (("«", "»"), ('"', '"')):
            topic = topic[1:-1].strip()
        if (not topic or _DANGLING_RE.search(topic) or re.search(r"\bили\b", topic, re.I)
                or re.fullmatch(r"(?i)(?:об\s+)?(?:этом|н[её]м|ней|них|подробнее|больше|вам)", topic)):
            return ""
        return topic
