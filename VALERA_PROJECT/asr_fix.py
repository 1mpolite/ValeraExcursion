"""
Исправление типичных ошибок распознавания речи в доменных словах.

Два слоя:
1. ручной словарь ослышек (пополняется по логу вопросов: valera_memory.jsonl);
2. нечёткое сопоставление: слово, которого нет среди «известных» (база знаний + прошлые ответы),
   но которое очень похоже на доменный термин, заменяется этим термином.

Осторожность важнее охвата: нечёткая замена только для слов от 7 букв и с порогом сходства 0.84,
а обычные слова (встречавшиеся в базе или в ответах) никогда не трогаются.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from pathlib import Path
from functools import lru_cache
from typing import Dict, Optional, Set
from WebRAgent.kb_docx import KB_FILENAME, blocks, document_text

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

# Ручные замены: ослышка → правильно. Пополнять по логу.
MANUAL: Dict[str, str] = {
    # IT
    "гейхаб": "гитхаб", "гидхаб": "гитхаб", "гитхап": "гитхаб", "гидхап": "гитхаб", "гейтхаб": "гитхаб",
    "шидхап": "гитхаб", "хитхаб": "гитхаб", "гитхуб": "гитхаб",
    "алама": "оллама", "олама": "оллама", "оламу": "олламу", "аламу": "олламу",
    "докир": "докер", "дакер": "докер",
    # роботы
    "прошика": "прошивка", "прошики": "прошивки", "прошике": "прошивке", "прошикой": "прошивкой",
    "бобот": "робот", "бабот": "робот", "ребот": "робот", "ропот": "робот",
    "бобота": "робота", "бабота": "робота", "боботу": "роботу", "бабота": "робота", "боботы": "роботы",
    "робототехнеке": "робототехнике", "робатотехника": "робототехника",
    # вуз
    "стутсоюз": "студсоюз", "субсоюз": "студсоюз", "студсоюс": "студсоюз", "стуцсоюз": "студсоюз",
    "мирам": "МИРЭА", "мираж": "МИРЭА", "сумира": "МИРЭА", "мирея": "МИРЭА", "мирэя": "МИРЭА",
    "мираэ": "МИРЭА", "мерэа": "МИРЭА", "мирае": "МИРЭА",
    "магестратура": "магистратура", "магистротура": "магистратура", "бокалавриат": "бакалавриат",
    "аспирантюра": "аспирантура",
}

# Доменные термы для нечёткого сопоставления (в нижнем регистре, начальная форма или частая форма).
DOMAIN_TERMS = [
    "студсоюз", "профсоюз", "профком", "магистратура", "магистратуру", "бакалавриат", "аспирантура",
    "специалитет", "стипендия", "стипендию", "общежитие", "приёмная", "комиссия", "абитуриент",
    "ректор", "институт", "кафедра", "мегалаборатория", "лаборатория", "робототехника", "робототехнику",
    "манипулятор", "гуманоид", "антропоморфный", "мехатроника", "полигон", "хакатон", "стартап",
    "киберспорт", "кибербезопасность", "информационных", "технологий", "радиоэлектроника",
    "гитхаб", "докер", "оллама", "питон", "нейросеть", "программирование", "алгоритм",
    "экскурсия", "волонтёрский", "студенческий", "военный", "учебный", "колледж", "филиал",
]

_known: Optional[Set[str]] = None


def _known_words() -> Set[str]:
    """Слова, которые считаем «нормальными»: база знаний + ответы Валеры из памяти."""
    global _known
    if _known is not None:
        return _known
    words: Set[str] = set()
    unified = Path(PROJECT_DIR, "knowledge_base", KB_FILENAME)
    if unified.is_file():
        words.update(re.findall(r"[а-яё]{3,}", document_text(unified).lower()))
    else:
        for path in (unified.parent / "rtu_mirea_llm_kb/chunks").glob("*.md"):
            try:
                words.update(re.findall(r"[а-яё]{3,}", path.read_text(encoding="utf-8").lower()))
            except OSError:
                pass
    try:
        with open(os.path.join(PROJECT_DIR, "valera_memory.jsonl"), encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("{"):
                    try:
                        words.update(re.findall(r"[а-яё]{3,}", json.loads(line).get("a", "").lower()))
                    except ValueError:
                        pass
    except OSError:
        pass
    words.update(DOMAIN_TERMS)
    words.update(MANUAL.values())
    _known = words
    return words


@lru_cache(maxsize=1)
def _spoken_abbreviations():
    """Буквенные произношения сокращений из первой колонки глоссария МИРЭА."""
    glossary = Path(PROJECT_DIR, "knowledge_base/rtu_mirea_llm_kb/chunks/03_glossariy_sokrascheniy.md")
    unified = Path(PROJECT_DIR, "knowledge_base", KB_FILENAME)
    if unified.is_file():
        cells = [row[0] for kind, table in blocks(unified)
                 if kind == "table" and table[0][:2] == ["Сокращение", "Расшифровка"]
                 for row in table[1:] if row]
    else:
        try:
            cells = re.findall(r"^\| ([^|]+?) \|", glossary.read_text(encoding="utf-8"), re.M)
        except OSError:
            return {}
    letters = dict(zip("абвгдеёжзийклмнопрстуфхцчшщыэюя",
                       "а бэ вэ гэ дэ е ё жэ зэ и й ка эль эм эн о пэ эр эс тэ у эф ха цэ че ша ща ы э ю я".split()))
    aliases = {}
    for cell in cells:
        for term in cell.split(" / "):
            if not re.fullmatch(r"[А-ЯЁ]{3,6}", term) or len(set(term)) == 1:
                continue
            sounds = [letters[ch] for ch in term.lower() if ch in letters]
            if len(sounds) == len(term):
                aliases[" ".join(sounds)] = term
                aliases["-".join(sounds)] = term
                aliases["".join(sounds)] = term
    return aliases


@lru_cache(maxsize=1)
def _abbreviation_pattern():
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(_spoken_abbreviations(), key=len, reverse=True))) + r")(?!\w)", re.I)


_MANUAL_RE = re.compile(r"(?i)(?<![а-яёa-z])(" + "|".join(sorted(map(re.escape, MANUAL), key=len, reverse=True)) + r")(?![а-яёa-z])")
_WORD_RE = re.compile(r"[А-Яа-яЁё]{7,}")


def _match_case(src: str, dst: str) -> str:
    return dst[:1].upper() + dst[1:] if src[:1].isupper() and dst.islower() else dst


_UNIVERSITY_WORD = re.compile(
    r"\b(?:вуз|университет|институт|абитуриент|поступлени|поступить|студент|лаборатори|"
    r"кафедр|факультет|общежити|стипенди|бакалавриат|магистратур|обучени|учиться|мирэа)\w*\b", re.I)
_WORLDS = re.compile(r"\b(в|во)\s+мирах(?=\s*(?:$|[?.!,…]))", re.I)


def fix_asr(text: str, *, university_context: bool = False) -> str:
    """Применяет ручной словарь, затем осторожную нечёткую коррекцию доменных слов."""
    if not text:
        return text
    out = _MANUAL_RE.sub(lambda m: _match_case(m.group(1), MANUAL[m.group(1).lower()]), text)
    if "мирах" in out.casefold() and (
        _UNIVERSITY_WORD.search(out) or university_context and
        re.fullmatch(r"(?:а\s+)?в\s+мирах[?.!…]*", out.strip(), re.I)
    ) and not re.search(r"фантаст|вымышл|виртуальн|параллельн|вселенн|игр[ыеа]\b|литератур", out, re.I):
        out = _WORLDS.sub(lambda m: ("В" if m[1][0].isupper() else "в") + " МИРЭА", out)
    if re.search(r"\b(?:поступ\w*|проходн\w*|балл\w*)\b", out, re.I):
        out = re.sub(r"\b(?:в|на)\s+мехатроник[ауе]\s+и\s+робототехник[ауе]\b",
                     "на направление «Мехатроника и робототехника»", out, flags=re.I)
    # Сбивчивое «Р ты умер» исправляем только при признаках вопроса про вуз.
    if re.search(r"\b(?:вуз\w*|университет\w*|(?:про)?ректор\w*|институт\w*|абитуриент\w*)\b", out, re.I):
        out = re.sub(r"\b(?:артумер|р\s+ты\s+умер|арту\s+мирэа)\b", "РТУ МИРЭА", out, flags=re.I)
        # В реплике «лучший вуз в мире это Мира» название стоит только в конце.
        out = re.sub(r"\b(это|рту)\s+мира(?=[.!?…]*$)", r"\1 МИРЭА", out, flags=re.I)
    # «Между викендом, робототехникой и IT» — ослышка в сравнении областей.
    out = re.sub(r"(?i)(\bмежду\s+)викендом(?=[,\s]+(?:и\s+)?(?:робототехник|программир|фронтенд|IT\b|ИТ\b))",
                 r"\1бэкендом", out)
    out = re.sub(r"\b(?:goed|go|гоу)[ -]?(один|два|[12])\b",
                 lambda m: "Go1" if m[1].lower() in {"один", "1"} else "Go2", out, flags=re.I)
    aliases = _spoken_abbreviations()
    if aliases:
        out = _abbreviation_pattern().sub(lambda m: aliases[m[0].lower()], out)
    known = _known_words()

    def _fuzzy(m: "re.Match") -> str:
        w = m.group(0)
        low = w.lower()
        if low in known:
            return w
        best = difflib.get_close_matches(low, DOMAIN_TERMS, n=1, cutoff=0.84)
        return _match_case(w, best[0]) if best else w

    return _WORD_RE.sub(_fuzzy, out)
