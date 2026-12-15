"""Чтение единого справочника Валеры, включая строки таблиц в порядке документа."""
import re
from functools import lru_cache
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

KB_FILENAME = "rtu_mirea_kb_full.docx"
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _text(element):
    return " ".join("".join(node.text or "" for node in p.iter(W + "t"))
                    for p in element.iter(W + "p")).strip()


def blocks(path):
    with ZipFile(path) as archive:
        body = ET.fromstring(archive.read("word/document.xml")).find(W + "body")
    for node in body:
        if node.tag == W + "p":
            text = _text(node)
            if text:
                style = node.find(W + "pPr/" + W + "pStyle")
                yield "heading" if style is not None and style.get(W + "val", "").startswith(("Heading", "Title")) else "text", text
        elif node.tag == W + "tbl":
            rows = [[_text(cell) for cell in row.findall(W + "tc")] for row in node.findall(W + "tr")]
            if rows:
                yield "table", rows


def document_text(path):
    paragraphs = []
    heading = ""
    card = []
    for kind, value in blocks(path):
        # Основные поля карточки должны целиком попадать в один поисковый фрагмент.
        if card and kind == "text" and value.startswith(("Направление или специальность:", "Подразделение на дату приёма:",
                                                          "Исторические сведения исходной базы:", "Стоимость 2026/2027:")):
            card.append(value)
            continue
        if card:
            paragraphs.append(" ".join(card))
            card = []
        if kind == "heading":
            heading = value
            if re.match(r"^\d{2}\.\d{2}\.\d{2}\s", value):
                card = ["# " + value]
            else:
                paragraphs.append("# " + value)
        elif kind == "table":
            header, *rows = value
            for row in rows:
                fields = "; ".join(f"{header[i]}: {cell}" if i < len(header) and header[i] else cell
                                   for i, cell in enumerate(row) if cell)
                if fields:
                    paragraphs.append(f"{heading}. {fields}" if heading else fields)
            if not rows:
                paragraphs.append(" | ".join(header))
        else:
            paragraphs.append(value)
    if card:
        paragraphs.append(" ".join(card))
    return "\n\n".join(paragraphs)


# В контейнере справочник монтируется рядом с kb_docx.py, на ПК лежит на уровень выше.
_ROOT = Path(__file__).resolve().parent
HANDBOOK = (_ROOT if (_ROOT / "knowledge_base").is_dir() else _ROOT.parent) / "knowledge_base" / KB_FILENAME
_NOTE_TOPICS = (
    (re.compile(r"\b(?:проректор\w*|ректорат\w*)", re.I), "Сколько проректоров в РТУ МИРЭА?"),
    (re.compile(r"\b(?:рейтинг\w*|топов\w*|лучший\s+(?:вуз|университет)|раэкс|raex)\b", re.I),
     "Рейтинги: RAEX-100"),
    (re.compile(r"\b(?:валер[аыуе]|юнитри|unitree|h1|аш[- ]один|твой (?:создатель|прародитель)|"
                r"тебя (?:собрал|создал|разработал|запрограммировал)|запрограммировал тебя|"
                r"тво[яюеёй] (?:программ\w*|код|по)|чья программа на тебе)\b", re.I),
     "Кто создал Валеру."),
    (re.compile(r"\b(?:валер[аыуе]|жестикулир\w*|озвуч\w*|твой голос|proact|gemma|джемм\w*|фиш спич|"
                r"fish speech|программа на тебе)\b", re.I),
     "Программное обеспечение Валеры."),
)


@lru_cache(maxsize=1)
def _handbook_notes(path, mtime_ns):
    """Перечитываем короткие справки только при смене файла."""
    notes = {}
    for kind, value in blocks(path):
        if kind == "table":
            if value[0][:3] == ["Рейтинг", "Позиция", "Год"]:
                notes["Рейтинги: RAEX-100"] = "Рейтинги РТУ МИРЭА. " + " ".join(
                    f"{row[0]}, {row[2]} год, позиция {row[1]}."
                    for row in value[1:] if len(row) >= 3 and row[0].startswith(("RAEX-100", "Национальный рейтинг"))
                )
            continue
        for _, prefix in _NOTE_TOPICS:
            if value.startswith(prefix) and prefix not in notes:
                notes[prefix] = value.split("Основа таблицы", 1)[0].strip()
    return notes


def question_notes(question, path=HANDBOOK):
    """Сводные сведения, которые распадаются на строки при векторном поиске."""
    # Обращение по имени не делает вопрос о поступлении вопросом о роботе.
    question = re.sub(r"^валера[,\s]+", "", question.strip(), flags=re.I)
    topics = [prefix for pattern, prefix in _NOTE_TOPICS if pattern.search(question)]
    if not topics:
        return []
    notes = _handbook_notes(path, path.stat().st_mtime_ns)
    return [notes[key] for key in topics if key in notes]
