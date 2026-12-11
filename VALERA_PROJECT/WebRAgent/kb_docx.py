"""Чтение единого справочника Валеры, включая строки таблиц в порядке документа."""
import re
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
