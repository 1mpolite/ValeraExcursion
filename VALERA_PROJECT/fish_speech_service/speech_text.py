"""Подготовка текста, который непосредственно произносит голосовой движок."""
import re
import unicodedata

# Названия из глоссария базы МИРЭА. По полному названию поиск различает институты.
INSTITUTES = {
    "ИИТ": "Институт информационных технологий",
    "ИИИ": "Институт искусственного интеллекта",
    "ИКБ": "Институт кибербезопасности и цифровых технологий",
    "ИРИП": "Институт радиоэлектроники и индустриального программирования",
    "ИТУ": "Институт технологий управления",
    "ИТХТ": "Институт тонких химических технологий",
}
# Названия букв нужны до удаления дефисов и скобок. Обычные слова
# в основном тексте и написание ответа на экране сохраняются.
_INITIALS = {"ИИТ": "и и тэ", "ИИИ": "и и и", "ИКБ": "и ка бэ", "ИРИП": "и эр и пэ",
             "ИТУ": "и тэ у", "ИТХТ": "и тэ ха тэ", "СВЧ": "эс вэ чэ"}
_INITIALS_RE = re.compile(r"\b(?:" + "|".join(_INITIALS) + r")\b")

_NAME = r"(?:" + "|".join(INSTITUTES) + r")"
_INSTITUTE_LIST = re.compile(
    r"\b(?:(?P<prep>(?i:в|об|о|из|от|для|с|к))\s+)?(?P<items>" + _NAME
    + r"(?:(?:\s*,\s*(?:и\s+)?|\s+(?:и|или)\s+)" + _NAME + r")+)(?!\w)"
)
_INSTITUTE_TOKEN = re.compile(r"\b" + _NAME + r"\b")


def _read_institute_list(match: re.Match) -> str:
    prep = match["prep"] or ""
    noun = {"в": "институте", "об": "институте", "о": "институте", "из": "института",
            "от": "института", "для": "института", "с": "институтом", "к": "институту"}.get(prep.lower(), "институт")
    names = _INSTITUTE_TOKEN.sub(lambda m: INSTITUTES[m[0]].replace("Институт", noun, 1), match["items"])
    return (prep + " " if prep else "") + names


_INTRODUCTORY = re.compile(
    r"да|нет|здравствуйте|конечно|пожалуйста|хотите|знаете|смотрите|"
    r"подскажите|скажите|уточните|возможно|к сожалению|вероятно", re.I,
)
_PREFACE = re.compile(
    r"(?:(?:кстати|например|в частности|кроме того|помимо этого|вообще|напротив|"
    r"таким образом|по сути|как правило)|(?:по мнению|по словам|по данным|помимо|"
    r"кроме|в отличие от|вместо|благодаря|несмотря на)\s+.+)", re.I,
)
_CLAUSE_START = re.compile(
    r"(?:я|мы|вы|что|кто|почему|зачем|чтобы|где|когда|если|котор\w*|потому|но|"
    r"поскольку|(?:о\s+)?как\w*|а|и|или)\b", re.I,
)


def list_phrases(text: str) -> list[str]:
    """Выделяет перечисление до удаления запятых и сохраняет союз последнего пункта."""
    text = _INSTITUTE_LIST.sub(_read_institute_list, text)
    # Запятая внутри названия и десятичная запятая принадлежат самому пункту.
    pieces = re.split(r'(«[^»]*»|"[^"]*")', text)
    parts = [""]
    for index, piece in enumerate(pieces):
        groups = [piece] if index % 2 else re.split(r",\s+(?!\d)", piece)
        parts[-1] += groups[0]
        parts.extend(groups[1:])
    # «Кстати, по мнению работодателей, ...» — два вводных оборота.
    # После них по-прежнему может идти настоящее перечисление.
    first = 0
    while first < len(parts) - 1 and _PREFACE.fullmatch(parts[first]):
        first += 1
    if first:
        parts[:first + 1] = [", ".join(parts[:first + 1])]
    if len(parts) < 2:
        return [text]
    # Не режем обращение, вводное слово или зависимое предложение на куски.
    if any(_INTRODUCTORY.fullmatch(p) for p in parts) or any(_CLAUSE_START.match(p) for p in parts[1:]):
        return [text]
    if (re.match(r"(?:я|мы|вы|у меня|у нас)\b", parts[0], re.I)
            and not re.search(r"\b(?:изучаем|предлагаем|покажем|есть|доступны)\b", parts[0], re.I)):
        return [text]
    last = parts[-1]
    ending = [last]
    for match in re.finditer(r'«[^»]*»|"[^"]*"|\s+(?=(?:и|или)\s+)', last, re.I):
        if match[0].isspace():
            ending = [last[:match.start()], last[match.end():]]
            break
    if len(parts) == 2 and len(ending) == 1 and not re.match(r"(?:затем|далее|после этого)\b", parts[1], re.I):
        return [text]
    return parts[:-1] + ending


def first_speech_parts(text: str) -> list[str]:
    """Две сопоставимые по длине части для раннего старта длинного предложения."""
    words = text.split()
    if len(words) < 10 or len(list_phrases(text)) > 1:
        return [text]
    # Синтез второй части должен укладываться во время звучания первой.
    # Не разрываем заголовки в кавычках, числа и отдельные пункты списка.
    for match in re.finditer(r'«[^»]*»|"[^"]*"|“[^”]*”|\([^)]*\)|[,;:]\s+', text):
        if match[0][0] not in ",;:":
            continue
        left, right = text[:match.end()].rstrip(), text[match.end():]
        n = len(left.split())
        if (_PREFACE.fullmatch(left[:-1]) or re.search(r"\d\s*[,;:]\s*\d", text[match.start()-1:match.end()+1])
                or left.count("«") != left.count("»") or left.count('"') % 2):
            continue
        if len(words) // 2 <= n <= len(words) * 0.65 and len(right.split()) >= 4:
            return [left, right]
    return [text]


def words_only(text: str) -> str:
    """Оставляет слова и ударения. Разделитель между словами заменяет пробелом."""
    text = unicodedata.normalize("NFC", text)
    text = _INSTITUTE_LIST.sub(_read_institute_list, text)
    text = _INITIALS_RE.sub(lambda m: _INITIALS[m[0]], text)
    for pattern, spoken in (
        (r"unitree|юньитри|юнит[- ]три", "Юнитри"), (r"kuka", "Кука"),
        (r"youbot", "ю бот"), (r"g1", "джи один"), (r"h1", "аш один"),
        (r"go1", "го один"), (r"go2", "го два"),
    ):
        text = re.sub(r"\b(?:" + pattern + r")\b", spoken, text, flags=re.I)
    # Разделяем название ABB GoFa для более ясного произношения.
    text = re.sub(r"\b(?:abb|а[- ]?б[- ]?б)\s+(?:gofa|го[- ]?фа)\b", "АББ серии Гофа", text, flags=re.I)
    text = re.sub(r"\b(?:abb|а[- ]?б[- ]?б)\b", "а бэ бэ", text, flags=re.I)
    text = re.sub(r"\b(?:iiwa|и[- ]и[- ]вэ[- ]а)\b", "ива", text, flags=re.I)
    text = re.sub(r"\b(?:gofa|го[- ]фа)\b", "гофа", text, flags=re.I)
    clean = "".join(ch if ch.isalnum() or unicodedata.category(ch).startswith("M") else " " for ch in text)
    return " ".join(word for word in clean.split() if any(ch.isalnum() for ch in word))
