"""Чтение чисел в тексте ответа перед показом и озвучкой."""
import re
from datetime import date
from decimal import Decimal

from num2words import num2words

_MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
_AMOUNT = r"(?<!\d)(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?"
_GENITIVE_PREFIX = r"\b(?:от|до|около|порядка|свыше|более|менее)\s+"
_GENITIVE = {
    num2words(n, lang="ru"): num2words(n, lang="ru", case="genitive")
    for n in (*range(20), *range(20, 100, 10), *range(100, 1000, 100))
}
_GENITIVE.update({"одна": "одной", "две": "двух"})
_NUMBER_WORD = "(?:" + "|".join(_GENITIVE) + ")"
_WORD_AMOUNT = re.compile(
    rf"({_GENITIVE_PREFIX})({_NUMBER_WORD}(?:\s+{_NUMBER_WORD}){{0,2}})\s+"
    r"(процент(?:ов|а)?|рубл(?:ь|я|ей)|тысяч[аи]?|балл(?:а|ов)?)\b", re.I)


def _decline_words(match):
    """Исправляет уже написанное моделью «до двадцать пять процентов»."""
    words = match[2].casefold().split()
    single = words[-1] in {"один", "одна"}
    noun = match[3].casefold()
    if noun.startswith("тысяч"):
        words[-1] = {"один": "одна", "два": "две"}.get(words[-1], words[-1])
        unit = "тысячи" if single else "тысяч"
    elif noun.startswith("рубл"):
        unit = "рубля" if single else "рублей"
    elif noun.startswith("балл"):
        unit = "балла" if single else "баллов"
    else:
        unit = "процента" if single else "процентов"
    return match[1] + " ".join(_GENITIVE[w] for w in words) + " " + unit


def _ordinal(value, **forms):
    return num2words(int(value), lang="ru", to="ordinal", **forms)


def spoken_numbers(text):
    text = _WORD_AMOUNT.sub(_decline_words, text)
    if not re.search(r"\d", text):
        return text

    names = {"go1": "Го один", "go2": "Го два", "h1": "Аш-один", "g1": "Джи один", "3d": "три дэ", "5g": "пять джи", "v2": "вэ два"}
    text = re.sub(r"\b(?:go1|go2|h1|g1|3d|5g|v2)\b", lambda m: names[m[0].lower()], text, flags=re.I)

    def calendar(match):
        day, month, year = match.group("day", "month", "year")
        month_num = _MONTHS.index(month.lower()) + 1 if month.lower() in _MONTHS else int(month)
        try:
            date(int(year or 2000), month_num, int(day))
        except ValueError:
            return match.group()
        # «с первого мая», «на первое мая», «дата — первое мая».
        prefix = match.string[:match.start()]
        case = "genitive" if re.search(r"\b(?:с|со|от|до|после)\s+$", prefix, re.I) else "nominative"
        result = _ordinal(day, gender="neuter", case=case) + " " + _MONTHS[month_num-1]
        return result + (" " + _ordinal(year, case="genitive") + " года" if year else "")

    suffix = r"(?:\s+(?:года\b|г\.))?"
    text = re.sub(r"\b(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})\b", calendar, text)
    text = re.sub(r"\b(?P<day>\d{1,2})(?P<sep>[./-])(?P<month>\d{1,2})(?P=sep)(?P<year>\d{4})\b" + suffix, calendar, text)
    text = re.sub(r"\b(?P<day>\d{1,2})\s+(?P<month>" + "|".join(_MONTHS) +
                  r")\b(?:\s+(?P<year>\d{4})\b" + suffix + ")?", calendar, text, flags=re.I)
    text = re.sub(r"\b(в|с|до|от)\s+(\d{4})\s+г\.", lambda m: m[1] + " " + m[2] + " " +
                  {"в": "году", "с": "года", "до": "года", "от": "года"}[m[1].lower()], text, flags=re.I)
    cases = {"год": "nominative", "года": "genitive", "году": "prepositional", "годом": "instrumental"}
    text = re.sub(r"\b(\d{4})\s+(год(?:ом|а|у)?)\b",
                  lambda m: _ordinal(m[1], case=cases[m[2].lower()]) + " " + m[2], text, flags=re.I)

    def dotted(match):
        pieces = match["number"].split(".")
        spoken = []
        for part in pieces:
            if part.startswith("0") and len(part) > 1:
                spoken.append(" ".join(num2words(int(d), lang="ru") for d in part))
            else:
                spoken.append(num2words(int(part), lang="ru"))
        return (match.groupdict().get("prefix") or "") + " точка ".join(spoken)

    text = re.sub(r"(?P<prefix>\bверси[яиюей]+\s+)[vв]?(?P<number>\d+(?:\.\d+)+)", dotted, text, flags=re.I)
    text = re.sub(r"(?<!\d)(?P<number>\d+(?:\.\d+){2,})(?!\d)", dotted, text)

    def amount(match):
        value = Decimal("".join(match[0].split()).replace(",", "."))
        case = "genitive" if re.search(_GENITIVE_PREFIX + "$", match.string[:match.start()], re.I) else "nominative"
        return num2words(value, lang="ru", case=case)

    def price(match):
        value = Decimal("".join(match[1].split()).replace(",", "."))
        if re.search(_GENITIVE_PREFIX + "$", match.string[:match.start()], re.I):
            def genitive(n, gender, one, many):
                unit = one if n % 10 == 1 and n % 100 != 11 else many
                return num2words(n, lang="ru", case="genitive", gender=gender) + " " + unit

            rubles = int(value)
            cents = int((value - rubles) * 100)
            result = genitive(rubles, "masculine", "рубля", "рублей")
            if cents:
                result += " " + genitive(cents, "feminine", "копейки", "копеек")
            return result
        return num2words(value, lang="ru", to="currency", currency="RUB").removesuffix(", ноль копеек")

    text = re.sub("(" + _AMOUNT + r")\s*(?:₽|руб(?:лей|ля|ль|ли)\b|руб\b\.?)", price, text, flags=re.I)
    text = re.sub(r"(?<=\d)[–—-](?=\d)", " — ", text)
    text = re.sub(r"(?<!\w)[−-](?=\d)", "минус ", text)
    def percent(match):
        number = Decimal("".join(match[1].split()).replace(",", "."))
        if number % 1 == 0 and re.search(_GENITIVE_PREFIX + "$", match.string[:match.start()], re.I):
            ending = "процента" if _percent_unit(int(number)) == "процент" else "процентов"
            return num2words(int(number), lang="ru", case="genitive") + " " + ending
        ending = "процента" if number % 1 else _percent_unit(int(number))
        return num2words(number, lang="ru") + " " + ending

    text = re.sub("(" + _AMOUNT + r")\s*(?:%|процент(?:а|ов)?\b)", percent, text, flags=re.I)
    return re.sub(_AMOUNT, amount, text)


def _percent_unit(value):
    if 11 <= value % 100 <= 14:
        return "процентов"
    return {1: "процент", 2: "процента", 3: "процента", 4: "процента"}.get(value % 10, "процентов")


_ANGLE_WORDS = {num2words(n, lang="ru"): n for n in range(181)}


def parse_relative_angle(text: str) -> int | None:
    """Разбирает направление относительно Валеры: вправо — минус, влево — плюс."""
    text = " ".join(text.casefold().split()).strip(" .!")
    front = r"прямо(?: (?:перед тобой|от тебя))?"
    if re.fullmatch(front, text):
        return 0
    # «от тебя слева» и «справа от себя» задают направление от робота.
    direction = r"справа|вправо|слева|влево"
    text = re.sub(rf"\b(от (?:тебя|себя)) ({direction})\b", r"\2 \1", text)
    side = rf"(?P<side>(?:{direction})(?: от (?:тебя|себя))?|{front})"
    # ASR иногда пишет угол как температуру. Принимаем его только рядом со стороной.
    amount = r"(?:ровно )?(?:(?:на|под(?: углом)?) )?(?P<number>[0-9]{1,3}|[а-яё ]+?)\s*(?:°(?:\s*[cс])?|градус(?:а|ов)?)"

    for pattern in (rf"{side} {amount}", rf"{amount} {side}"):
        match = re.fullmatch(pattern, text)
        if match:
            number = match["number"].strip()
            degrees = int(number) if number.isdigit() else _ANGLE_WORDS.get(number)
            if degrees is None or degrees > 180:
                return None
            if match["side"].startswith("прямо"):
                return 0 if degrees == 0 else None
            return -degrees if match["side"].startswith(("справа", "вправо")) else degrees

    return None
