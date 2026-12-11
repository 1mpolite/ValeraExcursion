import math
import os
import re
import select
import subprocess
import threading
import time

H1_GESTURE_RUNNER = "~/valera/gesture_runner.py"

GREETING_REPLY = "Здравствуйте!"
GREETING_RE = re.compile(r"^\s*здравствуйте\s*(?:[.!?,…]|$)", re.IGNORECASE)
HANDSHAKE_RE = re.compile(
    r"(?:(?:дава(?:й|йте)\s+)?(?:пожм[её]м\s+руки|обменяемся\s+рукопожатием|"
    r"(?:я\s+)?пожму\s+(?:вам|тебе)\s+руку)|можно\s+пожать\s+(?:вам|тебе)\s+руку)"
    r"[.!?…]*", re.IGNORECASE,
)
_HAND_REQUEST_RE = re.compile(
    r"(?:дава(?:й|йте)\s+)?(?:пожм[её]м\s+(?:руки|друг\s+другу\s+руки)|руки\s+пожм[её]м|"
    r"(?:пожми(?:те)?|дай(?:те)?|протяни(?:те)?|мож(?:ешь|ете)\s+(?:пожать|дать|протянуть))"
    r"\s+(?:мне\s+)?(?:руку|лапу))", re.I,
)
_WAVE_REQUEST_RE = re.compile(
    r"(?:помаши(?:те)?|мож(?:ешь|ете)\s+помахать)(?:\s+(?:мне|нам|ей|ему|им))?(?:\s+рукой)?", re.I,
)
WAVE_REPLY = "Машу Вам рукой!"

# Разбираем начало собственной фразы Валеры. Цитата и пересказ команды
# внутри предложения сами по себе не обращены к собеседнику.
_LEAD = r"^\s*(?:(?:а теперь|теперь|в общем|пожалуйста|коллеги|итак)[,\s]+)*"
_ATTENTION = r"(?:обратите внимание|(?:прошу|хочу) обратить (?:ваше )?внимание|давайте обратим внимание)"
_LOOK = rf"(?:{_ATTENTION}|посмотрите|взгляните|взглянем|давайте\s+(?:посмотрим|взглянем))"
_POINT_CUE = re.compile(_LEAD + rf"(?:{_LOOK}|вот|перед вами|справа|слева|покажу|я покажу|здесь находится)\b", re.I)
_EXHIBIT = re.compile(r"\b(?:полигон|стенд|экспонат|манипулятор|установк|витрин)\w*\b", re.I)
_PLACE = re.compile(r"\b(?:справа|слева|перед вами|передо мной|прямо по курсу)\b", re.I)
_REF = re.compile(r"\b(?:на (?:него|неё|нее|них)|к нему|как (?:он|она|они) (?:движ|работа)\w*|(?:этот|эту|эти|тот|наш)\s+"
                  r"(?:полигон|стенд|экспонат|манипулятор|установку|витрину))\b", re.I)
_ABSTRACT_SUBJECT = re.compile(r"^\s*[,]?\s*(?:пожалуйста[, ]+)?(?:на\s+)?(?:то,? что|"
                               r"тот факт|почему|срок\w*|требован\w*|правил\w*|стоимость|"
                               r"(?:важн\w*|основн\w*)\s+(?:момент|деталь))\b", re.I)
_EMPHASIS = re.compile(_LEAD + rf"(?:{_ATTENTION}|"
                       r"(?:особенно )?важно\s+(?:понимать|помнить|отметить|учесть)|стоит\s+(?:отметить|подчеркнуть)|"
                       r"(?:(?:есть|здесь есть|тут есть|вот|ещ[её])\s+)?(?:(?:один|одна|очень)\s+)?важн\w*\s+(?:момент|деталь)|"
                       r"главное(?=\s*[,—–-]|\s+(?:вот что|здесь|помнить))|подчеркну|заметьте|"
                       r"(?:посмотрите|взгляните)(?=(?:, пожалуйста)?(?:\s+сюда)?[.!…]*$))\b", re.I)


def points_in_speech(phrase):
    cue = _POINT_CUE.match(phrase)
    if cue:
        return not _ABSTRACT_SUBJECT.match(phrase[cue.end():])
    return bool(_EXHIBIT.match(phrase) and _PLACE.search(phrase))


def refers_to_object(phrase):
    return bool(_EXHIBIT.search(phrase) or _REF.search(phrase)
                or re.search(r'\bна\s+(?:[«"]|[А-ЯЁ][а-яё])', phrase))


def mentioned_objects(phrase, names):
    """Имена из памяти в порядке речи, с обычными падежами «Луна», «Город»."""
    hits = []
    for name in names:
        base = name.casefold()
        if base.endswith("а"):
            pattern = re.escape(base[:-1]) + "(?:а|у|ы|и|е|ой)"
        elif base.endswith("я"):
            pattern = re.escape(base[:-1]) + "(?:я|ю|и|е|ей)"
        elif base.endswith("ый"):
            pattern = re.escape(base[:-2]) + "(?:ый|ом|ого|ому|ым)"
        else:
            pattern = re.escape(base) + "(?:а|у|е|ом)?"
        for match in re.finditer(r"(?<!\w)" + pattern + r"(?!\w)", phrase, re.I):
            hits.append((match.start(), -match.end(), name))
    # «Город будущего» и «Город» могут быть разными стендами.
    selected = []
    end = 0
    for start, negative_end, name in sorted(hits):
        if start >= end:
            if name not in selected:
                selected.append(name)
            end = -negative_end
    return selected


def refers_to_focused_object(phrase):
    # Ссылка на «этот стенд» заканчивается перед пояснением или паузой.
    # Если дальше идёт новое имя, использовать координаты прошлого стенда нельзя.
    ref = _REF.search(phrase)
    if ref and re.match(r"\s*(?:$|[,.!?:;…—])", phrase[ref.end():]):
        return True
    return bool(re.fullmatch(_LEAD + _LOOK +
                r"(?:, пожалуйста,?)?\s+на\s+(?:стенд|полигон|экспонат)[.!…]*", phrase, re.I))


def gesture_reply(command: str) -> str:
    """Подбирает произносимую фразу для прямой просьбы гостя."""
    command = command.strip(" .!?…")
    command = re.sub(r"^(?:(?:ну|ладно|тогда|пожалуйста|[аэ](?:-[аэ])+)[,\s]+)+", "", command, flags=re.I)
    command = re.sub(r"[,\s]+пожалуйста$", "", command, flags=re.I)
    if _HAND_REQUEST_RE.fullmatch(command) or HANDSHAKE_RE.fullmatch(command):
        return "Пожмём руки!"
    if _WAVE_REQUEST_RE.fullmatch(command):
        return WAVE_REPLY
    if re.fullmatch(r"поздоровай(?:ся|тесь)|поприветствуй(?:ся|те| нас| меня| гостей)?", command, re.I):
        return GREETING_REPLY
    return ""


def choose_gesture(phrase: str, *, first_phrase: bool) -> str | None:
    """Выбирает жест для фразы, которую Валера собирается произнести."""
    if HANDSHAKE_RE.fullmatch(phrase.strip()):
        return "shake_hand"
    if first_phrase and GREETING_RE.match(phrase):
        return "greeting"
    if phrase == WAVE_REPLY:
        return "wave_hand"
    if _EMPHASIS.match(phrase) and not (points_in_speech(phrase) and refers_to_object(phrase)):
        return "speech_emphasis"

    return None


def _ssh_command(remote: str) -> list[str]:
    return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5",
            "unitree@192.168.1.196", remote]


def send_gesture(gesture: str) -> bool:
    """Отправляет H1 один жест по SSH и возвращает результат команды."""
    if gesture not in {"wave_hand", "shake_hand"}:
        print(f"На H1 пока не настроен жест: {gesture}")
        return False

    command = _ssh_command(f"python3 {H1_GESTURE_RUNNER} {gesture}")

    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=45 if gesture == "shake_hand" else 10
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        print(f"Не удалось отправить жест: {error}")
        return False

    if result.returncode != 0:
        print(f"Ошибка команды жеста: {result.stderr.strip()}")
        return False

    return True


_gesture_lock = threading.Lock()


def gesture_busy() -> bool:
    return _gesture_lock.locked()


def _wait_for_point_ready(process, cancelled) -> bool:
    deadline = time.monotonic() + 14  # SSH, discovery of H1 state, then FSM check.
    pending = b""
    while not cancelled() and time.monotonic() < deadline:
        if select.select([process.stdout], [], [], 0.1)[0]:
            data = os.read(process.stdout.fileno(), 4096)
            if not data:
                return False
            lines = (pending + data).split(b"\n")
            pending = lines.pop()
            if b"READY" in lines:
                return True
    return False


def _finish_point(process, cancelled, timeout=50):
    try:
        deadline = time.monotonic() + timeout
        while process.poll() is None and not cancelled() and time.monotonic() < deadline:
            time.sleep(0.05)
        # EOF requests release of the arm overlay, including on interruption.
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            status = process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            status = process.wait()
        if status:
            print(f"Показ H1 завершился с кодом {status}", flush=True)
    finally:
        process.stdout.close()
        _gesture_lock.release()


def start_polygon_gesture(angle: float, cancelled) -> bool:
    """Дожидается свободных рук и готовности H1, затем даёт старт перед звуком."""
    if type(angle) not in (int, float) or not math.isfinite(angle) or abs(angle) > 180:
        return False
    return _start_overlay(f"point_polygon {float(angle)}", cancelled)


def start_point_sequence(angles, cancelled):
    if not angles or any(type(a) not in (int, float) or not math.isfinite(a) or abs(a) > 180 for a in angles):
        return False
    return _start_overlay("point_sequence " + " ".join(str(float(a)) for a in angles),
                          cancelled, timeout=50 + 20 * (len(angles) - 1))


def _start_overlay(command, cancelled, *, wait=True, timeout=50):
    if not wait and not _gesture_lock.acquire(blocking=False):
        return False
    while wait and not _gesture_lock.acquire(timeout=0.1):
        if cancelled():
            return False
    process = None
    handed_off = False
    try:
        if cancelled():
            return False
        process = subprocess.Popen(
            _ssh_command(f"exec python3 {H1_GESTURE_RUNNER} {command}"),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        if not _wait_for_point_ready(process, cancelled) or cancelled():
            print("H1 не подтвердил готовность к показу.", flush=True)
            return False
        process.stdin.write(b"GO\n")
        process.stdin.flush()
        threading.Thread(target=_finish_point, args=(process, cancelled, timeout), daemon=True).start()
        handed_off = True
        return True
    except OSError as error:
        print(f"Не удалось начать показ на H1: {error}", flush=True)
        return False
    finally:
        if not handed_off:
            if process is None:
                _gesture_lock.release()
            else:
                _finish_point(process, lambda: True)


def start_gesture(gesture: str) -> None:
    """Запускает отправку жеста в фоне, чтобы голос мог звучать сразу."""
    if not _gesture_lock.acquire(blocking=False):
        print(f"Жест {gesture} пропущен: предыдущая команда ещё выполняется.", flush=True)
        return

    def worker():
        try:
            send_gesture(gesture)
        finally:
            _gesture_lock.release()

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()


def handle_reply_gesture(phrase: str, *, first_phrase: bool, sent: set, cancelled=lambda: False) -> None:
    """Выбирает жест и обрабатывает его один раз за ответ Валеры."""
    gesture = choose_gesture(phrase, first_phrase=first_phrase)
    if gesture is None or gesture in sent:
        return

    sent.add(gesture)
    print(f"Жест: {gesture}", flush=True)

    if os.getenv("VALERA_ROBOT_GESTURES") == "1":
        if gesture in {"greeting", "speech_emphasis"}:
            _start_overlay(gesture, cancelled, wait=False)
        else:
            start_gesture(gesture)
