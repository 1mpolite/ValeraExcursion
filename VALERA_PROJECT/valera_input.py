"""Отдельный HTTP-вход H1. Веб-пульт и его административные маршруты сюда не попадают."""
from __future__ import annotations

from collections import OrderedDict
import re
import secrets
import threading

from flask import Flask, request

from robot_input.client import COMMANDS


# Команды используют обычную логику диалога, включая настройки жестов.
_PHRASES = {
    "greet": "Здравствуйте!",
    "repeat": "Повтори.",
    "wave_hand": "Помаши рукой.",
    "shake_hand": "Пожмём руки.",
}


def create_input_app(runner, key: str) -> Flask:
    if not key:
        raise ValueError("Для ввода H1 необходим ключ.")
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    lock = threading.Lock()
    recent = OrderedDict()
    active = None

    def remember(uid, data, result):
        # Под lock. Повтор запроса после обрыва связи не запускает жест второй раз.
        recent[uid] = (data, result)
        if len(recent) > 64:
            recent.popitem(last=False)

    @app.errorhandler(413)
    def too_large(_error):
        return {"error": "Слишком большой запрос."}, 413

    @app.post("/v1/input")
    def receive():
        nonlocal active
        auth = request.headers.get("Authorization", "")
        if not secrets.compare_digest(auth.encode(), f"Bearer {key}".encode()):
            return {"error": "Проверьте ключ ввода H1."}, 401
        data = request.get_json(silent=True)
        if not isinstance(data, dict) or set(data) not in ({"id", "text"}, {"id", "command"}):
            return {"error": "Нужны id и одно из полей text или command."}, 400
        uid = data["id"]
        if not isinstance(uid, str) or not re.fullmatch(r"[a-f0-9]{32}", uid):
            return {"error": "Неверный id."}, 400
        command = data.get("command")
        if "command" in data and command not in COMMANDS:
            return {"error": "Неизвестная команда."}, 400
        text = data.get("text", "")
        if "text" in data and (not isinstance(text, str) or not 1 <= len(text.strip()) <= 2000
                               or not text.isprintable()):
            return {"error": "Ожидается одна строка от 1 до 2000 символов."}, 400

        bot = runner.assistant
        if not runner.running or not bot or not bot.is_recording or not bot.robot_input:
            return {"error": "Ассистент ещё не готов к приёму текста."}, 503
        with lock:
            if uid in recent:
                previous, response = recent[uid]
                if previous != data:
                    return {"error": "Этот id использован для другого запроса."}, 409
                return response
            if uid == active:
                return {"error": "Этот запрос уже обрабатывается."}, 409
            if command == "ping":
                return {"ok": True, "busy": active is not None}
            if command == "stop_speech":
                result = {"ok": True, "interrupted": bot.interrupt_robot_speech()}
                remember(uid, data, result)
                return result
            if active is not None:
                return {"error": "Валера ещё отвечает."}, 409
            active = uid
        result = ({"error": "Не удалось обработать реплику."}, 500)
        try:
            if command == "new_chat":
                bot.new_conversation()
                bot.runtime.set_transcript("")
                result = {"ok": True}
            else:
                answer = bot.handle_robot_text(_PHRASES[command] if command else text.strip())
                result = {"ok": True, "answer": answer}
        except Exception:
            app.logger.exception("Ошибка обработки реплики H1")
        finally:
            with lock:
                active = None
                remember(uid, data, result)
        return result

    return app
