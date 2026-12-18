#!/usr/bin/env python3
"""Клиент H1 для отдельного канала ввода Валеры через SSH."""
from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import sys
import uuid

PORT = 8138
KEY_FILE = Path(__file__).with_name(".input-key")
COMMANDS = ("ping", "stop_speech", "new_chat", "repeat", "greet", "wave_hand", "shake_hand")


def init_key(path=KEY_FILE):
    """Запускается один раз на сервере. Существующий ключ не меняем."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="ascii") as output:
        output.write(secrets.token_hex(32) + "\n")
    return True


def read_key(path=KEY_FILE):
    try:
        key = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        raise RuntimeError("Нет ключа. Создайте его на сервере командой python3 robot_input/client.py --init-key "
                           "и скопируйте каталог robot_input на H1.") from None
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise RuntimeError("Неверный формат ключа robot_input.")
    return key


def send(key, payload, port=PORT):
    """В robot_input уходит только JSON. Транспорт до сервера обеспечивает SSH."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        request = {"id": uuid.uuid4().hex, **payload}
        connection.request("POST", "/v1/input", json.dumps(request, ensure_ascii=False).encode(),
                           {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        response = connection.getresponse()
        result = json.loads(response.read())
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status} — {result.get('error', 'ошибка сервера')}")
        return result
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init-key", action="store_true", help="создать ключ на компьютере")
    mode.add_argument("--text", help="отправить распознанную фразу")
    mode.add_argument("--command", choices=COMMANDS)
    mode.add_argument("--listen", action="store_true", help="распознавать речь с микрофона H1")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--device", default="default", help="микрофон ALSA на H1")
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--pause", type=float, default=0.75)
    parser.add_argument("--levels", action="store_true", help="показывать на H1 уровень сигнала и оценку речи")
    parser.add_argument("--reduce-hum", action="store_true", help="подавлять гул 172 и 344–364 Гц на Fifine")
    args = parser.parse_args()
    if not 0 < args.threshold < 1 or not 0.1 <= args.pause <= 5 or not 1 <= args.port <= 65535:
        parser.error("Проверьте --threshold (0…1), --pause (0.1…5 с) и номер порта.")
    if args.init_key:
        print("Ключ создан." if init_key() else "Ключ уже существует.")
        return
    key = read_key()
    if args.listen:
        # Проверяем соединение до загрузки ASR и открытия микрофона.
        send(key, {"command": "ping"}, args.port)
        if __package__:
            from .recognition import listen
        else:
            from recognition import listen
        for text in listen(args.device, args.threshold, args.pause,
                           levels=args.levels, reduce_hum=args.reduce_hum):
            print("Распознано:", text, flush=True)
            result = send(key, {"text": text}, args.port)
            print("Валера:", result.get("answer") or "—", flush=True)
    else:
        payload = {"command": args.command} if args.command else {"text": args.text}
        print(json.dumps(send(key, payload, args.port), ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError, RuntimeError, http.client.HTTPException, ValueError, ImportError) as exc:
        sys.exit(f"Ввод H1 — {exc}")
