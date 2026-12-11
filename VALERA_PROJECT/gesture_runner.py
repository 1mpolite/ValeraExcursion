"""Исполнитель жестов для H1. На роботе файл размещается в ~/valera/gesture_runner.py."""

import argparse
import math
import os
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Запустить жест Валеры на H1")
    parser.add_argument("gesture", choices=("greeting", "speech_emphasis", "wave_hand", "shake_hand",
                                             "point_polygon", "point_sequence", "probe_point"))
    parser.add_argument("degrees", type=float, nargs="*", help="Направление от базы H1: влево плюс, вправо минус")
    args = parser.parse_args(argv)
    gesture = args.gesture
    if gesture in {"point_polygon", "point_sequence"}:
        if (not args.degrees or (gesture == "point_polygon" and len(args.degrees) != 1)
                or any(not math.isfinite(a) or abs(a) > 180 for a in args.degrees)):
            parser.error("укажите углы показа от -180 до 180")
    elif args.degrees:
        parser.error("углы нужны только для показа объектов")
    if gesture not in {"wave_hand", "shake_hand"}:
        point = Path(__file__).resolve().parent / "h1_gestures/build/h1_point"
        if gesture == "probe_point":
            params = ["--probe", "eth0"]
        elif gesture == "point_polygon":
            params = ["eth0", str(args.degrees[0])]
        elif gesture == "point_sequence":
            params = ["--points", ",".join(map(str, args.degrees))]
        else:
            params = ["--clip", gesture]
        try:
            os.execv(point, [str(point), *params])
        except OSError as error:
            print(f"Не удалось запустить исполнитель H1 {point}: {error}", file=sys.stderr)
            return 1
    client = Path.home() / "unitree_sdk2/build/bin/h1_loco_client"
    # Клиент H1 сам выполняет обе стадии --shake_hand с паузой между ними.
    try:
        return subprocess.run([str(client), "--network_interface=eth0", "--" + gesture]).returncode
    except OSError as error:
        print(f"Не удалось запустить клиент H1: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
