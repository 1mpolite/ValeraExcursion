"""Подготовить кадры озвученных жестов из тех же CSV, что читает MuJoCo."""
import csv
import math
import sys
from pathlib import Path


JOINTS = ["torso_joint"] + [
    f"{side}_{part}_joint" for side in ("right", "left")
    for part in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
]


def clip_source(name):
    with Path(__file__).with_name(name + ".csv").open() as source:
        rows = csv.DictReader(source)
        columns = [joint + "_offset_rad" for joint in JOINTS]
        if set(rows.fieldnames or ()) - {"time_ms", *columns}:
            raise ValueError(f"{name}: неизвестный сустав")
        frames = [(float(row["time_ms"]) / 1000, [float(row.get(c, 0)) for c in columns])
                  for row in rows]
    if len(frames) < 2 or frames[0][0] != 0 or any(frames[0][1]) or any(frames[-1][1]):
        raise ValueError(f"{name}: жест должен начинаться и заканчиваться в исходной позе")
    lines = []
    previous = -1
    for t, pose in frames:
        if not previous < t <= 10 or not all(math.isfinite(q) and abs(q) <= 1.5 for q in pose):
            raise ValueError(f"{name}: некорректный кадр")
        previous = t
        lines.append("    {" + str(t) + ", {" + ", ".join(map(str, pose)) + "}},")
    return "const Frames " + name + " {\n" + "\n".join(lines) + "\n};\n"


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(clip_source("zdravstvuyte") + clip_source("invitation"))
