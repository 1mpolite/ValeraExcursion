"""Small standard-library gate: HTTP success is not proof of audible speech."""
from __future__ import annotations

import argparse
import array
import math
import sys
from pathlib import Path


def check_pcm(pcm: bytes, sample_rate: int = 44100, min_seconds: float = 0.18) -> dict:
    if sample_rate <= 0 or len(pcm) % 2:
        raise ValueError("Fish Speech вернул повреждённый PCM16")
    if len(pcm) < sample_rate * 2 * min_seconds:
        raise ValueError("Fish Speech вернул пустой или слишком короткий PCM16")
    if pcm.startswith((b"RIFF", b"<!DOCTYPE", b"<html", b'{"error"')):
        raise ValueError("Fish Speech вернул не PCM16")
    samples = array.array("h")
    samples.frombytes(pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    peak = max(abs(x) for x in samples)
    rms = math.sqrt(sum(x * x for x in samples) / len(samples))
    if peak < 64 or rms < 6:
        raise ValueError("Fish Speech вернул тишину вместо речи")
    return {"seconds": len(samples) / sample_rate, "samples": len(samples), "peak": peak, "rms": rms}


def main() -> int:
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("pcm", type=Path)
    arg.add_argument("--rate", type=int, default=44100)
    value = arg.parse_args()
    try:
        proof = check_pcm(value.pcm.read_bytes(), value.rate)
    except (OSError, ValueError) as err:
        print(f"[Fish Speech] {err}", file=sys.stderr)
        return 1
    print(f"[Fish Speech] Прогрев: {proof['seconds']:.2f} с ненулевого аудио.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
