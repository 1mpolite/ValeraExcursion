#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_DIR="${FISH_SPEECH_CACHE:-$HOME/.cache/valera/fish-speech}"
SOURCE_DIR="$CACHE_DIR/s2.cpp"
MODEL="$CACHE_DIR/s2-pro-q4_k_m.gguf"
BIN="$SOURCE_DIR/build-vulkan/s2"
TOKENIZER="$SOURCE_DIR/tokenizer.json"
VOICE_DIR="${FISH_SPEECH_VOICE_DIR:-$ROOT/fish_speech_service/voices}"
VOICE="$VOICE_DIR/valera.wav"
VOICE_PROFILE="$VOICE_DIR/valera.s2voice"
SAMPLE="${FISH_SPEECH_SOURCE_VOICE:-$HOME/Downloads/obrazets-golosa.webm}"
REFERENCE_TEXT="Утром я открыл окно и услышал, как шумит дождь. На кухне пахло свежим хлебом, а на столе остывал чай."

mkdir -p "$CACHE_DIR" "$VOICE_DIR"

if [[ ! -x "$BIN" ]]; then
  if [[ ! -d "$SOURCE_DIR/.git" ]]; then
    git clone https://github.com/rodrigomatta/s2.cpp.git "$SOURCE_DIR"
  fi
  git -C "$SOURCE_DIR" submodule update --init --recursive
  cmake -S "$SOURCE_DIR" -B "$SOURCE_DIR/build-vulkan" -G Ninja -DGGML_VULKAN=ON
  cmake --build "$SOURCE_DIR/build-vulkan" --target s2 --parallel
fi

if [[ ! -s "$MODEL" ]]; then
  command -v hf >/dev/null 2>&1 || {
    echo "Не найден hf CLI. Установите Hugging Face CLI, затем повторите setup.sh." >&2
    exit 1
  }
  hf download rodrigomt/s2-pro-gguf s2-pro-q4_k_m.gguf --local-dir "$CACHE_DIR"
fi

if [[ ! -s "$VOICE" ]]; then
  [[ -f "$SAMPLE" ]] || {
    echo "Не найден образец голоса: $SAMPLE. Укажите FISH_SPEECH_SOURCE_VOICE=/path/to/recording." >&2
    exit 1
  }
  command -v ffmpeg >/dev/null 2>&1 || { echo "Для подготовки образца установите ffmpeg." >&2; exit 1; }
  ffmpeg -nostdin -y -v error -i "$SAMPLE" -ac 1 -ar 24000 -c:a pcm_s16le "$VOICE"
fi

if [[ ! -s "$VOICE_PROFILE" ]]; then
  echo "Создаю переиспользуемый профиль вашего голоса; он ускорит каждую фразу."
  "$BIN" --model "$MODEL" --tokenizer "$TOKENIZER" --voice-dir "$VOICE_DIR" \
    --vulkan "${FISH_SPEECH_GPU:-0}" --codec-follow-backend \
    --threads "${FISH_SPEECH_THREADS:-8}" \
    --prompt-audio "$VOICE" --prompt-text "$REFERENCE_TEXT" \
    --voice valera --save-voice --text "Здравствуйте." \
    --output "$CACHE_DIR/fish-warmup.wav"
  rm -f "$CACHE_DIR/fish-warmup.wav"
fi

[[ -x "$BIN" && -s "$MODEL" && -s "$TOKENIZER" && -s "$VOICE" && -s "$VOICE_PROFILE" ]] || {
  echo "Fish Speech настроен не полностью. Проверьте вывод выше." >&2
  exit 1
}
echo "Fish Speech готов: $BIN"
echo "Модель: $MODEL"
echo "Голосовой профиль Fish Speech: $VOICE_PROFILE"
