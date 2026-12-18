#!/bin/bash
# run_all.sh – объединённый запуск WebRAgent (Docker) + Ollama + TTS
# ============================================================================
#
#   ./run_all.sh [dev|prod|talk|voice|voice-fast|web|gui|kb-ingest|kb-check|reset] [опции]
#
# Режимы:
#   dev           — веб-пульт, микрофон и распознавание на ПК, без команд H1
#   prod          — веб-пульт на ПК, микрофон и распознавание на H1
#   talk          — (по умолчанию) стек без приложения: поднимает WebRAgent,
#                   Ollama и TTS и держит их запущенными до Ctrl+C.
#   voice         — voice_assistant.py (с подтверждением вопроса)
#   voice-fast    — voice_assistant.py (БЕЗ подтверждения, сразу ответ)
#   web           — ⭐ РЕКОМЕНДУЕТСЯ. Веб-пульт на «невзрачном» порту 8137:
#                   тумблеры, визуализация звука, устройства, чаты. Открывается
#                   в браузере (в т.ч. с планшета/телефона), заменяет GUI.
#   gui           — настольный графический пульт (valera_gui.py)
#   kb-ingest     — залить базу знаний МИРЭА из архива в WebRAgent
#   kb-check      — проверить полноту базы знаний в Qdrant (без заливки)
#   reset         — сбросить состояние: файлы (chat_id/log/настройки) и,
#                   с --chats, все чаты WebRAgent из MongoDB
#
# Опции (передаются после режима):
#   --stt kairos    — модель распознавания речи Kairos (лёгкая, быстрая; по умолчанию)
#   --keep-ollama   — НЕ перезапускать Ollama (использовать уже запущенную)
#   --new-chat      — начать новый разговор (сбросить контекст)
#   --no-clean      — НЕ чистить текст вопроса (сохранять имена/мат в вопросе)
#   --preload       — прогреть STT-модель при старте (первая фраза быстрее)
#   --barge-in      — прерывать озвучку ответа, если пользователь начал говорить
#   --no-auto-vad   — выключить авто-регулировку чувствительности (ручной порог)
#   --web-port N    — (только web) порт веб-пульта (по умолчанию 8137)
#   --web-host H    — (только web) адрес веб-пульта; 0.0.0.0 — доступ из сети
#   --robot-input   — (только web) принимать готовые фразы и команды H1 через SSH
#   --with-full     — (только kb-ingest) залить и полный документ базы знаний
#   --reset-kb      — (только kb-ingest) пересоздать коллекцию «МИРЭА» с нуля
#   --no-kb-check   — не проверять полноту базы знаний при старте
#   --no-kb-fix     — при неполной базе только предупредить, не перезаливать
#   --chats         — (только reset) удалить все чаты WebRAgent из MongoDB
#   --dry-run       — dev/prod показывают настройки без запуска, reset показывает план очистки
#   --yes           — (только reset) без вопроса-подтверждения
#   --proxy URL     — HTTP-прокси для исходящих запросов (SearXNG→поисковики,
#                     приложение, Ollama). Пример: --proxy http://127.0.0.1:12334
#
# Важно про Ollama:
#   По умолчанию скрипт ОСТАНАВЛИВАЕТ все процессы `ollama serve`, запущенные
#   вне проекта (чужие), и запускает свою копию. Это гарантирует, что
#   используется нужная модель и настройки проекта.
#   Если вы сами запустили Ollama и хотите её сохранить — добавьте --keep-ollama.
#
# Жизненный цикл:
#   Скрипт владеет ВСЕМ стеком сразу: веб-пульт/GUI запускается вместе с
#   сервером и гасится вместе с ним (Ctrl+C). Повторный запуск завершается до изменения сервисов.
# ============================================================================

set -e

# Пути к проектам (относительно папки скрипта)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_MODE="${1:-talk}"
EXTRA_ARGS="${*:2}"
ROBOT_INPUT=0
if [[ " $EXTRA_ARGS " == *" --robot-input "* ]]; then
    if [[ "$RUN_MODE" != web && "$RUN_MODE" != prod ]]; then
        echo "Ввод с H1 доступен в режиме prod. Используйте ./run_all.sh prod" >&2
        exit 1
    fi
    ROBOT_INPUT=1
fi

# Разбираем профиль до блокировки и запуска сервисов. Старые команды web сохраняются.
case "$RUN_MODE" in
    dev|prod|web)
        if [[ "$RUN_MODE" == prod || "$ROBOT_INPUT" == 1 ]]; then
            export VALERA_MODE=prod VALERA_H1_SIM=0
            if [[ "$ROBOT_INPUT" == 0 ]]; then
                EXTRA_ARGS="--robot-input $EXTRA_ARGS"
            fi
            ROBOT_INPUT=1
        else
            export VALERA_MODE=dev VALERA_ROBOT_GESTURES=0 VALERA_PROACT_H1=0
        fi
        RUN_MODE=web
        echo "  Профиль Валеры — $VALERA_MODE"
        if [[ " $EXTRA_ARGS " == *" --dry-run "* ]]; then
            echo "  ROBOT_INPUT=$ROBOT_INPUT VALERA_H1_SIM=${VALERA_H1_SIM:-0}"
            echo "  VALERA_ROBOT_GESTURES=${VALERA_ROBOT_GESTURES:-0} VALERA_PROACT_H1=${VALERA_PROACT_H1:-0}"
            exit 0
        fi
        if [[ "$ROBOT_INPUT" == 1 && ! -s "$SCRIPT_DIR/robot_input/.input-key" ]]; then
            echo "Сначала создайте ключ командой python3 robot_input/client.py --init-key" >&2
            exit 1
        fi
        ;;
esac

# Все режимы управляют одним Docker Compose. Держим блокировку каталога
# проекта до завершения cleanup, включая запуск из другого терминала.
exec 9<"$SCRIPT_DIR"
if flock -n -E 75 9; then
    :
else
    rc=$?
    if [[ $rc == 75 ]]; then
        echo "Валера уже запущен или останавливается. Повторный запуск отменён." >&2
    fi
    exit "$rc"
fi

APP_PID_FILE="$SCRIPT_DIR/.valera_app.pid"
# Пульт предыдущей версии мог стартовать до появления блокировки.
if [[ -r "$APP_PID_FILE" ]] && read -r previous_pid < "$APP_PID_FILE" &&
   [[ $previous_pid =~ ^[1-9][0-9]*$ ]] &&
   [[ $(readlink "/proc/$previous_pid/cwd") == "$SCRIPT_DIR" ]] &&
   grep -Fzxq 'voice_assistant.py' "/proc/$previous_pid/cmdline" &&
   grep -Fzxq -- '--web' "/proc/$previous_pid/cmdline"; then
    echo "Валера уже запущен (PID $previous_pid). Повторный запуск отменён." >&2
    exit 75
fi

# Bash сохраняет дескриптор блокировки на время блока, не передавая его сервисам.
{
WEBRAGENT_DIR="$SCRIPT_DIR/WebRAgent"
MIC_DIR="$SCRIPT_DIR/mic_to_text"
FISH_SPEECH_CACHE="${FISH_SPEECH_CACHE:-$HOME/.cache/valera/fish-speech}"
FISH_SPEECH_VOICE_DIR="${FISH_SPEECH_VOICE_DIR:-$SCRIPT_DIR/fish_speech_service/voices}"
FISH_SPEECH_BIN="${FISH_SPEECH_BIN:-$FISH_SPEECH_CACHE/s2.cpp/build-vulkan/s2}"
FISH_SPEECH_MODEL="${FISH_SPEECH_MODEL:-$FISH_SPEECH_CACHE/s2-pro-q4_k_m.gguf}"
FISH_SPEECH_TOKENIZER="${FISH_SPEECH_TOKENIZER:-$FISH_SPEECH_CACHE/s2.cpp/tokenizer.json}"
FISH_SPEECH_PORT="${FISH_SPEECH_PORT:-3030}"
FISH_SPEECH_PID=""
FISH_SPEECH_OWNED=0
MIC_ENV_NAME="mic_to_text_env"
MODELFILE_PATH="$SCRIPT_DIR/Modelfile"
#OLLAMA_MODEL_NAME="valera_live:latest"
OLLAMA_MODEL_NAME="true_valera:latest"

# Разбираем флаг --keep-ollama (не перезапускать чужую Ollama)
KEEP_OLLAMA=0
if [[ "$EXTRA_ARGS" == *"--keep-ollama"* ]]; then
    KEEP_OLLAMA=1
    EXTRA_ARGS="${EXTRA_ARGS//--keep-ollama/}"
fi

# Разбираем флаг --proxy URL (прокси для исходящих запросов SearXNG и приложения)
PROXY=""
if [[ "$EXTRA_ARGS" == *"--proxy"* ]]; then
    # Извлекаем значение после --proxy (в формате: --proxy http://host:port)
    PROXY="$(echo "$EXTRA_ARGS" | sed -n 's/.*--proxy[ =]\?\([^ ]*\).*/\1/p')"
    EXTRA_ARGS="$(echo "$EXTRA_ARGS" | sed 's/--proxy[ =]\?[^ ]*//')"
fi

# Разбираем флаги, специфичные для kb-ingest (в voice_assistant они не нужны)
KB_WITH_FULL=0
KB_RESET=0
if [[ "$EXTRA_ARGS" == *"--with-full"* ]]; then
    KB_WITH_FULL=1
    EXTRA_ARGS="${EXTRA_ARGS//--with-full/}"
fi
if [[ "$EXTRA_ARGS" == *"--reset-kb"* ]]; then
    KB_RESET=1
    EXTRA_ARGS="${EXTRA_ARGS//--reset-kb/}"
fi

# Проверка полноты базы знаний перед стартом (kb_check.py).
#   --no-kb-check — не проверять;  --no-kb-fix — только предупредить, не заливать
KB_CHECK=1
KB_FIX=1
if [[ "$EXTRA_ARGS" == *"--no-kb-check"* ]]; then
    KB_CHECK=0
    EXTRA_ARGS="${EXTRA_ARGS//--no-kb-check/}"
fi
if [[ "$EXTRA_ARGS" == *"--no-kb-fix"* ]]; then
    KB_FIX=0
    EXTRA_ARGS="${EXTRA_ARGS//--no-kb-fix/}"
fi

# PID своей Ollama (запущенной этим скриптом)
OLLAMA_PID=""

# ---------------------------------------------------------------------------
# База знаний: заливка и проверка полноты
# ---------------------------------------------------------------------------

# Заливает базу МИРЭА в Qdrant изнутри контейнера app (быстрый путь).
# Первый аргумент "reset" — предварительно пересоздать коллекцию.
kb_ingest_in_container() {
    local reset_flag=""
    [ "$1" = "reset" ] && reset_flag="--reset"

    local app_cid
    app_cid="$(docker compose -f "$WEBRAGENT_DIR/docker-compose.yml" ps -q app 2>/dev/null || true)"
    if [ -z "$app_cid" ]; then
        echo "  ⚠️ Контейнер app не запущен — некуда заливать. Сначала: ./run_all.sh"
        return 1
    fi

    echo "  Копирую базу знаний в контейнер..."
    local source="$SCRIPT_DIR/knowledge_base/rtu_mirea_kb_full.docx" kb_path
    if [ -f "$source" ]; then
        kb_path="/app/data/uploads/rtu_mirea_kb_full.docx"
    else
        source="$SCRIPT_DIR/knowledge_base/rtu_mirea_llm_kb/."
        kb_path="$(docker exec "$app_cid" mktemp -d /tmp/valera-kb.XXXXXXXX)" || return 1
    fi
    docker cp "$source" "$app_cid:$kb_path" || return 1
    docker cp "$WEBRAGENT_DIR/kb_docx.py" "$app_cid:/tmp/kb_docx.py" || return 1
    docker cp "$WEBRAGENT_DIR/ingest_local.py" "$app_cid:/tmp/ingest_local.py" || return 1

    echo "  Заливаю (прямой REST, вся база)..."
    # Модель эмбеддингов: KB_EMBEDDING_MODEL (по умолчанию — многоязычная
    # MiniLM; для максимума качества: KB_EMBEDDING_MODEL=BAAI/bge-m3).
    docker exec -e KB_EMBEDDING_MODEL="${KB_EMBEDDING_MODEL:-}" "$app_cid" \
        python /tmp/ingest_local.py --kb "$kb_path" --collection "МИРЭА" $reset_flag
}

# Проверяет, что файлы базы реально лежат в Qdrant; при неполной базе
# перезаливает её. Если восстановление не удалось, не запускает ассистента.
kb_verify_and_fix() {
    [ "$KB_CHECK" = "1" ] || return 0
    echo ""
    echo "[База знаний] Проверяю полноту коллекции «МИРЭА»..."

    local rc=2 attempt
    # Qdrant может подниматься ещё несколько секунд — ждём до ~30 с.
    for attempt in 1 2 3 4 5 6; do
        rc=0
        python3 "$SCRIPT_DIR/kb_check.py" || rc=$?
        [ "$rc" != "2" ] && break
        echo "  Qdrant ещё не отвечает, жду 5 с (попытка $attempt/6)..."
        sleep 5
    done

    if [ "$rc" = "0" ]; then
        return 0
    elif [ "$rc" = "2" ]; then
        echo "  ⚠️ Проверка базы пропущена: Qdrant недоступен."
        return 0
    fi

    if [ "$KB_FIX" != "1" ]; then
        echo "  ⚠️ База неполная. Исправить: ./run_all.sh kb-ingest --reset-kb"
        return 0
    fi

    echo "  ♻️ База неполная — перезаливаю коллекцию с нуля..."
    if kb_ingest_in_container reset; then
        if ! python3 "$SCRIPT_DIR/kb_check.py" --quiet; then
            echo "  ❌ После перезаливки коллекция не прошла проверку: ./run_all.sh kb-check" >&2
            return 1
        fi
    else
        echo "  ❌ Перезаливка не удалась. Повторите: ./run_all.sh kb-ingest --reset-kb" >&2
        return 1
    fi
    return 0
}

# ---------------------------------------------------------------------------
# Управление Ollama
# ---------------------------------------------------------------------------

# Останавливает ВСЕ процессы ollama (serve и др.).
stop_all_ollama() {
    echo ""
    echo "[Ollama] Останавливаю все процессы ollama..."

    # Собираем PID'ы текущего дерева скрипта (себя + потомков),
    # чтобы НЕ убивать собственный процесс и его детей (conda python и т.п.)
    local own_pids
    own_pids=$(pgrep -f "run_all.sh" || true)

    local pids
    pids=$(pgrep -f "ollama" || true)
    if [ -z "$pids" ]; then
        echo "  → Процессов ollama не найдено."
        return
    fi
    for pid in $pids; do
        if echo "$own_pids" | grep -qw "$pid"; then
            continue
        fi
        echo "  → Убиваю PID $pid (ollama)"
        kill "$pid" 2>/dev/null || true
    done
    sleep 2
    # Принудительно добиваем оставшиеся
    pids=$(pgrep -f "ollama" || true)
    if [ -n "$pids" ]; then
        for pid in $pids; do
            if echo "$own_pids" | grep -qw "$pid"; then
                continue
            fi
            echo "  → Принудительно завершаю PID $pid"
            kill -9 "$pid" 2>/dev/null || true
        done
        sleep 1
    fi
    echo "  ✓ Все процессы ollama остановлены."
}

# Проверяет, отвечает ли ollama на порту 11434
ollama_is_up() {
    curl -s http://localhost:11434/api/tags > /dev/null 2>&1
}

# Останавливает СВОЮ Ollama (при очистке)
stop_own_ollama() {
    if [ -n "$OLLAMA_PID" ] && kill -0 "$OLLAMA_PID" 2>/dev/null; then
        echo "Остановка своей ollama serve (PID $OLLAMA_PID)..."
        kill "$OLLAMA_PID" 2>/dev/null || true
    fi
}

# ---------------------------------------------------------------------------
# Управление приложением (веб-пульт / GUI)
# ---------------------------------------------------------------------------
# Жизненный цикл приложения привязан к стеку: запускается вместе с ним и
# гасится вместе с ним (Ctrl+C, ошибка, любой выход). Иначе сайт оставался
# висеть после остановки сервера и держал порт — при следующем запуске
# «порт занят» и пустая страница.

# PID приложения, запущенного этим скриптом
APP_PID=""
WEB_PORT_DEFAULT=8137

# Завершаем только дочерний пульт этого запуска.
stop_app() {
    if [[ -z "$APP_PID" ]]; then
        return
    fi
    if kill -0 "$APP_PID" 2>/dev/null; then
        kill "$APP_PID" 2>/dev/null || true
        sleep 1
        kill -KILL "$APP_PID" 2>/dev/null || true
        wait "$APP_PID" 2>/dev/null || true
    fi
    if [[ -f "$APP_PID_FILE" && $(<"$APP_PID_FILE") == "$APP_PID" ]]; then
        rm -f "$APP_PID_FILE"
    fi
}

# Создаёт модель проекта (true_valera), если её нет
ensure_model() {
    echo ""
    # Модель пересоздаётся не только когда её нет, но и когда изменился Modelfile
    # (иначе новый промпт/базовая модель не применялись бы без ручного ollama create).
    local sha_file="$SCRIPT_DIR/.modelfile.sha"
    local cur_sha old_sha="" base_model
    [[ -s "$MODELFILE_PATH" ]] || { echo "Не найден $MODELFILE_PATH" >&2; return 1; }
    cur_sha="$(sha256sum "$MODELFILE_PATH" | cut -d' ' -f1)"
    [[ ! -f "$sha_file" ]] || old_sha="$(cat "$sha_file")"

    if ! ollama show "$OLLAMA_MODEL_NAME" >/dev/null 2>&1 || [[ "$cur_sha" != "$old_sha" ]]; then
        base_model="$(awk 'toupper($1) == "FROM" { print $2; exit }' "$MODELFILE_PATH")"
        [[ -n "$base_model" ]] || { echo "В Modelfile отсутствует FROM" >&2; return 1; }
        if ! ollama show "$base_model" >/dev/null 2>&1; then
            echo "[Ollama] Скачиваю $base_model для первого запуска…"
            ollama pull "$base_model" || return 1
        fi
        ollama create "$OLLAMA_MODEL_NAME" -f "$MODELFILE_PATH" || return 1
        printf '%s\n' "$cur_sha" > "$sha_file"
    fi
    echo "[Ollama] Модель $OLLAMA_MODEL_NAME готова."
}

# ---------------------------------------------------------------------------
# Раскладка сервисов по видеокартам (gpu_plan.py)
# ---------------------------------------------------------------------------
# LLM — на самую быструю карту, Fish Speech — на следующую, распознавание речи — на третью (или
# вместе с Fish Speech, если карт две). Каждый сервис видит только «свою» карту через
# CUDA_VISIBLE_DEVICES, поэтому они не мешают друг другу. Переопределение:
#   LLM_GPU=0 FISH_SPEECH_GPU=1 ASR_GPU=1 ./run_all.sh web      LLM_SPREAD=1 — LLM на все карты.
LLM_VISIBLE=""
ASR_GPU="${ASR_GPU:-}"
if [[ "$ROBOT_INPUT" == 1 ]]; then
    ASR_GPU=""
fi
plan_gpus() {
    export CUDA_DEVICE_ORDER=PCI_BUS_ID          # индексы nvidia-smi = индексы CUDA
    command -v nvidia-smi >/dev/null 2>&1 || { echo "  [GPU] nvidia-smi не найден — раскладка по картам пропущена."; return 0; }
    local plan
    plan="$(python3 "$SCRIPT_DIR/gpu_plan.py" 2> >(sed 's/^/  [GPU] /' >&2))" || return 0
    eval "$(echo "$plan" | grep '^export ')"
}

# ---------------------------------------------------------------------------
# Fish Speech S2 Pro — единственный движок озвучки.
# ---------------------------------------------------------------------------
start_fish_speech() {
    local url="http://127.0.0.1:$FISH_SPEECH_PORT" status i gpu
    local -a codec_flags=()
    case "${FISH_SPEECH_CODEC_DEVICE:-gpu}" in
        cpu) codec_flags=(--codec-cpu) ;;
        gpu) codec_flags=(--codec-follow-backend) ;;
        auto) ;;
        *) echo "[Fish Speech] FISH_SPEECH_CODEC_DEVICE должен быть cpu, gpu или auto." >&2; return 1 ;;
    esac
    export FISH_SPEECH_URL="$url" FISH_SPEECH_VOICE_DIR
    fish_warmup() (
        set -e
        local pcm
        pcm="$(mktemp "${TMPDIR:-/tmp}/valera-fish-prewarm.XXXXXX")"
        trap 'rm -f -- "$pcm"' EXIT
        curl --noproxy '*' --fail --silent --show-error --max-time 180 "$url/generate" \
            --form-string 'text=Здравствуйте.' --form-string 'voice=valera' \
            --form-string "voice_dir=$FISH_SPEECH_VOICE_DIR" \
            --form-string 'params={"stream":true,"chunked":false,"output_format":"pcm_s16le","max_new_tokens":96,"verbose":false}' \
            -o "$pcm" || return 1
        python3 "$SCRIPT_DIR/fish_speech_service/pcm_check.py" "$pcm" --rate "${FISH_SPEECH_SAMPLE_RATE:-44100}"
    )
    status="$(curl -s -m 2 -o /dev/null -w '%{http_code}' "$url/generate" 2>/dev/null || true)"
    if [[ "$status" != "000" && -n "$status" ]]; then
        echo "[Fish Speech] Сервер уже слушает порт $FISH_SPEECH_PORT; прогреваю профиль голоса."
        fish_warmup || return 1
        export FISH_SPEECH_PREWARMED=1
        return 0
    fi

    if [[ ! -x "$FISH_SPEECH_BIN" || ! -s "$FISH_SPEECH_MODEL" || ! -s "$FISH_SPEECH_TOKENIZER" || ! -s "$FISH_SPEECH_VOICE_DIR/valera.s2voice" ]]; then
        echo "[Fish Speech] Не найдены бинарник или модель. Подготавливаю S2 Pro…"
        ( activate_valera_env "$MIC_ENV_NAME" && bash "$SCRIPT_DIR/fish_speech_service/setup.sh" ) || return 1
    fi
    [[ -s "$FISH_SPEECH_VOICE_DIR/valera.s2voice" ]] || {
        echo "[Fish Speech] Не найден голосовой профиль: $FISH_SPEECH_VOICE_DIR/valera.s2voice." >&2
        return 1
    }

    gpu="${FISH_SPEECH_GPU:-0}"
    export FISH_SPEECH_URL="$url"
    echo "[Fish Speech] Загружаю S2 Pro на GPU $gpu. Первый запуск модели может занять минуту…"
    mkdir -p "$SCRIPT_DIR/logs"
    "$FISH_SPEECH_BIN" --model "$FISH_SPEECH_MODEL" --tokenizer "$FISH_SPEECH_TOKENIZER" \
        --server --host 127.0.0.1 --port "$FISH_SPEECH_PORT" --vulkan "$gpu" \
        "${codec_flags[@]}" --threads "${FISH_SPEECH_THREADS:-8}" \
        >>"$SCRIPT_DIR/logs/fish-speech.log" 2>&1 &
    FISH_SPEECH_PID=$!
    FISH_SPEECH_OWNED=1

    for i in $(seq 1 180); do
        status="$(curl -s -m 2 -o /dev/null -w '%{http_code}' "$url/generate" 2>/dev/null || true)"
        if [[ "$status" != "000" && -n "$status" ]]; then
            echo "[Fish Speech] Модель загружена; прогреваю профиль голоса."
            fish_warmup || return 1
            export FISH_SPEECH_PREWARMED=1
            return 0
        fi
        if ! kill -0 "$FISH_SPEECH_PID" 2>/dev/null; then
            echo "[Fish Speech] Сервер завершился. Последние сообщения модели:"
            tail -n 40 "$SCRIPT_DIR/logs/fish-speech.log" >&2
            return 1
        fi
        if (( i % 10 == 0 )); then
            printf '[Fish Speech] Загрузка модели: %d/180 (примерно %d с)\n' "$i" "$((i * 2))"
            tail -n 2 "$SCRIPT_DIR/logs/fish-speech.log" || true
        fi
        sleep 2
    done
    echo "[Fish Speech] Модель не подняла HTTP-сервер за 6 минут. См. logs/fish-speech.log." >&2
    tail -n 40 "$SCRIPT_DIR/logs/fish-speech.log" >&2
    return 1
}

stop_fish_speech() {
    if [ "$FISH_SPEECH_OWNED" = "1" ] && [ -n "$FISH_SPEECH_PID" ] && kill -0 "$FISH_SPEECH_PID" 2>/dev/null; then
        echo "Останавливаю Fish Speech (PID $FISH_SPEECH_PID)…"
        kill "$FISH_SPEECH_PID" 2>/dev/null || true
    fi
}

# ---------------------------------------------------------------------------
# Переранжирование поиска (rerank_service, BAAI/bge-reranker-v2-m3) — на карте Fish Speech
# ---------------------------------------------------------------------------
RERANK_PORT="${RERANK_PORT:-8152}"
RERANK_PID=""
start_rerank() {
    [ "${RAG_RERANK:-1}" = "0" ] && { echo "[Rerank] RAG_RERANK=0 — пропускаю."; return 0; }
    if curl -s -m 2 --noproxy '*' "http://127.0.0.1:$RERANK_PORT/health" 2>/dev/null | grep -q '"ok"'; then
        echo "[Rerank] Сервис уже работает на :$RERANK_PORT."; return 0
    fi
    local model_dir="${RERANK_MODEL_DIR:-$HOME/.cache/valera/bge-reranker-v2-m3}"
    if [ ! -f "$model_dir/model.safetensors" ]; then
        echo "[Rerank] Модели нет ($model_dir). Скачать: bash rerank_service/download_model.sh — пока поиск без переранжирования."
        return 0
    fi
    conda env list | grep -q "^$MIC_ENV_NAME " || { echo "[Rerank] Нет окружения $MIC_ENV_NAME — пропускаю."; return 0; }
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    local gpu="${RERANK_GPU:-${FISH_SPEECH_GPU:-0}}"
    echo "[Rerank] Запускаю на GPU $gpu, порт $RERANK_PORT..."
    ( activate_valera_env "$MIC_ENV_NAME" && \
      CUDA_VISIBLE_DEVICES="$gpu" RERANK_PORT="$RERANK_PORT" NO_PROXY="*" exec python "$SCRIPT_DIR/rerank_service/server.py" ) &
    RERANK_PID=$!
    local i
    for i in $(seq 1 40); do
        curl -s -m 2 --noproxy '*' "http://127.0.0.1:$RERANK_PORT/health" 2>/dev/null | grep -q '"ok"' && { echo "  ✓ Реранкер готов (PID $RERANK_PID)"; return 0; }
        kill -0 "$RERANK_PID" 2>/dev/null || { echo "  ⚠️ Реранкер завершился — поиск без него."; RERANK_PID=""; return 0; }
        sleep 2
    done
    echo "  ⚠️ Реранкер не ответил за 80 с — поиск пока без него."
}
stop_rerank() {
    [ -n "$RERANK_PID" ] && kill "$RERANK_PID" 2>/dev/null || true
    pkill -f "rerank_service/server.py" >/dev/null 2>&1 || true
}

# ---------------------------------------------------------------------------
# Функция очистки при завершении
# ---------------------------------------------------------------------------
cleanup() {
    echo ""
    echo "=== Остановка всех сервисов ==="
    # Приложение (веб-пульт/GUI) — ПЕРВЫМ, он держит порт и микрофон
    stop_app
    stop_fish_speech
    stop_rerank
    if [ -f "$WEBRAGENT_DIR/docker-compose.yml" ]; then
        docker compose -f "$WEBRAGENT_DIR/docker-compose.yml" down 2>/dev/null || true
    fi
    # Останавливаем СВОЮ ollama (запущенную этим скриптом), чужие — не трогаем
    stop_own_ollama
    echo "Готово."
    exit 0
}

# Перехватываем Ctrl+C и SIGTERM (для корректного гашения всего стека)
trap cleanup SIGINT SIGTERM

echo "============================================"
echo "  Запуск единого стека: WebRAgent + Ollama + TTS"
echo "  Режим: $RUN_MODE"
echo "  Аргументы: $EXTRA_ARGS"
# Модель распознавания речи: Kairos — лёгкая и быстрая
if [[ "$ROBOT_INPUT" == 1 ]]; then
    echo "  Ввод с H1, локальный микрофон отключён."
elif [[ "$EXTRA_ARGS" == *"--stt"* ]]; then
    echo "  STT: Kairos (лёгкая, быстрая)"
fi
echo "============================================"

# 1. Инициализация conda
echo ""
for command_name in docker ollama curl; do
    command -v "$command_name" >/dev/null || {
        echo "Не найдена команда $command_name. См. быстрый старт в README.md." >&2
        exit 1
    }
done
docker compose version >/dev/null
docker info >/dev/null
case "$RUN_MODE" in
    web|voice|voice-fast|gui)
        for command_name in arecord aplay; do
            if [[ "$ROBOT_INPUT" == 1 && "$command_name" == arecord ]]; then
                continue
            fi
            command -v "$command_name" >/dev/null || {
                echo "Не найдена команда $command_name. Установите alsa-utils." >&2
                exit 1
            }
        done
        ;;
esac
echo "[1/5] Инициализация conda..."
#
# ВАЖНО: conda может отсутствовать в PATH.
# Она приходит из ~/.bashrc, а неинтерактивные шеллы (setsid, nohup, systemd,
# cron, запуск из другого скрипта) .bashrc НЕ читают. Тогда
# `conda info --base` возвращает пустоту, `source` молча падает, окружения
# НЕ активируются — и rerank стартует СИСТЕМНЫМ python, где нет uvicorn.
# Симптом ровно такой, как наблюдали: «No module named 'uvicorn'» и голос
# приложение не запускается в нужном окружении и не находит зависимости.
if ! command -v conda >/dev/null 2>&1; then
    for _cand in "$HOME/miniconda3/bin/conda" "$HOME/anaconda3/bin/conda" \
                 "$SCRIPT_DIR/miniconda3/bin/conda" "/opt/conda/bin/conda"; do
        if [ -x "$_cand" ]; then
            export PATH="$(dirname "$_cand"):$PATH"
            echo "  conda найдена: $_cand"
            break
        fi
    done
fi
if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
else
    echo "  ⚠️ conda не найдена — окружения не активируются; проверьте зависимости STT."
fi

# Если поверх (base) активирован venv, conda может оставить его bin первым
# в PATH. Дочерние процессы сервиса тоже должны видеть Python своего Conda-env.
activate_valera_env() {
    conda activate "$1" || return 1
    if [[ "${PATH%%:*}" != "$CONDA_PREFIX/bin" ]]; then
        export PATH="$CONDA_PREFIX/bin:$PATH"
    fi
    unset VIRTUAL_ENV VIRTUAL_ENV_PROMPT
}

# 2. Создание Conda-окружений (если отсутствуют)
echo ""
echo "[2/5] Проверка Conda-окружений..."

create_env_if_missing() {
    local env_name="$1"
    local env_file="$2"
    command -v conda >/dev/null || {
        echo "Для режима $RUN_MODE установите Miniconda." >&2
        return 1
    }
    if ! conda env list | grep -q "^$env_name "; then
        echo "  Окружение '$env_name' не найдено. Создаём из $env_file..."
        conda env create -f "$env_file"
    else
        echo "  Окружение '$env_name' уже существует."
    fi
}

if [ "$RUN_MODE" = "voice" ] || [ "$RUN_MODE" = "voice-fast" ] || [ "$RUN_MODE" = "web" ] || [ "$RUN_MODE" = "gui" ] || [ "$RUN_MODE" = "kb-ingest" ] || [ "$RUN_MODE" = "reset" ]; then
    create_env_if_missing "$MIC_ENV_NAME" "$MIC_DIR/environment.yml"
fi

# 3. Запуск Ollama (перезапуск, если требуется)
#    Для режима reset Ollama не нужна — там только файлы и MongoDB.
echo ""
echo "[3/5] Настройка Ollama..."
plan_gpus

if [ "$RUN_MODE" = "reset" ]; then
    echo "  reset: Ollama не требуется — пропускаю."
elif [ "$KEEP_OLLAMA" = "1" ]; then
    echo "  --keep-ollama: используем уже запущенную Ollama."
    if ollama_is_up; then
        echo "  ✓ Ollama уже отвечает на :11434"
    else
        echo "  ⚠️ Ollama не отвечает, но --keep-ollama указан. Запускаю свою..."
        OLLAMA_HOST=0.0.0.0:11434 \
        OLLAMA_SCHED_SPREAD=${LLM_SPREAD:-0} OLLAMA_FLASH_ATTENTION=1 \
    OLLAMA_KV_CACHE_TYPE=${OLLAMA_KV_CACHE_TYPE:-q8_0} \
    OLLAMA_MAX_LOADED_MODELS=2 \
        OLLAMA_NUM_PARALLEL=1 \
        OLLAMA_KEEP_ALIVE=-1 \
            env ${LLM_VISIBLE:+CUDA_VISIBLE_DEVICES=$LLM_VISIBLE} ollama serve &
        OLLAMA_PID=$!
        echo "  ollama serve запущен (PID $OLLAMA_PID)"
    fi
else
    echo "  Останавливаю чужие/старые процессы ollama для перезапуска проекта..."
    stop_all_ollama

    echo "  Запускаю ollama serve для проекта..."
    # OLLAMA_HOST=0.0.0.0:11434 — критично для Docker: по умолчанию Ollama
    # слушает только 127.0.0.1, и контейнер WebRAgent не может достучаться до
    # него по 172.17.0.1 (docker bridge). А через localhost запросы с большим
    # контекстом обрываются VPN — отсюда 500 на /api/generate и «зависший»
    # поиск по базе знаний.
    #
    # Второй слот доступен для отдельной модели разбора плана обсуждения.
    # Конец фразы и историю обрабатывает Python без запросов к Ollama.
    # OLLAMA_NUM_PARALLEL=1 — один запрос за раз: голосовому роботу больше не
    # нужно, а лишние слоты только делят контекст и память.
    # OLLAMA_KEEP_ALIVE=-1 — модели не выгружаются между вопросами.
    OLLAMA_HOST=0.0.0.0:11434 \
    OLLAMA_SCHED_SPREAD=${LLM_SPREAD:-0} OLLAMA_FLASH_ATTENTION=1 \
    OLLAMA_KV_CACHE_TYPE=${OLLAMA_KV_CACHE_TYPE:-q8_0} \
    OLLAMA_MAX_LOADED_MODELS=2 \
    OLLAMA_NUM_PARALLEL=1 \
    OLLAMA_KEEP_ALIVE=-1 \
        env ${LLM_VISIBLE:+CUDA_VISIBLE_DEVICES=$LLM_VISIBLE} ollama serve &
    OLLAMA_PID=$!
    echo "  ollama serve запущен (PID $OLLAMA_PID, слушает 0.0.0.0:11434)"
fi

# Ждём, пока ollama поднимется (до ~30 сек)
echo "  Ожидание запуска Ollama..."
for i in $(seq 1 30); do
    if ollama_is_up; then
        echo "  ✓ Ollama работает."
        break
    fi
    if [ "$i" -eq 30 ]; then
        echo "  ⚠️ Ollama так и не отвечает на :11434."
    fi
    sleep 1
done

# Гарантируем наличие модели проекта (для reset модель не нужна)
if [ "$RUN_MODE" != "reset" ]; then
    ensure_model
fi

# 4. Запуск WebRAgent через Docker Compose
#    (нужен и для reset — чистка чатов идёт через MongoDB в контейнере)
echo ""
echo "[4/5] Запуск WebRAgent через Docker Compose..."
cd "$WEBRAGENT_DIR"
if [[ ! -f .env ]]; then
    (umask 077; sed '/^FLASK_SECRET_KEY=/d' .env.example > .env
     printf 'FLASK_SECRET_KEY=%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >> .env)
fi
if [ -n "$PROXY" ]; then
    echo "  🌐 Прокси для SearXNG (исходящие запросы к поисковикам): $PROXY"
    # Внутри контейнера searxng хост доступен как host.docker.internal,
    # поэтому заменяем 127.0.0.1/localhost на этот адрес для прокси.
    PROXY_URL_FOR_DOCKER="$(echo "$PROXY" | sed -E 's#//(127\.0\.0\.1|localhost):#//host.docker.internal:#')"
    echo "  → Для Docker-контейнера: $PROXY_URL_FOR_DOCKER"
    PROXY_URL="$PROXY_URL_FOR_DOCKER" docker compose up -d
else
    docker compose up -d
fi
cd "$SCRIPT_DIR"

# Даём сервисам время подняться
echo "Ожидаю WebRAgent и Qdrant…"
for attempt in $(seq 1 60); do
    if curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:5000/auth/login >/dev/null 2>&1 &&
       curl --noproxy '*' -fsS --max-time 2 http://127.0.0.1:6333/readyz >/dev/null 2>&1; then
        break
    fi
    if [[ "$attempt" == 60 ]]; then
        echo "WebRAgent или Qdrant не готовы. Проверьте docker compose logs в WebRAgent." >&2
        exit 1
    fi
    sleep 2
done

# Перед стартом приложения убеждаемся, что база знаний залита полностью.
case "$RUN_MODE" in
    talk|voice|voice-fast|web|gui)
        kb_verify_and_fix || {
            echo "Базу знаний МИРЭА не удалось восстановить; останавливаю запуск." >&2
            exit 1
        }
        ;;
esac

# Fish Speech запускается только в режимах, где робот говорит.
case "$RUN_MODE" in
    talk|voice|voice-fast|web|gui) start_fish_speech || { echo "Fish Speech не готов; прекращаю запуск вместо переключения на другой голос." >&2; exit 1; }; start_rerank ;;
esac

# 5. Запуск приложения
# Если задан прокси — экспортируем его в окружение (requests в приложении и
# Ollama подхватят HTTP_PROXY/HTTPS_PROXY автоматически).
if [ -n "$PROXY" ]; then
    export HTTP_PROXY="$PROXY"
    export HTTPS_PROXY="$PROXY"
    export ALL_PROXY="$PROXY"
    export NO_PROXY="localhost,127.0.0.1,::1,searxng,qdrant,mongodb,app"
fi

if [ "$RUN_MODE" = "voice" ]; then
    # --- Режим голосового ассистента (с подтверждением) ---
    echo ""
    echo "[5/5] Активация окружения '$MIC_ENV_NAME' (голосовой ассистент)..."
    activate_valera_env "$MIC_ENV_NAME"

    echo ""
    echo "[5/5] Запуск voice_assistant.py ${EXTRA_ARGS}..."
    cd "$SCRIPT_DIR"
    env ${ASR_GPU:+CUDA_VISIBLE_DEVICES=$ASR_GPU} python voice_assistant.py $EXTRA_ARGS
elif [ "$RUN_MODE" = "voice-fast" ]; then
    # --- Режим голосового ассистента (без подтверждения) ---
    echo ""
    echo "[5/5] Активация окружения '$MIC_ENV_NAME' (голосовой ассистент, fast)..."
    activate_valera_env "$MIC_ENV_NAME"

    echo ""
    echo "[5/5] Запуск voice_assistant.py --no-confirm ${EXTRA_ARGS}..."
    cd "$SCRIPT_DIR"
    env ${ASR_GPU:+CUDA_VISIBLE_DEVICES=$ASR_GPU} python voice_assistant.py --no-confirm $EXTRA_ARGS
elif [ "$RUN_MODE" = "web" ]; then
    # --- Веб-пульт: сайт вместо консоли и настольного GUI ---
    echo ""
    echo "[5/5] Активация окружения '$MIC_ENV_NAME' (веб-пульт)..."
    activate_valera_env "$MIC_ENV_NAME"

    # Порт/адрес можно переопределить флагами --web-port / --web-host
    WEB_PORT="$WEB_PORT_DEFAULT"
    WEB_HOST="127.0.0.1"
    if [[ "$EXTRA_ARGS" == *"--web-port"* ]]; then
        WEB_PORT="$(echo "$EXTRA_ARGS" | sed -n 's/.*--web-port[ =]\?\([0-9]*\).*/\1/p')"
        EXTRA_ARGS="$(echo "$EXTRA_ARGS" | sed 's/--web-port[ =]\?[0-9]*//')"
    fi
    if [[ "$EXTRA_ARGS" == *"--web-host"* ]]; then
        WEB_HOST="$(echo "$EXTRA_ARGS" | sed -n 's/.*--web-host[ =]\?\([^ ]*\).*/\1/p')"
        EXTRA_ARGS="$(echo "$EXTRA_ARGS" | sed 's/--web-host[ =]\?[^ ]*//')"
    fi

    echo ""
    echo "[5/5] Запуск веб-пульта Валеры на http://${WEB_HOST}:${WEB_PORT}..."
    echo "  Откройте этот адрес в браузере. Интерфейс заменяет настольный GUI:"
    echo "  тумблеры функций, визуализация звука, устройства, триггеры, чаты."
    echo "  Пульт остановится вместе со стеком (Ctrl+C)."
    cd "$SCRIPT_DIR"

    # Запускаем в ФОНЕ и запоминаем PID: так cleanup() сможет его погасить,
    # а скрипт остаётся «хозяином» стека и ждёт Ctrl+C.
    env ${ASR_GPU:+CUDA_VISIBLE_DEVICES=$ASR_GPU} python voice_assistant.py --web --web-port "$WEB_PORT" --web-host "$WEB_HOST" $EXTRA_ARGS &
    APP_PID=$!
    echo "$APP_PID" > "$APP_PID_FILE"
    echo "  ✓ Веб-пульт запущен (PID $APP_PID)"

    # Ждём, пока приложение живо. Если оно упадёт — сообщаем и завершаем стек.
    wait "$APP_PID" || true
    echo ""
    echo "  ⚠️ Веб-пульт завершился — останавливаю стек."
elif [ "$RUN_MODE" = "gui" ]; then
    # --- Графический пульт: тумблеры, визуализация звука, триггеры ---
    echo ""
    echo "[5/5] Активация окружения '$MIC_ENV_NAME' (GUI)..."
    activate_valera_env "$MIC_ENV_NAME"

    echo ""
    echo "[5/5] Запуск valera_gui.py ${EXTRA_ARGS}..."
    echo "  В окне доступны: тумблеры функций, авто/ручная чувствительность,"
    echo "  визуализация звука (микрофон → шумодав → итог) и триггеры «слово → curl»."
    cd "$SCRIPT_DIR"
    env ${ASR_GPU:+CUDA_VISIBLE_DEVICES=$ASR_GPU} python valera_gui.py $EXTRA_ARGS
elif [ "$RUN_MODE" = "kb-ingest" ]; then
    # --- Загрузка базы знаний МИРЭА (быстрый путь: прямо в контейнере) -----
    # Почему НЕ по HTTP: в этом окружении VPN обрезает крупные HTTP-запросы
    # (>16 КБ), поэтому заливка через веб-интерфейс WebRAgent «виснет» на
    # больших файлах. Direct-путь читает файлы внутри контейнера и пишет в
    # Qdrant напрямую через REST (в обход loopback) — вся база (~170 файлов)
    # заливается за ~12 секунд.
    echo ""
    echo "[5/5] Заливка базы знаний в контейнере (быстрый путь)..."
    cd "$SCRIPT_DIR"
    if [ "$KB_RESET" = "1" ]; then
        kb_ingest_in_container reset || exit 1
    else
        kb_ingest_in_container || exit 1
    fi
    python3 "$SCRIPT_DIR/kb_check.py" || true
elif [ "$RUN_MODE" = "kb-check" ]; then
    # --- Только проверка полноты базы знаний (без заливки) ---
    cd "$SCRIPT_DIR"
    python3 "$SCRIPT_DIR/kb_check.py"
elif [ "$RUN_MODE" = "reset" ]; then
    # --- Сброс состояния Валеры (файлы + чаты WebRAgent) ---
    echo ""
    echo "[5/5] Активация окружения '$MIC_ENV_NAME' (reset)..."
    activate_valera_env "$MIC_ENV_NAME"

    # По умолчанию чистим и чаты (это самое полезное), но можно переопределить
    if [[ "$EXTRA_ARGS" != *"--dry-run"* ]]; then
        EXTRA_ARGS="$EXTRA_ARGS --chats"
    fi

    echo ""
    echo "[5/5] Запуск valera_reset.py ${EXTRA_ARGS}..."
    cd "$SCRIPT_DIR"
    python valera_reset.py $EXTRA_ARGS
else
    # --- Режим по умолчанию: стек работает, приложение не запускается ---
    # Раньше здесь стартовал TALK.py. Теперь мы просто ДЕРЖИМ стек живым:
    # WebRAgent, Ollama и TTS уже подняты выше, а скрипт остаётся «хозяином»
    # стека и ждёт Ctrl+C, после чего cleanup() корректно всё гасит.
    echo ""
    echo "[5/5] Режим по умолчанию: стек запущен, приложение не стартует."
    echo "  Что доступно:"
    echo "    • Веб-пульт Валера:  ./run_all.sh web"
    echo "    • Голосовой бот:     ./run_all.sh voice"
    echo "    • Настольный GUI:    ./run_all.sh gui"
    echo "  Ctrl+C — остановить весь стек."

    # Бесконечный цикл: пока пользователь не нажмёт Ctrl+C (SIGINT/SIGTERM),
    # процесс живёт и держит сервер + Ollama. sleep запускаем в фоне и ждём
    # через wait — так сигнал прерывает ожидание МГНОВЕННО (в отличие от
    # простого цикла «sleep 1», где выход задерживается до конца тика).
    while true; do
        sleep 3600 &
        wait $! 2>/dev/null || true
    done
fi

# Приложение отработало — завершаем
cleanup
} 9<&-
