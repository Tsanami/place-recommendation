#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# LLM-судья 0-3 на кластере: Qwen2.5-72B-Instruct-AWQ через vLLM (1×A100 80GB).
# Строит judge_cache_qwen72b.jsonl из judge_tasks.jsonl, затем собирает train.
# 72B ≈ класс Groq-70b-эталона → лучший по качеству судья для llm03-арки абляции.
# Автономный: resume по кэшу (инкрементальная запись), переживает перезапуск.
#
# Судейскую логику НЕ дублируем — зовём общий pipelines/evaluation/judge/judge_local_kaggle.py
# (это универсальный vLLM-судья: работает и на T4/Kaggle, и на A100 — просто другие флаги).
#
# Запуск:            sbatch pipelines/evaluation/judge/judge_qwen72b_a100.sbatch
# Синтакс-проверка:  sbatch --test-only pipelines/evaluation/judge/judge_qwen72b_a100.sbatch
# ═══════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=judge-72b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=06:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ
# ─────────────────────────────────────────────────────────────────────────
REPO="${REPO:-$HOME/place-recommendation}"
TASKS="${TASKS:-$REPO/artifacts/training/judge/tasks_train_thin.jsonl}"
RUN_DIR="${RUN_DIR:-$REPO/artifacts/evaluation/runs/${EXP_ID:?задай EXP_ID (напр. EXP_ID=EXP-031): выход пишется в artifacts/evaluation/runs/<EXP_ID>}}"                       # выгрузка 01 --export-tasks
CRITERIA="${CRITERIA:-$REPO/configs/evaluation/gold_criteria.md}"                 # единая шкала train==eval
META="${META:-$REPO/artifacts/indexes/jina-clip-v2/places_metadata.csv}"    # для сборки train (text_block)
OUT="${OUT:-$RUN_DIR/labels.jsonl}"                  # кэш оценок {q,pid,g}
TRAIN_OUT="${TRAIN_OUT:-$RUN_DIR/train_llm03.jsonl}"       # итоговый train (FlagEmbedding)
DOC="${DOC:-reranker}"             # документ места в триплетах (src/place_search/documents/place_cards): reranker = прод; raw = как v1–v3

VENV="${VENV:-$HOME/venvs/vllm}"          # ОТДЕЛЬНЫЙ venv c vllm (НЕ FlagEmbedding — конфликт transformers!)
MODEL="${MODEL:-Qwen/Qwen2.5-72B-Instruct-AWQ}"   # int4 ~40 ГБ → влезает в A100 80GB
CHUNK="${CHUNK:-15}"                       # 72B сильный → 15 карточек/промпт (как у 70b-эталона)
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
BATCH_PROMPTS="${BATCH_PROMPTS:-2000}"     # лог+запись кэша каждые N промптов
OFFLINE="${OFFLINE:-0}"                    # 1 = не ходить в интернет (модель предзагружена на login-узле)

# ─────────────────────────────────────────────────────────────────────────
# Логи в $HOME/logs (%j). #SBATCH не раскрывает $HOME → redirect тут.
# ─────────────────────────────────────────────────────────────────────────
mkdir -p "$HOME/logs"
JOB_ID="${SLURM_JOB_ID:-manual}"
LOG_OUT="$HOME/logs/judge72b_${JOB_ID}.out"
LOG_ERR="$HOME/logs/judge72b_${JOB_ID}.err"
exec >>"$LOG_OUT" 2>>"$LOG_ERR"

START_TS=$(date +%s)
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] Старт джоба ${JOB_ID} на $(hostname)"
echo "  модель = $MODEL"
echo "  tasks  = $TASKS"
echo "  out    = $OUT"

# ─────────────────────────────────────────────────────────────────────────
# ПРОВЕРКИ ДО ЗАНЯТИЯ GPU
# ─────────────────────────────────────────────────────────────────────────
if [[ ! -s "$TASKS" ]]; then
  echo "[FATAL] Нет/пуст файл задач: $TASKS (сделай 01 --export-tasks)" >&2
  exit 1
fi
echo "  пар в tasks: $(wc -l < "$TASKS")"

if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "[FATAL] venv не найден: $VENV/bin/activate" >&2
  echo "        Нужен ОТДЕЛЬНЫЙ venv c vllm (не FlagEmbedding-окружение)." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

python -c 'import vllm' 2>/dev/null \
  || { echo "[FATAL] vllm не установлен в venv $VENV (pip install vllm)" >&2; exit 1; }
python -c 'import openai' >/dev/null 2>&1 || true   # openai не нужен, судья локальный

[[ -f "$CRITERIA" ]] || echo "[WARN] Нет $CRITERIA — судья пойдёт с дефолтной шкалой (train≠eval критерии)."

# ─────────────────────────────────────────────────────────────────────────
# GPU: одна карта; при air-gapped узле включи OFFLINE=1 (модель предзагрузи на login-узле:
#   python -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL')")
# ─────────────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES=0
if [[ "$OFFLINE" == "1" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "  режим OFFLINE: беру модель только из кэша HF"
fi

# flashinfer 0.6.x JIT-компилирует ядро сэмплинга и падает на CCCL/CUB 3.x
# (BlockAdjacentDifference::FlagHeads удалён) → используем родной сэмплер vLLM.
# Мы судим с temperature=0 (жадный выбор), top-k/top-p не нужен — потерь нет.
export VLLM_USE_FLASHINFER_SAMPLER=0

cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines

# ─────────────────────────────────────────────────────────────────────────
# СУДЕЙСТВО (vLLM 72B-AWQ, TP=1, CUDA-графы вкл — A100 их тянет; resume по кэшу)
# ─────────────────────────────────────────────────────────────────────────
echo "[$(date '+%F %T')] Запуск судьи (vLLM $MODEL)..."
python pipelines/evaluation/judge/judge_local_kaggle.py \
  --tasks "$TASKS" \
  --out "$OUT" \
  --criteria "$CRITERIA" \
  --model "$MODEL" \
  --tensor-parallel 1 \
  --cuda-graphs \
  --max-model-len "$MAX_MODEL_LEN" \
  --chunk "$CHUNK" \
  --batch-prompts "$BATCH_PROMPTS"

echo "[$(date '+%F %T')] Судейство завершено. Кэш: $OUT ($(wc -l < "$OUT") оценок)"

# ─────────────────────────────────────────────────────────────────────────
# СБОРКА TRAIN (CPU, дёшево; не фатально — при сбое соберёшь build_triplets вручную)
# ─────────────────────────────────────────────────────────────────────────
if python pipelines/training/triplets/build_triplets.py --tasks "$TASKS" --grades "$OUT" --meta "$META" \
      --doc "$DOC" --out "$TRAIN_OUT" --out-debug "${TRAIN_OUT%.jsonl}_debug.jsonl"; then
  TRAIN_MSG="собран: $TRAIN_OUT ($(wc -l < "$TRAIN_OUT") триплетов)"
else
  TRAIN_MSG="СБОРКА НЕ УДАЛАСЬ — кэш цел ($OUT), собери build_triplets.py вручную"
  echo "[WARN] $TRAIN_MSG" >&2
fi

# ─────────────────────────────────────────────────────────────────────────
# ИТОГ
# ─────────────────────────────────────────────────────────────────────────
ELAPSED=$(( $(date +%s) - START_TS ))
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] ГОТОВО за $((ELAPSED/60)) мин"
echo "  judge-кэш : $OUT"
echo "  train     : $TRAIN_MSG"
echo "  логи      : $LOG_OUT"
echo "════════════════════════════════════════════════════════════════"
