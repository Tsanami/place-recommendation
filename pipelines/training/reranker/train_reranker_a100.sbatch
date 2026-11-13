#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# Дообучение кросс-энкодера BAAI/bge-reranker-v2-m3 на Slurm (1×A100 80GB).
# ПОЛНЫЙ рецепт (bf16, passage 512, эфф. батч 32) — не урезанный T4-вариант.
# Автономный: переживает перезапуск (resume по чекпоинту), сам пушит веса на HF.
#
# Замечания по Slurm:
#   • #SBATCH НЕ раскрывает $HOME и прочие env — поэтому реальные логи пишем
#     ниже через exec-redirect в $HOME/logs/ (имя с ${SLURM_JOB_ID} = %j).
#     Директивы --output/--error оставлены запасным «сырым» логом в submit-dir.
#   • --time намеренно короткий (2ч ≫ ~25-40 мин обучения) — короткие джобы
#     пролезают backfill'ом, пока узлы заняты.
#
# Запуск на кластере:   sbatch pipelines/training/reranker/train_reranker_a100.sbatch
# Синтакс-проверка:     sbatch --test-only pipelines/training/reranker/train_reranker_a100.sbatch
# ═══════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=rerank-ft
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ (всё здесь, ниже в команде — только переменные)
# ─────────────────────────────────────────────────────────────────────────
# ── ВЫБОР ПРОГОНА (train + output + HF-ревизия ходят вместе; менять втроём под источник негативов) ──
#   BM25+Gold (готов сейчас):  train_bm25gold.jsonl  → ревизия v2-bm25gold   ← текущий дефолт
#   LLM-0-3   (ждёт Kaggle):   train_llm03.jsonl     → ревизия v2-llm03
#     переопределить: TRAIN_DATA=$HOME/vk-job/train_llm03.jsonl \
#                     OUTPUT_DIR=$HOME/models/bge-reranker-msk-ft-v2llm03 \
#                     HF_REVISION=v2-llm03 sbatch pipelines/training/reranker/train_reranker_a100.sbatch
TRAIN_DATA="${TRAIN_DATA:-$HOME/place-recommendation/artifacts/training/reranker/v2/train_bm25gold.jsonl}"   # вход {query,pos,neg}
MODEL="${MODEL:-BAAI/bge-reranker-v2-m3}"
OUTPUT_DIR="${OUTPUT_DIR:-$HOME/models/bge-reranker-msk-ft-v2bm25gold}"  # веса+чекпоинты в $HOME (переживают узел)
CACHE_PATH="${CACHE_PATH:-$HOME/.cache/flagemb_$(basename "$OUTPUT_DIR")}"  # кэш токенизации, уникальный на прогон (от OUTPUT_DIR)

VENV="${VENV:-$HOME/venvs/flagembedding}"                       # venv с FlagEmbedding
TRANSFORMERS_PIN="4.46.3"                                       # пин! на 5.x убран overwrite_output_dir

# гиперпараметры (полный A100-рецепт)
LR="6e-5"
EPOCHS="2"
GROUP_SIZE="8"                 # 1 pos + 7 neg
QUERY_MAX_LEN="128"
PASSAGE_MAX_LEN="512"
PER_DEVICE_BS="8"              # эфф. батч = PER_DEVICE_BS * GRAD_ACCUM * 1 GPU = 32
GRAD_ACCUM="4"
MAX_GRAD_NORM="1.0"
SEED="42"
WARMUP_RATIO="0.1"
LOGGING_STEPS="20"
SAVE_STEPS="50"                # частые чекпоинты → тонкая гранулярность resume
SAVE_TOTAL_LIMIT="2"           # держим 2 последних (диск не пухнет)
# gradient_checkpointing НЕ используем — на 80 ГБ памяти хватает, так быстрее.

# HuggingFace-пуш весов
HF_REPO="Tsanami/bge-reranker-msk-ft"
HF_REVISION="${HF_REVISION:-v2-bm25gold}"   # отдельная ревизия/ветка — НЕ затирать тег v1 (и v2-llm03)!
# токен ожидается в env: HF_TOKEN

# ─────────────────────────────────────────────────────────────────────────
# Логи в $HOME/logs (%j = job id). #SBATCH не умеет $HOME, поэтому redirect тут.
# ─────────────────────────────────────────────────────────────────────────
mkdir -p "$HOME/logs"
JOB_ID="${SLURM_JOB_ID:-manual}"
LOG_OUT="$HOME/logs/rerank_${JOB_ID}.out"
LOG_ERR="$HOME/logs/rerank_${JOB_ID}.err"
exec >>"$LOG_OUT" 2>>"$LOG_ERR"

START_TS=$(date +%s)
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] Старт джоба ${JOB_ID} на $(hostname)"
echo "  train_data = $TRAIN_DATA"
echo "  output_dir = $OUTPUT_DIR"
echo "  модель     = $MODEL"

# ─────────────────────────────────────────────────────────────────────────
# ПРОВЕРКИ ДО ЗАНЯТИЯ GPU (падаем быстро и внятно, не тратя очередь/карту)
# ─────────────────────────────────────────────────────────────────────────
# 1) входной файл существует и НЕ пустой
if [[ ! -s "$TRAIN_DATA" ]]; then
  echo "[FATAL] Входной файл отсутствует или пуст: $TRAIN_DATA" >&2
  echo "        Собери его (build_triplets.py / 01b_neg_bm25_gold.py) и повтори." >&2
  exit 1
fi
echo "  строк в train: $(wc -l < "$TRAIN_DATA")"

# 2) HF-токен задан (иначе обучимся, а запушить не сможем — ловим заранее)
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "[FATAL] Не задан HF_TOKEN (нужен для пуша весов на $HF_REPO)." >&2
  exit 1
fi

# 3) venv для FlagEmbedding
if [[ ! -f "$VENV/bin/activate" ]]; then
  echo "[FATAL] venv не найден: $VENV/bin/activate" >&2
  echo "        Создай venv с FlagEmbedding и transformers==$TRANSFORMERS_PIN." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# 3b) train — ВАЛИДНЫЙ JSONL. Ловит обрыв scp/rsync (усечённая строка): иначе узнаешь
# об этом только на GPU через datasets.DatasetGenerationError.
python - "$TRAIN_DATA" <<'PY' || { echo "[FATAL] Битый JSONL — перезалей файл (rsync -avP --checksum) и сверь md5." >&2; exit 1; }
import json, sys
p, n = sys.argv[1], 0
try:
    with open(p, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except Exception as e:
                print(f"[FATAL] {p}: строка {i} не парсится: {e}", file=sys.stderr)
                sys.exit(1)
            n = i
except UnicodeDecodeError as e:
    print(f"[FATAL] {p}: файл повреждён — обрыв передачи? ({e})", file=sys.stderr)
    sys.exit(1)
print(f"  JSONL валиден: {n} строк")
PY

# 4) пин transformers (на 5.x падает FlagEmbedding: удалён overwrite_output_dir)
TF_VER="$(python -c 'import transformers; print(transformers.__version__)' 2>/dev/null || echo none)"
if [[ "$TF_VER" != "$TRANSFORMERS_PIN" ]]; then
  echo "[WARN] transformers=$TF_VER != $TRANSFORMERS_PIN — ставлю пин (без -U)"
  pip install "transformers==$TRANSFORMERS_PIN" \
    || { echo "[FATAL] не удалось поставить transformers==$TRANSFORMERS_PIN" >&2; exit 1; }
fi
python -c 'import FlagEmbedding' 2>/dev/null \
  || { echo "[FATAL] FlagEmbedding не установлен в venv $VENV" >&2; exit 1; }
python -c 'import huggingface_hub' 2>/dev/null \
  || { echo "[FATAL] huggingface_hub не установлен в venv $VENV" >&2; exit 1; }

# ─────────────────────────────────────────────────────────────────────────
# GPU: единственная карта видима явно (проектная ловушка — иначе DataParallel)
# ─────────────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES=0
mkdir -p "$OUTPUT_DIR" "$CACHE_PATH"

# resume: если в output_dir есть checkpoint-* — продолжаем с последнего
RESUME_ARGS=()
last_ckpt="$(ls -d "$OUTPUT_DIR"/checkpoint-* 2>/dev/null | sort -V | tail -n1 || true)"
if [[ -n "$last_ckpt" ]]; then
  echo "[RESUME] Найден чекпоинт: $last_ckpt — продолжаю обучение."
  RESUME_ARGS=(--resume_from_checkpoint "$last_ckpt")
fi

# ─────────────────────────────────────────────────────────────────────────
# ОБУЧЕНИЕ (плейн python -m, НЕ torchrun; одна карта → без DataParallel)
# ─────────────────────────────────────────────────────────────────────────
echo "[$(date '+%F %T')] Запуск обучения (эфф. батч = $((PER_DEVICE_BS*GRAD_ACCUM)))..."
python -m FlagEmbedding.finetune.reranker.encoder_only.base \
  --model_name_or_path "$MODEL" \
  --train_data "$TRAIN_DATA" \
  --cache_path "$CACHE_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --learning_rate "$LR" \
  --num_train_epochs "$EPOCHS" \
  --per_device_train_batch_size "$PER_DEVICE_BS" \
  --gradient_accumulation_steps "$GRAD_ACCUM" \
  --train_group_size "$GROUP_SIZE" \
  --query_max_len "$QUERY_MAX_LEN" \
  --passage_max_len "$PASSAGE_MAX_LEN" \
  --pad_to_multiple_of 8 \
  --bf16 \
  --max_grad_norm "$MAX_GRAD_NORM" \
  --seed "$SEED" \
  --dataloader_drop_last True \
  --warmup_ratio "$WARMUP_RATIO" \
  --logging_steps "$LOGGING_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --overwrite_output_dir \
  "${RESUME_ARGS[@]}"

echo "[$(date '+%F %T')] Обучение завершено. Веса: $OUTPUT_DIR"

# происхождение триплетов (документ места, документ судьи) — едет в ревизию HF вместе с весами
if [[ -s "${TRAIN_DATA}.meta.json" ]]; then
  cp "${TRAIN_DATA}.meta.json" "$OUTPUT_DIR/train_data_meta.json"
else
  echo "[WARN] нет ${TRAIN_DATA}.meta.json — в ревизии не будет записано, на каком документе учились" >&2
fi

# ─────────────────────────────────────────────────────────────────────────
# ПУШ на HF: upload_folder (не upload_file) в ревизию v2-llm03, тег v1 не трогаем
# ─────────────────────────────────────────────────────────────────────────
echo "[$(date '+%F %T')] Пуш весов на $HF_REPO@$HF_REVISION ..."
export OUTPUT_DIR HF_REPO HF_REVISION
if python - <<'PY'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo, rev, folder = os.environ["HF_REPO"], os.environ["HF_REVISION"], os.environ["OUTPUT_DIR"]
api.create_repo(repo, repo_type="model", exist_ok=True)
# отдельная ветка/ревизия — main и тег v1 остаются нетронутыми
api.create_branch(repo, branch=rev, exist_ok=True)
api.upload_folder(
    folder_path=folder, repo_id=repo, repo_type="model", revision=rev,
    commit_message="reranker v2-llm03: LLM-0-3 hard negatives, bf16 A100 (passage512, eff_batch32)",
    ignore_patterns=["checkpoint-*", "cache/*", "*.log"],   # чекпоинты/кэш не заливаем
)
print(f"[OK] Запушено: {repo} (revision={rev})")
PY
then
  PUSH_MSG="запушено на $HF_REPO@$HF_REVISION"
else
  PUSH_MSG="ПУШ НЕ УДАЛСЯ — веса целы локально в $OUTPUT_DIR (запушить вручную)"
  echo "[WARN] $PUSH_MSG" >&2
fi

# ─────────────────────────────────────────────────────────────────────────
# ИТОГ
# ─────────────────────────────────────────────────────────────────────────
ELAPSED=$(( $(date +%s) - START_TS ))
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] ГОТОВО за $((ELAPSED/60)) мин $((ELAPSED%60)) сек"
echo "  веса     : $OUTPUT_DIR"
echo "  HF       : $PUSH_MSG"
echo "  логи     : $LOG_OUT | $LOG_ERR"
echo "════════════════════════════════════════════════════════════════"
