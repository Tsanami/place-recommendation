#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# GOLD-судья 0-3 на кластере: Qwen2.5-72B-Instruct-AWQ через vLLM (1×A100 80GB).
# Пересуживает ВЕСЬ gold-пул на gold_criteria.md.
#
# CoT ПО УМОЛЧАНИЮ (COT=1): судья возвращает {idx:{parsing,reasoning,score}} — разбор
# тип/подтип/удобства ДО балла (см. «Формат ответа» в gold_criteria.md). Бьёт по шуму
# судьи на 2↔3. Финал → judge_cache_goldcrit_qwen72b_cot.jsonl; reasoning → сайдкар
# <OUT_BYTEXT>.cot.jsonl (аудит «почему такой балл»). COT=0 → старый плоский {idx:score}.
#
# Отличие от judge_qwen72b_a100.sbatch (train): БЕЗ build_triplets — это eval.
# Вход — плоские задачи judge_tasks_gold.jsonl (из pipelines/evaluation/judge/gold_pool_to_tasks.py),
# судейскую логику НЕ дублируем (общий pipelines/evaluation/judge/judge_local_kaggle.py).
#
# КЛЮЧ КЭША: judge_local пишет q=<текст запроса>, а 07 читает gold по qid →
# после судейства РЕМАП текст→qid (шаг ниже) в финальный кэш.
#
# Порядок (login-узел, до sbatch):
#   # brief = документ для судьи (src/place_search/documents/place_cards: обогащённый, 2000 симв; --doc thin — исторический):
#   python pipelines/evaluation/judge/gold_pool_to_tasks.py \
#       --pool data/gold/gold_set/legacy_pools/gold_pool_full_goldcrit.jsonl \
#       --queries data/gold/gold_set/gold_queries.jsonl --out judge_tasks_gold.jsonl
#   sbatch pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch
#
# Синтакс-проверка:  sbatch --test-only pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch
# ═══════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=judge-gold-72b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ (переопределяются env перед sbatch: VAR=... sbatch ...)
# ─────────────────────────────────────────────────────────────────────────
REPO="${REPO:-$HOME/place-recommendation}"
TASKS="${TASKS:-$REPO/artifacts/evaluation/judge/gold/tasks_full100.jsonl}"                       # из gold_pool_to_tasks.py
QUERIES="${QUERIES:-$REPO/data/gold/gold_set/gold_queries.jsonl}"       # qid↔query для ремапа
CRITERIA="${CRITERIA:-$REPO/configs/evaluation/gold_criteria.md}"                       # ЦЕЛЬ: пересуд на этой рубрике

# CoT-режим по умолчанию ВКЛ (судья разбирает тип/подтип/удобства ДО балла — «Формат ответа» в рубрике).
# COT=0 → старый плоский {idx:score}. При смене режима МЕНЯЙ имена кэшей (не мешать CoT и не-CoT оценки!).
COT="${COT:-1}"
RUN_DIR="${RUN_DIR:-$REPO/artifacts/evaluation/runs/${EXP_ID:?задай EXP_ID (напр. EXP_ID=EXP-031): выход пишется в artifacts/evaluation/runs/<EXP_ID>}}"   # выход судьи — папка прогона
if [[ "$COT" == "1" ]]; then
  OUT_BYTEXT="${OUT_BYTEXT:-$RUN_DIR/labels_cot.bytext.jsonl}"       # промежуточный (q=текст, resume)
  OUT="${OUT:-$RUN_DIR/labels_cot.jsonl}"                  # финал (q=qid, ест 07 --gold-judge)
  CHUNK="${CHUNK:-8}"                                               # CoT: меньше карточек/промпт (индексы не путаются)
  MAX_TOKENS="${MAX_TOKENS:-3000}"                                  # CoT: per-place разбор → нужен запас, иначе обрыв→нули
  COT_FLAG="--cot"
else
  OUT_BYTEXT="${OUT_BYTEXT:-$RUN_DIR/labels.bytext.jsonl}"
  OUT="${OUT:-$RUN_DIR/labels.jsonl}"
  CHUNK="${CHUNK:-15}"
  MAX_TOKENS="${MAX_TOKENS:-512}"
  COT_FLAG=""
fi

VENV="${VENV:-$HOME/venvs/vllm}"                                    # venv c vllm (НЕ FlagEmbedding)
MODEL="${MODEL:-Qwen/Qwen2.5-72B-Instruct-AWQ}"                     # int4 ~40 ГБ → влезает в A100 80GB
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"                             # документ для судьи (2000 симв) × chunk + CoT
                                                                   # → худший промпт ~8.4К ток; 16384 с запасом
BATCH_PROMPTS="${BATCH_PROMPTS:-150}"              # писать кэш каждые N промптов: ранняя диагностика
                                                  # (CoT-нули видно сразу) + resume при обрыве (не 1 llm.chat на всё)
OFFLINE="${OFFLINE:-0}"

# ─────────────────────────────────────────────────────────────────────────
# Логи в $HOME/logs (#SBATCH не раскрывает $HOME → redirect тут).
# ─────────────────────────────────────────────────────────────────────────
mkdir -p "$HOME/logs"
JOB_ID="${SLURM_JOB_ID:-manual}"
LOG_OUT="$HOME/logs/judge_gold72b_${JOB_ID}.out"
LOG_ERR="$HOME/logs/judge_gold72b_${JOB_ID}.err"
exec >>"$LOG_OUT" 2>>"$LOG_ERR"

START_TS=$(date +%s)
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] Старт GOLD-судьи ${JOB_ID} на $(hostname)"
echo "  модель   = $MODEL"
echo "  tasks    = $TASKS"
echo "  criteria = $CRITERIA"
echo "  out      = $OUT (через $OUT_BYTEXT)"

# ─────────────────────────────────────────────────────────────────────────
# ПРОВЕРКИ ДО ЗАНЯТИЯ GPU (fail-fast)
# ─────────────────────────────────────────────────────────────────────────
[[ -s "$TASKS"    ]] || { echo "[FATAL] нет/пуст $TASKS (сделай gold_pool_to_tasks.py)" >&2; exit 1; }
[[ -s "$QUERIES"  ]] || { echo "[FATAL] нет/пуст $QUERIES" >&2; exit 1; }
[[ -f "$CRITERIA" ]] || { echo "[FATAL] нет $CRITERIA — пересуд ДОЛЖЕН быть на gold_criteria.md" >&2; exit 1; }
echo "  задач в tasks: $(wc -l < "$TASKS")"

# venv активируем ПЕРВЫМ: в базовом окружении узла `python` нет (он только в venv) —
# иначе python-гейты ниже падают с `python: command not found`.
[[ -f "$VENV/bin/activate" ]] || { echo "[FATAL] venv не найден: $VENV/bin/activate" >&2; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
command -v python >/dev/null 2>&1 || { echo "[FATAL] python нет даже после активации venv $VENV" >&2; exit 1; }
python -c 'import vllm' 2>/dev/null || { echo "[FATAL] vllm не в venv $VENV" >&2; exit 1; }

# валидность JSONL до GPU (битый scp/rsync ловим тут, а не на 40-й минуте) — python уже из venv
python - "$TASKS" <<'PY' || { echo "[FATAL] $TASKS не валидный JSONL" >&2; exit 1; }
import json,sys
n=0
for ln in open(sys.argv[1], encoding="utf-8"):
    ln=ln.strip()
    if not ln: continue
    d=json.loads(ln); assert {"query","pid","brief"} <= set(d); n+=1
print(f"  [gate] tasks OK: {n} строк валидны")
PY

# ─────────────────────────────────────────────────────────────────────────
# GPU: одна карта; OFFLINE=1 если узел air-gapped (модель предзагрузи на login-узле)
# ─────────────────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES=0
if [[ "$OFFLINE" == "1" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "  режим OFFLINE"
fi
# flashinfer JIT падает на CCCL/CUB 3.x; судим с temperature=0 → родной сэмплер vLLM
export VLLM_USE_FLASHINFER_SAMPLER=0

cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines

# ─────────────────────────────────────────────────────────────────────────
# СУДЕЙСТВО (vLLM 72B-AWQ, TP=1, CUDA-графы вкл; resume по OUT_BYTEXT)
# ─────────────────────────────────────────────────────────────────────────
echo "[$(date '+%F %T')] Запуск судьи (vLLM $MODEL, chunk=$CHUNK, CoT=$COT, max_tokens=$MAX_TOKENS)..."
python pipelines/evaluation/judge/judge_local_kaggle.py \
  --tasks "$TASKS" \
  --out "$OUT_BYTEXT" \
  --criteria "$CRITERIA" \
  --model "$MODEL" \
  --tensor-parallel 1 \
  --cuda-graphs \
  --max-model-len "$MAX_MODEL_LEN" \
  --chunk "$CHUNK" \
  --max-tokens "$MAX_TOKENS" \
  --batch-prompts "$BATCH_PROMPTS" \
  $COT_FLAG

echo "[$(date '+%F %T')] Судейство готово: $OUT_BYTEXT ($(wc -l < "$OUT_BYTEXT") оценок, q=текст)"

# ─────────────────────────────────────────────────────────────────────────
# РЕМАП текст→qid → финальный кэш (идемпотентно; тексты запросов уникальны)
# ─────────────────────────────────────────────────────────────────────────
echo "[$(date '+%F %T')] Ремап текст→qid → $OUT ..."
python - "$QUERIES" "$OUT_BYTEXT" "$OUT" <<'PY'
import json, sys
queries_fn, bytext_fn, out_fn = sys.argv[1], sys.argv[2], sys.argv[3]
text2qid = {}
for ln in open(queries_fn, encoding="utf-8"):
    ln = ln.strip()
    if not ln: continue
    r = json.loads(ln); text2qid[r["query"]] = r["qid"]
n_ok, n_miss, seen = 0, 0, set()
with open(out_fn, "w", encoding="utf-8") as f:
    for ln in open(bytext_fn, encoding="utf-8"):
        ln = ln.strip()
        if not ln: continue
        r = json.loads(ln)
        qid = text2qid.get(r["q"])
        if qid is None:
            n_miss += 1; continue
        k = (qid, int(r["pid"]))
        if k in seen: continue
        seen.add(k)
        f.write(json.dumps({"q": qid, "pid": int(r["pid"]), "g": int(r["g"])}) + "\n")
        n_ok += 1
print(f"  [remap] записано {n_ok} пар (q=qid); не нашли текст→qid: {n_miss}")
PY

echo "[$(date '+%F %T')] Финальный gold-кэш: $OUT ($(wc -l < "$OUT") пар)"
ELAPSED=$(( $(date +%s) - START_TS ))
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] ГОТОВО за $((ELAPSED/60)) мин"
echo "  gold-кэш (для 07 --gold-judge): $OUT"
echo "  промежуточный (q=текст, resume): $OUT_BYTEXT"
echo "  логи: $LOG_OUT"
echo "════════════════════════════════════════════════════════════════"
