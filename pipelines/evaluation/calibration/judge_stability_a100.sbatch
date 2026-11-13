#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# ЗАМЕР ШУМА судьи на 200-парном срезе (Qwen2.5-72B-AWQ, 1×A100), БЕЗ пересуда всех 6700.
#
#   • САМО-СОГЛАСИЕ: базовый срез судится N_REPEAT раз (temp=0) → run1/run2/run3.
#     Прогоны — ОТДЕЛЬНЫЕ процессы (модель грузится заново) → честный кросс-процессный
#     тест воспроизводимости жадного декодинга (а не «один llm.chat подряд»).
#   • ORDER-BIAS: переставленный срез судится 1 раз → perm.jsonl.
#
# Режим судьи = КАК В ПРОДЕ (CoT, chunk=8, max_tokens=3000, gold_criteria.md) — меряем шум
# именно того судьи, что пойдёт на полный пул. Каждый прогон — в СВОЙ файл (resume в
# judge_local пропустил бы уже сделанное → 2-й прогон был бы пустым).
#
# Пути изолированы по JOB_ID → повторный сабмит не затирает и не «доедает» прошлый.
#
# Порядок (login-узел, до sbatch):
#   python pipelines/evaluation/calibration/make_stability_subset.py --tasks judge_tasks_gold.jsonl \
#       --out-base judge_tasks_gold_200 --n-queries 10 --per-query 20 --seed 42
#   sbatch pipelines/evaluation/calibration/judge_stability_a100.sbatch
# После (на Mac, скачав $OUTDIR/*.jsonl):
#   python pipelines/evaluation/calibration/judge_agreement.py --runs run1.jsonl run2.jsonl run3.jsonl --perm perm.jsonl
# ═══════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=judge-stab-72b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err

set -euo pipefail

REPO="${REPO:-$HOME/place-recommendation}"
SUBSET="${SUBSET:-$REPO/artifacts/evaluation/runs/EXP-017/judge_tasks_gold_200.jsonl}"           # базовый срез (порядок ранга)
SUBSET_PERM="${SUBSET_PERM:-$REPO/artifacts/evaluation/runs/EXP-017/judge_tasks_gold_200_perm.jsonl}"  # переставленный срез
N_REPEAT="${N_REPEAT:-3}"                                      # прогонов само-согласия
CRITERIA="${CRITERIA:-$REPO/configs/evaluation/gold_criteria.md}"

# Режим судьи — как в проде (CoT). Меняешь на COT=0 → меняй OUTDIR (не мешать CoT и не-CoT!).
COT="${COT:-1}"
if [[ "$COT" == "1" ]]; then
  CHUNK="${CHUNK:-8}"; MAX_TOKENS="${MAX_TOKENS:-3000}"; COT_FLAG="--cot"
else
  CHUNK="${CHUNK:-15}"; MAX_TOKENS="${MAX_TOKENS:-512}"; COT_FLAG=""
fi

VENV="${VENV:-$HOME/venvs/vllm}"
MODEL="${MODEL:-Qwen/Qwen2.5-72B-Instruct-AWQ}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
BATCH_PROMPTS="${BATCH_PROMPTS:-150}"

mkdir -p "$HOME/logs"
JOB_ID="${SLURM_JOB_ID:-manual}"
OUTDIR="${OUTDIR:-$REPO/artifacts/evaluation/runs/${EXP_ID:-stability_${JOB_ID}}}"                  # изоляция по джобе → нет resume-коллизий
LOG_OUT="$HOME/logs/judge_stab72b_${JOB_ID}.out"
LOG_ERR="$HOME/logs/judge_stab72b_${JOB_ID}.err"
exec >>"$LOG_OUT" 2>>"$LOG_ERR"

START_TS=$(date +%s)
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] Старт замера шума судьи ${JOB_ID} на $(hostname)"
echo "  модель=$MODEL  CoT=$COT  chunk=$CHUNK  max_tokens=$MAX_TOKENS  N_REPEAT=$N_REPEAT"
echo "  срез=$SUBSET  perm=$SUBSET_PERM  → $OUTDIR"

# ── fail-fast ДО GPU
[[ -s "$SUBSET" ]]      || { echo "[FATAL] нет/пуст $SUBSET (make_stability_subset.py)" >&2; exit 1; }
[[ -s "$SUBSET_PERM" ]] || { echo "[FATAL] нет/пуст $SUBSET_PERM" >&2; exit 1; }
[[ -f "$CRITERIA" ]]    || { echo "[FATAL] нет $CRITERIA" >&2; exit 1; }
[[ -f "$VENV/bin/activate" ]] || { echo "[FATAL] venv не найден: $VENV/bin/activate" >&2; exit 1; }
# venv ПЕРВЫМ (в базовом окружении узла python нет → гейты ниже упадут «command not found»)
# shellcheck disable=SC1091
source "$VENV/bin/activate"
command -v python >/dev/null 2>&1 || { echo "[FATAL] python нет после активации venv" >&2; exit 1; }
python -c 'import vllm' 2>/dev/null || { echo "[FATAL] vllm не в venv $VENV" >&2; exit 1; }
for F in "$SUBSET" "$SUBSET_PERM"; do
  python - "$F" <<'PY' || { echo "[FATAL] невалидный JSONL: см. выше" >&2; exit 1; }
import json,sys
n=0
for ln in open(sys.argv[1], encoding="utf-8"):
    ln=ln.strip()
    if not ln: continue
    d=json.loads(ln); assert {"query","pid","brief"} <= set(d); n+=1
print(f"  [gate] {sys.argv[1]}: {n} строк валидны")
PY
done

export CUDA_VISIBLE_DEVICES=0
export VLLM_USE_FLASHINFER_SAMPLER=0     # flashinfer JIT падает на CCCL/CUB 3.x; temp=0 → родной сэмплер
mkdir -p "$OUTDIR"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines

run_judge () {  # $1=tasks  $2=out
  python pipelines/evaluation/judge/judge_local_kaggle.py \
    --tasks "$1" --out "$2" --criteria "$CRITERIA" \
    --model "$MODEL" --tensor-parallel 1 --cuda-graphs \
    --max-model-len "$MAX_MODEL_LEN" --chunk "$CHUNK" \
    --max-tokens "$MAX_TOKENS" --batch-prompts "$BATCH_PROMPTS" $COT_FLAG
}

# ── САМО-СОГЛАСИЕ: N отдельных процессов (модель грузится заново каждый раз)
for i in $(seq 1 "$N_REPEAT"); do
  echo "[$(date '+%F %T')] само-согласие: прогон $i/$N_REPEAT → $OUTDIR/run${i}.jsonl"
  run_judge "$SUBSET" "$OUTDIR/run${i}.jsonl"
done

# ── ORDER-BIAS: переставленный срез, 1 прогон
echo "[$(date '+%F %T')] order-bias: перестановка → $OUTDIR/perm.jsonl"
run_judge "$SUBSET_PERM" "$OUTDIR/perm.jsonl"

ELAPSED=$(( $(date +%s) - START_TS ))
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] ГОТОВО за $((ELAPSED/60)) мин. Файлы в $OUTDIR:"
ls -la "$OUTDIR"
echo "Анализ (на Mac):"
echo "  python pipelines/evaluation/calibration/judge_agreement.py --runs $OUTDIR/run1.jsonl $OUTDIR/run2.jsonl $OUTDIR/run3.jsonl --perm $OUTDIR/perm.jsonl"
echo "════════════════════════════════════════════════════════════════"
