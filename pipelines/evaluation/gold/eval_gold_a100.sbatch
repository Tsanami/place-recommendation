#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# Пере-07 по ВСЕМ аркам абляции на A100: прод-верный документ (--doc reranker).
#
# Зачем: арки учились на СЫРОМ документе (text_block[:1500], документ raw в src/place_search/documents/place_cards),
# а боевой путь (демка) кормит их документом reranker — обогащённым
# (схлопнутые «Особенности» + Часы/Аспекты). Документы расходятся у ~90% мест пула.
# Старая таблица снята в режиме raw → этот прогон даёт ПРОД-ВЕРНЫЕ числа,
# а разница «reranker − raw» = цена train/inference skew.
#
# Пул берём ФАЙЛОМ (--pool-file): он заморожен и уже отсужен, поэтому ретривер не нужен →
# на кластере НЕ требуются jina + FAISS + BM25 и индекс целиком (artifacts/indexes, 669 МБ),
# и не возникает конфликт версий transformers (jina требует 4.44). Нужны только
# torch + transformers + pandas и places_metadata.csv ради text_block.
# Порядок строк в пуле не важен: реранкер скорит весь пул и пересортирует его целиком.
#
# ПОЛОЖИТЬ НА КЛАСТЕР (всё gitignored — везти руками, напр. rsync -avP):
#   gold_pool_full100.jsonl
#   artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl
#   data/gold/gold_set/gold_queries.jsonl
#   artifacts/indexes/jina-clip-v2/places_metadata.csv        (~62 МБ)
#   data/reference/aspects_hours_map.csv                   (нужен ТОЛЬКО для --doc reranker)
#
# Запуск:
#   sbatch pipelines/evaluation/gold/eval_gold_a100.sbatch                 # прод-документ (дефолт)
#   DOC=raw sbatch pipelines/evaluation/gold/eval_gold_a100.sbatch         # воспроизвести старую таблицу
#   ARMS="frozen v3-glm" sbatch pipelines/evaluation/gold/eval_gold_a100.sbatch    # только часть арок
# Синтакс-проверка: sbatch --test-only pipelines/evaluation/gold/eval_gold_a100.sbatch
# ═══════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=eval-gold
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
VENV="${VENV:-$HOME/venvs/vllm}"          # любой venv с torch+transformers+pandas (vllm подходит)

POOL="${POOL:-$REPO/data/gold/gold_set/gold_pool_full100.jsonl}"
JUDGE="${JUDGE:-$REPO/artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl}"
QUERIES="${QUERIES:-$REPO/data/gold/gold_set/gold_queries.jsonl}"
META="${META:-$REPO/artifacts/indexes/jina-clip-v2/places_metadata.csv}"

DOC="${DOC:-reranker}"                    # reranker (бывш. prod) = как в демке/проде; raw = формат обучения арок
REL_THR="${REL_THR:-2}"                   # порог бинарной релевантности g≥N (как в таблице)
OUTDIR="${OUTDIR:-$REPO/artifacts/evaluation/runs/${EXP_ID:?задай EXP_ID (напр. EXP_ID=EXP-031): выход пишется в artifacts/evaluation/runs/<EXP_ID>}}"
ARMS="${ARMS:-frozen v1 v2-bm25gold v2-glm v2-qwen v3-glm v3-qwen}"
HF_REPO="${HF_REPO:-Tsanami/bge-reranker-msk-ft}"
FROZEN_ID="${FROZEN_ID:-BAAI/bge-reranker-v2-m3}"

# ─────────────────────────────────────────────────────────────────────────
# Логи в $HOME/logs (#SBATCH не раскрывает $HOME → redirect тут).
# ─────────────────────────────────────────────────────────────────────────
mkdir -p "$HOME/logs" "$OUTDIR"
JOB_ID="${SLURM_JOB_ID:-manual}"
LOG_OUT="$HOME/logs/eval_gold_${JOB_ID}.out"
LOG_ERR="$HOME/logs/eval_gold_${JOB_ID}.err"
exec >>"$LOG_OUT" 2>>"$LOG_ERR"

START_TS=$(date +%s)
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] Пере-07 ${JOB_ID} на $(hostname)"
echo "  документ = $DOC   (reranker = compact+Часы/Аспекты, raw = сырой text_block)"
echo "  арки     = $ARMS"
echo "  пул      = $POOL"
echo "  судья    = $JUDGE"
echo "  выход    = $OUTDIR/ablation_${DOC}_<арка>.json"

# ─────────────────────────────────────────────────────────────────────────
# venv ПЕРВЫМ: в базовом окружении узла `python` нет → python-гейты ниже
# падали бы с «command not found» и врали про «битый файл».
# ─────────────────────────────────────────────────────────────────────────
[[ -f "$VENV/bin/activate" ]] || { echo "[FATAL] venv не найден: $VENV/bin/activate" >&2; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"
command -v python >/dev/null 2>&1 || { echo "[FATAL] нет python даже после activate $VENV" >&2; exit 1; }
python - <<'PY' || { echo "[FATAL] в venv нет torch/transformers/pandas" >&2; exit 1; }
import torch, transformers, pandas
print(f"  [gate] torch {torch.__version__} | transformers {transformers.__version__} "
      f"| cuda={torch.cuda.is_available()}")
PY

# ── входные файлы (fail-fast ДО занятия GPU) ──
for f in "$POOL" "$JUDGE" "$QUERIES" "$META"; do
  [[ -s "$f" ]] || { echo "[FATAL] нет или пуст: $f" >&2; exit 1; }
done
if [[ "$DOC" == "reranker" ]]; then
  # fail-fast ДО занятия GPU; сам модуль (src/place_search/documents/place_cards) тоже упадёт без карты, но уже на узле
  [[ -s "$REPO/data/reference/aspects_hours_map.csv" ]] \
    || { echo "[FATAL] --doc reranker требует data/reference/aspects_hours_map.csv (иначе документ не тот)" >&2; exit 1; }
fi

python - "$POOL" "$JUDGE" <<'PY' || { echo "[FATAL] битый JSONL — перезалей (rsync -avP) и сверь md5" >&2; exit 1; }
import json, sys
from collections import defaultdict
pool, judge = sys.argv[1], sys.argv[2]
per = defaultdict(int)
for ln in open(pool, encoding="utf-8"):
    if ln.strip():
        r = json.loads(ln); per[r["qid"]] += 1
sizes = sorted(set(per.values()))
n = sum(1 for ln in open(judge, encoding="utf-8") if ln.strip())
print(f"  [gate] пул: {len(per)} запросов, размеры {sizes} | judge-кэш: {n} оценок")
assert per, "пул пуст"
PY

cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

# ─────────────────────────────────────────────────────────────────────────
# ПРОГОН ПО АРКАМ (результат каждой пишется сразу → обрыв не теряет всё;
# повторный запуск пропускает уже посчитанные = resume)
# ─────────────────────────────────────────────────────────────────────────
for ARM in $ARMS; do
  if [[ "$ARM" == "frozen" ]]; then MODEL="$FROZEN_ID"; else MODEL="$HF_REPO@$ARM"; fi
  OUT="$OUTDIR/ablation_${DOC}_${ARM}.json"
  if [[ -s "$OUT" ]]; then
    echo "[$(date '+%F %T')] $ARM — уже посчитан ($OUT), пропуск"
    continue
  fi
  echo "[$(date '+%F %T')] ── арка $ARM ($MODEL) ──"
  T0=$(date +%s)
  python pipelines/evaluation/gold/07_eval_gold.py \
    --gold-judge "$JUDGE" \
    --gold-queries "$QUERIES" \
    --pool-file "$POOL" \
    --meta "$META" \
    --doc "$DOC" \
    --rel-threshold "$REL_THR" \
    --reranker "$MODEL" \
    --out "$OUT"
  echo "[$(date '+%F %T')] $ARM готова за $(( ($(date +%s) - T0) / 60 )) мин → $OUT"
done

# ─────────────────────────────────────────────────────────────────────────
# СВОДНАЯ ТАБЛИЦА (колонки как в CLAUDE.md; Δ считается от frozen)
# ─────────────────────────────────────────────────────────────────────────
echo
echo "[$(date '+%F %T')] Сводная таблица:"
python - "$OUTDIR" "$DOC" <<'PY'
import json, sys, glob, os
outdir, doc = sys.argv[1], sys.argv[2]
rows = {}
for p in glob.glob(os.path.join(outdir, f"ablation_{doc}_*.json")):
    arm = os.path.basename(p)[len(f"ablation_{doc}_"):-len(".json")]
    d = json.load(open(p, encoding="utf-8"))
    m = d["metrics"]
    rows[arm] = {"m": m, "n": d.get("n_queries", 0), "cov": d.get("coverage_top10", 0)}
if not rows:
    print("  нет результатов"); raise SystemExit
base = rows.get("frozen", {}).get("m", {})
hdr = f"| {'Арка':<13} | success@1 | =q/N | Δ vs frozen | MAP@10 | mrr@10 | prec@10 | nDCG_bin@10 | graded@10 | покрытие |"
sep = "|" + "|".join("-" * len(c) for c in hdr.split("|")[1:-1]) + "|"
lines = [hdr, sep]
for arm, r in sorted(rows.items(), key=lambda kv: -kv[1]["m"].get("map@10", 0)):
    m, n = r["m"], r["n"]
    s1 = m.get("success@1", 0)
    d1 = s1 - base.get("success@1", 0) if base else 0
    lines.append(f"| {arm:<13} | {s1:9.4f} | {round(s1*n):>4} | {d1:+11.3f} | {m.get('map@10',0):6.4f} "
                 f"| {m.get('mrr@10',0):6.4f} | {m.get('precision@10',0):7.4f} "
                 f"| {m.get('ndcg_bin@10',0):11.4f} | {m.get('ndcg_graded@10',0):9.4f} | {r['cov']:7.1%} |")
tbl = "\n".join(lines)
print(tbl)
rc = {arm: round(r["m"].get("recall@100", 0), 4) for arm, r in rows.items()}
note = (f"\nrecall@100 по аркам: {rc}\n"
        f"(должен совпадать у ВСЕХ — все реордерят один пул; если разъехался, пул подменился)\n"
        f"документ: {doc} — "
        + ("прод-верный (compact + Часы/Аспекты, как в демке)" if doc == "reranker"
           else "формат обучения арок (сырой text_block)"))
print(note)
with open(os.path.join(outdir, f"ablation_{doc}.md"), "w", encoding="utf-8") as f:
    f.write(f"# Абляция на gold — документ `{doc}`\n\n{tbl}\n{note}\n")
print(f"\nсохранено: {os.path.join(outdir, f'ablation_{doc}.md')}")
PY

ELAPSED=$(( $(date +%s) - START_TS ))
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] ГОТОВО за $((ELAPSED/60)) мин | логи: $LOG_OUT"
echo "  результаты: $OUTDIR/ablation_${DOC}_*.json + ablation_${DOC}.md"
echo "════════════════════════════════════════════════════════════════"
