#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════════════
# Стресс-набор целиком на A100: прогон демки → задачи судье → судья Llama → отчёт по кластерам.
#
#   1. pipelines/evaluation/stress/stress_run.py  — data/gold/stress/stress_queries.jsonl через place_search.service.cascade_data (CUDA):
#        вариант off (как сейчас) для всех запросов, вариант on (разбор «что + где») —
#        где место распознано. Печатает до/после для «шаурма у чистых прудов/у покровки».
#   2. pipelines/evaluation/stress/stress_tasks.py — только недостающие пары «запрос — место» (gold-кэш Llama
#        покрывает контроль и «близнецов» gold) + 100 повторных gold-пар на дрейф судьи.
#   3. pipelines/evaluation/judge/judge_local_kaggle.py — Llama-3.3-70B-AWQ, CoT, gold_criteria.md (тот же судья,
#        что во всех таблицах). Свой кэш STRESS_CACHE (q=текст) — resume по нему.
#   4. pipelines/evaluation/stress/stress_report.py — research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json + research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters_numbers.md.
#
# Два окружения: STRESS_VENV (jina-clip-v2 → transformers 4.44, faiss, BM25, pymorphy3;
# СОЗДАЁТСЯ САМ при первом запуске из pipelines/evaluation/stress/stress_requirements.txt, нужен интернет на узле)
# и VLLM_VENV (судья, как в judge_gold_qwen72b_a100.sbatch).
#
# ПЕРЕНЕСТИ НА КЛАСТЕР (с мака: bash tools/cluster_sync.sh to <user@host>):
#   весь код репо (src/, pipelines/, configs/ — в т.ч. configs/evaluation/gold_criteria.md),
#   данные через dvc pull: data/gold/stress/stress_queries.jsonl, data/reference/{gazetteer.json,geo_map.csv,
#   aspects_hours_map.csv,photo_map.csv},
#   artifacts/indexes/jina-clip-v2/{faiss_text.index,faiss_photo_mean.index,places_metadata.csv,bm25_cache.pkl},
#   artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl, data/gold/gold_set/gold_queries.jsonl
#
# Запуск (из любой папки; REPO — где лежит код):
#   SMOKE=1 sbatch pipelines/evaluation/stress/stress_a100.sbatch   # пробный: 3 запроса, без судьи
#   sbatch pipelines/evaluation/stress/stress_a100.sbatch            # весь набор (~10-20 мин прогон + ~1 ч судья)
# Повторный запуск продолжает с места обрыва (прогоны и кэш судьи дописываются).
# Синтакс-проверка: sbatch --test-only pipelines/evaluation/stress/stress_a100.sbatch
# ═══════════════════════════════════════════════════════════════════════════
#SBATCH --job-name=stress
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
STRESS_VENV="${STRESS_VENV:-$HOME/venvs/stress}"      # jina-окружение (создаётся само)
VLLM_VENV="${VLLM_VENV:-$HOME/venvs/vllm}"            # судья
MODEL="${MODEL:-casperhansen/llama-3.3-70b-instruct-awq}"
CRITERIA="${CRITERIA:-$REPO/configs/evaluation/gold_criteria.md}"
GOLD_CACHE="${GOLD_CACHE:-$REPO/artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl}"
GOLD_QUERIES="${GOLD_QUERIES:-$REPO/data/gold/gold_set/gold_queries.jsonl}"
RERANKER="${RERANKER:-v3-glm}"
SMOKE="${SMOKE:-0}"                  # 1 = 3 запроса (s000 контроль + ваши два про шаурму), без судьи
SMOKE_JUDGE="${SMOKE_JUDGE:-0}"      # 1 = в пробном режиме всё-таки поднять судью (лишние ~5 мин)
CHUNK="${CHUNK:-8}"                  # CoT: 8 карточек на промпт (как gold-пересуд)
MAX_TOKENS="${MAX_TOKENS:-3000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
BATCH_PROMPTS="${BATCH_PROMPTS:-150}"
OFFLINE="${OFFLINE:-0}"              # 1 = узел без интернета (модели и venv подготовить заранее)

if [[ "$SMOKE" == "1" ]]; then
  RUN_DIR="${RUN_DIR:-$REPO/artifacts/evaluation/runs/stress_smoke}"
  STRESS_CACHE="${STRESS_CACHE:-$RUN_DIR/judge_smoke_bytext.jsonl}"
  OUT_JSON="${OUT_JSON:-$RUN_DIR/problem_clusters.json}"
  OUT_MD="${OUT_MD:-$RUN_DIR/problem_clusters_numbers.md}"
  RUN_ARGS=(--qids "s000,s052,s067")
  DRIFT=2
else
  RUN_DIR="${RUN_DIR:-$REPO/artifacts/evaluation/runs/${EXP_ID:?задай EXP_ID (напр. EXP_ID=EXP-031): выход пишется в artifacts/evaluation/runs/<EXP_ID>}}"
  STRESS_CACHE="${STRESS_CACHE:-$REPO/artifacts/evaluation/judge/stress/labels/llama-3.3-70b-awq_cot.bytext.jsonl}"
  OUT_JSON="${OUT_JSON:-$RUN_DIR/problem_clusters.json}"
  OUT_MD="${OUT_MD:-$RUN_DIR/problem_clusters_numbers.md}"
  RUN_ARGS=()
  DRIFT="${DRIFT:-100}"
fi
TASKS="$RUN_DIR/judge_tasks_stress.jsonl"

# ─────────────────────────────────────────────────────────────────────────
# Логи в $HOME/logs (#SBATCH не раскрывает $HOME → redirect тут).
# ─────────────────────────────────────────────────────────────────────────
mkdir -p "$HOME/logs" "$RUN_DIR" "$(dirname "$STRESS_CACHE")"
JOB_ID="${SLURM_JOB_ID:-manual}"
LOG_OUT="$HOME/logs/stress_${JOB_ID}.out"
LOG_ERR="$HOME/logs/stress_${JOB_ID}.err"
exec >>"$LOG_OUT" 2>>"$LOG_ERR"
START_TS=$(date +%s)
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] Стресс-набор ${JOB_ID} на $(hostname) | SMOKE=$SMOKE"
echo "  repo=$REPO  runs=$RUN_DIR  судья=$MODEL  кэш судьи=$STRESS_CACHE"
cd "$REPO"
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines

# ─────────────────────────────────────────────────────────────────────────
# 0. ВХОДНЫЕ ФАЙЛЫ — fail-fast ДО окружения и GPU
# ─────────────────────────────────────────────────────────────────────────
NEED=(configs/pipeline.yaml src/place_search/reranking/cross_encoder.py src/place_search/retrieval/geo_intent.py src/place_search/retrieval/hybrid.py
      src/place_search/service/{__init__,cascade,resources,rerankers,why,summary,text,items,filters,judge_view}.py
      pipelines/evaluation/stress/stress_run.py pipelines/evaluation/stress/stress_tasks.py pipelines/evaluation/stress/stress_report.py pipelines/evaluation/judge/judge_local_kaggle.py
      pipelines/evaluation/stress/stress_requirements.txt data/gold/stress/stress_queries.jsonl data/reference/gazetteer.json data/reference/geo_map.csv
      data/reference/aspects_hours_map.csv data/reference/photo_map.csv
      artifacts/indexes/jina-clip-v2/faiss_text.index artifacts/indexes/jina-clip-v2/faiss_photo_mean.index
      artifacts/indexes/jina-clip-v2/places_metadata.csv artifacts/indexes/jina-clip-v2/bm25_cache.pkl)
for f in "${NEED[@]}"; do
  [[ -s "$f" ]] || { echo "[FATAL] нет или пуст: $REPO/$f (bash tools/cluster_sync.sh to <host> на маке)" >&2; exit 1; }
done
for f in "$GOLD_CACHE" "$GOLD_QUERIES" "$CRITERIA"; do
  [[ -s "$f" ]] || { echo "[FATAL] нет или пуст: $f" >&2; exit 1; }
done
echo "  [gate] входные файлы на месте"

# ─────────────────────────────────────────────────────────────────────────
# 1. ОКРУЖЕНИЕ ДЛЯ JINA (создаём, если нет). python берём из vllm-venv: в базовом окружении
#    узла python нет. Пины — pipelines/evaluation/stress/stress_requirements.txt.
# ─────────────────────────────────────────────────────────────────────────
if [[ ! -x "$STRESS_VENV/bin/python" ]]; then
  BASE_PY="${BASE_PY:-$VLLM_VENV/bin/python}"
  [[ -x "$BASE_PY" ]] || { echo "[FATAL] нет python для создания venv: $BASE_PY (задай BASE_PY=...)" >&2; exit 1; }
  echo "[$(date '+%F %T')] создаю $STRESS_VENV (один раз, ~5 мин)..."
  "$BASE_PY" -m venv "$STRESS_VENV"
  "$STRESS_VENV/bin/python" -m pip install -q --upgrade pip
  "$STRESS_VENV/bin/python" -m pip install -q -r pipelines/evaluation/stress/stress_requirements.txt
fi
PY="$STRESS_VENV/bin/python"
"$PY" - <<'PY' || { echo "[FATAL] окружение $STRESS_VENV неполное — удали его и перезапусти" >&2; exit 1; }
import torch, transformers, faiss, rank_bm25, pymorphy3, pandas, yaml, einops, timm
assert transformers.__version__ == "4.44.0", f"transformers {transformers.__version__}: jina требует 4.44.0"
assert torch.cuda.is_available(), "нет CUDA"
print(f"  [gate] torch {torch.__version__} | transformers {transformers.__version__} | "
      f"faiss {faiss.__version__} | GPU {torch.cuda.get_device_name(0)}")
PY
"$PY" - <<'PY' || { echo "[FATAL] битый data/gold/stress/stress_queries.jsonl" >&2; exit 1; }
import json
rows = [json.loads(l) for l in open("data/gold/stress/stress_queries.jsonl", encoding="utf-8") if l.strip()]
assert len({r["qid"] for r in rows}) == len(rows)
print(f"  [gate] стресс-набор: {len(rows)} запросов")
PY

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
if [[ "$OFFLINE" == "1" ]]; then
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
  echo "  режим OFFLINE"
fi

# ─────────────────────────────────────────────────────────────────────────
# 2. ПРОГОН ДЕМКИ (resume по qid — повторный запуск дописывает)
# ─────────────────────────────────────────────────────────────────────────
for V in off on; do
  echo "[$(date '+%F %T')] прогон $V..."
  "$PY" -u pipelines/evaluation/stress/stress_run.py --variant "$V" --reranker "$RERANKER" \
    --out "$RUN_DIR/run_$V.jsonl" "${RUN_ARGS[@]+"${RUN_ARGS[@]}"}"
done

echo "[$(date '+%F %T')] Ваши примеры: топ-5 как было → с разбором «что + где»"
"$PY" - "$RUN_DIR" <<'PY'
import json, sys
d = sys.argv[1]
runs = {}
for v in ("off", "on"):
    try:
        for l in open(f"{d}/run_{v}.jsonl", encoding="utf-8"):
            r = json.loads(l); runs[(v, r["query"])] = r
    except FileNotFoundError:
        pass
for q in ("шаурма у чистых прудов", "шаурма у покровки"):
    print(f"  «{q}»")
    for v in ("off", "on"):
        r = runs.get((v, q))
        if not r:
            continue
        if r.get("same_as_off"):
            print(f"    {v}: место не распознано — как off"); continue
        dist = {x["pid"]: x.get("dist_geo_km") for x in r.get("reranked", [])}
        top = [f"{t['title']}" + (f" ({dist[t['pid']]} км)" if dist.get(t["pid"]) is not None else "")
               for t in r.get("top", [])[:5]]
        g = r.get("geo") or {}
        head = f"{v} [{g.get('where')}, ищем «{r.get('rerank_query')}», до {g.get('rmax_km')} км]" if g else v
        print(f"    {head}: " + "; ".join(top))
PY

# ─────────────────────────────────────────────────────────────────────────
# 3. ЗАДАЧИ СУДЬЕ (только недостающие пары + дрейф)
# ─────────────────────────────────────────────────────────────────────────
"$PY" pipelines/evaluation/stress/stress_tasks.py --runs "$RUN_DIR/run_off.jsonl" "$RUN_DIR/run_on.jsonl" \
  --gold-cache "$GOLD_CACHE" --gold-queries "$GOLD_QUERIES" --stress-cache "$STRESS_CACHE" \
  --drift "$DRIFT" --out-tasks "$TASKS" --out-queries "$RUN_DIR/judge_queries_stress.jsonl"
N_TASKS=$(grep -c . "$TASKS" || true)
echo "  задач судье: $N_TASKS"

# ─────────────────────────────────────────────────────────────────────────
# 4. СУДЬЯ (vLLM, свой venv; resume по STRESS_CACHE)
# ─────────────────────────────────────────────────────────────────────────
RUN_JUDGE=1
if [[ "$SMOKE" == "1" && "$SMOKE_JUDGE" != "1" ]]; then RUN_JUDGE=0; echo "  пробный режим: судью пропускаю"; fi
if [[ "$N_TASKS" == "0" ]]; then RUN_JUDGE=0; echo "  все пары уже оценены — судья не нужен"; fi
if [[ "$RUN_JUDGE" == "1" ]]; then
  [[ -f "$VLLM_VENV/bin/activate" ]] || { echo "[FATAL] нет vllm-venv: $VLLM_VENV" >&2; exit 1; }
  (
    # shellcheck disable=SC1091
    source "$VLLM_VENV/bin/activate"
    python -c 'import vllm' || { echo "[FATAL] vllm не в $VLLM_VENV" >&2; exit 1; }
    export VLLM_USE_FLASHINFER_SAMPLER=0          # flashinfer JIT падает на CCCL 3.x; temperature=0
    echo "[$(date '+%F %T')] судья $MODEL (chunk=$CHUNK, CoT, max_tokens=$MAX_TOKENS)..."
    python pipelines/evaluation/judge/judge_local_kaggle.py --tasks "$TASKS" --out "$STRESS_CACHE" \
      --criteria "$CRITERIA" --model "$MODEL" --tensor-parallel 1 --cuda-graphs \
      --max-model-len "$MAX_MODEL_LEN" --chunk "$CHUNK" --max-tokens "$MAX_TOKENS" \
      --batch-prompts "$BATCH_PROMPTS" --cot
  )
  # 100% нулей = сбой JSON/CoT у судьи, а не «всё нерелевантно» (ловушка из CLAUDE.md)
  "$PY" - "$STRESS_CACHE" <<'PY'
import json, sys
from collections import Counter
c = Counter(json.loads(l)["g"] for l in open(sys.argv[1], encoding="utf-8") if l.strip())
n = sum(c.values())
print(f"  [судья] оценок {n}, распределение {dict(sorted(c.items()))}")
if n and c.get(0, 0) == n:
    print("  [ВНИМАНИЕ] все оценки 0 — похоже на сбой разбора ответа судьи, а не на нерелевантность")
PY
fi

# ─────────────────────────────────────────────────────────────────────────
# 5. ОТЧЁТ (цифры по кластерам; рассказ пишется по ним — research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.md)
# ─────────────────────────────────────────────────────────────────────────
"$PY" pipelines/evaluation/stress/stress_report.py --runs "$RUN_DIR/run_off.jsonl" "$RUN_DIR/run_on.jsonl" \
  --gold-cache "$GOLD_CACHE" --gold-queries "$GOLD_QUERIES" --stress-cache "$STRESS_CACHE" \
  --out-json "$OUT_JSON" --out-md "$OUT_MD" --reranker "$RERANKER" --where A100 --pool 100
echo; head -40 "$OUT_MD" || true

ELAPSED=$(( $(date +%s) - START_TS ))
echo "════════════════════════════════════════════════════════════════"
echo "[$(date '+%F %T')] ГОТОВО за $((ELAPSED/60)) мин | лог: $LOG_OUT"
echo "  вернуть на мак (bash tools/cluster_sync.sh from <host>):"
echo "    $RUN_DIR/  $STRESS_CACHE (+ .cot.jsonl)  $OUT_JSON  $OUT_MD"
echo "════════════════════════════════════════════════════════════════"
