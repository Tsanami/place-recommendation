# -*- coding: utf-8 -*-
"""Этап 3.4, слой B (вручную): голые имена файлов, выходные пути, sbatch.
Правило: ВХОДНЫЕ умолчания → от REPO_ROOT (новая раскладка); ВЫХОДЫ — относительно CWD или обязательные,
и никогда не указывают в архив (data/*, artifacts/*, research/experiments/*)."""
import re
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "place-recommendation"
CRIT = "configs/evaluation/gold_criteria.md"
GROQ_GOLD = "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl"
V1_CLEAN = "artifacts/training/reranker/v1/train_data_clean.jsonl"
TASKS_TRAIN = "artifacts/training/judge/tasks_train_thin.jsonl"
GQ = "data/gold/gold_set/gold_queries.jsonl"
IMPORT = "from place_search.core.paths import REPO_ROOT"


def edit(path, pairs, need_import=False):
    p = ROOT / path
    s = p.read_text(encoding="utf-8")
    for old, new in pairs:
        assert old in s, f"{path}: не найдено {old[:90]!r}"
        s = s.replace(old, new)
    if need_import and not re.search(r"^from place_search\.core\.paths import REPO_ROOT$", s, flags=re.M):
        ls = s.split("\n")
        idx = max(i for i, l in enumerate(ls[:120]) if re.match(r"(import |from )\S", l))
        while "(" in ls[idx] and ")" not in ls[idx]:
            idx += 1
        ls.insert(idx + 1, IMPORT)
        s = "\n".join(ls)
    p.write_text(s, encoding="utf-8")


R = lambda rel: f'str(REPO_ROOT / "{rel}")'

# ── Python ──
edit("pipelines/evaluation/calibration/annotate_calib.py",
     [('CRITERIA_FILE = "gold_criteria.md"', f"CRITERIA_FILE = {R(CRIT)}")], True)
edit("pipelines/evaluation/gold/10_gold_annotate.py", [
    ('CRITERIA_FILE = "gold_criteria.md"', f"CRITERIA_FILE = {R(CRIT)}"),
    ('ap.add_argument("--queries", default="gold_queries.jsonl")', f'ap.add_argument("--queries", default={R(GQ)})'),
    ('ap.add_argument("--pool", default="gold_pool.jsonl")',
     f'ap.add_argument("--pool", default={R("data/gold/gold_set/legacy_pools/gold_pool.jsonl")})'),
    ('ap.add_argument("--judge-cache", default="judge_cache.jsonl",', f'ap.add_argument("--judge-cache", default={R(GROQ_GOLD)},'),
], True)
edit("pipelines/training/triplets/01_build_train_data.py", [
    ('CRITERIA_FILE = "gold_criteria.md"', f"CRITERIA_FILE = {R(CRIT)}"),
    ('ap.add_argument("--train-src", default="train_data_clean.jsonl")', f'ap.add_argument("--train-src", default={R(V1_CLEAN)})'),
], True)
edit("pipelines/training/triplets/01b_neg_bm25_gold.py", [
    ('ap.add_argument("--train-src", default="train_data_clean.jsonl")', f'ap.add_argument("--train-src", default={R(V1_CLEAN)})'),
], True)
edit("pipelines/training/encoder/04_train_encoder.py", [
    ('ap.add_argument("--train", default="train_data_clean.jsonl")', f'ap.add_argument("--train", default={R(V1_CLEAN)})'),
    ("--train train_data_clean.jsonl", f"--train {V1_CLEAN}"),
], True)
edit("pipelines/training/encoder/04b_train_encoder_bge.sh", [
    ('TRAIN_DATA="${1:-train_data_clean.jsonl}"', f'TRAIN_DATA="${{1:-{V1_CLEAN}}}"'),
])
edit("pipelines/evaluation/judge/08_llm_judge.py", [
    ('ap.add_argument("--criteria", default="gold_criteria.md",', f'ap.add_argument("--criteria", default={R(CRIT)},'),
], True)
edit("pipelines/training/triplets/build_triplets.py", [
    ('ap.add_argument("--tasks", default="judge_tasks.jsonl",', f'ap.add_argument("--tasks", default={R(TASKS_TRAIN)},'),
], True)
edit("pipelines/evaluation/calibration/calc_calib_kappa.py", [
    ('CACHE      = "judge_cache.jsonl"            # оценки llama-70b {q=qid, pid, g}',
     f'CACHE      = {R(GROQ_GOLD)}   # оценки llama-70b (Groq) {{q=qid, pid, g}}'),
    ('OUT_JSON   = "results/calib_kappa.json"\n', ""),
    ('QUERIES    = "gold_queries.jsonl"           # {qid, query, strata} — для среза по стратам запросов',
     f'QUERIES    = {R(GQ)}   # {{qid, query, strata}} — для среза по стратам запросов'),
    ('ap.add_argument("--out", default=OUT_JSON)',
     'ap.add_argument("--out", required=True,\n'
     '                    help="куда писать результат: папка эксперимента, напр. research/experiments/…/results/kappa.json"\n'
     '                         " (умолчания нет — раньше все прогоны затирали один results/calib_kappa.json)")'),
], True)
edit("pipelines/evaluation/calibration/select_calib_pairs.py", [
    ('CACHE    = "judge_cache.jsonl"                        # оценки llama-70b {q=qid, pid, g}',
     f'CACHE    = {R(GROQ_GOLD)}   # оценки llama-70b (Groq) {{q=qid, pid, g}}'),
], True)
edit("pipelines/training/triplets/sanitize_train_data.py", [
    ('ap.add_argument("--input", default="train_data.jsonl")',
     f'ap.add_argument("--input", default={R("artifacts/training/reranker/v1/train_data.jsonl")})'),
], True)
edit("pipelines/data/enrichment/build_gazetteer.py", [
    ('METRO_JSON = ROOT / "data" / "metro_hh.json"', 'METRO_JSON = ROOT / "data" / "raw" / "external" / "metro_hh.json"'),
    ('META = ROOT / "vectorized_output" / "places_metadata.csv"', 'META = ROOT / "artifacts" / "indexes" / "jina-clip-v2" / "places_metadata.csv"'),
    ('GEO_MAP = ROOT / "data" / "geo_map.csv"', 'GEO_MAP = ROOT / "data" / "reference" / "geo_map.csv"'),
    ('OUT = ROOT / "data" / "gazetteer.json"', 'OUT = ROOT / "data" / "reference" / "gazetteer.json"'),
])
edit("pipelines/evaluation/stress/build_stress_set.py", [
    ('OUT = ROOT / "data" / "stress_queries.jsonl"', 'OUT = ROOT / "data" / "gold" / "stress" / "stress_queries.jsonl"'),
    ('METRO_JSON = ROOT / "data" / "metro_hh.json"', 'METRO_JSON = ROOT / "data" / "raw" / "external" / "metro_hh.json"'),
    ('META = ROOT / "vectorized_output" / "places_metadata.csv"', 'META = ROOT / "artifacts" / "indexes" / "jina-clip-v2" / "places_metadata.csv"'),
    ('GEO_MAP = ROOT / "data" / "geo_map.csv"', 'GEO_MAP = ROOT / "data" / "reference" / "geo_map.csv"'),
    ('GOLD = ROOT / "outputs_results" / "gold_queries.jsonl"', 'GOLD = ROOT / "data" / "gold" / "gold_set" / "gold_queries.jsonl"'),
    ('# train реранкера (вне git, лежит в основной копии репозитория) — только для проверки на совпадения\n'
     'TRAIN_CANDIDATES = [ROOT / "reranker_training" / "v1" / "train_data_clean.jsonl",\n'
     '                    ROOT.parents[2] / "reranker_training" / "v1" / "train_data_clean.jsonl"]',
     '# train реранкера (под DVC) — только для проверки на совпадения\n'
     'TRAIN_CANDIDATES = [ROOT / "artifacts" / "training" / "reranker" / "v1" / "train_data_clean.jsonl"]'),
])
edit("pipelines/data/enrichment/make_full_dataset.py", [
    ('ap.add_argument("--places",     default="../vectorized_output/places.csv")',
     f'ap.add_argument("--places",     default={R("data/processed/places.csv")})'),
    ('ap.add_argument("--extra",      default="../vectorized_output/extra_photos_reviews.csv")',
     f'ap.add_argument("--extra",      default={R("data/raw/reviews_scraper/extra_photos_reviews.csv")})'),
    ('ap.add_argument("--output",     default="../data/processed/places_merged.csv")',
     'ap.add_argument("--output",     default="places_full.csv",\n'
     '                    help="архивная версия — data/processed/places_full_v4.csv (её не перезаписываем)")'),
    ("--places ../vectorized_output/places.csv", "--places data/processed/places.csv"),
    ("--extra  ../vectorized_output/extra_photos_reviews.csv", "--extra  data/raw/reviews_scraper/extra_photos_reviews.csv"),
], True)
edit("pipelines/data/enrichment/build_aspects_hours_map.py", [
    ('ap.add_argument("--raw-glob", default="data/raw/apify/*.csv")', f'ap.add_argument("--raw-glob", default={R("data/raw/apify/*.csv")})'),
])
edit("pipelines/data/cleaning/merge_dedup_datasets.py", [
    ("    python merge_dedup_datasets.py --input-dir ./apify_exports --output places_merged.csv",
     "    python merge_dedup_datasets.py --input-dir ./apify_exports --output places_merged.csv\n"
     "Как реально собран корпус (2026-06, проверено по колонке _source_file):\n"
     "    python pipelines/data/cleaning/merge_dedup_datasets.py --input data/processed/places_clean.csv \\\n"
     "        --output data/processed/places.csv"),
])
edit("pipelines/evaluation/stress/stress_report.py", [
    ('ap.add_argument("--out-json", default=str(REPO_ROOT / "research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json"))',
     'ap.add_argument("--out-json", required=True, help="выход: папка прогона/эксперимента (архив EXP-026 не перезаписываем)")'),
    ('ap.add_argument("--out-md", default=str(REPO_ROOT / "research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters_numbers.md"))',
     'ap.add_argument("--out-md", required=True)'),
])
edit("pipelines/evaluation/stress/stress_tasks.py", [
    ('ap.add_argument("--out-tasks", default=str(REPO_ROOT / "artifacts/evaluation/runs/EXP-026/judge_tasks_stress.jsonl"))',
     'ap.add_argument("--out-tasks", required=True, help="выход в папку нового прогона (архив EXP-026 не перезаписываем)")'),
    ('ap.add_argument("--out-queries", default=str(REPO_ROOT / "artifacts/evaluation/runs/EXP-026/judge_queries_stress.jsonl"))',
     'ap.add_argument("--out-queries", required=True)'),
])
edit("pipelines/evaluation/stress/stress_run.py", [
    ('DEFAULT_OUT_DIR = "results/stress_runs"', 'DEFAULT_OUT_DIR = "stress_runs"   # относительно CWD; sbatch передаёт --out в папку прогона'),
])

# ── sbatch: новый репо по умолчанию, PYTHONPATH, входы — новая раскладка, выходы — папка прогона ──
SB = ["pipelines/evaluation/gold/eval_gold_a100.sbatch", "pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch",
      "pipelines/evaluation/judge/judge_qwen72b_a100.sbatch", "pipelines/evaluation/calibration/judge_stability_a100.sbatch",
      "pipelines/evaluation/stress/stress_a100.sbatch"]
PYP = 'export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines'
NEED_EXP = '${EXP_ID:?задай EXP_ID (напр. EXP_ID=EXP-031): выход пишется в artifacts/evaluation/runs/<EXP_ID>}'
for f in SB:
    edit(f, [('REPO="${REPO:-$HOME/vk-job}"', 'REPO="${REPO:-$HOME/place-recommendation}"'),
             ('cd "$REPO"\n', f'cd "$REPO"\n{PYP}\n'),
             ('$REPO/gold_criteria.md', f'$REPO/{CRIT}')])
edit("pipelines/evaluation/gold/eval_gold_a100.sbatch", [
    ('POOL="${POOL:-$REPO/gold_pool_full100.jsonl}"', 'POOL="${POOL:-$REPO/data/gold/gold_set/gold_pool_full100.jsonl}"'),
    ('OUTDIR="${OUTDIR:-$REPO/results}"', f'OUTDIR="${{OUTDIR:-$REPO/artifacts/evaluation/runs/{NEED_EXP}}}"'),
])
edit("pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch", [
    ('TASKS="${TASKS:-$REPO/judge_tasks_gold.jsonl}"', 'TASKS="${TASKS:-$REPO/artifacts/evaluation/judge/gold/tasks_full100.jsonl}"'),
    ('COT="${COT:-1}"\n', f'COT="${{COT:-1}}"\nRUN_DIR="${{RUN_DIR:-$REPO/artifacts/evaluation/runs/{NEED_EXP}}}"   # выход судьи — папка прогона\n'),
    ('OUT_BYTEXT="${OUT_BYTEXT:-$REPO/judge_gold_qwen72b_cot_bytext.jsonl}"', 'OUT_BYTEXT="${OUT_BYTEXT:-$RUN_DIR/labels_cot.bytext.jsonl}"'),
    ('OUT="${OUT:-$REPO/judge_cache_goldcrit_qwen72b_cot.jsonl}"', 'OUT="${OUT:-$RUN_DIR/labels_cot.jsonl}"'),
    ('OUT_BYTEXT="${OUT_BYTEXT:-$REPO/judge_gold_qwen72b_bytext.jsonl}"', 'OUT_BYTEXT="${OUT_BYTEXT:-$RUN_DIR/labels.bytext.jsonl}"'),
    ('OUT="${OUT:-$REPO/judge_cache_goldcrit_qwen72b.jsonl}"', 'OUT="${OUT:-$RUN_DIR/labels.jsonl}"'),
])
edit("pipelines/evaluation/judge/judge_qwen72b_a100.sbatch", [
    ('TASKS="${TASKS:-$REPO/judge_tasks.jsonl}"', f'TASKS="${{TASKS:-$REPO/{TASKS_TRAIN}}}"\nRUN_DIR="${{RUN_DIR:-$REPO/artifacts/evaluation/runs/{NEED_EXP}}}"'),
    ('OUT="${OUT:-$REPO/judge_cache_qwen72b.jsonl}"', 'OUT="${OUT:-$RUN_DIR/labels.jsonl}"'),
    ('TRAIN_OUT="${TRAIN_OUT:-$REPO/train_llm03_qwen72b.jsonl}"', 'TRAIN_OUT="${TRAIN_OUT:-$RUN_DIR/train_llm03.jsonl}"'),
])
edit("pipelines/evaluation/calibration/judge_stability_a100.sbatch", [
    ('SUBSET="${SUBSET:-$REPO/judge_tasks_gold_200.jsonl}"', 'SUBSET="${SUBSET:-$REPO/artifacts/evaluation/runs/EXP-017/judge_tasks_gold_200.jsonl}"'),
    ('SUBSET_PERM="${SUBSET_PERM:-$REPO/judge_tasks_gold_200_perm.jsonl}"', 'SUBSET_PERM="${SUBSET_PERM:-$REPO/artifacts/evaluation/runs/EXP-017/judge_tasks_gold_200_perm.jsonl}"'),
    ('OUTDIR="${OUTDIR:-$REPO/stability_${JOB_ID}}"', 'OUTDIR="${OUTDIR:-$REPO/artifacts/evaluation/runs/${EXP_ID:-stability_${JOB_ID}}}"'),
])
edit("pipelines/evaluation/stress/stress_a100.sbatch", [
    ('RUN_DIR="${RUN_DIR:-$REPO/results/stress_runs_smoke}"', 'RUN_DIR="${RUN_DIR:-$REPO/artifacts/evaluation/runs/stress_smoke}"'),
    ('RUN_DIR="${RUN_DIR:-$REPO/results/stress_runs}"', f'RUN_DIR="${{RUN_DIR:-$REPO/artifacts/evaluation/runs/{NEED_EXP}}}"'),
    ('OUT_JSON="${OUT_JSON:-$REPO/research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json}"',
     'OUT_JSON="${OUT_JSON:-$RUN_DIR/problem_clusters.json}"'),
    ('OUT_MD="${OUT_MD:-$REPO/research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters_numbers.md}"',
     'OUT_MD="${OUT_MD:-$RUN_DIR/problem_clusters_numbers.md}"'),
    ('#   код ветки (scripts/, src/ — в т.ч. src/place_search/service/, src/place_search/reranking/cross_encoder.py, configs/, gold_criteria.md),\n'
     '#   data/{stress_queries.jsonl,gazetteer.json,geo_map.csv,aspects_hours_map.csv,photo_map.csv},\n',
     '#   весь код репо (src/, pipelines/, configs/ — в т.ч. configs/evaluation/gold_criteria.md),\n'
     '#   данные через dvc pull: data/gold/stress/stress_queries.jsonl, data/reference/{gazetteer.json,geo_map.csv,\n'
     '#   aspects_hours_map.csv,photo_map.csv},\n'),
])
edit("pipelines/training/reranker/train_reranker_a100.sbatch", [
    ('TRAIN_DATA="${TRAIN_DATA:-$HOME/vk-job/train_bm25gold.jsonl}"',
     'TRAIN_DATA="${TRAIN_DATA:-$HOME/place-recommendation/artifacts/training/reranker/v2/train_bm25gold.jsonl}"'),
])
print("ok")
