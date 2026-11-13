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

# ── sbatch: новый репо по умолчанию, PYTHONPATH, входы — новая раскладка, выходы — папка прогона ──
SB = ["pipelines/evaluation/gold/eval_gold_a100.sbatch", "pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch",
      "pipelines/evaluation/judge/judge_qwen72b_a100.sbatch", "pipelines/evaluation/calibration/judge_stability_a100.sbatch",
      "pipelines/evaluation/stress/stress_a100.sbatch"]
PYP = 'export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"   # пакеты place_search и pipelines'
NEED_EXP = '${EXP_ID:?задай EXP_ID (напр. EXP_ID=EXP-031): выход пишется в artifacts/evaluation/runs/<EXP_ID>}'
for f in SB:
    pairs = [('REPO="${REPO:-$HOME/vk-job}"', 'REPO="${REPO:-$HOME/place-recommendation}"'),
             ('cd "$REPO"\n', f'cd "$REPO"\n{PYP}\n')]
    if '$REPO/gold_criteria.md' in (ROOT / f).read_text(encoding='utf-8'):
        pairs.append(('$REPO/gold_criteria.md', f'$REPO/{CRIT}'))
    edit(f, pairs)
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

