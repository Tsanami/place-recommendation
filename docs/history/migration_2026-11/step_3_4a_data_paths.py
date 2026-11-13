# -*- coding: utf-8 -*-
"""Этап 3.4, слой A: однозначные пути к данным (с префиксом папки) → новая раскладка.

Python: строковый литерал, целиком равный старому пути (это путь в коде) → str(REPO_ROOT / "новый"),
        и импорт REPO_ROOT; вхождения внутри длинных строк/комментариев → текстовая замена.
sbatch/sh/yaml/html/js/md: текстовая замена.
Голые имена файлов (gold_criteria.md, judge_tasks_gold.jsonl …) и ВЫХОДНЫЕ пути — слой B, вручную."""
import io
import re
import subprocess
import tokenize
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "place-recommendation"
IDX = "artifacts/indexes/jina-clip-v2"
EXP26 = "research/experiments/evaluation/EXP-026-stress-set/results"
T = {
    "vectorized_output/places_metadata.csv": f"{IDX}/places_metadata.csv",
    "vectorized_output/faiss_text.index": f"{IDX}/faiss_text.index",
    "vectorized_output/faiss_photo_mean.index": f"{IDX}/faiss_photo_mean.index",
    "vectorized_output/bm25_cache.pkl": f"{IDX}/bm25_cache.pkl",
    "vectorized_output/merged.csv": "data/processed/places_merged.csv",
    "vectorized_output/": f"{IDX}/",
    "outputs_results/gold_queries.jsonl": "data/gold/gold_set/gold_queries.jsonl",
    "outputs_results/gold_pool_v3_new.jsonl": "data/gold/gold_set/legacy_pools/gold_pool_v3_new.jsonl",
    "outputs_results/gold_pool_full_goldcrit.jsonl": "data/gold/gold_set/legacy_pools/gold_pool_full_goldcrit.jsonl",
    "data/aspects_hours_map.csv": "data/reference/aspects_hours_map.csv",
    "data/photo_map.csv": "data/reference/photo_map.csv",
    "data/geo_map.csv": "data/reference/geo_map.csv",
    "data/gazetteer.json": "data/reference/gazetteer.json",
    "data/metro_hh.json": "data/raw/external/metro_hh.json",
    "data/gold_queries.txt": "data/gold/gold_set/gold_queries.txt",
    "data/stress_queries.jsonl": "data/gold/stress/stress_queries.jsonl",
    "data/calib_200_rich.jsonl": "data/gold/calibration/calib_200_rich.jsonl",
    "data/calib_200_key.jsonl": "data/gold/calibration/calib_200_key.jsonl",
    "data/calib_200.jsonl": "data/gold/calibration/calib_200.jsonl",
    "data/human_labels_rich_audited.jsonl": "data/gold/calibration/human_labels_rich_audited.jsonl",
    "data/human_labels_rich.jsonl": "data/gold/calibration/human_labels_rich.jsonl",
    "data/human_labels.jsonl": "data/gold/calibration/human_labels.jsonl",
    "data/eval_llm.json": "data/gold/legacy/eval_llm.json",
    "data/apify_exports/": "data/raw/apify/",
    "data/extra_photos_reviews.csv": "data/raw/reviews_scraper/extra_photos_reviews.csv",
    "data/places_full_v4.csv": "data/processed/places_full_v4.csv",
    "data/places_merged.csv": "data/processed/places_merged.csv",
    "data/places_clean.csv": "data/processed/places_clean.csv",
    "data/places.csv": "data/processed/places.csv",
    "judge_files/judge_cache_goldcrit_llama_cot.jsonl": "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl",
    "judge_files/judge_gold_llama_cot_bytext.jsonl": "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.bytext.jsonl",
    "judge_files/judge_gold_qwen72b_cot_bytext.jsonl": "artifacts/evaluation/judge/gold/labels/qwen2.5-72b-awq_cot.bytext.jsonl",
    "judge_files/judge_stress_llama_cot_bytext.jsonl": "artifacts/evaluation/judge/stress/labels/llama-3.3-70b-awq_cot.bytext.jsonl",
    "results/problem_clusters_numbers.md": f"{EXP26}/problem_clusters_numbers.md",
    "results/problem_clusters.json": f"{EXP26}/problem_clusters.json",
    "results/problem_clusters.md": f"{EXP26}/problem_clusters.md",
    "results/stress_runs/run_on.jsonl": "artifacts/evaluation/runs/EXP-026/run_on.jsonl",
    "results/stress_runs/run_off.jsonl": "artifacts/evaluation/runs/EXP-026/run_off.jsonl",
    "results/stress_runs/judge_tasks_stress.jsonl": "artifacts/evaluation/runs/EXP-026/judge_tasks_stress.jsonl",
    "results/stress_runs/judge_queries_stress.jsonl": "artifacts/evaluation/runs/EXP-026/judge_queries_stress.jsonl",
    "reranker_training/v1/train_data_clean.jsonl": "artifacts/training/reranker/v1/train_data_clean.jsonl",
}
KEYS = sorted(T, key=len, reverse=True)
PAT = re.compile(r"(?<![\w.-])(" + "|".join(re.escape(k) for k in KEYS) + r")(?![\w])")
# в путях с ./ или $REPO/ слева тоже менять: (?<![\w.-]) пропускает "/" и "$"
SKIP = ("research/legacy_code/", "tests/fixtures/", "research/notebooks/")
STANDALONE = {"pipelines/evaluation/judge/judge_local_kaggle.py"}     # один файл для Kaggle, без place_search
EXT_TEXT = (".sbatch", ".sh", ".yaml", ".yml", ".html", ".js", ".md", ".ini", ".txt")


def text_sub(s):
    n = [0]
    def rep(m):
        n[0] += 1
        return T[m.group(1)]
    return PAT.sub(rep, s), n[0]


def py_sub(src, path):
    """Литерал, целиком равный пути → выражение от REPO_ROOT; остальное — текстом (через токены)."""
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    out_parts, n_expr, n_txt = [], 0, 0
    lines = src.splitlines(keepends=True)
    offs = [0]
    for ln in lines:
        offs.append(offs[-1] + len(ln))
    pos = lambda rc: offs[rc[0] - 1] + rc[1]
    last = 0
    for t in toks:
        if t.type not in (tokenize.STRING, tokenize.COMMENT):
            continue
        a, b = pos(t.start), pos(t.end)
        out_parts.append(src[last:a])
        text = src[a:b]
        if t.type == tokenize.STRING and path not in STANDALONE:
            m = re.fullmatch(r'([rRbBuU]?)(["\'])(.*)\2', text, flags=re.S)
            if m and not m.group(1) and m.group(3) in T:
                text = f'str(REPO_ROOT / "{T[m.group(3)]}")'
                n_expr += 1
                out_parts.append(text); last = b
                continue
        new, k = text_sub(text)
        n_txt += k
        out_parts.append(new); last = b
    out_parts.append(src[last:])
    out = "".join(out_parts)
    if n_expr and not re.search(r"^from place_search\.core\.paths import [^\n]*\bREPO_ROOT\b(?! as)", out, flags=re.M):
        ls = out.split("\n")
        # после последнего импорта верхнего уровня в первых 120 строках
        idx = max(i for i, l in enumerate(ls[:120]) if re.match(r"(import |from )\S", l))
        # если импорт многострочный — дойти до закрывающей скобки
        while "(" in ls[idx] and ")" not in ls[idx]:
            idx += 1
            while ")" not in ls[idx]:
                idx += 1
        ls.insert(idx + 1, "from place_search.core.paths import REPO_ROOT")
        out = "\n".join(ls)
    return out, n_expr, n_txt


files = [f for f in subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
         if not f.startswith(SKIP)]
tot_e = tot_t = 0
for f in files:
    p = ROOT / f
    if f.endswith(".py"):
        s = p.read_text(encoding="utf-8")
        out, ne, nt = py_sub(s, f)
    elif f.endswith(EXT_TEXT):
        s = p.read_text(encoding="utf-8")
        out, nt = text_sub(s); ne = 0
    else:
        continue
    if out != s:
        p.write_text(out, encoding="utf-8")
        tot_e += ne; tot_t += nt
        print(f"expr {ne:3d}  text {nt:3d}  {f}")
print(f"итого: выражений {tot_e}, текстовых замен {tot_t}")
