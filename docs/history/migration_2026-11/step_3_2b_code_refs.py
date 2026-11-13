# -*- coding: utf-8 -*-
"""Этап 3.2b: текстовые ссылки на РАСПОЛОЖЕНИЕ КОДА (комментарии, докстринги, sbatch, docs) → новая раскладка.
Один проход объединённым регэкспом (длинные ключи раньше), замены не пересканируются.
Пути к ДАННЫМ (data/*.csv, judge_files/…) здесь не трогаются — этап 3.4."""
import importlib.util
import re
import subprocess
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "place-recommendation"
spec = importlib.util.spec_from_file_location("m", Path(__file__).with_name("step_3_2_move_code.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

TABLE = {}
for old, new in M.MOVES:
    if old.startswith(("scripts/", "data/", "src/scraping/", "notebookes/", "utils/", "tests/")) or old in (
            "build_llm_evalset.py", "build_llm_evalset_locally.py", "rerank_stage3.py", "gold_criteria.md"):
        if old.endswith("__init__.py"):
            continue
        TABLE[old] = new
TABLE.update({
    "src/place_cards.py": "src/place_search/documents/place_cards.py",
    "src/place_cards": "src/place_search/documents/place_cards",
    "src/retrieval.py": "src/place_search/retrieval/hybrid.py",
    "src/retrieval": "src/place_search/retrieval/hybrid",
    "src/artifacts.py": "src/place_search/artifacts.py",
    "src/artifacts": "src/place_search/artifacts",
    "src/ranking_metrics.py": "src/place_search/ranking_metrics.py",
    "src/ranking_metrics": "src/place_search/ranking_metrics",
    "src/geo_intent.py": "src/place_search/retrieval/geo_intent.py",
    "src/geo_intent": "src/place_search/retrieval/geo_intent",
    "src/service/": "src/place_search/service/",
    "src/service": "src/place_search/service",
    "src/scraping/": "pipelines/data/scraping/",
    "src.service": "place_search.service",
    "src.place_cards": "place_search.documents.place_cards",
    "src.retrieval": "place_search.retrieval.hybrid",
    "src.ranking_metrics": "place_search.ranking_metrics",
    "src.artifacts": "place_search.artifacts",
    "src.geo_intent": "place_search.retrieval.geo_intent",
    "rerank_stage3": "place_search.reranking.cross_encoder",
    "backend/api.py": "apps/api/main.py",
    "backend.api:app": "apps.api.main:app",
    "backend.api": "apps.api.main",
    "frontend-html/": "apps/web/",
    "frontend-html": "apps/web",
    "notebookes/": "research/notebooks/",
    "scripts/stress_sync.sh": "tools/cluster_sync.sh",
})
TABLE.pop("gold_criteria.md", None)          # путь к рубрике = путь к конфигу, этап 3.4
keys = sorted(TABLE, key=len, reverse=True)
PAT = re.compile(r"(?<![\w.-])(" + "|".join(re.escape(k) for k in keys) + r")(?![\w])")

SKIP_PREFIX = ("research/legacy_code/", "tests/fixtures/", "research/notebooks/")
EXT = (".py", ".sbatch", ".sh", ".md", ".html", ".js", ".yaml", ".yml", ".ini", ".txt")
files = [f for f in subprocess.run(["git", "ls-files"], capture_output=True, text=True).stdout.split()
         if f.endswith(EXT) and not f.startswith(SKIP_PREFIX)]
total = 0
for f in files:
    p = ROOT / f
    s = p.read_text(encoding="utf-8")
    n = 0
    def rep(m):
        global n
        n += 1
        return TABLE[m.group(1)]
    out = PAT.sub(rep, s)
    if out != s:
        p.write_text(out, encoding="utf-8")
        total += n
        print(f"{n:4d}  {f}")
print("замен:", total)
