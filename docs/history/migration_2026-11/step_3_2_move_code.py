# -*- coding: utf-8 -*-
"""Этап 3.2: перенос КОДА в новую раскладку (git mv, без коммитов) + переписывание импортов.

Запуск из корня копии (~/Documents/place-recommendation):  python step_3_2_move_code.py
Данные (data/*.csv|json|jsonl, results/*) здесь НЕ трогаются — это этап 3.4."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / ".git").exists() and ROOT.name == "place-recommendation", f"не та папка: {ROOT}"

S, P, T = "src/place_search", "pipelines", "tests"
MOVES = [
    # ── ядро поиска ──
    ("src/__init__.py",                  f"{S}/__init__.py"),
    ("src/artifacts.py",                 f"{S}/artifacts.py"),
    ("src/ranking_metrics.py",           f"{S}/ranking_metrics.py"),
    ("src/place_cards.py",               f"{S}/documents/place_cards.py"),
    ("src/retrieval.py",                 f"{S}/retrieval/hybrid.py"),
    ("src/geo_intent.py",                f"{S}/retrieval/geo_intent.py"),
    ("rerank_stage3.py",                 f"{S}/reranking/cross_encoder.py"),
    *[(f"src/service/{m}.py", f"{S}/service/{m}.py") for m in (
        "__init__", "cascade", "filters", "items", "judge_view", "rerankers", "resources", "summary", "text", "why")],
    # ── приложения ──
    ("backend/__init__.py",              "apps/api/__init__.py"),
    ("backend/api.py",                   "apps/api/main.py"),
    *[(f"frontend-html/{f}", f"apps/web/{f}") for f in (
        "index.html", "ranking_metrics.js", "report.html", "showcase.json", "stress_report.json")],
    # ── сбор данных ──
    ("src/scraping/__init__.py",         f"{P}/data/scraping/__init__.py"),
    ("src/scraping/yandex_maps_scraper.py", f"{P}/data/scraping/yandex_maps_scraper.py"),
    ("data/optimize_dataset.py",         f"{P}/data/cleaning/optimize_dataset.py"),
    ("data/merge_dedup_datasets.py",     f"{P}/data/cleaning/merge_dedup_datasets.py"),
    ("data/make_full_dataset.py",        f"{P}/data/enrichment/make_full_dataset.py"),
    ("data/build_aspects_hours_map.py",  f"{P}/data/enrichment/build_aspects_hours_map.py"),
    ("data/build_gazetteer.py",          f"{P}/data/enrichment/build_gazetteer.py"),
    ("notebookes/baseline.ipynb",        f"{P}/data/indexing/baseline.ipynb"),
    ("scripts/05_reindex.py",            f"{P}/data/indexing/05_reindex.py"),
    # ── обучение ──
    ("scripts/01_build_train_data.py",   f"{P}/training/triplets/01_build_train_data.py"),
    ("scripts/01b_neg_bm25_gold.py",     f"{P}/training/triplets/01b_neg_bm25_gold.py"),
    ("scripts/build_triplets.py",        f"{P}/training/triplets/build_triplets.py"),
    ("data/sanitize_train_data.py",      f"{P}/training/triplets/sanitize_train_data.py"),
    ("scripts/train_reranker_a100.sbatch", f"{P}/training/reranker/train_reranker_a100.sbatch"),
    ("scripts/04_train_encoder.py",      f"{P}/training/encoder/04_train_encoder.py"),
    ("scripts/04b_train_encoder_bge.sh", f"{P}/training/encoder/04b_train_encoder_bge.sh"),
    # ── оценка ──
    *[(f"scripts/{f}", f"{P}/evaluation/gold/{f}") for f in (
        "06_build_gold_pool.py", "07_eval_gold.py", "10_gold_annotate.py", "inspect_cascade.py",
        "eval_gold_a100.sbatch")],
    *[(f"scripts/{f}", f"{P}/evaluation/judge/{f}") for f in (
        "08_llm_judge.py", "judge_local_kaggle.py", "judge_glm_zai.py", "gold_pool_to_tasks.py",
        "judge_qwen72b_a100.sbatch", "judge_gold_qwen72b_a100.sbatch")],
    *[(f"scripts/{f}", f"{P}/evaluation/calibration/{f}") for f in (
        "select_calib_pairs.py", "annotate_calib.py", "calc_calib_kappa.py", "calibrate_judge.py",
        "judge_vs_human.py", "judge_agreement.py", "make_stability_subset.py", "judge_stability_a100.sbatch")],
    *[(f"scripts/{f}", f"{P}/evaluation/stress/{f}") for f in (
        "build_stress_set.py", "stress_run.py", "stress_tasks.py", "stress_report.py",
        "export_stress_report.py", "stress_a100.sbatch", "stress_requirements.txt")],
    # ── инструменты ──
    ("scripts/dump_fixtures.py",         "tools/dump_fixtures.py"),
    ("scripts/dump_showcase.py",         "tools/dump_showcase.py"),
    ("scripts/why_tune.py",              "tools/why_tune.py"),
    ("scripts/stress_sync.sh",           "tools/cluster_sync.sh"),
    ("data/upload_to_hf.py",             "tools/upload_public_corpus.py"),
    # ── исследования ──
    *[(f"notebookes/{f}", f"research/notebooks/{f}") for f in (
        "EDA.ipynb", "EDA_only_coffee.ipynb", "EDA_traindata.ipynb", "vlms_comparison.ipynb")],
    ("build_llm_evalset.py",             "research/legacy_code/build_llm_evalset.py"),
    ("build_llm_evalset_locally.py",     "research/legacy_code/build_llm_evalset_locally.py"),
    ("scripts/02_train_reranker.sh",     "research/legacy_code/02_train_reranker.sh"),
    ("src/scraping/debug_selectors.py",  "research/legacy_code/debug_selectors.py"),
    *[(f"utils/{f}", f"research/legacy_code/utils/{f}") for f in (
        "eval_modalities.py", "eval_vlm.py", "results_utils.py")],
    # ── конфиги ──
    ("gold_criteria.md",                 "configs/evaluation/gold_criteria.md"),
    # ── тесты ──
    *[(f"tests/{f}", f"{T}/unit/{f}") for f in (
        "test_geo_intent.py", "test_place_cards.py", "test_ranking_metrics.py", "test_ranking_metrics_js.py",
        "check_ranking_metrics.js", "make_ranking_metrics_vectors.py", "test_retrieval.py",
        "test_service_filters.py", "test_stress_eval.py")],
    *[(f"tests/{f}", f"{T}/integration/{f}") for f in (
        "fake_service.py", "test_service_snapshot.py", "test_geo_cascade.py", "test_search_stream.py",
        "test_service_resources.py", "test_stress_report_page.py")],
]

NEW_INITS = {   # пакеты: короткая строка о назначении
    f"{S}/core/__init__.py":        "Инфраструктура ядра: пути репозитория, версии моделей.",
    f"{S}/documents/__init__.py":   "Документы места: единственный источник формата text_block (place_cards).",
    f"{S}/retrieval/__init__.py":   "Ретрив: гибридный поиск (семантика + BM25 + фото + RRF) и разбор «что + где».",
    f"{S}/reranking/__init__.py":   "Реранкинг: cross-encoder (bge-reranker) поверх пула ретривера.",
    "apps/__init__.py":             "Пользовательские приложения поверх place_search.",
    f"{P}/__init__.py":             "Офлайн-конвейеры: сбор данных, обучение, оценка.",
    f"{P}/data/__init__.py":        "Сбор и подготовка данных: скрейпинг, чистка, обогащение, индексация.",
    f"{P}/data/cleaning/__init__.py":   "Чистка выгрузок Apify: optimize → merge_dedup.",
    f"{P}/data/enrichment/__init__.py": "Обогащение: text_block, карты Часы/Аспекты, фото, координаты, справочник мест.",
    f"{P}/data/indexing/__init__.py":   "Индексация корпуса (FAISS/BM25).",
    f"{P}/training/__init__.py":    "Обучение: триплеты, реранкер, энкодер.",
    f"{P}/training/triplets/__init__.py": "Сборка обучающих триплетов реранкера.",
    f"{P}/training/reranker/__init__.py": "Дообучение реранкера (Slurm/A100).",
    f"{P}/training/encoder/__init__.py":  "Дообучение би-энкодера (в прод не идёт: frozen ≡ дообученный).",
    f"{P}/evaluation/__init__.py":  "Оценка: gold, LLM-судья, калибровка, стресс-набор.",
    f"{P}/evaluation/gold/__init__.py":        "Gold-оценка реранкеров по оценкам судьи.",
    f"{P}/evaluation/judge/__init__.py":       "LLM-судья: задачи, бэкенды (Groq, vLLM, GLM), кэш оценок.",
    f"{P}/evaluation/calibration/__init__.py": "Калибровка судьи: человек ↔ судья, судья ↔ судья, шум.",
    f"{P}/evaluation/stress/__init__.py":      "Стресс-набор трудных сценариев.",
    "tools/__init__.py":            "CLI и вспомогательные утилиты.",
}

# ── переписывание импортов: (regex, замена), порядок важен (частное раньше общего) ──
IMPORT_RULES = [
    (r"\bfrom src import retrieval as R\b",        "from place_search.retrieval import hybrid as R"),
    (r"\bfrom src\.retrieval import\b",            "from place_search.retrieval.hybrid import"),
    (r"\bfrom src\.artifacts import\b",            "from place_search.artifacts import"),
    (r"\bimport src\.artifacts\b",                 "import place_search.artifacts"),
    (r"\bsrc\.artifacts\.load_context\b",          "place_search.artifacts.load_context"),
    (r"(?<![\w.])src\.artifacts\b(?=\s*,)",        "place_search.artifacts"),       # monkeypatch.setattr(src.artifacts, …)
    (r"\bfrom src\.place_cards import\b",          "from place_search.documents.place_cards import"),
    (r"\bfrom src\.ranking_metrics import\b",      "from place_search.ranking_metrics import"),
    (r"\bfrom src\.geo_intent import\b",           "from place_search.retrieval.geo_intent import"),
    (r"\bimport src\.service as svc\b",            "import place_search.service as svc"),
    (r"\bfrom src\.service\.(\w+) import\b",       r"from place_search.service.\1 import"),
    (r"\bfrom src\.service import\b",              "from place_search.service import"),
    (r"\bfrom rerank_stage3 import\b",             "from place_search.reranking.cross_encoder import"),
    (r"\bfrom backend\.api import app\b",          "from apps.api.main import app"),
    (r"\bfrom backend import api as module\b",     "from apps.api import main as module"),
    (r"\bfrom backend import api\b",               "from apps.api import main as api"),
    (r"\bimport src\.service as svc\b",            "import place_search.service as svc"),
    # строковые имена модулей (svc.reload)
    (r'"src\.place_cards"',     '"place_search.documents.place_cards"'),
    (r'"src\.geo_intent"',      '"place_search.retrieval.geo_intent"'),
    (r'"src\.retrieval"',       '"place_search.retrieval.hybrid"'),
    (r'"src\.ranking_metrics"', '"place_search.ranking_metrics"'),
]


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def main():
    for old, new in MOVES:
        if not (ROOT / old).exists():
            sys.exit(f"нет файла для переноса: {old}")
        (ROOT / new).parent.mkdir(parents=True, exist_ok=True)
        git("mv", old, new)
    git("rm", "-r", "-q", "frontend-react")
    for path, doc in NEW_INITS.items():
        p = ROOT / path
        assert not p.exists(), path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'"""{doc}"""\n', encoding="utf-8")
        git("add", path)
    changed = []
    for rel in git("ls-files", "*.py").split():
        p = ROOT / rel
        src = p.read_text(encoding="utf-8")
        out = src
        for pat, rep in IMPORT_RULES:
            out = re.sub(pat, rep, out)
        if out != src:
            p.write_text(out, encoding="utf-8")
            changed.append(rel)
    print(f"перенесено {len(MOVES)} файлов, новых пакетов {len(NEW_INITS)}, импорты переписаны в {len(changed)} файлах:")
    for rel in changed:
        print("   ", rel)


if __name__ == "__main__":
    main()
