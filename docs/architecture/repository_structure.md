# Структура репозитория

```
place-recommendation/
├── src/place_search/           ядро поиска (pip install -e .), не импортирует FastAPI, apps, pipelines, research, tools
│   ├── core/                   paths.py (всё от корня репо, не от CWD), revisions.py (имя ветки HF → SHA)
│   ├── documents/place_cards.py   документы места reranker/judge/index/raw/thin — единственный владелец формата
│   ├── retrieval/              hybrid.py (семантика + BM25 + фото + RRF), geo_intent.py («что + где»)
│   ├── reranking/cross_encoder.py
│   ├── service/                фасад сервиса (cascade, filters, why, summary, judge_view, rerankers, resources…)
│   ├── ranking_metrics.py      формулы метрик выдачи (JS-двойник — apps/web/ranking_metrics.js)
│   └── artifacts.py            load_context: модель + FAISS + BM25 + таблица мест
├── apps/api/main.py            FastAPI; apps/web/ — фронт (index.html, report.html, showcase/stress_report.json)
├── pipelines/                  офлайн; общая логика — модули, скрипты — CLI-обёртки
│   ├── data/                   scraping/ cleaning/ enrichment/ indexing/  + README (порядок шагов)
│   ├── training/               triplets/ (triplets_core.py) reranker/ encoder/
│   └── evaluation/             gold/ judge/ (judge_core.py) calibration/ stress/
├── research/
│   ├── experiment_registry.csv реестр всех экспериментов
│   ├── experiments/<категория>/EXP-XXX-имя/   README, config.yaml, manifest.json, metrics.json, results/
│   ├── notebooks/  legacy_code/  reports/ (отчёты, thesis/ — заготовки главы ВКР)
├── data/                       raw/ processed/ reference/ gold/   — под DVC
├── artifacts/                  indexes/ training/ evaluation/      — под DVC
├── configs/                    pipeline.yaml, models.yaml, evaluation/gold_criteria.md
├── tools/                      experiments/ (CLI), check_repo.py, check_migration.py, cluster_sync.sh, colab_pack.sh, dump_*.py
├── tests/                      unit/ integration/ fixtures/ conftest.py (разрешённые пропуски)
├── docs/                       architecture/ methodology/ experiments/ adr/ history/ references/ search_contract.md
├── requirements/               runtime / evaluation / training / data / dev + locks/
└── dvc.yaml dvc.lock pyproject.toml pytest.ini README.md CLAUDE.md CONTEXT.md
```

## Правила (проверяются тестами)

- `place_search` не импортирует `apps`, `pipelines`, `research`, `tools`, FastAPI (`tests/unit/test_layout.py`).
- Скрипты не загружают друг друга по пути к файлу: общая логика — в импортируемых модулях
  (`judge_core.py`, `triplets_core.py`), скрипт с цифрой в имени — только CLI.
- Пути — от корня репо (`place_search.core.paths`), а не от папки запуска (`tests/unit/test_paths.py`).
- В git под `data/` и `artifacts/` — только `.dvc` и `.gitignore` (`tools/check_repo.py`, `tests/unit/test_check_repo.py`).
- `judge_local_kaggle.py` и `judge_glm_zai.py` — самодостаточные файлы (Kaggle, Colab): без импортов проекта.

## Запуск кода

Из корня репо с `PYTHONPATH=src:.` или после `pip install -e . --no-deps`:
`python pipelines/evaluation/gold/07_eval_gold.py …`, `python -m tools.experiments …`, `uvicorn apps.api.main:app`.
sbatch-файлы сами выставляют `PYTHONPATH`; репо на кластере по умолчанию — `$HOME/place-recommendation`.

## Было → стало

Переезд 2026-11-12…13 — `research/reports/legacy_migration.md`. Код:

| Было | Стало |
|---|---|
| `backend/api.py`, `frontend-html/` | `apps/api/main.py`, `apps/web/` |
| `src/{artifacts,ranking_metrics,place_cards,retrieval,geo_intent}.py`, `rerank_stage3.py` | `src/place_search/…` (`documents/`, `retrieval/hybrid.py`, `reranking/cross_encoder.py`) |
| `src/service/*` | `src/place_search/service/*` |
| `src/scraping/`, `data/*.py` | `pipelines/data/{scraping,cleaning,enrichment}/` (`sanitize_train_data.py` → `pipelines/training/triplets/`) |
| `scripts/01*, build_triplets, 02, 04*` | `pipelines/training/{triplets,reranker,encoder}/` |
| `scripts/06, 07, 10, inspect_cascade, eval_gold_a100` | `pipelines/evaluation/gold/` |
| `scripts/08, judge_*, gold_pool_to_tasks` | `pipelines/evaluation/judge/` |
| `scripts/*calib*, judge_vs_human, judge_agreement, make_stability_subset, judge_stability` | `pipelines/evaluation/calibration/` |
| `scripts/*stress*` | `pipelines/evaluation/stress/` (`stress_sync.sh` → `tools/cluster_sync.sh`) |
| `scripts/dump_*, why_tune`, `data/upload_to_hf.py` | `tools/` |
| `notebookes/`, `utils/`, `build_llm_evalset*`, `02_train_reranker.sh` | `research/notebooks/`, `research/legacy_code/` |
| `gold_criteria.md`, `requirements.txt` | `configs/evaluation/gold_criteria.md`, `requirements/` |
| `results/`, `outputs_results/`, `judge_files/`, `reranker_training/`, `vectorized_output/` | папки экспериментов, `artifacts/`, `data/` (карта с md5 — `research/reports/migration_data_map.csv`) |
| `frontend-react/` | не перенесён (заброшен; есть в истории git) |
