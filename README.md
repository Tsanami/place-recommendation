# Рекомендация мест Москвы

Поиск мест (кафе, музеи, парки, смотровые…) по запросу на естественном языке: «уютная кофейня поработать»,
«место с панорамным видом». 7192 места с Яндекс.Карт: описание, особенности, до 10 отзывов, до 5 фото.
Проект — основа ВКР, поэтому каждый результат привязан к версиям кода, данных и моделей.

**Архитектура — retrieve → rerank:** гибридный ретрив (jina-clip-v2 + FAISS, BM25 с лемматизацией, фото) с
взвешенным RRF → cross-encoder `bge-reranker-v2-m3` (готовый и дообученные арки) → FastAPI + HTML-фронт.
Качество меряется на gold-наборе (67 запросов, пул 67 × 100) по оценкам LLM-судьи Llama-3.3-70B, который
откалиброван по ручной разметке (κ = 0.756, EXP-021).

> **Удалённое версионирование не завершено.** Данные и артефакты под DVC, но хранилище DVC ещё не настроено:
> копии есть только в этой рабочей папке и её локальном кэше DVC. Как подключить — `docs/methodology/reproducibility.md`.

## Структура

```
src/place_search/   ядро поиска (без FastAPI): документы мест, ретрив, реранк, метрики, сервис-фасад
apps/               api (FastAPI) и web (HTML-фронт)
pipelines/          офлайн: data (сбор и индексация), training (триплеты, реранкер), evaluation (gold, судья, калибровка, стресс)
research/           эксперименты (реестр + папка на эксперимент), ноутбуки, отчёты, заготовки главы ВКР
data/, artifacts/   данные и тяжёлые артефакты — под DVC (в git только .dvc-метаданные)
configs/            pipeline.yaml (ретрив/реранк), models.yaml (SHA моделей), evaluation/gold_criteria.md (рубрика судьи)
tools/              CLI экспериментов, проверки репо и переезда, синхронизация с кластером
docs/               архитектура, методология, ADR, контракт /search, история
```

Подробно — `docs/architecture/repository_structure.md`; как всё связано — `docs/architecture/system_overview.md`.

## Быстрый старт

```bash
# окружение для сервиса и тестов (версии — requirements/; полный снимок — requirements/locks/)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/runtime.txt -r requirements/evaluation.txt -r requirements/dev.txt
pip install -e . --no-deps                  # пакеты place_search, pipelines, tools, apps (или PYTHONPATH=src:.)

pytest -q                                   # тесты (без моделей; пропуски — только разрешённые, см. tests/README.md)

dvc pull                                    # данные и артефакты нужной версии (после настройки хранилища DVC)
uvicorn apps.api.main:app --port 8000       # сервис; фронт — http://localhost:8000
```

Модели (jina, реранкеры) скачиваются с HuggingFace по неизменяемым SHA из `configs/models.yaml`;
дообученные арки лежат в закрытом `Tsanami/bge-reranker-msk-ft` — нужен `HF_TOKEN`.
Запуск на Colab и кластере — `apps/api/main.py` (докстринг) и `docs/methodology/reproducibility.md`.

## Эксперименты

Реестр — `research/experiment_registry.csv`; протокол — `docs/methodology/experimental_protocol.md`.

```bash
python -m tools.experiments create --name hybrid-rrf --category retrieval
python -m tools.experiments run --id EXP-028          # штамп версий (manifest.json) + лог
python -m tools.experiments finalize --id EXP-028     # метрики → проверка → dvc push → восстановление в чистой копии
python -m tools.experiments compare EXP-023 EXP-024 --baseline EXP-024:frozen
```

Главный результат на сегодня — EXP-024 (абляция источников негативов на документе прода): на первой позиции
дообученные арки лучше готовой на +4 запроса из 67 (не значимо), по глубине выдачи разницы нет; LLM-негативы
надёжно лучше BM25+Gold. Метрики и их определения — `docs/methodology/metrics.md`.

Для сравнения качества и скорости ранжирования доступны два экспериментальных режима CatBoost. Один использует скор кросс-энкодера, второй работает по признакам ретривера и места. [Обучение, оценка на gold и подключение к API](pipelines/training/boosting/README.md)

## Данные

Конвейер «сырьё Apify → корпус → индекс → справочники» — `dvc.yaml` (граф подтверждён перезапуском, см.
`docs/architecture/data_and_artifacts.md`). Сбор — `pipelines/data/README.md`. Чувствительные данные (ключ слепой
разметки, ручные метки, отзывы с именами авторов) — только в закрытом хранилище: `docs/methodology/data_protection.md`.
