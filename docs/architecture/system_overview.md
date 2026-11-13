# Как устроена система

## Онлайн: ответ на запрос

```
запрос ─▶ apps/api/main.py (FastAPI: /search, /search/stream, /why, /health …)
            │  тонкая обёртка
            ▼
          place_search.service (фасад: boot, cascade_data, why_data, status, reload)
            │  cascade:
            ├─▶ retrieval.geo_intent      разбор «что + где» по справочнику мест
            ├─▶ retrieval.hybrid          jina-clip-v2 + FAISS (текст, фото) и BM25 → взвешенный RRF → пул 100
            ├─▶ reranking.cross_encoder   bge-reranker (готовый или арка; версия — SHA из configs/models.yaml)
            ├─▶ service.filters           пост-фильтр по пулу («молчит ≠ опровергнуто»)
            ├─▶ service.why / summary     «почему подходит», саммари карточки
            └─▶ service.judge_view        оценки судьи и метрики «в моменте» (только gold-запросы)
          ◀─ JSON (контракт — docs/search_contract.md) ─▶ apps/web (index.html; офлайн — fixtures.json)
```

Документ места, который видит реранкер, строит `place_search.documents.place_cards` — единственный владелец
формата `text_block` (ADR 0001). Из него же — документы судьи (`judge`), индекса (`index`) и старых арок (`raw`, `thin`).
Загрузка всего тяжёлого — `place_search.artifacts.load_context` (jina, FAISS, BM25, таблица мест по pid).

## Офлайн: откуда берутся данные, модели и цифры

```
pipelines/data      Apify → чистка → места + отзывы → индекс (Colab, GPU) → справочники     (dvc.yaml)
pipelines/training  запросы → кандидаты ретривера → LLM-судья 0–3 → триплеты → дообучение (A100) → HF
pipelines/evaluation  gold: пул 67×100 → судья → 07_eval_gold (метрики по аркам)
                      calibration: судья ↔ человек, судья ↔ судья, шум судьи
                      stress: трудные сценарии (отрицание, место, часы, условия…)
research            реестр экспериментов, папка на эксперимент, отчёты (tools/experiments)
```

## Что общее у онлайна и офлайна

| Модуль | Сервис | Обучение | Оценка | Сбор данных |
|---|---|---|---|---|
| `documents.place_cards` | ✓ | ✓ (триплеты) | ✓ (документы судьи) | ✓ (формат text_block) |
| `artifacts`, `retrieval.hybrid` | ✓ | ✓ (кандидаты) | ✓ (пул) | — |
| `reranking.cross_encoder`, `ranking_metrics` | ✓ | — | ✓ | — |

Поэтому они в ядре `src/place_search`, а не в `apps` или `pipelines`: одна реализация → train = eval = прод.
Метрики выдачи считает только `place_search.ranking_metrics` (JS-двойник для офлайн-фронта — `apps/web/ranking_metrics.js`).

## Ключевые инварианты

- **pid = номер строки сборки 2026-06-09** (`data/processed/places_merged.csv`): на нём FAISS, BM25, все оценки
  и триплеты. Новый сбор корпуса = новое пространство pid = пересуд и пересборка индекса.
- **Пул реранкера = 100** (`configs/pipeline.yaml: pool_size`) и в проде, и в оценке, и в судимом пуле — иначе
  покрытие оценками < 100%.
- **Версия модели — SHA коммита HF** (`configs/models.yaml`), не имя ветки.
- **Документ: обучение = оценка = прод** — расхождение уже исказило вывод о дообучении (EXP-023…025).
