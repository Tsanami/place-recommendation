# Сбор и подготовка данных

Порядок шагов — реальный (подтверждён перезапуском и датами файлов; старое README описывало обратный порядок
чистки). Шаги 2–3 и 5–7 — стадии `dvc.yaml`: `dvc repro` пересоберёт то, у чего поменялись входы.

| # | Шаг | Команда | Выход |
|---|---|---|---|
| 1 | Сбор мест — Apify (поисковые запросы-категории × Москва; 28 запросов — колонка `query`) | вне репо (платно) | `data/raw/apify/` |
| 2 | Чистка: ~19 полей, дедуп по placeId | `python pipelines/data/cleaning/optimize_dataset.py --input "data/raw/apify/*.csv" data/raw/apify/items.json --output data/processed/places_clean.csv` | `places_clean.csv` |
| 3 | Дедуп и `found_by_queries` | `python pipelines/data/cleaning/merge_dedup_datasets.py --input data/processed/places_clean.csv --output data/processed/places.csv` | `places.csv` |
| 4 | Отзывы (до 10) и фото (до 5) — Playwright | `python pipelines/data/scraping/yandex_maps_scraper.py --input data/processed/places.csv --output …` (нужен `playwright install chromium`) | `data/raw/reviews_scraper/extra_photos_reviews.csv` |
| 5 | Места + отзывы → pid = номер строки (frozen) | `python pipelines/data/indexing/merge_reviews.py --output …` | `places_merged.csv` |
| 6 | Индекс: jina-clip-v2 → FAISS текст/фото, `places_metadata.csv` (frozen, GPU) | `pipelines/data/indexing/baseline.ipynb` в Colab | `artifacts/indexes/jina-clip-v2/` |
| 7 | Справочники сервиса | `build_place_maps.py`, `build_aspects_hours_map.py`, `build_gazetteer.py` (`pipelines/data/enrichment/`) | `data/reference/` |

- `make_full_dataset.py` — тупиковая ветка (`places_full_v4.csv`, никто не читает); `05_reindex.py` — переиндексация
  после смены весов энкодера (в прод не используется: дообученный энкодер ≡ frozen).
- Публичный корпус на HF (`Tsanami/moscow-places-7k`) — `tools/upload_public_corpus.py`; к индексу сервиса отношения не имеет.
- Новый сбор (>10k мест) = новое пространство pid: пересборка индекса, пересуд gold и новая версия данных под DVC.

Запускать из корня репо с `PYTHONPATH=src:.` (или после `pip install -e . --no-deps`); зависимости — `requirements/data.txt`.
