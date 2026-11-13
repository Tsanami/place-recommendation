# Данные и артефакты

Всё здесь — под DVC: в git лежат только `.dvc`-файлы и `dvc.lock` с md5. Восстановить версию:
`git checkout <коммит> && dvc pull` (хранилище DVC — `docs/methodology/reproducibility.md`; **пока не настроено**).

## Граф данных (dvc.yaml) — как он подтверждён

Граф восстановлен по реальным чтениям и записям кода, а не по именам скриптов. Каждое ребро подтверждено.

| Шаг | Вход → выход | Доказательство | В dvc.yaml |
|---|---|---|---|
| `clean_places` | 6 выгрузок Apify + `items.json` → `data/processed/places_clean.csv` | перезапуск 2026-11-13 побайтно; `places_clean.csv` (05.06 15:55) старше питерских выгрузок (16:00–16:01) → они не входили | живой |
| `dedup_places` | `places_clean.csv` → `places.csv` | перезапуск побайтно; у всех строк `_source_file = places_clean.csv` (README описывал обратный порядок) | живой |
| `merge_reviews` | `places.csv` + отзывы скрейпера → `places_merged.csv` (pid = номер строки) | ячейка 5 ноутбука, вынесена в скрипт; содержимое совпало, но 9 значений `totalScore` pandas в Colab форматировал иначе | frozen |
| `build_index` | `places_merged.csv` → FAISS текст/фото, эмбеддинги, `places_metadata.csv` | ячейки 11–17 ноутбука, GPU (Colab T4); `bm25_cache.pkl` дописывает `load_context` | frozen |
| `place_maps` | `places_merged.csv` → `photo_map.csv`, `geo_map.csv` | перезапуск побайтно (раньше скрипта не было — карты собирали руками) | живой |
| `aspects_hours_map` | сырые выгрузки + `places_metadata.csv` → `aspects_hours_map.csv` | перезапуск побайтно (после фикса концов строк: скрипт писал CRLF, git хранил LF) | живой |
| `gazetteer` | снимок метро hh.ru + `places_metadata.csv` + `geo_map.csv` → `gazetteer.json` | перезапуск побайтно (после пересборки с новыми путями в поле `sources`) | живой |

Тупиковая ветка: `make_full_dataset.py` → `data/processed/places_full_v4.csv` — файл никто не читает, его
`text_block` расходится с индексом в 9 строках; хранится как архив (`dvc add`), не как шаг.

`dvc repro` пересоберёт только живые шаги, если поменяются их входы; frozen-шаги пропускаются, а их выходы
(архивные версии, по которым построены индекс и все оценки) закреплены в `dvc.lock`.

## Что лежит и откуда

| Путь | Что | Происхождение | Незаменимо |
|---|---|---|---|
| `data/raw/apify/` (+ `spb/`) | выгрузки Apify (6 CSV, items.json; Питер — не в корпусе) | Apify, платно | да |
| `data/raw/reviews_scraper/` | отзывы и фото 7186 мест; пилот 1250 мест | Playwright-скрейпер | да |
| `data/raw/external/metro_hh.json` | снимок станций api.hh.ru | разовая загрузка | снимок |
| `data/processed/` | places_clean → places → places_merged; places_full_v4 (архив) | `dvc.yaml` | — |
| `data/reference/` | photo_map, geo_map, aspects_hours_map, gazetteer | `dvc.yaml` | — |
| `data/gold/gold_set/` | 67 gold-запросов (txt, jsonl с qid), пул 67×100, старые пулы | 06_build_gold_pool | запросы — да |
| `data/gold/calibration/` | якорь 200 пар, ключ слепой разметки, ручные метки (в т.ч. аудит) | ручной труд | **да, чувствительно** |
| `data/gold/stress/`, `data/gold/legacy/` | 222 стресс-запроса; eval_llm (160) | build_stress_set; генерация Qwen | заморожены |
| `artifacts/indexes/jina-clip-v2/` | FAISS, эмбеддинги, `places_metadata.csv` (истина по pid), BM25 | `build_index` | GPU-часы |
| `artifacts/training/reranker/` | триплеты v1–v3 + debug, пилот | EXP-009 | v1 — да |
| `artifacts/training/judge/` | задачи судьи train, оценки GLM и Qwen72B, пилоты | EXP-009 | оценки — да |
| `artifacts/evaluation/judge/{gold,calibration,stress,legacy_evalllm}/` | задачи и оценки судей (+ рассуждения CoT, сайдкары `.meta.json`) | EXP-011…026 | да |
| `artifacts/evaluation/runs/<EXP>/` | тяжёлые выходы прогонов | эксперименты | — |
| `apps/web/fixtures.json` | офлайн-ответы /search для фронта (**устарел**: собран до карты Часы/Аспекты в git) | `tools/dump_fixtures.py` (GPU) | — |
| `research/notebooks/baseline_with_outputs.ipynb`, `docs/references/papers/` | ноутбук векторизации с выходами; PDF статей | — | — |

Полная опись с md5 и бывшими путями — `research/reports/migration_data_map.csv`.

## Известные особенности данных

- **pid = номер строки** сборки 2026-06-09; 7192 строки на 7186 мест Яндекса: 3 места продублированы ×3
  (три строки `places.csv` делят один url, слияние по url их размножило; pid 3275–3284, кроме 3278).
  Исправление = новое пространство pid (новая версия корпуса).
- Публичный датасет `Tsanami/moscow-places-7k` на HF — другая выборка полей (без `place_id` и `text_block`),
  не то, что индексирует сервис; содержит имена авторов отзывов и телефоны (`docs/methodology/data_protection.md`).
