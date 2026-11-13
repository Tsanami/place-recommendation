# Перенос проекта в новую структуру (2026-11-12…13)

Исходный проект — `~/Documents/vk-job` (ветка `refactor/demo-service`, коммит `f80e09c`), он не менялся.
Новая структура собрана в независимой копии; сценарии переноса — `docs/history/migration_2026-11/`.

## Что проверено

| Проверка | Итог |
|---|---|
| Тесты (было 118) | все проходят; тест-снимок сервиса (`tests/fixtures/service_snapshot.json`, md5 `a3d9720b…`) не изменился |
| Документы мест (reranker/judge/index/raw/thin) для всех 7192 мест | побайтно как у старого кода |
| Карты фото и координат, Часы/Аспекты, справочник мест | собираются заново побайтно (справочник — после правки путей в поле `sources`, см. ниже) |
| Отчёт стресс-набора EXP-026 | пересчитывается в тот же результат |
| κ на аудированном якоре (EXP-021) | 0.7564 — как в архиве |
| «Ничего не потеряно» (`tools/check_migration.py`) | каждый файл исходного проекта учтён: 176 — тем же md5, 79 — код в истории git, 1 zip — всем содержимым, 9 — исключены с причиной (`migration_inventory.csv`) |
| Гигиена репо (`tools/check_repo.py`) | данные только под DVC, секретов и чувствительных файлов в git нет |

## Данные: что куда и что переименовано

Полная карта «было → стало» с md5 — `migration_data_map.csv` (145 файлов, 1.89 ГБ; 34 переименованы).
Переименования исправляют вводящие в заблуждение имена:

| Было | Стало | Почему |
|---|---|---|
| `judge_files/judge_cache_goldcrit_llama_cot.jsonl` | `artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl` | основные gold-оценки; файлы Llama назывались по скрипту для Qwen |
| `judge_files/judge_cache.jsonl` | `…/gold/labels/llama-3.3-70b-versatile-groq.jsonl` | это оценки Groq-70B (ранняя рубрика), не «кэш вообще» |
| `judge_files/judge_cache_goldcrit_qwen72b.jsonl` | `…/gold/labels/qwen2.5-72b-awq_nocot.jsonl` | Qwen без CoT (7395 пар) |
| `judge_files/judge_cache_calib200_cot.jsonl` | `…/calibration/labels/qwen2.5-72b-awq_cot.jsonl` | судья — Qwen2.5-72B |
| `reranker_training/v2/train_llm03_debug.jsonl` | `artifacts/training/reranker/v2/train_llm03_glm_debug.jsonl` | это debug-файл GLM (4606 запросов) |
| `reranker_training/v2/train_llm03.jsonl` | `artifacts/training/reranker/pilot/train_llm03_llama31-8b_50q.jsonl` | смоук-пилот на 50 запросах (судья 8b) |
| `results.csv` | `data/raw/reviews_scraper/results_pilot_2026-06-04.csv` | это не результат эксперимента, а пилотный прогон скрейпера |

**Не перенесено (с причиной):** точные дубли — `vectorized_output.zip` (всё содержимое есть), `_ckpt_*`
(равны итоговым файлам), `data/places_merged.csv` (= `vectorized_output/merged.csv`); служебный чекпоинт
ноутбука `_ckpt_pos.txt` (5 байт); окружение `venv/`, кэши, `.DS_Store`, чистый worktree сессии Claude.

**Изменено при переезде (содержимое не меняет смысл):**
- `data/reference/gazetteer.json` пересобран: поменялось только поле `sources` (пути); места и синонимы
  те же; прежняя версия — `tests/fixtures/gazetteer.json` и история git.
- `pipelines/data/indexing/baseline.ipynb` в git — без выходов и состояния виджетов Colab (60 МБ → 42 КБ),
  код ячеек тот же; оригинал с выходами — `research/notebooks/baseline_with_outputs.ipynb` (DVC).

## Эксперименты

27 прошлых экспериментов (EXP-001…027 = E01…E27 аудита) — в `research/experiment_registry.csv` со статусом
`archived`. В каждой папке: README из 13 разделов, конфиг (только известное), legacy-manifest, метрики
с источником каждого числа. `python -m tools.experiments validate --all` перечисляет, чего у каждого нет.

**Восстановлено из истории git** (файлы перезаписывались): результат EXP-014 (Qwen без CoT, κ 0.4421,
коммит `b81efce`) и исходный результат EXP-013 от 2026-08-03 (коммит `f78d2f0`).

**Расхождения заметок с файлами (исправлены по файлам):**

| Где | В заметках | По файлу / пересчёту |
|---|---|---|
| EXP-006, диапазон recall@100 свипа RRF | 0.775–0.806 | 0.6625–0.8063 |
| EXP-007, знаковый тест frozen vs ft (70/70/20) | p = 0.53 | p ≈ 1.0 |
| EXP-008, κ 8b ↔ 70b | 0.36 («каппа») | невзвешенная κ; квадратичная (основная в проекте) — 0.644 (EXP-028) |
| EXP-021, κ Qwen на аудированном якоре | файл «qwen audited» = 0.466 | файл посчитан на НЕаудированных метках (`.INVALID`); на аудированных — 0.477 |
| EXP-018, `calib_kappa_cot_bytext.json` | — | пустой прогон (n = 0), оставлен с суффиксом `.EMPTY` |
| арка `v1` | «тег v1» | аннотированный тег (объект `1446d2e…`) → коммит `731797e…` = текущий `main` |

**Невоспроизводимо:** веса H100 (EXP-004), дообучение энкодера без чисел (EXP-005), CoT-правило без кода (EXP-020).

**Числа только из заметок — пересчитаны без моделей 2026-11-13** (`tools.experiments run`, manifest с версиями
входов; прогоны на незакоммиченных правках — `--allow-dirty`, полный diff в `provenance/`):
EXP-008 → EXP-028 (совпали; «κ 0.36» — невзвешенная, квадратичная 0.644), EXP-009 → EXP-029 (доли добора),
EXP-017 → EXP-030 (шум судьи), EXP-019 → EXP-031 (совпадение судей 62%), EXP-021 → EXP-032 (κ Qwen 0.477 и
все числа Llama на исправленном якоре). Все совпали.

## Что ждёт с кластера

Файлы, которых нет на маке (скорее всего лежат в `/home2/<user>/vk-job`): `results/ablation_raw_frozen.json`,
`judge_files/judge_cache_goldcrit_qwen72b_cot.jsonl`, `judge_files/judge_calib200_{,llama_}cot_bytext.jsonl`,
`judge_tasks_gold_200{,_perm}.jsonl` (входы EXP-017), логи задач `~/logs/*.out` (версии библиотек),
`pip freeze` окружений кластера (`requirements/locks/README.md`).

## Удалённое версионирование — не завершено

Хранилище DVC не настроено (адрес не придумывается — инструкции в `docs/methodology/reproducibility.md`).
До его настройки данные лежат только в рабочей копии и локальном кэше DVC, у всех экспериментов
`archive_status = local_only`.
