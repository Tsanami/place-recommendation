# Архитектурный разбор кодовой базы (2026-09-28)

Статус (обновлён 2026-10-21):
- Нумерация в HTML-отчёте разбора другая (там №1 — метрики, №2 — карточка места) → в разговоре
  называть кандидатов по именам, не по номерам.
- **П.1 (метрики) — СДЕЛАН**, PR #5 (слит 2026-10-07): модуль `src/ranking_metrics.py` + JS-двойник
  `frontend-html/ranking_metrics.js`, общие тест-векторы (pytest гоняет node), `judge.pool_grades` в
  ответе `/search`; удалены 03, 09, метрики `rerank_stage3`, CSV-путь 07; 07 пишет `per_query`.
  Фикстуры пересобраны на Colab (`--topn 100`), офлайн == бэкенд 41/41.
- **П.3 (документ реранкера) — СДЕЛАН**, PR #4 (слит 2026-10-02): модуль `src/place_cards.py`,
  глоссарий `CONTEXT.md`, решение `docs/adr/0001`. Разбор шёл шире, чем здесь описано: документов было
  не три, а восемь (плюс тонкий бриф train-меток v2/v3, `place_brief`, вид для разметчика,
  `truncate_card_to_llm_view`).
- **П.2 (поиск отдаёт ровно k) — СДЕЛАН** на ветке `refactor/rank-exact-k` (2026-10-21, 2 коммита, не
  запушено): `rank_for_query` и `fuse` (гео-ветка, PR #8 — та же ловушка) режут `[:k]` внутри; ручные
  срезы и комментарии «~3×k» убраны; `tests/test_retrieval.py` (на старом коде 4 из 8 падают). Без
  `per_source_k` (YAGNI). `_safety_check` и `generate_candidates` удалены по решению пользователя.
  Поведение изменилось только у 06 (реранкер-режимы — ровно pool_depth) и у добора негативов 01/
  build_triplets (строго ранги 31–100) — при следующих запусках; текущий gold и арки не задеты.
- Новые находки после этого файла:
  - `generate_candidates` демка не вызывала НИКОГДА (по истории git: единственный вызов был в 08,
    режим eval_llm, удалён 55c60b0 2026-09-28; «прод-путь» из комментариев 01/07/inspect_cascade —
    мёртвый) → `_safety_check` не работал нигде (→ П.2, удалены);
  - 12 из 18 коммитов `app_demo.py` правят и `index.html` (→ П.5);
  - при фильтрах «вклад реранкера» сравнивает отфильтрованный реранк с неотфильтрованным ретривером
    (онлайн и офлайн);
  - `utils/eval_modalities.py` — своя копия `rank_for_query`/`generate_candidates` на глобалях (→ П.6).
- **П.5 (распил app_demo) — СДЕЛАН** на ветке `refactor/demo-service` (2026-10-21, 6 коммитов, не запушено):
  пакет `src/service/` (resources, rerankers, cascade, why, summary, text, items, filters, judge_view +
  интерфейс в `__init__`: status() для /health, reranker_listing() для /rerankers); Gradio удалён
  (решение пользователя); бэкенд и скрипты ходят только через интерфейс; фильтр — `filters.apply`,
  судья в ответе — `judge_view.block`. Сеть безопасности — тест-снимок 51 сценария на фейковом мире
  (`tests/fake_service.py`), записан ДО переноса и не менялся; функции сверены по синтаксическим деревьям.
  Гео- и why-тесты переписаны на общий мир (через интерфейс). Следом — распил frontend-html (этап 3).
  Перед ним слит PR #10 (2026-10-21): страница «Трудные сценарии» + карта выключена по умолчанию.
- Остальные пункты (П.4 протокол судьи, П.6 мёртвый код: utils/eval_modalities.py,
  rerank_stage3.make_search_with_rerank, frontend-react/) — не начаты.

Общий корень почти всех ловушек из CLAUDE.md: одно и то же понятие (метрики, документ реранкера,
протокол судьи, глубина пула) реализовано в нескольких местах, и копии уже разошлись.
Кандидаты ниже упорядочены по «польза / стоимость».

---

## P1 — живые баги, дёшево

### 1. Метрики судьи в трёх копиях, фронтовая считает иначе

| где | роль |
|---|---|
| [scripts/07_eval_gold.py:52](../scripts/07_eval_gold.py#L52) `eval_all` | эталон (агрегат по запросам) |
| [app_demo.py:279](../app_demo.py#L279) `_judge_metrics` | «один в один как в 07» — формулы совпадают |
| [frontend-html/index.html:1151](../frontend-html/index.html#L1151) `judgeMetrics` | «зеркало app_demo» — **формулы другие** |

Расхождения JS против Python:
- `ndcg_graded`: идеал = пересортировка ПОКАЗАННЫХ оценок, а не лучшие k оценок ПУЛА → всегда завышен;
- `map`: `ap / hits` вместо `ap / min(R, k)` → завышен;
- `ndcg_bin`: IDCG = `dcg(n единиц)` вместо `dcg(min(R, k) единиц)` → расходится при R < k;
- `prec`: делит на число оценённых, а не на k (совпадает только при 100% покрытии).

Проверка на синтетике (топ-10 = девять g=1 + один g=2 на 10-м месте, в пуле R=15):

| метрика | бэкенд (`_judge_metrics`) | офлайн-фронт (`judgeMetrics`) |
|---|---|---|
| ndcg_graded | 0.161 | **0.783** |
| map | 0.01 | **0.1** |
| prec, ndcg_bin, mrr, recall | совпадают | совпадают |

Следствие: в офлайн-режиме (`buildOffline`, [index.html:1216](../frontend-html/index.html#L1216))
метрики реранкера пересчитываются JS-ом, а метрики ретривера берутся из фикстуры (формула бэкенда) →
**«вклад реранкера» в офлайн-демке завышен** (сравниваются разные формулы).

Что сделать:
- `src/metrics.py`: `query_metrics(ranked, grades, k=10, thr=2)` — один запрос; 07 агрегирует её,
  `app_demo` вызывает напрямую. Старые single-relevant `_metrics` (rerank_stage3, 03, 09, utils) —
  отдельная функция там же или удалить вместе со скриптами.
- Фронт: переписать `judgeMetrics` по тем же формулам; в фикстуру (`dump_fixtures.py`) класть
  `judge.pool_grades` ({pid: g} по пулу, ~100 пар на запрос), чтобы JS знал R и идеал graded.
- Общий файл тест-векторов (`tests/metrics_vectors.json`: вход + ожидаемый выход), который
  прогоняют и pytest, и `node` — иначе «зеркало» снова разъедется.

### 2. `rank_for_query(mode="all", k)` возвращает union ~3×k

[src/retrieval.py:64](../src/retrieval.py#L64): в `all` k — глубина на КАЖДЫЙ источник, фьюжн
отдаёт объединение. В CLAUDE.md это записано трижды как ловушка; 9 мест вручную дописывают `[:k]`,
три — нет:

- [scripts/03_evaluate.py:93](../scripts/03_evaluate.py#L93) — реранкер скорит ~300, а не 100 (не прод-верно);
- [scripts/06_build_gold_pool.py:255](../scripts/06_build_gold_pool.py#L255) — реранкер-режимы пула
  (источник тех ~695 пар «с глубины >100»);
- [scripts/06_build_gold_pool.py:220](../scripts/06_build_gold_pool.py#L220) `--full-pool` —
  корректен только при переданном `--max-per-query`;
- `01_build_train_data.py:353` / `build_triplets.py:131` (`deep_src`, k=DEEP_NEG_K=100) — на практике
  безвредно (добор берёт первые по рангу), но документированная глубина «хвост до 100» неверна.

Что сделать: `rank_for_query(..., k, per_source_k=None)` возвращает РОВНО k; `per_source_k`
по умолчанию = k. Для мест, где уже стоит `[:k]`, числа не меняются (при per_source_k = k порядок RRF
тот же) → после правки убрать все ручные `[:k]`. Проверить: для 67 gold-запросов старый
`rank_for_query(k=100)[:100]` == новый `rank_for_query(k=100)`.

---

## P2 — корректность экспериментов (разблокирует «Что осталось» 1(а))

### 3. Документ реранкера выбирается неявно

| документ | реализация | кто использует |
|---|---|---|
| raw `text_block[:1500]` | [src/retrieval.py:104](../src/retrieval.py#L104) `doc_text` | 01, 01b, 03 (train и старый eval) |
| prod (compact + Часы/Аспекты) | [rerank_stage3.py:95](../rerank_stage3.py#L95) `make_doc_fn` | app_demo, 06, 07, 08, inspect_cascade |
| judge (то же, 2000 симв) | `compact_text_block` напрямую | gold_pool_to_tasks |

Бюджет 1500 задан в четырёх местах: `pipeline.yaml: doc_max_chars`, `rerank_stage3.DOC_MAX_CHARS`,
`app_demo.DEMO_DOC_CHARS`, дефолт `doc_text`. `max_length=512` — в `make_rerank_scorer` и
`app_demo.RERANK_MAX_LEN`.

Главный вывод проекта (train ≠ prod документ → преимущество дообучения почти исчезло) — прямое
следствие этой развилки.

Что сделать:
- одна точка: `make_doc_fn(ctx, kind="prod" | "raw" | "judge")` в `src/` (рядом с textblock);
- бюджеты (`reranker_doc_chars: 1500`, `judge_doc_chars: 2000`, `reranker_max_len: 512`) — в `pipeline.yaml`;
- `R.doc_text` удалить → 01 / build_triplets / 01b выбирают документ явно (`--doc`), и пишут `doc_kind`
  в метаданные триплетов. Переобучение на прод-документе = смена флага.
- гейт `_assert_prod_differs` из 07 переехать внутрь `make_doc_fn(kind="prod")` (падать на любом
  потребителе, а не только в 07).

### 4. Протокол судьи в трёх копиях + ремап qid↔текст в ~13 файлах

`build_judge_prompt` / `parse_grades` в:
[08_llm_judge.py:170](../scripts/08_llm_judge.py#L170),
[judge_local_kaggle.py:106](../scripts/judge_local_kaggle.py#L106),
[judge_glm_zai.py:61](../scripts/judge_glm_zai.py#L61) — md5 тел `parse_grades` у всех трёх разные,
у GLM нет CoT. Ровно так случилась ловушка «CoT → все нули».

Ключ кэша то qid, то текст; ремап `gold_queries.jsonl` переписан в: app_demo, 01, 01b, 06, 07, 08,
10, calc_calib_kappa, dump_fixtures, gold_pool_to_tasks, judge_vs_human, select_calib_pairs + sbatch.

Что сделать:
- `src/judge_protocol.py`: промпт (с `cot`), парсер (плоский + CoT), запись кэша;
- один загрузчик `load_grades(path) -> {qid: {pid: g}}`: понимает оба формата ключа, ремапит
  текст→qid через `gold_queries.jsonl`, **громко падает**, если карта нужна, а её нет.

**Открытый вопрос:** `judge_local_kaggle.py` должен оставаться однофайловым для заливки на Kaggle?
Если да — держать копию, но с тестом «копия == src/judge_protocol» (сверка на тест-векторах).
Если основной путь теперь Slurm с полным rsync — ограничение снято, импортировать из `src/`.

---

## P3 — сопровождаемость

### 5. `app_demo.py` (1261 строка) = Gradio-демо И сервисный слой FastAPI

В одном файле: конфиг-константы, загрузка и состояние в модульных глобалях (`CTX`, `DOC_FN`,
`_RERANKERS`, `_JUDGE`, `_PHOTOS`, `_GEO` + самовосстановление после `importlib.reload`), судья и
метрики, «почему подходит» (~270 строк), саммари, фильтры, гео, карточки, HTML/CSS Gradio,
оркестрация `cascade_data`, Gradio UI, `main`.

Связность наружу через приватное: [backend/api.py](../backend/api.py) читает `demo._RERANKERS`;
`scripts/why_tune.py` зовёт `A._why_scored`, `A._why_select`, `A._load_judge`, `A._norm_q`, `A._meta`.

Что сделать — `src/service/`:
- `engine.py` — класс `Engine` (ctx, doc_fn, кэш реранкеров, фото/гео-карты) вместо глобалей;
- `cascade.py` — `cascade_data` (ретрив → реранк → дедуп → фильтр → сортировка → why → судья);
- `explain.py` — why + summary; `filters.py`; `cards.py`; `judge_view.py` (через `src/metrics`, п.1);
- `app_demo.py` → тонкая Gradio-обёртка (или удалить, если Gradio больше не нужен — основной фронт
  `frontend-html`). **Вопрос:** Gradio ещё используется для показов?

Контракт `/search` (`docs/search_contract.md`) не меняется.

### 6. Мёртвый код и упаковка

- [rerank_stage3.py:175](../rerank_stage3.py#L175) `make_search_with_rerank` — вызывает
  `generate_candidates` без ctx и с несуществующими kwargs (`use_semantic=...`) → упадёт при первом
  вызове; вызовов нет. `evaluate_rerank` / `_metrics` там же — вызовов нет.
- `scripts/03_evaluate.py` — свой `load_reranker(name, device)` и свой `_metrics` (дубль rerank_stage3).
- `frontend-react/` — заброшен (так и записано в CLAUDE.md), удалить.
- 19 файлов с `sys.path.insert`; `rerank_stage3.py` в корне, вне `src/` → ровно из-за этого
  «на кластер уехал старый rerank_stage3». Перенести в `src/rerank.py`, добавить `pyproject.toml` +
  `pip install -e .`.
- Защита от устаревшего кода на кластере: 07 (и train-sbatch) пишет в `--out` git SHA + флаг
  незакоммиченных изменений.

### Мелочь

[rerank_stage3.py:51](../rerank_stage3.py#L51) `load_reranker` знает только cuda/cpu → на маке jina
на MPS, а реранкер на CPU. Если не намеренно (MPS-память?) — добавить ветку `mps`.

---

## Порядок

1. **П.1 и П.2** — баги, по несколько файлов, проверяются синтетикой.
2. **П.3** — напрямую готовит переобучение на прод-документе.
3. **П.4** — после ответа про однофайловость `judge_local_kaggle.py`.
4. **П.5–6** — когда появится время на рефакторинг демки.
