# Два варианта CatBoost

Обе арки переупорядочивают один пул взвешенного RRF. B использует ранг и балл RRF,
ранги в семантической, фотографической и полнотекстовой ветках, рейтинг места,
логарифм числа отзывов, наличие метро и пересечение слов запроса с названием
и категориями. A добавляет оценку кросс-энкодера на документе `reranker`.
Колонки в обучении и поисковом сервисе строит один модуль `place_search.reranking.boosting`.

## Команды

Запускать из корня проекта. Для подготовки нужен рабочий runtime с индексами и GPU
кластера. Для обучения CatBoost и сравнения по подготовленным файлам достаточно CPU
с NumPy и зависимостями из `requirements/boosting.txt`. Укажите существующую папку
выходов вне архивных каталогов репозитория.

```bash
export PYTHONPATH=src:.
export BOOST_OUT=/tmp/place-boosting
mkdir -p "$BOOST_OUT"
export BOOST_CE=BAAI/bge-reranker-v2-m3

python -m pipelines.training.boosting prepare \
  --queries data/gold/gold_set/gold_queries.jsonl \
  --grades artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl \
  --fixed-gold-pool \
  --cross-encoder "$BOOST_CE" --out "$BOOST_OUT/gold.json"

python -m pipelines.training.boosting prepare \
  --tasks artifacts/training/judge/tasks_train_thin.jsonl \
  --grades artifacts/training/judge/labels/glm-4.5-flash.jsonl \
  --max-queries 300 --seed 42 --cross-encoder "$BOOST_CE" \
  --out "$BOOST_OUT/train.json"

python -m pipelines.training.boosting train \
  --dataset "$BOOST_OUT/train.json" --variant a --seed 42 --out "$BOOST_OUT/a.cbm"
python -m pipelines.training.boosting train \
  --dataset "$BOOST_OUT/train.json" --variant b --seed 42 --out "$BOOST_OUT/b.cbm"

python -m pipelines.training.boosting evaluate \
  --dataset "$BOOST_OUT/gold.json" \
  --model-a "$BOOST_OUT/a.cbm" --model-b "$BOOST_OUT/b.cbm" \
  --out "$BOOST_OUT/metrics.json"
```

Для первого запуска подходит закреплённый в конфиге исходный BGE. Арка v3-glm
обучалась на запросах из указанных задач обучения. Для честной оценки стекинга
с этой аркой нужны независимые запросы обучения CatBoost или прогнозы
кросс-энкодера на его отложенных фолдах.

Подготовка удаляет совпадения с gold, stress и eval_llm до случайной выборки.
Категории релевантности 0–3 берутся из существующего кэша судьи. CatBoost
получает сгруппированные по запросам оценённые пары, причём группы с одним
значением оценки исключаются. Валидация для выбора числа деревьев отделена
по нормализованному тексту запроса. Gold открывается при обучении только для
проверки пересечения запросов. B можно обучить на отдельной подготовке без
`--cross-encoder`, а для сравнения четырёх вариантов нужен gold с этим флагом.

Оценка сверяет состав всех 67 пулов с `gold_pool_full100.jsonl` и требует оценку
для каждого места. В отчёте четыре порядка выдачи, метрики success@1, MAP@10,
precision@10 при пороге релевантности 2, результаты по запросам и парная
статистика относительно кросс-энкодера. Запускайте подготовку gold и оценку
на одной машине. `search_ms` включает ретрив и реранжирование после загрузки
моделей, по сохранённым замерам этапов. Время построения ответа API, дедупликации,
гео, фильтров и пояснений в эту метрику не входит.

## Запуск в Colab

Выберите среду с GPU и клонируйте ветку `codex/catboost-reranking` обычным способом с доступом к GitHub. Положите `place-search-catboost-data.tar.gz` в закрытую папку `MyDrive/place-search-catboost`. В ноутбуке выполните ячейку:

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/place-recommendation
!tar -xzf /content/drive/MyDrive/place-search-catboost/place-search-catboost-data.tar.gz -C /content/place-recommendation
%pip -q install -r requirements/boosting.txt "transformers==4.44.0" "einops==0.8.0" timm faiss-cpu rank-bm25 pymorphy3 pymorphy3-dicts-ru
```

В новой ячейке проверьте GPU через `!nvidia-smi`. Затем вставьте блок команд из раздела выше в ячейку с `%%bash`. Добавьте `set -euo pipefail` первой строкой после `%%bash`. Сохраните локальный путь `BOOST_OUT=/tmp/place-boosting`: CLI публикует результаты атомарно через жёсткие ссылки. Для копии в Drive добавьте последними строками ячейки:

```bash
mkdir -p /content/drive/MyDrive/place-search-catboost/run-01
cp "$BOOST_OUT"/{gold.json,train.json,metrics.json,a.cbm,b.cbm} \
  /content/drive/MyDrive/place-search-catboost/run-01/
```

GPU нужен двум командам `prepare`. Команды `train` и `evaluate` работают на CPU. Выполните обе команды `prepare` и оценку в одной среде для сравнения задержки. При повторном запуске пропустите шаги с уже созданными выходами или используйте новую папку.

По завершении сохраните `metrics.json`, `a.cbm` и `b.cbm`. Отчёт содержит `variants` с метриками и задержками и `paired_vs_cross_encoder` с парным сравнением.

`--fixed-gold-pool` сохраняет кандидатов и порядок RRF из эталонного файла. Признаки веток и время ретрива вычисляются в текущей среде. В отчёте `pool_source=fixed_gold` и `live_pool_overlap` с размером пересечения по каждому запросу. Это сравнение ранжирования на одном размеченном пуле. Без флага действует строгая проверка совпадения текущего пула с эталоном.

## Подключение моделей к поиску

В окружении API установите `requirements/boosting.txt`. Перед запуском сервиса укажите пути к обученным файлам. Можно подключить любой из них отдельно.

```bash
export PLACE_SEARCH_CATBOOST_A="$BOOST_OUT/a.cbm"
export PLACE_SEARCH_CATBOOST_B="$BOOST_OUT/b.cbm"
export PLACE_SEARCH_PRELOAD_CE=0
uvicorn apps.api.main:app --port 8000
```

`/rerankers` и список в веб-интерфейсе покажут `catboost-ce` и `catboost-fast`. Те же метки принимает поле `reranker` в `/search` и `/search/stream`. В режиме A сервис берёт версию кросс-энкодера из файла модели. При `PLACE_SEARCH_PRELOAD_CE=0` запрос в режиме B выполняется без загрузки кросс-энкодера даже при холодном старте. Модель эмбеддингов для гибридного поиска по-прежнему нужна. После замены файла модели перезапустите сервис.
