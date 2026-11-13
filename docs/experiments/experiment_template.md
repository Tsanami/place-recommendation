# Шаблон эксперимента

Папку из шаблона создаёт `python -m tools.experiments create` (сам шаблон README —
`tools/experiments/templates/README.md`). Протокол — `docs/methodology/experimental_protocol.md`.

```
research/experiments/<retrieval|reranking|evaluation|data>/EXP-XXX-имя/
├── README.md        13 разделов (ниже); validate проверяет, что ни один не пуст и не заглушка
├── config.yaml      вопрос, гипотеза, бейзлайн, seed, command, inputs, models (алиасы), params, outputs
├── manifest.json    заполняет run: версии кода/данных/моделей, хеши, окружение, команда, время, код выхода
├── metrics.json     заполняет finalize из outputs: {"metrics": …} или {"variants": {вариант: {метрика: …}}},
│                    "per_query" (оценки по запросам — для парных тестов), "source" (откуда каждое число)
├── results/         мелкие результаты (в git); тяжёлое — artifacts/evaluation/runs/<EXP> (под DVC)
├── plots/           графики, если есть
├── provenance/      только при run --allow-dirty: полный diff, опись и содержимое новых файлов
└── run.log          вывод команды
```

## Разделы README

| № | Раздел | Что писать |
|---|---|---|
| 1 | Исследовательский вопрос (Research question) | один вопрос, на который эксперимент отвечает |
| 2 | Гипотеза (Hypothesis) | что ожидаем и какое изменение метрики будет подтверждением — **до** прогона |
| 3 | Мотивация (Motivation) | зачем: какое решение зависит от ответа |
| 4 | Бейзлайн (Baseline) | с чем сравниваем (`EXP-XXX:вариант`) |
| 5 | Данные (Dataset) | наборы и версии (пути из `inputs`, md5 — в manifest) |
| 6 | Методология (Methodology) | что меняется, что фиксировано |
| 7 | Постановка эксперимента (Experimental setup) | команда, параметры, seed, железо |
| 8 | Метрики (Metrics) | главные и вторичные, порог релевантности (`docs/methodology/metrics.md`) |
| 9 | Результаты (Results) | таблица из `python -m tools.experiments compare …` |
| 10 | Анализ (Analysis) | значимость (парный тест), что объясняет разницу |
| 11 | Вывод (Conclusion) | ответ на вопрос, решение |
| 12 | Ограничения (Limitations) | что могло исказить результат, где он не обобщается |
| 13 | Как воспроизвести (Reproduction instructions) | `git checkout <коммит>` → `dvc pull` → команда |

Полный пример заполненной папки — `research/experiments/reranking/EXP-024-ablation-prod-doc/` (прошлый эксперимент:
неизвестное помечено `unknown`/`legacy`).
