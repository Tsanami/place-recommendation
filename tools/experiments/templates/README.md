# {experiment_id} — {title}

| Поле | Значение |
|---|---|
| Категория | {category} |
| Статус | см. `research/experiment_registry.csv` |
| Бейзлайн | {baseline} |
| Версии кода, данных, моделей | `manifest.json` (заполняется `python -m tools.experiments run`) |

## 1. Исследовательский вопрос (Research question)
{research_question}

## 2. Гипотеза (Hypothesis)
{hypothesis}

## 3. Мотивация (Motivation)
_заполнить_

## 4. Бейзлайн (Baseline)
{baseline}

## 5. Данные (Dataset)
_заполнить: какие наборы и в каких версиях (пути из config.yaml → inputs, их md5 — в manifest.json)_

## 6. Методология (Methodology)
_заполнить_

## 7. Постановка эксперимента (Experimental setup)
_заполнить: команда, параметры, seed, железо — то же, что в config.yaml и manifest.json_

## 8. Метрики (Metrics)
_заполнить: какие метрики главные и почему (определения — docs/methodology/metrics.md)_

## 9. Результаты (Results)
_заполнить: таблица — `python -m tools.experiments compare {experiment_id} --baseline <EXP:вариант>`_

## 10. Анализ (Analysis)
_заполнить_

## 11. Вывод (Conclusion)
_заполнить_

## 12. Ограничения (Limitations)
_заполнить_

## 13. Как воспроизвести (Reproduction instructions)
```bash
git checkout <git_commit из manifest.json>
dvc pull                                   # данные и артефакты этой версии
python -m tools.experiments run --id {experiment_id}
```
