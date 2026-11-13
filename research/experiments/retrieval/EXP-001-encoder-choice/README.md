# EXP-001 — encoder-choice (legacy E01)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-06-10 |
| Категория | retrieval |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Какой текстовый энкодер лучше находит место по запросу: jina-clip-v2, bge-m3 или multilingual-e5-large?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Выбор энкодера для семантической ветки ретрива; у jina — мультиязычность, контекст 8192 и общее пространство с фото.

## 4. Бейзлайн (Baseline)
multilingual-e5-large (e5-large)

## 5. Данные (Dataset)
«Отзыв как запрос»: 300 запросов; корпус — data/processed/places_merged.csv (7192 места).

## 6. Методология (Methodology)
Для каждого запроса — одно релевантное место (то, из чьего отзыва взят запрос); recall@1/5/10, mrr@10, nDCG@10.

## 7. Постановка эксперимента (Experimental setup)
research/notebooks/vlms_comparison.ipynb (ячейки 5–8), research/legacy_code/utils/eval_vlm.py, Colab; журнал — results_utils.log_experiment.

## 8. Метрики (Metrics)
nDCG@10 — главная; recall@k и mrr@10 — вспомогательные (один релевантный документ).

## 9. Результаты (Results)
nDCG@10: jina-clip-v2 0.2859, bge-m3 0.2535, e5-large 0.2283 (results/result.json). В выводе ноутбука: e5 с префиксом query — 0.261.

## 10. Анализ (Analysis)
jina лидирует по всем метрикам; разрыв с bge-m3 — 0.03 nDCG@10.

## 11. Вывод (Conclusion)
В прод взят jina-clip-v2 (его же векторами построен индекс).

## 12. Ограничения (Limitations)
«Отзыв как запрос» протекает (отзыв дословно лежит в корпусе) — абсолюты завышены, сравнение энкодеров между собой — по относительному порядку; один релевантный на запрос; версии кода и данных не записаны.

## 13. Как воспроизвести (Reproduction instructions)
Невоспроизводимо командой: ноутбук импортирует модули, которых нет в репо (encoders_no_st). Код — research/notebooks/vlms_comparison.ipynb, research/legacy_code/utils/.

