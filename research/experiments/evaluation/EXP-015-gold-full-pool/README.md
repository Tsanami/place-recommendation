# EXP-015 — gold-full-pool (legacy E15)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-09-04 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Как дать любой арке 100% покрытие оценками, не пересуживая её топ?

## 2. Гипотеза (Hypothesis)
Реранкер переупорядочивает, а не ищет → достаточно разметить полный пул замороженного ретривера.

## 3. Мотивация (Motivation)
Неполное покрытие занижало метрики (EXP-012).

## 4. Бейзлайн (Baseline)
пул 20 на запрос (EXP-011)

## 5. Данные (Dataset)
rank_for_query(all, k=100) для 67 запросов → data/gold/gold_set/gold_pool_full100.jsonl.

## 6. Методология (Methodology)
06 --full-pool --pool-depth 100 --max-per-query 100.

## 7. Постановка эксперимента (Experimental setup)
pipelines/evaluation/gold/06_build_gold_pool.py (мак, MPS, секунды).

## 8. Метрики (Metrics)
число пар, покрытие.

## 9. Результаты (Results)
6700 пар (67 × 100); recall@100 = 1.0 у всех арок.

## 10. Анализ (Analysis)
Покрытие любой арки — 100% без пересуда.

## 11. Вывод (Conclusion)
Полный пул — основа всех поздних таблиц.

## 12. Ограничения (Limitations)
Пул задаёт замороженный ретривер; смена ретривера = новый пул и пересуд.

## 13. Как воспроизвести (Reproduction instructions)
python pipelines/evaluation/gold/06_build_gold_pool.py --full-pool --pool-depth 100 --max-per-query 100

