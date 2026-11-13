# EXP-027 — stress-reanalysis (legacy E27)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-10-19…26 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Подтверждаются ли выводы стресс-отчёта независимым пересчётом?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Проверить отчёт EXP-026 руками.

## 4. Бейзлайн (Baseline)
EXP-026

## 5. Данные (Dataset)
research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json.

## 6. Методология (Methodology)
pandas: метрики по сценариям, бутстрап разности к контролю, сравнение судьи с проверками без судьи.

## 7. Постановка эксперимента (Experimental setup)
research/notebooks/danya_pro_analysis.ipynb (локальный venv).

## 8. Метрики (Metrics)
как в EXP-026.

## 9. Результаты (Results)
Уровни тяжести сценариев совпали с отчётом 18 из 18.

## 10. Анализ (Analysis)
Отчёт воспроизводится независимо.

## 11. Вывод (Conclusion)
Выводы EXP-026 подтверждены.

## 12. Ограничения (Limitations)
Автор ноутбука по репо не установлен; ноутбук был вне git.

## 13. Как воспроизвести (Reproduction instructions)
Открыть research/notebooks/danya_pro_analysis.ipynb.

