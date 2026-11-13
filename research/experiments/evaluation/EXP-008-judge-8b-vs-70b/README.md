# EXP-008 — judge-8b-vs-70b (legacy E08)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-07-07 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Можно ли судить дешёвой llama-3.1-8b вместо 70b?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Суточный лимит Groq на 70b — главная стенка разметки.

## 4. Бейзлайн (Baseline)
llama-3.3-70b (эталон)

## 5. Данные (Dataset)
Пары eval_llm, оценённые обоими судьями (artifacts/evaluation/judge/legacy_evalllm/labels/).

## 6. Методология (Methodology)
Квадратичная κ между судьями, распределение оценок.

## 7. Постановка эксперимента (Experimental setup)
pipelines/evaluation/calibration/calibrate_judge.py (вывод только на экран).

## 8. Метрики (Metrics)
quadratic κ, доля оценок 0/3.

## 9. Результаты (Results)
κ(8b, 70b) = 0.36; 76% оценок 8b — 0 или 3 (середина шкалы разрушена); 8% заведомо релевантных pid обнулены.

## 10. Анализ (Analysis)
8b не различает 1 и 2 — для graded-метрик непригодна.

## 11. Вывод (Conclusion)
Судья — минимум 70b-класс; согласие судей мерить до доверия вердикту.

## 12. Ограничения (Limitations)
Числа — только в заметках (скрипт печатал на экран); пересчёт из кэшей — в плане (EXP-008, повторный прогон).

## 13. Как воспроизвести (Reproduction instructions)
python pipelines/evaluation/calibration/calibrate_judge.py --ref <70b> --cand <8b> (кэши в artifacts/evaluation/judge/legacy_evalllm/labels/).

