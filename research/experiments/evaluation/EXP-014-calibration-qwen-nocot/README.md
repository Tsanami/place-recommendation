# EXP-014 — calibration-qwen-nocot (legacy E14)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-09-04 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Ближе ли к человеку локальный Qwen2.5-72B (без CoT), чем Groq-70B?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Локальный судья на A100 снимает лимиты API.

## 4. Бейзлайн (Baseline)
EXP-013

## 5. Данные (Dataset)
Тот же якорь (200 пар).

## 6. Методология (Methodology)
κ судьи Qwen2.5-72B-AWQ (без CoT) с человеком.

## 7. Постановка эксперимента (Experimental setup)
calc_calib_kappa.py.

## 8. Метрики (Metrics)
quadratic κ.

## 9. Результаты (Results)
κ (все 200) = 0.4421; страт A 0.4771, страт B 0.37.

## 10. Анализ (Analysis)
Не лучше Groq-70B.

## 11. Вывод (Conclusion)
Нужны выравнивание материала и CoT (EXP-018) или другой судья (EXP-019).

## 12. Ограничения (Limitations)
Результат существовал только в истории git (файл потом перезаписан) — восстановлен оттуда побайтно.

## 13. Как воспроизвести (Reproduction instructions)
git show b81efce:results/calib_kappa.json; судья — artifacts/evaluation/judge/gold/labels/qwen2.5-72b-awq_nocot.jsonl.

