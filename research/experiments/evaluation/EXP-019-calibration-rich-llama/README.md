# EXP-019 — calibration-rich-llama (legacy E19)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-09-15 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Ближе ли к человеку Llama-3.3-70B, чем Qwen2.5-72B, при том же протоколе?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Выбор основного судьи.

## 4. Бейзлайн (Baseline)
EXP-018 (Qwen CoT)

## 5. Данные (Dataset)
Тот же обогащённый якорь.

## 6. Методология (Methodology)
Llama-3.3-70B-AWQ CoT, те же рубрика/карточка/чанк.

## 7. Постановка эксперимента (Experimental setup)
judge_local_kaggle.py --model casperhansen/llama-3.3-70b-instruct-awq.

## 8. Метрики (Metrics)
quadratic κ, binary κ, κ на узких запросах, совпадение судей.

## 9. Результаты (Results)
κ = 0.6855 [0.5401; 0.8046] против 0.466 у Qwen; binary κ 0.5114; сдвиг +0.17. Qwen и Llama совпадают в 62% пар.

## 10. Анализ (Analysis)
Больше параметров ≠ лучше судья (оба AWQ — не квантизация); выбор судьи не безразличен.

## 11. Вывод (Conclusion)
Llama-3.3-70B — основной судья.

## 12. Ограничения (Limitations)
Совпадение судей 62% — из заметок; пересчитано в EXP-031 — совпало (0.620, перескок порога g ≥ 2 — 16.5%).

## 13. Как воспроизвести (Reproduction instructions)
calc_calib_kappa.py --human data/gold/calibration/human_labels_rich.jsonl --cache artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl --out …

