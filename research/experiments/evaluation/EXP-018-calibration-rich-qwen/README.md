# EXP-018 — calibration-rich-qwen (legacy E18)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-09-14 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Поднимает ли согласие с человеком выровненный материал (обогащённая карточка, та же рубрика) и CoT у Qwen2.5-72B?

## 2. Гипотеза (Hypothesis)
Прежнее низкое согласие — артефакт разного материала у судьи и человека.

## 3. Мотивация (Motivation)
Отделить шум судьи от конфаунда материала.

## 4. Бейзлайн (Baseline)
EXP-014

## 5. Данные (Dataset)
Обогащённый якорь data/gold/calibration/calib_200_rich.jsonl + human_labels_rich.jsonl; судья видит побайтно то же (tasks_calib200.jsonl).

## 6. Методология (Methodology)
Qwen2.5-72B-AWQ CoT на тех же brief; κ.

## 7. Постановка эксперимента (Experimental setup)
judge_gold_qwen72b_a100.sbatch (TASKS=калибровка) → calc_calib_kappa.py.

## 8. Метрики (Metrics)
quadratic κ, binary κ, сдвиг.

## 9. Результаты (Results)
κ = 0.466 [0.3142; 0.5956], binary κ 0.2713; судья мягче на +0.28 балла.

## 10. Анализ (Analysis)
Выравнивание κ не подняло — гипотеза о конфаунде опровергнута; судья систематически завышает.

## 11. Вывод (Conclusion)
Дело в судье, а не в материале → EXP-019.

## 12. Ограничения (Limitations)
Файл calib_kappa_cot_bytext.json — пустой прогон (n = 0: кэш с q=текст подан скрипту, ждущему q=qid), оставлен с суффиксом .EMPTY.

## 13. Как воспроизвести (Reproduction instructions)
calc_calib_kappa.py --human data/gold/calibration/human_labels_rich.jsonl --cache artifacts/evaluation/judge/calibration/labels/qwen2.5-72b-awq_cot.jsonl --out …

