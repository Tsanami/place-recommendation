# EXP-013 — calibration-anchor-v1 (legacy E13)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-08-03 (пересчёт 2026-09-14) |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Насколько LLM-судья (Groq llama-3.3-70b) согласуется с человеком?

## 2. Гипотеза (Hypothesis)
Согласие достаточное для доверия судье: quadratic κ ≥ 0.6 (порог из пред-регистрации docs/methodology/calibration_plan.md).

## 3. Мотивация (Motivation)
Gold размечает только LLM — нужен якорь доверия.

## 4. Бейзлайн (Baseline)
человек (якорь)

## 5. Данные (Dataset)
200 пар (страт A — 120 случайных, страт B — 80 пограничных g∈{1,2}), тонкая карточка; data/gold/calibration/{calib_200,calib_200_key,human_labels}.jsonl.

## 6. Методология (Methodology)
Слепая ручная разметка (annotate_calib.py), κ с бутстрап-ДИ по запросам.

## 7. Постановка эксперимента (Experimental setup)
select_calib_pairs.py → annotate_calib.py → calc_calib_kappa.py.

## 8. Метрики (Metrics)
quadratic κ (главная), binary κ при пороге g≥2.

## 9. Результаты (Results)
κ (все 200) = 0.4852 [95% ДИ 0.3343; 0.6132], binary κ 0.3642; страт A 0.5284, страт B 0.2989.

## 10. Анализ (Analysis)
κ ниже порога 0.6; на пограничных парах согласие слабое.

## 11. Вывод (Conclusion)
Судье в абсолюте не доверять; дальше — выравнивание материала (EXP-018) и выбор судьи (EXP-019).

## 12. Ограничения (Limitations)
Материал судьи и человека тогда не совпадал (рубрики/карточки); файл перезаписывался — оригинал 2026-08-03 восстановлен из истории git.

## 13. Как воспроизвести (Reproduction instructions)
python pipelines/evaluation/calibration/calc_calib_kappa.py --human data/gold/calibration/human_labels.jsonl --cache artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl --out …

