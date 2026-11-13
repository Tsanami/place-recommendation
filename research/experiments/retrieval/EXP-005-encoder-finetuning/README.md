# EXP-005 — encoder-finetuning (legacy E05)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-06-22…07-05 |
| Категория | retrieval |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Даёт ли дообучение би-энкодера (jina, bge-m3) прирост end-to-end?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Ретривер задаёт потолок реранкера (recall@100).

## 4. Бейзлайн (Baseline)
frozen jina-clip-v2

## 5. Данные (Dataset)
artifacts/training/reranker/v1/train_data_clean.jsonl.

## 6. Методология (Methodology)
Дообучение энкодера, переиндексация, сравнение end-to-end.

## 7. Постановка эксперимента (Experimental setup)
pipelines/training/encoder/04_train_encoder.py, 04b_train_encoder_bge.sh, pipelines/data/indexing/05_reindex.py (ветка git exp/encoders_finetuning).

## 8. Метрики (Metrics)
recall@100 ретривера и итог после реранка.

## 9. Результаты (Results)
Чисел не сохранилось. Вывод в заметках: «frozen ≡ дообученный end-to-end, recall@100 не двигался».

## 10. Анализ (Analysis)
Реранкер пересчитывает пул заново, поэтому выигрыш энкодера не доходит до выдачи.

## 11. Вывод (Conclusion)
В прод — frozen jina-clip-v2.

## 12. Ограничения (Limitations)
Невоспроизводимо: чисел нет, веса утеряны.

## 13. Как воспроизвести (Reproduction instructions)
Невоспроизводимо (нет чисел и весов); код — pipelines/training/encoder/.

