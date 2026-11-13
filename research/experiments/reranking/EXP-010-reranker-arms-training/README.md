# EXP-010 — reranker-arms-training (legacy E10)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-07-22…08-04 |
| Категория | reranking |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Обучить арки абляции источников негативов единым рецептом.

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Чтобы различие арок было только в данных.

## 4. Бейзлайн (Baseline)
v1 (Kaggle-рецепт)

## 5. Данные (Dataset)
Триплеты EXP-009 (artifacts/training/reranker/v2, v3).

## 6. Методология (Methodology)
FlagEmbedding; групповой softmax-CE, train_group_size 8.

## 7. Постановка эксперимента (Experimental setup)
pipelines/training/reranker/train_reranker_a100.sbatch: A100 bf16, passage 512, батч 8 × накопление 4 = 32, lr 6e-5, 2 эпохи, seed 42.

## 8. Метрики (Metrics)
(обучение; качество — EXP-012/016/023/024)

## 9. Результаты (Results)
Модели на HF Tsanami/bge-reranker-msk-ft: v2-bm25gold → 94cf90b6e0; v2-glm → c8edf44636; v2-qwen → 90eee764b1; v3-glm → 85b0f62f44; v3-qwen → e6bb27e339.

## 10. Анализ (Analysis)
—

## 11. Вывод (Conclusion)
Пять арок для абляции.

## 12. Ограничения (Limitations)
Ни в одну ревизию не записан train_data_meta.json (сайдкар появился 2026-09-28); сообщение коммита везде «v2-llm03».

## 13. Как воспроизвести (Reproduction instructions)
TRAIN_DATA=<триплеты> OUTPUT_DIR=… HF_REVISION=<арка> sbatch pipelines/training/reranker/train_reranker_a100.sbatch

