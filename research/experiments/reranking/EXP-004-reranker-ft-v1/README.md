# EXP-004 — reranker-ft-v1 (legacy E04)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-06…07 |
| Категория | reranking |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Даёт ли дообучение реранкера (арка v1) прирост поверх готового?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Проверить, окупается ли дообучение на собственных данных.

## 4. Бейзлайн (Baseline)
EXP-003:frozen

## 5. Данные (Dataset)
Обучение: artifacts/training/reranker/v1/train_data_clean.jsonl (4652 триплета, запросы сгенерированы Qwen2.5-72B). Оценка: eval_llm.json.

## 6. Методология (Methodology)
FlagEmbedding, групповой softmax-CE (1 pos + 7 neg).

## 7. Постановка эксперимента (Experimental setup)
8×H100: bf16, эфф. батч 32, passage 512 (research/legacy_code/02_train_reranker.sh). Kaggle T4: fp32, эфф. батч 16, passage 256, lr 6e-5, 2 эпохи.

## 8. Метрики (Metrics)
nDCG@10 на eval_llm.

## 9. Результаты (Results)
nDCG@10: H100 0.494; Kaggle T4 0.4667 против frozen 0.4262 (+9.5%); recall@10 0.6438, recall@100 0.8375, mrr@10 0.4106 (T4).

## 10. Анализ (Analysis)
Прирост согласован по метрикам, но eval одно-релевантный.

## 11. Вывод (Conclusion)
Позже на gold (EXP-024) v1 — худшая арка: вывод «+9.5%» не подтвердился.

## 12. Ограничения (Limitations)
Веса H100 потеряны (сервер забрали); на T4 fp16 расходился (loss 2.079 = ln 8) → fp32; версии данных и кода не записаны.

## 13. Как воспроизвести (Reproduction instructions)
Kaggle-рецепт описан в docs/history; обучение — pipelines/training/reranker/train_reranker_a100.sbatch (рецепт A100), модель v1 — HF Tsanami/bge-reranker-msk-ft@731797e0.

