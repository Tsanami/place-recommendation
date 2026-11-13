# EXP-003 — frozen-reranker-evalllm (legacy E03)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-06 (конец) |
| Категория | reranking |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Насколько cross-encoder bge-reranker-v2-m3 без дообучения улучшает выдачу ретривера?

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Решить, нужен ли этап реранка.

## 4. Бейзлайн (Baseline)
ретривер (RRF всех веток) без реранка

## 5. Данные (Dataset)
data/gold/legacy/eval_llm.json (160 запросов, один релевантный).

## 6. Методология (Methodology)
Реранк пула ретривера → recall@1/10/100, mrr@10, nDCG@10.

## 7. Постановка эксперимента (Experimental setup)
pipelines/data/indexing/baseline.ipynb (ячейки 33–34 в оригинале с выходами: research/notebooks/baseline_with_outputs.ipynb).

## 8. Метрики (Metrics)
nDCG@10 — главная.

## 9. Результаты (Results)
nDCG@10: ретривер 0.2643 → +bge (frozen) 0.4262; recall@10 0.4188 → 0.5750; recall@100 0.8000 → 0.8250.

## 10. Анализ (Analysis)
Реранк почти удваивает recall@1 (0.1437 → 0.2875).

## 11. Вывод (Conclusion)
Каскад retrieve → rerank оставлен.

## 12. Ограничения (Limitations)
Один релевантный на запрос (метрики занижены, разрешение — 1 запрос из 160); версии не записаны.

## 13. Как воспроизвести (Reproduction instructions)
Ячейки ноутбука; часть функций (make_doc_fn, evaluate_rerank) из кода удалена — нужен код из истории git.

