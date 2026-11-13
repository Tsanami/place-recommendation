# EXP-024 — ablation-prod-doc (legacy E24)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-09-23 |
| Категория | reranking |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Абляция источников негативов на документе прода (compact text_block + Часы/Аспекты) — главный результат

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Сравнить арки на откалиброванном судье и при 100% покрытии.

## 4. Бейзлайн (Baseline)
frozen (bge-reranker-v2-m3 без дообучения)

## 5. Данные (Dataset)
Полный пул 67 × 100 (EXP-015), оценки Llama-3.3-70B CoT (EXP-022); документ prod.

## 6. Методология (Methodology)
07_eval_gold.py --pool-file … --doc prod (сейчас называется reranker); бинарная релевантность g ≥ 2.

## 7. Постановка эксперимента (Experimental setup)
pipelines/evaluation/gold/eval_gold_a100.sbatch (по умолчанию), Slurm A100.

## 8. Метрики (Metrics)
success@1 и mrr@10 (первая позиция), MAP@10, prec@10, nDCG_bin@10 — главные; graded nDCG@10 — вторичная.

## 9. Результаты (Results)
success@1: frozen 0.8955, лучшая дообученная (v2-qwen) 0.9552; MAP@10: frozen 0.7962, v2-glm 0.7995, v1 0.6741.

## 10. Анализ (Analysis)
На документе прода преимущество дообучения почти исчезло: +4 запроса на success@1 (из 67), по MAP +0.003 (шум), по prec@10 frozen лучше.

## 11. Вывод (Conclusion)
Порядок: {v2-glm ≈ v2-qwen ≈ frozen} > {v3-*} > v2-bm25gold > v1; LLM-негативы надёжно лучше BM25+Gold (+0.12 MAP). Честный ответ о пользе дообучения — после переобучения на документе прода (train = eval = прод).

## 12. Ограничения (Limitations)
Нет оценок по запросам (per_query появился в 07 позже) → парный тест невозможен без перепрогона; файлы не записывают судью и коммит; +4 из 67 не значимо (Мак-Немар 4:0 → p = 0.125).

## 13. Как воспроизвести (Reproduction instructions)
EXP_ID=… DOC=reranker sbatch pipelines/evaluation/gold/eval_gold_a100.sbatch

