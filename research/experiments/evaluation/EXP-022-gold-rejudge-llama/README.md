# EXP-022 — gold-rejudge-llama (legacy E22)

> Прошлый эксперимент, перенесён 2026-11-13. Числа — из файлов `results/` или из заметок (docs/history/CLAUDE_2026-10-22.md) — источник каждого числа в `metrics.json`. Неизвестное помечено `unknown`/`legacy` и не восстанавливалось.

| Поле | Значение |
|---|---|
| Дата | 2026-09-15 |
| Категория | evaluation |
| Статус | archived (legacy) |
| Файлы результатов | `results/` |

## 1. Исследовательский вопрос (Research question)
Переразметить полный gold-пул лучшим судьёй (Llama-3.3-70B, CoT).

## 2. Гипотеза (Hypothesis)
не фиксировалась (legacy: эксперимент проведён до введения протокола; формулировка не восстанавливается)

## 3. Мотивация (Motivation)
Судья Llama ближе к человеку (EXP-019).

## 4. Бейзлайн (Baseline)
оценки Qwen CoT

## 5. Данные (Dataset)
data/gold/gold_set/gold_pool_full100.jsonl → задачи artifacts/evaluation/judge/gold/tasks_full100.jsonl (документ judge, 2000 симв.).

## 6. Методология (Methodology)
CoT, chunk 8, max_tokens 3000, ремап текст → qid.

## 7. Постановка эксперимента (Experimental setup)
judge_gold_qwen72b_a100.sbatch с MODEL=casperhansen/llama-3.3-70b-instruct-awq.

## 8. Метрики (Metrics)
распределение оценок, покрытие.

## 9. Результаты (Results)
Распределение оценок: 0: 13%, 1: 21%, 2: 34%, 3: 32% (6700 пар).

## 10. Анализ (Analysis)
Покрытие пула — 100%.

## 11. Вывод (Conclusion)
Основные gold-оценки проекта (их же показывает демка).

## 12. Ограничения (Limitations)
Модель записана только в имени файла (сайдкар .meta.json появился позже).

## 13. Как воспроизвести (Reproduction instructions)
MODEL=casperhansen/llama-3.3-70b-instruct-awq EXP_ID=… sbatch pipelines/evaluation/judge/judge_gold_qwen72b_a100.sbatch

