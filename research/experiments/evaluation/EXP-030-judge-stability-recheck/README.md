# EXP-030 — judge-stability-recheck

| Поле | Значение |
|---|---|
| Категория | evaluation |
| Статус | см. `research/experiment_registry.csv` |
| Повтор эксперимента | EXP-017 |
| Бейзлайн | EXP-017 (числа из заметок) |
| Версии кода, данных, моделей | `manifest.json` (заполняется `python -m tools.experiments run`) |

## 1. Исследовательский вопрос (Research question)
Воспроизводятся ли числа EXP-017 (шум судьи: повторы при temp = 0 и перестановка карточек в промпте) из сохранённых оценок задачи Slurm 4459?

## 2. Гипотеза (Hypothesis)
Числа заметок EXP-017: Fleiss κ по трём прогонам = 1.0; перестановка — точное совпадение 0.735, бинарное (g ≥ 2) 0.945, средний сдвиг оценки около 0.

## 3. Мотивация (Motivation)
На выводе «верить бинарным метрикам, graded — со звёздочкой» держится чтение всех таблиц абляции; числа EXP-017 — только из вывода на экран.

## 4. Бейзлайн (Baseline)
EXP-017 (числа из заметок)

## 5. Данные (Dataset)
Четыре кэша оценок задачи Slurm 4459: три прогона одного среза (temp = 0) и прогон с перестановкой карточек в чанке — `artifacts/evaluation/runs/EXP-017/` (DVC; md5 — manifest.json).

## 6. Методология (Methodology)
`judge_agreement.py`: само-согласие трёх прогонов (Fleiss κ, доля одинаковых пар, перескоки порога g ≥ 2); order-bias — база (run1) против перестановки: точное совпадение, квадратичная κ, бинарное совпадение, средний сдвиг, матрица 4×4.

## 7. Постановка эксперимента (Experimental setup)
Команда — `config.yaml` → `command`; `run --allow-dirty` на Mac (CPU), без моделей. Вывод в JSON (`--out`) добавлен после коммита → diff в `provenance/`.

## 8. Метрики (Metrics)
Главные — `binary` и `exact` у перестановки (устойчивость к порядку карточек), `fleiss_graded` у повторов (детерминизм декодинга).

## 9. Результаты (Results)
200 пар. Источник — `metrics.json` (= `results/judge_stability.json`).

| Число | Заметки EXP-017 | Пересчёт |
|---|---|---|
| Fleiss κ, 3 прогона temp = 0 (graded / бинарная) | 1.0 | 1.000 / 1.000 (все 200 пар одинаковы) |
| перестановка: точное совпадение | 0.735 | 0.735 |
| перестановка: бинарное совпадение (g ≥ 2) | 0.945 | 0.945 |
| перестановка: квадратичная κ | — | 0.739 |
| перестановка: средний сдвиг оценки | ≈ 0 | −0.05 |

Матрица «база → перестановка»: 2 → 3 — 17, 3 → 2 — 17, 1 → 0 — 5, 0 → 1 — 3, 2 → 1 — 5, 1 → 2 — 3, 3 → 1 — 2,
2 → 0 — 1.

## 10. Анализ (Analysis)
Числа совпали до третьего знака. Из 53 несовпадений при перестановке 34 — на оси 2 ↔ 3 и 8 — на оси 0 ↔ 1;
через порог g ≥ 2 переходят 11 пар (5.5%). Сдвиг −0.05 — систематического смещения нет.

## 11. Вывод (Conclusion)
Подтверждено: декодинг детерминирован, шум судьи — от порядка карточек в промпте и почти весь внутри
«релевантной» и «нерелевантной» половин шкалы → бинарным метрикам (g ≥ 2) верить, graded-зазорам — с оговоркой.

## 12. Ограничения (Limitations)
Модель судьи в прогоне не записана (умолчание скрипта — Qwen2.5-72B-AWQ); задачи среза остались на кластере → проверяется расчёт согласия по готовым оценкам, а не сам прогон судьи.

## 13. Как воспроизвести (Reproduction instructions)
Прогон шёл на незакоммиченных правках (`--allow-dirty`) → код = коммит из manifest.json + патчи из provenance/.
```bash
cp -r research/experiments/evaluation/EXP-030-judge-stability-recheck/provenance /tmp/prov_EXP-030               # патчи — до checkout (папки в базовом коммите ещё нет)
git checkout <git_commit из manifest.json>
git apply /tmp/prov_EXP-030/git_diff.patch /tmp/prov_EXP-030/untracked.patch
dvc pull artifacts/evaluation/runs/EXP-017.dvc            # после настройки хранилища DVC; сейчас данные только в локальном кэше
PYTHONPATH=src:. python pipelines/evaluation/calibration/judge_agreement.py --runs artifacts/evaluation/runs/EXP-017/run1.jsonl artifacts/evaluation/runs/EXP-017/run2.jsonl artifacts/evaluation/runs/EXP-017/run3.jsonl --perm artifacts/evaluation/runs/EXP-017/perm.jsonl --out research/experiments/evaluation/EXP-030-judge-stability-recheck/results/judge_stability.json
```
Если папка эксперимента уже закоммичена — достаточно `git checkout` этого коммита, `dvc pull` и команды.

