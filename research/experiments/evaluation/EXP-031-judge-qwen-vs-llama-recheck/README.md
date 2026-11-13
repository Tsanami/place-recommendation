# EXP-031 — judge-qwen-vs-llama-recheck

| Поле | Значение |
|---|---|
| Категория | evaluation |
| Статус | см. `research/experiment_registry.csv` |
| Повтор эксперимента | EXP-019 |
| Бейзлайн | EXP-019 (числа из заметок) |
| Версии кода, данных, моделей | `manifest.json` (заполняется `python -m tools.experiments run`) |

## 1. Исследовательский вопрос (Research question)
Насколько совпадают оценки Qwen2.5-72B и Llama-3.3-70B (обе AWQ, CoT, одна рубрика и карточка) на 200 калибровочных парах — воспроизводятся ли 62% и 16.5% из заметок EXP-019?

## 2. Гипотеза (Hypothesis)
Точное совпадение оценок Qwen и Llama ≈ 0.62, бинарная релевантность (g ≥ 2) расходится у ≈ 16.5% пар (бинарное совпадение ≈ 0.835).

## 3. Мотивация (Motivation)
«Выбор судьи не безразличен» — довод за смену основного судьи на Llama; 62% совпадений — только из заметок.

## 4. Бейзлайн (Baseline)
EXP-019 (числа из заметок)

## 5. Данные (Dataset)
Оценки 0–3 двух судей на 200 калибровочных парах (одна рубрика, CoT, одна карточка `judge`, AWQ на A100): `artifacts/evaluation/judge/calibration/labels/{qwen2.5-72b-awq_cot,llama-3.3-70b-awq_cot}.jsonl` (DVC; md5 — manifest.json).

## 6. Методология (Methodology)
`judge_agreement.py` с двумя «прогонами» — Qwen и Llama: точное совпадение, квадратичная κ, бинарное совпадение при g ≥ 2 (= 1 − доля перескоков порога), распределения оценок.

## 7. Постановка эксперимента (Experimental setup)
Команда — `config.yaml` → `command`; `run --allow-dirty` на Mac (CPU), без моделей.

## 8. Метрики (Metrics)
`exact` (заметки: 0.62) и `binary` (заметки: 16.5% перескоков → 0.835); `quad_kappa` — для полноты.

## 9. Результаты (Results)
200 пар. Источник — `metrics.json` (= `results/qwen_vs_llama.json`, блок `self_agreement.pairwise.0`).

| Число | Заметки EXP-019 | Пересчёт |
|---|---|---|
| точное совпадение Qwen ↔ Llama | 62% | 0.620 (124 из 200) |
| перескок порога g ≥ 2 | 16.5% | 16.5% (33 из 200) → бинарное совпадение 0.835 |
| квадратичная κ | — | 0.568 |
| доля g ≥ 2 | — | Qwen 92% (184), Llama 78.5% (157) |

Распределения оценок: Qwen 0:2 1:14 2:106 3:78; Llama 0:11 1:32 2:65 3:92. Расхождение на 2 балла — 10 пар.

## 10. Анализ (Analysis)
Числа совпали. Перескоки порога почти все в одну сторону: в 30 из 33 Qwen считает место релевантным, а Llama
нет, в 3 — наоборот (следует из 33 перескоков и разницы 184 − 157 = 27 релевантных). Это систематическое различие
судей (Qwen мягче), а не шум: у одного судьи повторы дают 100% совпадения (EXP-030).

## 11. Вывод (Conclusion)
Подтверждено: выбор судьи меняет бинарные метрики примерно на каждой шестой паре. Какой судья ближе к человеку —
EXP-019 и EXP-032 (Llama).

## 12. Ограничения (Limitations)
200 пар, отобранных стратифицированно (страт B — пограничные), а не случайно из пула → совпадение на всём пуле может отличаться. Согласие двух судей не говорит, кто из них прав (это — EXP-019 против человека).

## 13. Как воспроизвести (Reproduction instructions)
Прогон шёл на незакоммиченных правках (`--allow-dirty`) → код = коммит из manifest.json + патчи из provenance/.
```bash
cp -r research/experiments/evaluation/EXP-031-judge-qwen-vs-llama-recheck/provenance /tmp/prov_EXP-031               # патчи — до checkout (папки в базовом коммите ещё нет)
git checkout <git_commit из manifest.json>
git apply /tmp/prov_EXP-031/git_diff.patch /tmp/prov_EXP-031/untracked.patch
dvc pull artifacts/evaluation/judge/calibration.dvc            # после настройки хранилища DVC; сейчас данные только в локальном кэше
PYTHONPATH=src:. python pipelines/evaluation/calibration/judge_agreement.py --runs artifacts/evaluation/judge/calibration/labels/qwen2.5-72b-awq_cot.jsonl artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl --out research/experiments/evaluation/EXP-031-judge-qwen-vs-llama-recheck/results/qwen_vs_llama.json
```
Если папка эксперимента уже закоммичена — достаточно `git checkout` этого коммита, `dvc pull` и команды.

