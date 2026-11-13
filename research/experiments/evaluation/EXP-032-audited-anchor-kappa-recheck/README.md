# EXP-032 — audited-anchor-kappa-recheck

| Поле | Значение |
|---|---|
| Категория | evaluation |
| Статус | см. `research/experiment_registry.csv` |
| Повтор эксперимента | EXP-021 |
| Бейзлайн | EXP-021:all_200 (Llama на исправленном якоре) |
| Версии кода, данных, моделей | `manifest.json` (заполняется `python -m tools.experiments run`) |

## 1. Исследовательский вопрос (Research question)
Воспроизводятся ли κ судей на исправленном якоре (EXP-021): Llama 0.756 и Qwen 0.477?

## 2. Гипотеза (Hypothesis)
На human_labels_rich_audited quadratic κ по всем 200 парам: Llama = 0.7564 (как в файле EXP-021), Qwen = 0.477 (заметки EXP-021; не 0.466 из файла .INVALID, посчитанного на неисправленных метках).

## 3. Мотивация (Motivation)
В EXP-021 κ Qwen на исправленном якоре — только из заметок (0.477), а файл результата неверен (`.INVALID`, посчитан на неисправленных метках); κ Llama 0.756 есть в файле, но без записи версий входов.

## 4. Бейзлайн (Baseline)
EXP-021:all_200 (Llama на исправленном якоре)

## 5. Данные (Dataset)
Исправленный якорь `data/gold/calibration/human_labels_rich_audited.jsonl`, ключ страт `calib_200_key.jsonl` (чувствительный: только под DVC), gold-запросы для срезов по стратам; оценки Qwen и Llama на тех же 200 парах — `artifacts/evaluation/judge/calibration/labels/` (DVC; md5 — manifest.json).

## 6. Методология (Methodology)
`calc_calib_kappa.py` дважды (Qwen, затем Llama): квадратичная κ, бинарная κ (g ≥ 2), 95% бутстрап-ДИ по запросам (2000 повторов, seed 42) — для страт A, B и всех 200 пар.

## 7. Постановка эксперимента (Experimental setup)
Команда — `config.yaml` → `command`; `run --allow-dirty` на Mac (CPU), без моделей.

## 8. Метрики (Metrics)
Главная — `kappa` на `all_200`; пограничный страт B — с ДИ относительно порога 0.6.

## 9. Результаты (Results)
Источник — `metrics.json` (= `results/kappa_{qwen,llama}_audited.json`, блоки `kappa.*`); ДИ — бутстрап по
запросам, 2000 повторов, seed 42.

| Судья | Все 200: κ [95% ДИ] | Страт A | Страт B (пограничный) | бинарная κ, все 200 |
|---|---|---|---|---|
| Llama-3.3-70B | 0.7564 [0.6483; 0.8412] | 0.8188 [0.6929; 0.9061] | 0.6546 [0.4871; 0.7733] | 0.6244 |
| Qwen2.5-72B | 0.4770 [0.3290; 0.6079] | 0.5693 [0.3814; 0.7031] | 0.3430 [0.1534; 0.5313] | 0.3072 |

Средняя оценка на всех 200 парах: человек 1.985, Llama 2.19, Qwen 2.30.

## 10. Анализ (Analysis)
Llama: все числа EXP-021 совпали до четвёртого знака, теперь — с версиями входов. Qwen: 0.477, как в заметках;
файл `.INVALID` в EXP-021 (0.466) действительно посчитан на неисправленных метках. Разрыв Llama − Qwen на
исправленном якоре — 0.28 (на неисправленном было 0.686 − 0.466 = 0.22), но часть прироста Llama — следствие
выбора пар для аудита по расхождению с Llama (см. «Ограничения»). Оба судьи мягче человека: +0.21 у Llama, +0.31 у
Qwen к средней оценке.

## 11. Вывод (Conclusion)
Числа подтверждены. Llama остаётся основным судьёй: пограничный страт — 0.655, ДИ пересекает 0.6
(неоднозначно, нужен больший якорь); у Qwen ДИ пограничного страта целиком ниже 0.6.

## 12. Ограничения (Limitations)
Аудит правил только ячейки расхождения Llama с человеком → κ Llama — оптимистичная верхняя граница, а сравнение Qwen с Llama на этом якоре смещено в пользу Llama (пары для правки выбирались по Llama). Несмещённо — слепой переаудит случайной выборки.

## 13. Как воспроизвести (Reproduction instructions)
Прогон шёл на незакоммиченных правках (`--allow-dirty`) → код = коммит из manifest.json + патчи из provenance/.
```bash
cp -r research/experiments/evaluation/EXP-032-audited-anchor-kappa-recheck/provenance /tmp/prov_EXP-032               # патчи — до checkout (папки в базовом коммите ещё нет)
git checkout <git_commit из manifest.json>
git apply /tmp/prov_EXP-032/git_diff.patch /tmp/prov_EXP-032/untracked.patch
dvc pull data/gold/calibration.dvc data/gold/gold_set.dvc artifacts/evaluation/judge/calibration.dvc            # после настройки хранилища DVC; сейчас данные только в локальном кэше
PYTHONPATH=src:. python pipelines/evaluation/calibration/calc_calib_kappa.py --human data/gold/calibration/human_labels_rich_audited.jsonl --cache artifacts/evaluation/judge/calibration/labels/qwen2.5-72b-awq_cot.jsonl --out research/experiments/evaluation/EXP-032-audited-anchor-kappa-recheck/results/kappa_qwen_audited.json &&
  PYTHONPATH=src:. python pipelines/evaluation/calibration/calc_calib_kappa.py --human data/gold/calibration/human_labels_rich_audited.jsonl --cache artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl --out research/experiments/evaluation/EXP-032-audited-anchor-kappa-recheck/results/kappa_llama_audited.json
```
Если папка эксперимента уже закоммичена — достаточно `git checkout` этого коммита, `dvc pull` и команды.

