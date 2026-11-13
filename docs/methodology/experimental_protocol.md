# Протокол эксперимента

**Эксперимент не считается завершённым, пока его код, конфигурация, результаты, документация и нужные
артефакты не сохранены и не проверены на восстановление.** Это проверяет CLI: статус `completed` ставится
только после `dvc push` и восстановления в чистой копии.

## Шаги

```bash
# 1. Завести: папка research/experiments/<категория>/EXP-XXX-имя/ из шаблона + строка в реестре (planned)
python -m tools.experiments create --name hybrid-rrf --category retrieval \
    --question "…" --hypothesis "…" --baseline EXP-024:frozen

# 2. Заполнить README (вопрос, гипотеза, мотивация, бейзлайн, данные, методология) и config.yaml:
#    command, inputs (данные — их md5 попадут в manifest), models (алиасы из configs/models.yaml), outputs.
#    Закоммитить: запуск с незакоммиченными правками по умолчанию запрещён.

# 3. Прогон: manifest.json (коммит, версии данных и моделей, хеш конфига, seed, зависимости, железо, команда,
#    время) + run.log; статус running (ненулевой выход → failed). На кластере — внутри sbatch.
python -m tools.experiments run --id EXP-028

# 4. Тяжёлые выходы — под DVC; результаты и выводы — в README (разделы 8–13)
dvc add artifacts/evaluation/runs/EXP-028

# 5. Финализация: metrics.json из outputs → проверка полноты → dvc push → восстановление в чистой копии
python -m tools.experiments finalize --id EXP-028      # 1-й раз: собирает и пушит
git add research/experiments/…/EXP-028-* artifacts/evaluation/runs/EXP-028.dvc research/experiment_registry.csv
git commit -m "EXP-028: …"
python -m tools.experiments finalize --id EXP-028      # 2-й раз: проверка восстановления → completed
```

## Правила

- **Новый прогон = новый эксперимент.** Результаты не перезаписываются: `07_eval_gold.py` отказывается писать
  в существующий файл, sbatch пишут в `artifacts/evaluation/runs/<EXP_ID>`, `calc_calib_kappa.py` требует `--out`.
- **Версии моделей — SHA коммитов HF** (`configs/models.yaml`); имя ветки (`v3-glm`) само по себе — не версия.
  Новая арка → новая запись в `models.yaml`; старые не переписывать.
- **Незакоммиченные правки** — только `run --allow-dirty`: тогда в `provenance/` сохраняются полный diff,
  опись новых файлов и их содержимое, а в manifest — `git_dirty: true`. Снимки `provenance/` других экспериментов
  попадают только в опись (путь, md5), без содержимого — иначе патчи вкладывались бы друг в друга.
- **Бейзлайн и сравнение** — `compare` относительно бейзлайна; несопоставимая постановка (другой документ,
  судья, пул, версия данных) помечается. Значимость — только парными тестами по запросам (`docs/methodology/metrics.md`).
- **Судья:** кэш оценок копится между прогонами, но дописывать его можно только при тех же модели, рубрике,
  CoT, температуре и документе (сайдкар `<кэш>.meta.json` проверяет это сам).
- **Статусы:** planned → running → completed | failed; прошлые эксперименты — archived (их недостающее
  перечисляет `validate`). Поле `archive_status`: not_archived → local_only → pushed → restore_verified.
- **Проверка:** `python -m tools.experiments validate --id EXP-028` (или `--all`); с `--restore-check` — плюс
  восстановление в чистой копии.

Шаблон README — `docs/experiments/experiment_template.md`; воспроизведение — `docs/methodology/reproducibility.md`.
