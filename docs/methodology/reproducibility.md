# Воспроизводимость

Каждый результат восстанавливается из пяти вещей, у каждой — своя неизменяемая версия:

| Что | Где версия | Как восстановить |
|---|---|---|
| код и конфигурация | коммит git (`manifest.json → git_commit`; при `--allow-dirty` — плюс `provenance/*.patch`) | `git checkout <коммит>` (+ `git apply provenance/git_diff.patch`) |
| данные и артефакты | `.dvc`-файлы и `dvc.lock` в том же коммите; md5 входов — в `manifest.json → inputs` | `dvc pull` (нужно хранилище DVC — ниже) |
| модели | SHA коммитов HF — `configs/models.yaml` (и `manifest.json`) | загрузчики берут их сами; `PLACE_SEARCH_PIN_MODELS=0` выключает |
| зависимости | `requirements/*.txt`, снимки `requirements/locks/`; `dependencies_hash` в manifest | `pip install -r requirements/locks/<окружение>.txt` |
| параметры запуска | `config.yaml` эксперимента (хеш в manifest), `command`, `random_seed`, железо | `python -m tools.experiments run --id <EXP>` |

## Воспроизвести эксперимент с нуля

```bash
git clone <репозиторий> place-recommendation && cd place-recommendation
git checkout <git_commit из research/experiments/…/EXP-XXX-*/manifest.json>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements/locks/dev-macos-py3.11.txt     # или снимок нужного окружения
pip install -e . --no-deps
dvc pull                                                   # данные этой версии
python -m tools.experiments validate --id EXP-XXX --restore-check
# повторить прогон — команда из config.yaml (`run` создаст НОВЫЙ manifest; для повтора лучше новый EXP)
```

На кластере (без `.git`) версию кода фиксирует `CODE_VERSION.json`, который пишет `bash tools/cluster_sync.sh to user@host`.

## Хранилище DVC — НЕ НАСТРОЕНО

Пока его нет, данные существуют только в этой папке и её кэше DVC (`.dvc/cache`): удалённое версионирование
не завершено, у экспериментов `archive_status = local_only`. Адрес хранилища в репо не придуман — выбрать один
вариант и выполнить (учётные данные — только в `.dvc/config.local`, он вне git):

**SSH на кластер** (доступ уже есть, бесплатно; минус — кластер могут забрать, как было с 8×H100):
```bash
ssh <user@host> 'mkdir -p /home2/<user>/dvc-store && chmod 700 /home2/<user>/dvc-store'
dvc remote add -d cluster ssh://<host>/home2/<user>/dvc-store
dvc remote modify --local cluster user <user>        # ключ — из ~/.ssh/config
dvc push && dvc status -c                            # «Cache and remote are in sync»
# на самом кластере то же хранилище — локальной папкой:  dvc remote modify --local cluster url /home2/<user>/dvc-store
```

**Google Drive** (рядом с Colab, 15 ГБ бесплатно; нужен свой OAuth-клиент Google Cloud):
```bash
uv tool install "dvc[gdrive]"
dvc remote add -d gdrive gdrive://<id закрытой папки>
dvc remote modify --local gdrive gdrive_client_id <id>
dvc remote modify --local gdrive gdrive_client_secret <secret>
dvc push
```

**S3-совместимое** (VK Cloud / Yandex Object Storage; надёжно, копейки за ~2 ГБ):
```bash
uv tool install "dvc[s3]"
dvc remote add -d s3 s3://<закрытый бакет>/place-recommendation
dvc remote modify s3 endpointurl https://<endpoint>
dvc remote modify --local s3 access_key_id <key>
dvc remote modify --local s3 secret_access_key <secret>
dvc push
```

Проверка доступа (хранилище обязано быть закрытым — там ключ слепой разметки и ручные метки):
SSH — `ls -ld` папки (только владелец); Drive — папка без общего доступа по ссылке; S3 — бакет без публичных ACL
(`aws s3api get-bucket-acl`). После настройки: `dvc push`, затем для каждого эксперимента
`python -m tools.experiments validate --id EXP-XXX --restore-check`.

HuggingFace хранилищем DVC быть не может (в DVC нет такого типа хранилища). Если нужен датасет на HF — это
отдельный выпуск-копия (закрытый HF-датасет), а не замена DVC.

## Colab

```python
!git clone <репозиторий> /content/place-recommendation && cd /content/place-recommendation
!pip -q install -r requirements/runtime.txt && pip -q install -e . --no-deps
!uv tool install "dvc[ssh]" && dvc pull $(cat tools/service_data.txt)   # ~140 МБ, только то, что нужно сервису
# сервис — рецепт в докстринге apps/api/main.py (uvicorn в потоке + cloudflared)
```
