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

На кластере (без `.git`) версию кода фиксирует `CODE_VERSION.json`, который пишет `bash tools/cluster_sync.sh to user@host`;
на Colab тот же файл лежит в архиве кода от `tools/colab_pack.sh`.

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

## Colab (демо: бэкенд + фронт по одной ссылке)

Пока у репозитория нет удалённого адреса и хранилища DVC, код и данные едут через Google Drive двумя архивами.
Собрать на маке (код — ровно последний коммит + `CODE_VERSION.json`; данные — `tools/service_data.txt`, ~70 МБ):
```bash
bash tools/colab_pack.sh ~/Documents/place-recommendation-colab
```
Оба файла — в папку `MyDrive/place-recommendation` на Google Drive. В Colab: среда с GPU (T4), затем ячейки:
```python
from google.colab import drive; drive.mount('/content/drive')
D = '/content/drive/MyDrive/place-recommendation'
!tar -xzf {D}/place-recommendation-code.tar.gz -C /content
!tar -xzf {D}/service_data.tar.gz -C /content/place-recommendation

# зависимости: torch и numpy — родные колабовские (НЕ requirements/runtime.txt: он со снимка мака и
# переставил бы torch); transformers строго 4.44.0 — jina-clip-v2 на 5.x падает
!pip -q install fastapi uvicorn "transformers==4.44.0" einops timm pillow faiss-cpu rank_bm25 pymorphy3

import sys, threading, uvicorn
sys.path[:0] = ['/content/place-recommendation/src', '/content/place-recommendation']
from apps.api.main import app            # модели грузятся на старте сервера: jina + арка по умолчанию, ~3–5 мин
threading.Thread(target=lambda: uvicorn.run(app, host='0.0.0.0', port=8000), daemon=True).start()
```
```python
!curl -s localhost:8000/health           # когда модели загрузились — device, число мест, прогретые арки
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cf && chmod +x cf
!./cf tunnel --url http://localhost:8000   # → https://xxxx.trycloudflare.com: эта ссылка и есть демо (фронт с бэкенда)
```
- Ссылка живёт, пока жива сессия Colab. Правка кода без перезагрузки моделей — `import place_search.service as svc;
  svc.reload()`.
- Модели качаются с HF по SHA из `configs/models.yaml`. Если загрузка по SHA сломается — аварийно
  `os.environ["PLACE_SEARCH_PIN_MODELS"] = "0"` до импорта `apps.api.main` (ветки вместо SHA), и записать, что случилось.
- Остальные арки прогреваются в фоне (ещё ~4 ГБ скачивания и память): на бесплатном Colab возможна нехватка памяти.

Когда появятся удалённый репозиторий и хранилище DVC: первые две строки заменяются на `git clone` и
`dvc pull $(grep -v '^#' tools/service_data.txt)`.
