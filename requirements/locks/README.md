# Снимки окружений (lock-файлы)

`requirements/*.txt` — прямые зависимости по назначению (что нужно и с какими пинами).
Здесь — полные снимки `pip freeze` тех окружений, на которых результаты реально получены.
Их хеш (`dependencies_hash`) пишет в `manifest.json` каждый запуск эксперимента.

Отдельный инструмент для lock-файлов не используется: окружений четыре, они несовместимы между собой
(transformers 4.44 для jina, 4.46.3 для FlagEmbedding, свой у vLLM), а снимок `pip freeze` честно
фиксирует то, что работало, без пересчёта версий.

| Окружение | Где | Файл | Статус |
|---|---|---|---|
| разработка и тесты | мак, Python 3.11.9 | `dev-macos-py3.11.txt` | снят 2026-11-13 |
| сервис на Colab (GPU) | Colab | `runtime-colab.txt` | **ожидает**: снять в рабочей сессии |
| дообучение реранкера | кластер, `$HOME/venvs/flagembedding` | `training-cluster.txt` | **ожидает** |
| vLLM-судья | кластер, `$HOME/venvs/vllm` | `judge-vllm-cluster.txt` | **ожидает** |
| стресс-прогон | кластер, `$STRESS_VENV` | `stress-cluster.txt` | **ожидает** |

Снять снимок (на машине, где окружение работает):

```bash
source $HOME/venvs/vllm/bin/activate
pip freeze > requirements/locks/judge-vllm-cluster.txt
```

В Colab: `!pip freeze > requirements/locks/runtime-colab.txt`, затем скачать файл и положить сюда.
