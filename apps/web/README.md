# Фронт (один файл) — демо каскада retrieve → rerank

`index.html`: vanilla JS + Tailwind CDN, без сборки — открыть в браузере или раздать как статику.
Бэкенд отдаёт его сам: `uvicorn apps.api.main:app` → `http://localhost:8000`.

## Использование
1. Открыть `index.html` (с бэкенда, двойным кликом или любым статик-хостингом: `python -m http.server`).
2. В поле **Backend URL** — адрес FastAPI-бэкенда (`apps/api/main.py`): локально `http://localhost:8000`,
   на показе — cloudflared-URL из Colab. Сохраняется в localStorage; можно передать `index.html?api=<url>`.
3. Ввести запрос → выдача реранкера (и ретривера в dev-режиме), бейдж «↑ поднят с #N», для gold-запросов —
   оценки судьи и метрики.

Офлайн-режим без бэкенда — `fixtures.json` рядом со страницей (под DVC; **устарел** — пересобрать на GPU:
`python tools/dump_fixtures.py --topn 100`). Метрики в офлайне считает `ranking_metrics.js` (двойник
`src/place_search/ranking_metrics.py`). Страница «Трудные сценарии» — `report.html` + `stress_report.json`.

Контракт API — `docs/search_contract.md` (`/health`, `/rerankers`, `/categories`, `/search`, `/search/stream`, `/why`).
