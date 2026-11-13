# Frontend (single-file) — демо каскада retrieve→rerank

Один файл `index.html`: vanilla JS + Tailwind CDN. Никакой сборки — открыть в браузере или
залить куда угодно как статику.

## Использование
1. Открыть `index.html` (двойным кликом или любым статик-хостингом: GitHub Pages, Netlify drop,
   `python -m http.server`).
2. В поле **Backend URL** вставить адрес FastAPI-бэкенда (`backend/api.py`): локально
   `http://localhost:8000`, на показе — cloudflared-URL из Colab. Сохраняется в localStorage;
   можно передать `index.html?api=<url>`.
3. Ввести запрос → две колонки: топ ретривера vs топ реранкера, с бейджем «↑ поднят с #N».

## Когда что
- **этот single-file** — когда надо «просто открыть» / кинуть один файл / захостить в один клик.
- **frontend-react/** — когда нужен рост, компоненты, полированный UX.

Контракт API — см. `backend/api.py` (`/health`, `/rerankers`, `/search`).
