# -*- coding: utf-8 -*-
"""
backend/api.py — FastAPI-бэкенд каскада retrieve→rerank (под самописный фронт).

Отдаёт СТРУКТУРНЫЙ JSON (не HTML Gradio) — переиспользует app_demo.cascade_data() из корня
репо, т.е. ту же логику, что Gradio-демо и прод-каскад. Модели грузятся раз на старте.

Эндпоинты:
  GET  /health     — жив ли бэкенд, device, число мест, какие реранкеры прогреты
  GET  /rerankers  — список арок для дропдауна фронта
  POST /search     — {query, reranker?, pool_size?, top_n?, sort_by?, judge?, filters?, why?}
                     → {retriever:[...], reranked:[...], metrics_k, timing_ms, judge?}
                     Полный формат ответа и все поля карточки — docs/search_contract.md

ЗАПУСКАТЬ ИЗ КОРНЯ РЕПО (app_demo грузит configs/pipeline.yaml относительно CWD):

  # локально:  uvicorn backend.api:app --host 0.0.0.0 --port 8000
  # Colab (GPU) + публичный туннель для фронта:
  !pip -q install fastapi uvicorn "transformers==4.44.0" einops timm pillow faiss-cpu rank_bm25 pymorphy3
  import uvicorn, threading
  from backend.api import app
  threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000), daemon=True).start()
  !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cf && chmod +x cf
  !./cf tunnel --url http://localhost:8000   # → https://xxxx.trycloudflare.com — вставить в поле API на фронте

CORS открыт (allow_origins=*) — фронт на другом origin (Vercel/Netlify/локально) свободно ходит в API.
"""
import sys
import threading
from pathlib import Path
from contextlib import asynccontextmanager

# корень репо в path — чтобы найти app_demo, src, rerank_stage3
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import app_demo as demo

_FRONTEND = Path(__file__).resolve().parents[1] / "frontend-html"   # single-file UI отдаём с бэкенда


def _preload_and_warm():
    """Дефолтный реранкер синхронно (быстрый первый /search), остальные — в фоне."""
    demo.boot()
    labels = list(demo.RERANKERS_UI)
    demo.get_reranker(demo.RERANKERS_UI[labels[0]])

    def warm():
        for lbl in labels[1:]:
            try:
                demo.get_reranker(demo.RERANKERS_UI[lbl])
            except Exception:
                pass
    threading.Thread(target=warm, daemon=True).start()


@asynccontextmanager
async def lifespan(app):
    _preload_and_warm()
    yield


app = FastAPI(title="Places retrieve→rerank API", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])


class SearchReq(BaseModel):
    query: str
    reranker: str | None = None                 # метка арки; None → дефолтная
    pool_size: int = demo.DEFAULT_POOL
    top_n: int = demo.DEFAULT_TOPN
    sort_by: str = "relevance"                  # relevance|rating|reviews — принцип ранжирования выдачи
    judge: bool = False                         # приклеить оценки судьи (только gold-запросы) + метрики
    filters: dict | None = None                 # драфт-фильтрация: {category, min_rating, max_dist_km,
                                                #   user_lat, user_lng}; валидируется в _norm_filters
    why: bool = True                            # «почему подходит»: 0-2 фрагмента из данных места под
                                                #   запрос. Выключать, если нужна минимальная латентность


@app.get("/")
def index():
    """UI с того же origin → одна ссылка (туннель) отдаёт и фронт, и API; CORS/Backend URL не нужны."""
    f = _FRONTEND / "index.html"
    if f.exists():
        return FileResponse(str(f))
    return JSONResponse({"service": "places retrieve→rerank",
                         "note": "frontend-html/index.html не найден — есть только API",
                         "endpoints": ["/health", "/rerankers", "/search"]})


@app.get("/showcase.json")
def showcase():
    f = _FRONTEND / "showcase.json"
    return FileResponse(str(f)) if f.exists() else JSONResponse([])


@app.get("/ranking_metrics.js")
def ranking_metrics_js():
    """JS-двойник src/ranking_metrics.py — им фронт пересчитывает метрики в офлайн-режиме."""
    f = _FRONTEND / "ranking_metrics.js"
    if f.exists():
        return FileResponse(str(f), media_type="application/javascript")
    return JSONResponse({"error": "frontend-html/ranking_metrics.js не найден"}, status_code=404)


@app.get("/health")
def health():
    ready = demo.CTX is not None
    return {"ok": ready,
            "device": str(getattr(demo.CTX, "device", "?")) if ready else None,
            "n_places": len(demo.CTX.meta_by_pid) if ready else 0,
            "loaded_rerankers": list(demo._RERANKERS),
            # доступны ли оценки судьи и ПОЧЕМУ нет: judge-кэш и gold_queries.jsonl не едут
            # с репо (gitignored) — без этого поля пропажа файла молча выглядит как «не gold»
            "judge": demo.judge_status(),
            # контракт выдачи: на какой глубине считаются метрики судьи и как настроен блок «почему»
            # (фронту нужно, чтобы подписывать панель «prec@10», а не «prec@сколько показано»)
            "metrics_k": demo.METRICS_K,
            "why": {"min_score": demo.WHY_MIN_SCORE, "max_fragments": demo.WHY_MAX_FRAGMENTS,
                    "max_chars": demo.WHY_MAX_CHARS}}


@app.get("/rerankers")
def rerankers():
    labels = list(demo.RERANKERS_UI)
    return {"rerankers": labels, "default": labels[0], "info": demo.RERANKER_INFO,
            "loaded": list(demo._RERANKERS)}


@app.get("/categories")
def categories(n: int = 40):
    """Топ категорий корпуса — для дропдауна драфт-фильтра на фронте."""
    return {"categories": demo.top_categories(n)}


@app.post("/search")
def search(req: SearchReq):
    label = req.reranker or list(demo.RERANKERS_UI)[0]
    try:
        return demo.cascade_data(req.query, label, req.pool_size, req.top_n,
                                 sort_by=req.sort_by, judge=req.judge, filters=req.filters,
                                 why=req.why)
    except Exception as e:
        import traceback
        traceback.print_exc()   # трейс в логи uvicorn
        # вернуть JSON (200, с CORS) вместо голого 500 — иначе браузер видит «нет ACAP» и врёт про CORS
        return {"error": f"server_error: {type(e).__name__}: {e}"}
