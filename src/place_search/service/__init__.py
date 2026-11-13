# -*- coding: utf-8 -*-
"""Сервис поиска мест — то, чем пользуются бэкенд (apps/api/main.py) и скрипты (dump_fixtures,
dump_showcase, stress_run, why_tune). Каскад retrieve→rerank и всё вокруг выдачи:

  resources   — однократная загрузка: контекст поиска, карты фото и координат, справочник мест
  rerankers   — арки реранкера: список, ленивая загрузка, кэш
  cascade     — cascade_data: запрос → пул → реранк → фильтры → сортировка → «почему» → судья
  why         — «почему подходит» (why_data — порцией для POST /why)
  summary     — саммари карточки;  text — чистка текста места
  items       — карточка места в выдаче (поля контракта)
  filters     — драфт-фильтры и топ категорий
  judge_view  — оценки судьи и метрики выдачи «в моменте»

Контракт ответов — docs/search_contract.md. Запускать из корня репо (пути к данным — от CWD)."""
import logging
import os

# ловушки macOS (на Colab/cuda безвредно): двойной libomp faiss+torch → SIGSEGV
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

from . import judge_view, rerankers, resources, why                       # noqa: E402
from .cascade import DEFAULT_POOL, DEFAULT_TOPN, cascade_data            # noqa: E402
from .filters import top_categories                                     # noqa: E402
from .judge_view import METRICS_K, judge_status                          # noqa: E402
from .resources import boot, geo_intent, geo_status                      # noqa: E402
from .rerankers import RERANKER_INFO, RERANKERS_UI, get_reranker         # noqa: E402
from .why import why_data                                               # noqa: E402


def status():
    """То, что отдаёт /health: готов ли сервис, устройство, размер корпуса, прогретые арки,
    оценки судьи и разбор «что + где» (с причиной, если выключены), глубина метрик и настройки
    «почему подходит»."""
    ctx = resources.CTX
    ready = ctx is not None
    return {"ok": ready,
            "device": str(getattr(ctx, "device", "?")) if ready else None,
            "n_places": len(ctx.meta_by_pid) if ready else 0,
            "loaded_rerankers": rerankers.loaded(),
            # доступны ли оценки судьи и ПОЧЕМУ нет: judge-кэш и gold_queries.jsonl не едут
            # с репо (gitignored) — без этого поля пропажа файла молча выглядит как «не gold»
            "judge": judge_status(),
            # разбор «что + где»: справочник мест загружен? (нет файла → гео молча выключено бы)
            "geo": geo_status(),
            # контракт выдачи: на какой глубине считаются метрики судьи и как настроен блок «почему»
            # (фронту нужно, чтобы подписывать панель «prec@10», а не «prec@сколько показано»)
            "metrics_k": judge_view.METRICS_K,
            "why": {"min_score": why.WHY_MIN_SCORE, "max_fragments": why.WHY_MAX_FRAGMENTS,
                    "max_chars": why.WHY_MAX_CHARS}}


def reranker_listing():
    """То, что отдаёт /rerankers: метки арок (первая — дефолт), подсказка, какие загружены."""
    return rerankers.listing()


# порядок перезагрузки: сначала то, от чего зависят модули сервиса, потом сами модули — снизу вверх
_RELOAD_ORDER = ("place_search.documents.place_cards", "place_search.retrieval.geo_intent", "place_search.retrieval.hybrid", "place_search.ranking_metrics",
                 *(f"{__name__}.{m}" for m in ("text", "rerankers", "resources", "summary", "why",
                                                "filters", "judge_view", "items", "cascade")))


def reload(cards=True):
    """Горячая перезагрузка кода сервиса БЕЗ перезагрузки моделей (Colab: правка → git pull → reload).

    Контекст (jina + FAISS + BM25) и загруженные арки реранкера переживают перезагрузку; кэши
    («почему подходит», саммари, категории, оценки судьи), карты фото и координат и справочник мест
    читаются заново (секунды). cards=True — пересобрать карточки мест: подхватит правки
    src/place_search/documents/place_cards.py и карты Часы/Аспекты с диска. Бэкенд (apps/api/main.py) держит этот же объект
    пакета, поэтому следующий /search идёт уже по новому коду. → пакет (тот же объект)."""
    import importlib
    import sys
    ctx, loaded_rr = resources.CTX, dict(rerankers._CACHE)
    for name in _RELOAD_ORDER:
        if name in sys.modules:
            importlib.reload(sys.modules[name])
    pkg = importlib.reload(sys.modules[__name__])
    pkg.rerankers._CACHE.update(loaded_rr)
    if ctx is not None:                          # моделей ещё нет → и грузить их здесь незачем
        if cards:
            from place_search.documents.place_cards import PlaceCards
            ctx.cards = PlaceCards.from_config(ctx.cfg)
        pkg.resources.CTX = ctx
        pkg.boot()                               # контекст уже есть: дочитает только карты и справочник
    return pkg
