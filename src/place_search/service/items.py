# -*- coding: utf-8 -*-
"""Карточка места в выдаче — поля контракта /search (docs/search_contract.md): название, категории,
рейтинг, фото, координаты, саммари… Плюс ключ дедупа сетевых дублей по названию."""
from place_search.retrieval.geo_intent import haversine_km

from . import resources
from .summary import card_summary

MOSCOW_CENTER = (55.7558, 37.6173)   # для dist_center_km: подсветить выбросы за городом


def meta(pid):
    """Строка метаданных места (pandas.Series) или None, если места нет."""
    try:
        r = resources.CTX.meta_by_pid.loc[pid]
    except KeyError:
        return None
    return r


def _snippet(pid, n=180):
    """Начало «Описания» места, СЫРОЙ текст (для дебага). Нет описания → ""."""
    card = resources.CTX.cards.card(pid)
    tb = " ".join(card.description.split()) if card is not None else ""
    return tb[:n] + ("…" if len(tb) > n else "")


def card_dict(pid):
    """Структурная карточка места для JSON-API. Всё JSON-сериализуемо."""
    r = meta(pid)
    if r is None:
        return {"pid": int(pid), "title": None}
    rc = r.get("reviewsCount")
    try:
        rc = int(rc)
    except (ValueError, TypeError):
        rc = None
    score = r.get("totalScore")
    try:
        score = round(float(score), 2)
        if score != score:          # NaN (float(NaN) НЕ бросает) → иначе JSONResponse(allow_nan=False) даёт 500
            score = None
    except (ValueError, TypeError):
        score = None
    lat, lng = resources.coords(pid) or (None, None)
    photos = resources.photos(pid)
    summary, summary_kind = card_summary(pid)
    return {
        "pid": int(pid),
        "title": str(r.get("title", "") or ""),
        "categories": str(r.get("categories", "") or ""),
        "rating": score,
        "reviews_count": rc,
        "metro": str(r.get("metro", "") or "").split(";")[0].strip(),
        "address": str(r.get("address", "") or "").strip(),
        "url": str(r.get("url", "") or ""),
        "photos": photos,                                     # список URL (карусель)
        "photo": (photos or [""])[0],                         # первое (обратная совместимость)
        "lat": lat,                                           # широта (55.x для Москвы), float|None
        "lng": lng,                                           # долгота (37.x), исходное имя поля
        "lon": lng,                                           # алиас lng — для карт, где поле зовётся lon
        "dist_center_km": (None if lat is None else
                           round(haversine_km(MOSCOW_CENTER[0], MOSCOW_CENTER[1], lat, lng), 1)),
        "snippet": _snippet(pid),                             # СЫРОЕ начало «Описания» (для дебага)
        "summary": summary,                                   # чистое описание места (см. summary_kind)
        "summary_kind": summary_kind,                          # neuro | review | None
    }


def title_key(pid):
    """Ключ дедупа сетевых дублей (один текст/название, разные pid) → diversity в выдаче."""
    r = meta(pid)
    if r is None:
        return f"pid{pid}"
    return " ".join(str(r.get("title", "")).lower().split()) or f"pid{pid}"
