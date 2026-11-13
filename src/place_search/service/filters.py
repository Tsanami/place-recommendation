# -*- coding: utf-8 -*-
"""Драфт-фильтрация выдачи (этап 1: UI-контролы, без LLM) и топ категорий для дропдауна.

Пост-фильтр ПО ПУЛУ после реранка: recall ретривера не трогаем, скрытое не исчезает, а уходит
в filtered_out с причинами (фронт листает его своей пагинацией). Правило рубрики «молчит ≠
опровергнуто»: нет данных по фильтруемому полю → место НЕ скрываем, помечаем filter_unknown.
Капа на filtered_out НЕТ — размер ограничен самим пулом (pool_size)."""
from collections import Counter

from place_search.retrieval.geo_intent import haversine_km

from . import resources


def evaluate(item, f):
    """Оценка карточки против активных фильтров.
    → (ok, reasons, unknown): ok=False только при ЯВНОМ нарушении; отсутствие данных → unknown."""
    reasons, unknown = [], []
    cat = (f.get("category") or "").strip().lower()
    if cat:
        cats = str(item.get("categories") or "").lower()
        if not cats:
            unknown.append("категория неизвестна")
        elif cat not in cats:                       # подстрока по полю категорий («кофейня» ловит «кафе; кофейня»)
            reasons.append(f"не «{f['category']}»")
    mr = f.get("min_rating")
    if mr:
        r = item.get("rating")
        if r is None:
            unknown.append("рейтинг неизвестен")
        elif r < float(mr):
            reasons.append(f"рейтинг {r} < {mr}")
    dist = f.get("max_dist_km")
    if dist and f.get("user_lat") is not None and f.get("user_lng") is not None:
        lat, lng = item.get("lat"), item.get("lng")
        if lat is None or lng is None:
            unknown.append("гео неизвестно")
        else:
            km = haversine_km(float(f["user_lat"]), float(f["user_lng"]), lat, lng)
            if km > float(dist):
                reasons.append(f"{km:.1f} км > {dist} км")
    return (not reasons), reasons, unknown


def apply(cands, f, limit):
    """Пост-фильтр выдачи по ПОЛНОМУ реранк-порядку пула → (показанные, скрытые, статистика).

    cands — [(карточка, позиция в реранке без фильтра, 1-based)] в порядке реранка, сетевые дубли
    уже отброшены. Пул досматривается ДО КОНЦА (без break): требование «показывать всё, что отсекла
    фильтрация» — иначе в скрытые попадало бы только отброшенное ВЫШЕ последнего показанного, а число
    «Скрыто: N» отвечало бы на «сколько отсёк по пути», а не «сколько отсёк из пула».
    Прошедшие добирают выдачу до limit (rank = позиция в выдаче), сверх лимита только считаются;
    скрытые несут filter_reasons и rank = позицию в реранке («где стояло бы без фильтра»);
    нет данных по полю → не скрываем, а помечаем filter_unknown («молчит ≠ опровергнуто»)."""
    shown, hidden = [], []
    n_passed = n_unknown = 0
    for item, rerank_pos in cands:
        ok, reasons, unknown = evaluate(item, f)
        if ok:
            n_passed += 1
            if unknown:
                n_unknown += 1
                item["filter_unknown"] = unknown
            if len(shown) < limit:                  # сверх лимита — только считаем, в выдачу не кладём
                item["rank"] = len(shown) + 1
                shown.append(item)
        else:
            item["rank"] = rerank_pos
            item["filter_reasons"] = reasons
            hidden.append(item)
    stats = {"scanned": n_passed + len(hidden), "passed": n_passed,
             "shown": len(shown), "hidden": len(hidden),
             "kept_unknown": n_unknown}             # оставлены с пометкой («молчит ≠ опровергнуто»)
    return shown, hidden, stats


def normalize(filters):
    """Валидация фильтров из запроса → dict только с активными полями (или None)."""
    if not isinstance(filters, dict):
        return None
    f = {}
    if str(filters.get("category") or "").strip():
        f["category"] = str(filters["category"]).strip()
    for k in ("min_rating", "max_dist_km", "user_lat", "user_lng"):
        v = filters.get(k)
        if v is None or v == "":
            continue
        try:
            f[k] = float(v)
        except (TypeError, ValueError):
            pass
    if "max_dist_km" in f and ("user_lat" not in f or "user_lng" not in f):
        f.pop("max_dist_km")                        # радиус без координат пользователя не имеет смысла
    return f or None


_CATEGORIES = None       # топ категорий корпуса (для дропдауна фильтра), лениво


def top_categories(n=40):
    """[{name, count}] — самые частые категории корпуса (поле categories = «Кафе; кофейня»)."""
    global _CATEGORIES
    if _CATEGORIES is None:
        resources.boot()
        c = Counter()
        for cats in resources.CTX.meta_by_pid.get("categories", []):
            for t in str(cats or "").split(";"):
                t = t.strip().lower()
                if t:
                    c[t] += 1
        _CATEGORIES = [{"name": k, "count": v} for k, v in c.most_common(200)]
    return _CATEGORIES[:n]
