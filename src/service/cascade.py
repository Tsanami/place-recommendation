# -*- coding: utf-8 -*-
"""Каскад поиска: запрос → пул ретривера (с районом при «что + где») → реранк → дедуп → фильтры →
сортировка → «почему подходит» → оценки судьи. Ответ — объект /search (docs/search_contract.md)."""
import time

import numpy as np

from . import items, judge_view, rerankers, resources
from .filters import evaluate as filter_eval, normalize as normalize_filters
from .judge_view import METRICS_K
from .why import attach_safe as attach_why

DEFAULT_POOL = 100          # ПРОД-глубина: реранкер переупорядочивает весь пул 100 — как в eval (07).
                            # Было 50 ради скорости UI на CPU/MPS.
DEFAULT_TOPN = 100          # отдаём фронту ВСЮ переранжированную глубину: он листает её сам
                            # (по 10 на страницу) и своей пагинацией показывает скрытых фильтром.
GEO_PLAUSIBLE_TOP = 200              # глобальный топ по «что»: мало его мест в районе → район шире
GEO_POINTS_MAX = 50                  # якорей места в ответе (для карты); у длинной улицы их до 50


def cascade_data(query, reranker_label, pool_size, top_n, dedup=True, with_sources=False,
                 sort_by="relevance", judge=False, filters=None, why=True, on_stage=None, geo=False):
    """СТРУКТУРНЫЙ каскад для бэкенда (backend/api.py: /search, /search/stream) и скриптов.
    Возвращает {query, reranker, pool_size, retriever:[...], reranked:[...]} или {error:...}.
    retriever[i]: {rank, sources:[sem|bm25|photo], ...card}. reranked[i]: {rank, retriever_rank,
    delta, score, ...card}. delta>0 = реранкер поднял место с глубины (главный смысл каскада).

    sort_by: relevance|rating|reviews — принцип ранжирования ВЫДАЧИ (правой колонки).
      Применяется к топ-N шортлисту ПО РЕЛЕВАНТНОСТИ (не ко всему пулу!) — иначе «по рейтингу»
      вытащит нерелевантные, но высокорейтинговые места. Релевантность остаётся видимой (score/delta).
    judge=True: приклеить оценки судьи (gold full-pool) к карточкам + метрики ВСЕГДА @METRICS_K
      (10, как в 07_eval_gold), а не «@сколько показано»; шортлист ради этого расширяется до 10.
      Работает только если запрос ДОСЛОВНО из gold (67 шт.); иначе judge.matched=False.
    filters: драфт-фильтрация (этап 1) — {category, min_rating, max_dist_km, user_lat, user_lng}.
      ПОСТ-фильтр по пулу в порядке реранка: прошедшие добирают топ-N (бэкфилл из глубины),
      скрытые → filtered_out с причинами (прозрачность: фильтр ничего не «испаряет»);
      нет данных по полю → НЕ скрываем, помечаем filter_unknown («молчит ≠ опровергнуто»).
    why=True: приклеить к КАЖДОЙ карточке выдачи 0-2 дословных фрагмента из данных места,
      объясняющих связь с ЗАПРОСОМ (поле why, см. why.attach). Считается по ФИНАЛЬНОЙ выдаче
      (после фильтра и сортировки) — только по ней, retriever/filtered_out не трогаем.
    on_stage(name, info): колбэк НАЧАЛА этапа — для поэтапной выдачи (/search/stream, лоадер фронта).
      name: model_load (только если арка ещё не загружена; info={reranker}) | retrieval
      (info={where} при гео) | rerank (info={n} — размер пула) | why (info={n}, только при why=True).
      На результат не влияет.
    geo=True: разбор «что + где» (src/geo_intent.py). Место нашлось → поиск и реранкер получают
      «что» (rerank_query в ответе; по нему же «почему подходит» и /why), пул — топ по «что»
      ВНУТРИ района (R_max от якорей места; мало кандидатов — район шире), порядок = скор
      реранкера × множитель близости (ближе — выше среди одинаково подходящих). В ответ — блок geo
      и dist_geo_km/geo_mult на карточках. Места нет / справочник не загружен → путь прежний.
      По умолчанию выключено: скрипты (dump_fixtures, why_tune) ведут себя как раньше;
      API включает (SearchReq.geo=True)."""
    resources.boot()
    ctx = resources.CTX
    from src import retrieval as R
    query = (query or "").strip()
    if not query:
        return {"error": "empty_query"}
    pool_size, top_n = int(pool_size), int(top_n)
    if reranker_label not in rerankers.RERANKERS_UI:
        return {"error": f"unknown_reranker: {reranker_label}"}

    def stage(name, **info):
        if on_stage is not None:
            on_stage(name, info)

    # прогрев реранкера ВНЕ таймингов каскада: первый раз это скачивание ~2ГБ с HF (десятки секунд).
    # Иначе загрузка попадала в «rerank» и давала спайки до 50с.
    hf_id = rerankers.RERANKERS_UI[reranker_label]
    if not rerankers.is_loaded(hf_id):
        stage("model_load", reranker=reranker_label)
    tL = time.perf_counter()
    _, _, scorer = rerankers.get_reranker(hf_id)
    load_ms = round((time.perf_counter() - tL) * 1000)

    # ── «что + где»: место из запроса (без моделей, миллисекунды) ──
    gi = resources.geo_intent(query) if geo else None
    rq = query                             # текст для поиска, реранкера и «почему подходит»
    geo_block, dist_by_pid, area_r0 = None, None, None
    if gi is not None:
        what_ok = bool(gi.what) and bool(ctx.tokenize(gi.what))
        rq = gi.what if what_ok else query  # «что на Патриках»: «что» пустое → ищем исходным текстом
        geo_block = dict(gi.to_dict(), what=rq, status="ok",
                         points=[list(p) for p in gi.points[:GEO_POINTS_MAX]])
        # место задано в запросе — радиус «рядом со мной» (от координат пользователя) не применяем:
        # «шаурма у покровки» из дома в Бутово иначе скрыла бы всю выдачу у Покровки
        if isinstance(filters, dict) and filters.get("max_dist_km"):
            filters = {k: v for k, v in filters.items() if k != "max_dist_km"}
            geo_block["user_radius_ignored"] = True

    # ── ретрив (замеряем латентность): пул ≤ pool_size — весь его переупорядочит реранкер ──
    stage("retrieval", **({"where": gi.where} if gi is not None else {}))
    t0 = time.perf_counter()
    sem = bm = ph = frozenset()
    if gi is None:
        with resources.ENC_LOCK:           # jina кодирует запрос — один проход за раз (см. ENC_LOCK)
            pool = R.rank_for_query(ctx, query, mode="all", k=pool_size)
        if not pool:
            return {"error": "empty_pool"}
        if with_sources:                   # 3 доп. поиска (для тегов источников) — вариант B их не показывает
            with resources.ENC_LOCK:
                sem = set(R.semantic_search(ctx, query, pool_size))
                bm  = set(R.fulltext_search(ctx, query, pool_size))
                ph  = set(R.photo_search(ctx, query, pool_size))
    else:
        from src.geo_intent import choose_area
        with resources.ENC_LOCK:           # ветки на всю глубину: район выбирается после ранжирования
            full = R.full_rankings(ctx, rq)
        weights = ctx.cfg["rrf_weights"]
        plausible, _ = R.fuse(full, weights, k=GEO_PLAUSIBLE_TOP)
        dist_all = resources.geo_dists(gi.points)
        area_r0, rmax, steps, inside = choose_area(dist_all, gi.r0_km, plausible=plausible)
        if inside:
            pool, branches = R.fuse(full, weights, k=pool_size, allowed=inside)
            geo_block.update(r0_km=round(area_r0, 2), rmax_km=round(rmax, 2), expanded=steps,
                             n_in_area=len(inside))
        else:                              # вокруг места нет мест корпуса → обычный поиск по «что»
            pool, branches = R.fuse(full, weights, k=pool_size)
            geo_block.update(status="empty_area", rmax_km=round(rmax, 2), expanded=steps, n_in_area=0)
            area_r0 = None
        dist_by_pid = {p: dist_all.get(p) for p in pool}
        if with_sources:
            sem, bm, ph = (set(branches.get(n, ())) for n in ("semantic", "fulltext", "photo"))
    if not pool:
        return {"error": "empty_pool"}
    retr_rank = {pid: i for i, pid in enumerate(pool)}
    t1 = time.perf_counter()

    def srcs(pid):
        return [s for s, grp in (("sem", sem), ("bm25", bm), ("photo", ph)) if pid in grp]

    # ── реранк (замеряем латентность; модель уже прогрета выше) ──
    stage("rerank", n=len(pool))
    scores = scorer(rq, [ctx.cards.document(pid, "reranker") for pid in pool])
    geo_mult = None
    if area_r0 is not None:                # гео: скор × близость, при равенстве ближе выше
        from src.geo_intent import geo_order
        dists = [dist_by_pid.get(p) if dist_by_pid.get(p) is not None else 1e9 for p in pool]
        order, mult = geo_order(scores, dists, area_r0)
        geo_mult = {pid: float(mult[i]) for i, pid in enumerate(pool)}
    else:
        order = list(np.argsort(-scores))
    t2 = time.perf_counter()

    rr_pos = {pool[idx]: p for p, idx in enumerate(order)}   # pid → позиция в ПОЛНОМ реранке (0-based)
    score_by_pid = {pid: float(scores[i]) for i, pid in enumerate(pool)}

    # при judge=True шортлист расширяем до METRICS_K: метрики всегда @10, даже если показываем 5
    limit = max(top_n, METRICS_K) if judge else top_n

    def collect(pids_in_order, extra):
        """Дедуп сетевых дублей по названию (diversity), затем топ-limit; rank — позиция в выдаче."""
        out, seen = [], set()
        for pid in pids_in_order:
            k = items.title_key(pid) if dedup else pid
            if k in seen:
                continue
            seen.add(k)
            out.append(dict(items.card_dict(pid), rank=len(out) + 1, **extra(pid)))
            if len(out) >= limit:
                break
        return out

    retriever = collect(pool, lambda pid: {"sources": srcs(pid)})
    def _safe(x):                       # nan/inf → 0.0 (JSONResponse allow_nan=False иначе 500)
        x = round(float(x), 2)
        return x if x == x and abs(x) != float("inf") else 0.0
    def _extra_re(pid):
        x = {"retriever_rank": retr_rank[pid] + 1,
             "delta": retr_rank[pid] - rr_pos[pid],      # по ПОЛНЫМ позициям
             "score": _safe(score_by_pid[pid])}          # скор реранкера (без множителя близости)
        if dist_by_pid is not None and dist_by_pid.get(pid) is not None:
            x["dist_geo_km"] = round(dist_by_pid[pid], 2)  # до ближайшего якоря места из запроса
        if geo_mult is not None:
            x["geo_mult"] = round(geo_mult[pid], 3)
        return x

    f = normalize_filters(filters)
    filtered_out, filter_stats = [], None
    if f is None:
        reranked = collect((pool[idx] for idx in order), _extra_re)
    else:
        # Фильтр-проход по ПОЛНОМУ реранк-порядку. Пул досматривается ДО КОНЦА (без break):
        # требование «показывать всё, что отсекла фильтрация» — иначе в filtered_out попадало бы
        # только отброшенное ВЫШЕ последнего показанного, а число «Скрыто: N» отвечало бы на
        # «сколько отсёк по пути», а не «сколько отсёк из пула». Размер ограничен самим пулом (100).
        reranked, seen = [], set()
        n_passed = n_unknown = n_dedup = 0
        for idx in order:
            pid = pool[idx]
            k = items.title_key(pid) if dedup else pid
            if k in seen:
                n_dedup += 1                            # отброшено дедупом по названию, НЕ фильтром
                continue
            seen.add(k)
            item = dict(items.card_dict(pid), **_extra_re(pid))
            ok, reasons, unknown = filter_eval(item, f)
            if ok:
                n_passed += 1
                if unknown:
                    n_unknown += 1
                    item["filter_unknown"] = unknown
                if len(reranked) < limit:               # сверх лимита — только считаем, в выдачу не кладём
                    item["rank"] = len(reranked) + 1
                    reranked.append(item)
            else:
                item["rank"] = rr_pos[pid] + 1          # где стояло бы без фильтра (позиция реранка)
                item["filter_reasons"] = reasons
                filtered_out.append(item)
        filter_stats = {"scanned": n_passed + len(filtered_out), "passed": n_passed,
                        "shown": len(reranked), "hidden": len(filtered_out),
                        "kept_unknown": n_unknown,      # оставлены с пометкой («молчит ≠ опровергнуто»)
                        "dedup_skipped": n_dedup}

    # ── сортировка выдачи: пересортировка топ-N шортлиста (релевантность уже отобрала кандидатов)
    if sort_by == "rating":            # None → в конец; tie-break по числу отзывов
        reranked.sort(key=lambda it: (it["rating"] is None, -(it["rating"] or 0),
                                      -(it["reviews_count"] or 0)))
    elif sort_by == "reviews":
        reranked.sort(key=lambda it: (it["reviews_count"] is None, -(it["reviews_count"] or 0)))
    if sort_by != "relevance":
        for i, it in enumerate(reranked):
            it["rank"] = i + 1         # rank = позиция в ВЫДАЧЕ; релевантность видна в score/delta

    # ── оценки судьи считаем по расширенному шортлисту (@METRICS_K), показываем — top_n ──
    metrics_items_r, metrics_items_q = reranked[:METRICS_K], retriever[:METRICS_K]
    reranked, retriever = reranked[:top_n], retriever[:top_n]

    # ── «почему подходит»: фрагменты под запрос (только по финальной выдаче)
    why_ms = 0
    if why:
        stage("why", n=len(reranked))
        why_ms = attach_why(rq, reranked)      # по «что» (гео); кодировщик не роняет поиск

    # ── оценки судьи (метрика в моменте): только для дословных gold-запросов
    judge_block = (judge_view.block(query, retriever, reranked, metrics_items_q, metrics_items_r,
                                   filtered_out) if judge else None)

    timing_ms = {"retrieval": round((t1 - t0) * 1000),
                 "rerank": round((t2 - t1) * 1000),
                 "why": why_ms,
                 "total": round((time.perf_counter() - t0) * 1000),
                 "model_load": load_ms}   # >0 только при холодной арке (скачивание/загрузка)
    out = {"query": query, "reranker": reranker_label, "pool_size": pool_size,
           "dedup": bool(dedup), "sort_by": sort_by, "metrics_k": METRICS_K,
           "timing_ms": timing_ms,
           "retriever": retriever, "reranked": reranked}
    if f is not None:
        out["filters"] = f
        out["filtered_out"] = filtered_out
        out["filter_stats"] = filter_stats   # честная арифметика: сколько просмотрено/прошло/скрыто
    if judge_block is not None:
        out["judge"] = judge_block
    if geo_block is not None:
        out["geo"] = geo_block               # место из запроса: где искали и какой радиус
        out["rerank_query"] = rq             # «что»: по нему ищут поиск, реранкер и /why
    return out
