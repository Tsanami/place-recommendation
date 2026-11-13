# -*- coding: utf-8 -*-
"""
ranking_metrics.py — метрики выдачи по оценкам пула запроса (единственный источник формул).
==========================================================================================
Термины — CONTEXT.md: оценка (0–3; пара без оценки = 0), релевантное место (оценка ≥ порога,
по умолчанию 2), пул запроса, выдача, покрытие.

    from place_search.ranking_metrics import query_metrics, mean_over_queries
    m = query_metrics(ranked_pids, pool_grades, k=10)   # dict; None — у запроса нет оценок
    avg = mean_over_queries([m1, m2, ...])              # средние по запросам

Кто пользуется: pipelines/evaluation/gold/07_eval_gold.py (таблица абляции, k = 1/5/10/100), бэкенд демки (панель
метрик, k = 10) и JS-двойник apps/web/ranking_metrics.js (офлайн-режим фронта). Двойник обязан
совпадать с модулем на tests/fixtures/ranking_metrics_vectors.json — это проверяет pytest.

Инварианты:
  • pool_grades — оценки ВСЕГО пула запроса: от них зависят R (сколько релевантных в пуле), recall,
    MAP, nDCG и идеал graded nDCG. Пул размечен частично → эти метрики врут.
  • R = 0 (в пуле нет релевантных) → бинарные метрики не определены: None (JSON null, фронт «—»);
    средние считаются по определённым. Graded nDCG определён всегда, когда у запроса есть оценки.
  • Значения не округляются — округляет тот, кто показывает (07 — 4 знака, фронт — 3).
"""
import math

DEFAULT_THRESHOLD = 2           # порог релевантности: граница судьи {0,1}|{2,3} надёжнее, чем 2↔3
BINARY = ("prec", "recall", "success", "success1", "mrr", "map", "ndcg_bin")   # нужен R > 0
GRADED = ("ndcg_graded",)
METRICS = BINARY + GRADED


def _dcg_bin(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def _dcg_graded(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def query_metrics(ranked, pool_grades, k=10, threshold=DEFAULT_THRESHOLD):
    """Метрики первых k мест выдачи одного запроса.

    ranked      — pid в порядке выдачи (может быть длиннее k; места вне пула — без оценки, считаются 0);
    pool_grades — {pid: оценка 0–3} по всему пулу запроса; пусто → None (считать не по чему).

    Метрики (METRICS): prec = релевантных в топ-k / k; recall = … / R; success — есть ли релевантное
    в топ-k; success1 — релевантно ли первое место; mrr — 1/позиция первого релевантного в топ-k;
    map = AP@k / min(R, k); ndcg_bin — идеал из min(R, k) единиц; ndcg_graded — выгода 2^оценка−1,
    идеал = лучшие k оценок пула.
    Справочные: k, depth (сколько мест реально в топ-k), judged (из них с оценкой), coverage =
    judged/depth, total_rel = R, pool_judged, состав выдачи: mean_g, bad (≤1), perfect (=3)."""
    if not pool_grades:
        return None
    top = list(ranked[:k])
    g_top = [pool_grades.get(p) for p in top]
    judged = [g for g in g_top if g is not None]
    gains = [g if g is not None else 0 for g in g_top]
    rel = [g is not None and g >= threshold for g in g_top]
    R = sum(1 for g in pool_grades.values() if g >= threshold)
    idcg_graded = _dcg_graded(sorted(pool_grades.values(), reverse=True)[:k])

    m = {
        "k": k, "depth": len(top), "judged": len(judged),
        "coverage": len(judged) / len(top) if top else None,
        "total_rel": R, "pool_judged": len(pool_grades),
        "ndcg_graded": _dcg_graded(gains) / idcg_graded if idcg_graded > 0 else 0.0,
        "mean_g": sum(judged) / len(judged) if judged else None,
        "bad": sum(1 for g in judged if g <= 1),
        "perfect": sum(1 for g in judged if g == 3),
    }
    if R == 0:
        m.update(dict.fromkeys(BINARY))
        return m

    hits = sum(rel)
    first = next((i for i, r in enumerate(rel) if r), None)
    ap, h = 0.0, 0
    for i, r in enumerate(rel):
        if r:
            h += 1
            ap += h / (i + 1)
    m.update({
        "prec": hits / k,
        "recall": hits / R,
        "success": 1.0 if hits > 0 else 0.0,
        "success1": 1.0 if rel and rel[0] else 0.0,
        "mrr": 1.0 / (first + 1) if first is not None else 0.0,
        "map": ap / min(R, k),
        "ndcg_bin": _dcg_bin([1 if r else 0 for r in rel]) / _dcg_bin([1] * min(R, k)),
    })
    return m


def mean_over_queries(results, keys=METRICS):
    """Средние метрик по запросам. results — выходы query_metrics (одного k).

    None-результат (у запроса нет оценок) пропускается целиком; None-значение (метрика не определена,
    R = 0) — только в своей метрике. Итог: бинарные метрики усреднены по запросам с релевантными
    местами, graded — по всем запросам с оценками. Покрытие — по местам: Σjudged / Σdepth.
    Метрика не определена ни у одного запроса → None.
    Суммирование явное, слева направо: средние совпадают до бита с прежним 07 (sum() в Python ≥3.12
    суммирует с компенсацией и дал бы другие последние знаки)."""
    rows = [r for r in results if r is not None]
    out = {}
    for key in keys:
        total, n = 0.0, 0
        for r in rows:
            v = r.get(key)
            if v is not None:
                total += v
                n += 1
        out[key] = total / n if n else None
    depth = 0
    judged = 0
    for r in rows:
        depth += r["depth"]
        judged += r["judged"]
    out["coverage"] = judged / depth if depth else None
    out["queries"] = len(rows)
    out["queries_with_relevant"] = sum(1 for r in rows if r["total_rel"] > 0)
    return out
