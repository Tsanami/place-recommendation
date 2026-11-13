# -*- coding: utf-8 -*-
"""Тесты метрик выдачи — только через интерфейс (query_metrics, mean_over_queries)."""
import json
import math
from pathlib import Path

import pytest

from place_search.ranking_metrics import BINARY, METRICS, mean_over_queries, query_metrics

VECTORS = Path(__file__).parents[1] / "fixtures" / "ranking_metrics_vectors.json"


def pool_with(top_grades, extra_relevant=0, extra_zero=0):
    """Пул: места 1..n с оценками top_grades (в этом порядке — выдача), затем «хвост» пула."""
    grades = {i + 1: g for i, g in enumerate(top_grades)}
    nxt = len(grades) + 1
    for j in range(extra_relevant):
        grades[nxt + j] = 3
    nxt += extra_relevant
    for j in range(extra_zero):
        grades[nxt + j] = 0
    return list(range(1, len(top_grades) + 1)), grades


# ─────────────────────────── формулы на понятных примерах ───────────────────────────
def test_one_relevant_at_tenth_place_of_fifteen():
    """Пример из архитектурного разбора: девять мест с оценкой 1, релевантное (2) на 10-м, R = 15.
    Именно на нём JS-копия фронта давала graded nDCG 0.783 и MAP 0.1 вместо 0.161 и 0.01."""
    ranked, grades = pool_with([1] * 9 + [2], extra_relevant=14)
    m = query_metrics(ranked, grades, k=10)
    assert m["prec"] == 0.1 and m["mrr"] == 0.1 and m["success"] == 1.0 and m["success1"] == 0.0
    assert m["recall"] == pytest.approx(1 / 15)
    assert m["map"] == pytest.approx(0.01)                 # AP = 1/10, делим на min(R, k) = 10
    assert m["ndcg_bin"] == pytest.approx(0.064, abs=5e-4)
    assert m["ndcg_graded"] == pytest.approx(0.161, abs=5e-4)   # идеал — лучшие 10 оценок ПУЛА (3)
    assert (m["total_rel"], m["pool_judged"], m["judged"], m["bad"], m["perfect"]) == (15, 24, 10, 9, 0)
    assert m["mean_g"] == pytest.approx(1.1)


def test_perfect_ranking_is_all_ones():
    ranked, grades = pool_with([3] * 10, extra_zero=90)
    m = query_metrics(ranked, grades, k=10)
    assert all(m[key] == 1.0 for key in METRICS)
    assert m["coverage"] == 1.0 and m["perfect"] == 10


def test_no_relevant_in_pool_binary_undefined():
    ranked, grades = pool_with([1, 0, 1, 1, 0])
    m = query_metrics(ranked, grades, k=10)
    assert all(m[key] is None for key in BINARY)
    assert 0 < m["ndcg_graded"] < 1                         # оценки есть → graded определён
    assert m["total_rel"] == 0


def test_no_grades_means_no_metrics():
    assert query_metrics([1, 2, 3], {}, k=10) is None


def test_places_outside_pool_count_as_zero_and_lower_coverage():
    ranked, grades = pool_with([3, 3])
    m = query_metrics([1, 999, 2, 998], grades, k=4)
    assert m["prec"] == 0.5 and m["judged"] == 2 and m["depth"] == 4 and m["coverage"] == 0.5
    assert m["mrr"] == 1.0 and m["map"] == pytest.approx((1 + 2 / 3) / 2)


def test_short_ranking_still_divides_precision_by_k():
    ranked, grades = pool_with([3, 3, 3], extra_relevant=20)
    m = query_metrics(ranked, grades, k=10)
    assert m["prec"] == 0.3 and m["depth"] == 3 and m["recall"] == pytest.approx(3 / 23)


def test_threshold_moves_relevance_border():
    ranked, grades = pool_with([2, 3, 1])
    assert query_metrics(ranked, grades, k=3, threshold=3)["success1"] == 0.0
    assert query_metrics(ranked, grades, k=3, threshold=2)["success1"] == 1.0
    assert query_metrics(ranked, grades, k=3, threshold=1)["prec"] == 1.0


# ─────────────────────────── средние по запросам ───────────────────────────
def test_mean_skips_undefined_per_metric():
    good = query_metrics(*pool_with([3, 0]), k=2)            # prec 0.5
    no_rel = query_metrics(*pool_with([1, 0]), k=2)          # бинарные None, graded определён
    avg = mean_over_queries([good, no_rel, None])
    assert avg["prec"] == 0.5                                # по одному запросу с релевантными
    assert avg["ndcg_graded"] == pytest.approx((good["ndcg_graded"] + no_rel["ndcg_graded"]) / 2)
    assert (avg["queries"], avg["queries_with_relevant"]) == (2, 1)


def test_mean_coverage_is_over_places_not_queries():
    a = query_metrics(*pool_with([3] * 10), k=10)            # 10 из 10 оценены
    _, grades = pool_with([3])
    b = query_metrics([500, 501, 502, 503, 504], grades, k=10)   # 0 из 5
    assert mean_over_queries([a, b])["coverage"] == pytest.approx(10 / 15)


def test_mean_of_nothing_is_none():
    avg = mean_over_queries([None])
    assert avg["prec"] is None and avg["coverage"] is None and avg["queries"] == 0


# ─────────────────────────── тест-векторы (контракт с JS-двойником) ───────────────────────────
def test_vectors_unchanged():
    """Ожидаемые значения векторов посчитаны этим модулем; падение = формулы поменялись.
    Если намеренно — перегенерировать векторы (tests/unit/make_ranking_metrics_vectors.py) и JS-двойник."""
    cases = json.loads(VECTORS.read_text(encoding="utf-8"))["cases"]
    assert len(cases) > 50
    for c in cases:
        grades = {int(p): g for p, g in c["grades"].items()}
        got = query_metrics(c["ranked"], grades, c["k"], c["threshold"])
        assert got == c["expected"], c["name"]


def test_vectors_cover_edge_cases():
    cases = json.loads(VECTORS.read_text(encoding="utf-8"))["cases"]
    exp = [c["expected"] for c in cases]
    assert any(e["total_rel"] == 0 for e in exp)                       # R = 0
    assert any(e["coverage"] is not None and e["coverage"] < 1 for e in exp)   # места вне пула
    assert any(e["depth"] < e["k"] for e in exp)                       # выдача короче k
    assert any(e["depth"] == 0 for e in exp)                           # пустая выдача
    assert {c["threshold"] for c in cases} == {1, 2, 3}
    assert all(not isinstance(v, float) or math.isfinite(v) for e in exp for v in e.values())
