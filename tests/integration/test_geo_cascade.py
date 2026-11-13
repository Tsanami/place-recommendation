# -*- coding: utf-8 -*-
"""Каскад с разбором «что + где» (place_search.service.cascade_data(geo=...)) — через интерфейс сервиса
на общем фейковом мире (tests/integration/fake_service.py): у Покровки 14 мест корпуса, ещё 7 — в ~10 км.

Ветки поиска и реранкер мира здесь ещё и подслушиваем: КАКИМ текстом искали и реранкали
(по «что», а не по всему запросу). Живая выдача на моделях — задача на кластере
(pipelines/evaluation/stress/stress_a100.sbatch)."""
import numpy as np
import pytest

pytest.importorskip("pymorphy3")

import fake_service as F                                 # noqa: E402
import place_search.service as svc                                # noqa: E402
from place_search.retrieval import hybrid as R                           # noqa: E402
from place_search.service import rerankers                        # noqa: E402

Q = F.GOLD["g001"]                                       # «шаурма у покровки»
NEAR = {p["pid"] for p in F.PLACES if p["where"] == "near"}
SHAWARMA_NEAR = {4, 5}                                   # шаурма у Покровки; 14 и 19 — в ~10 км


@pytest.fixture(scope="module")
def gaz():
    return F.load_gaz()


@pytest.fixture
def world(monkeypatch, tmp_path, gaz):
    _, w = F.install(monkeypatch, tmp_path, gaz)
    calls = {"rank_for_query": [], "full_rankings": [], "scorer": []}
    rank_for_query, full_rankings = R.rank_for_query, R.full_rankings

    def spy_rank(ctx, query, **kw):
        calls["rank_for_query"].append(query)
        return rank_for_query(ctx, query, **kw)

    def spy_full(ctx, query):
        calls["full_rankings"].append(query)
        return full_rankings(ctx, query)

    def spy_scorer(query, docs):
        calls["scorer"].append(query)
        return F.scorer(query, docs)

    monkeypatch.setattr(R, "rank_for_query", spy_rank)
    monkeypatch.setattr(R, "full_rankings", spy_full)
    for hf in rerankers.RERANKERS_UI.values():
        monkeypatch.setitem(rerankers._CACHE, hf, (None, None, spy_scorer))
    w.calls = calls
    return w


def run(query, geo, **kw):
    return svc.cascade_data(query, list(svc.RERANKERS_UI)[0], pool_size=12, top_n=8, why=False, geo=geo, **kw)


def test_geo_off_is_old_path(world):
    d = run(Q, geo=False)
    assert world.calls["rank_for_query"] == [Q] and world.calls["full_rankings"] == []
    assert world.calls["scorer"] == [Q]                          # реранкер видит запрос целиком
    assert "geo" not in d and "rerank_query" not in d
    assert all("dist_geo_km" not in it for it in d["reranked"])


def test_geo_on_searches_what_inside_area(world):
    stages = []
    d = run(Q, geo=True, on_stage=lambda n, info: stages.append((n, info)))
    assert world.calls["full_rankings"] == ["шаурма"]            # поиск — по «что»
    assert world.calls["scorer"] == ["шаурма"]                   # реранкер — по «что»
    assert world.calls["rank_for_query"] == []
    assert d["rerank_query"] == "шаурма" and d["query"] == Q
    g = d["geo"]
    assert (g["where"], g["kind"], g["status"], g["span"]) == ("Покровка", "street", "ok", "у покровки")
    assert g["n_in_area"] == len(NEAR)                           # все места у Покровки, дальние — нет
    pids = [it["pid"] for it in d["reranked"]]
    assert set(pids) <= NEAR
    assert pids[0] in SHAWARMA_NEAR                              # первой — шаурма из района
    assert all(it["dist_geo_km"] < g["rmax_km"] for it in d["reranked"])
    assert ("retrieval", {"where": "Покровка"}) in stages


def test_geo_order_prefers_near_among_equal_scores(world, monkeypatch):
    """Одинаковый скор → ближе выше: множитель близости, а не порядок ретривера."""
    def flat(query, docs):
        return np.full(len(docs), 0.8, dtype=np.float32)
    for hf in rerankers.RERANKERS_UI.values():
        monkeypatch.setitem(rerankers._CACHE, hf, (None, None, flat))
    dists = [it["dist_geo_km"] for it in run(Q, geo=True)["reranked"]]
    assert dists == sorted(dists)


def test_geo_empty_area_falls_back_to_global(world):
    """Вокруг места нет мест корпуса → обычный поиск по «что», статус empty_area."""
    world.reset(geo="far_only")
    d = run(Q, geo=True)
    assert d["geo"]["status"] == "empty_area" and d["geo"]["n_in_area"] == 0
    assert d["rerank_query"] == "шаурма"
    assert {it["pid"] for it in d["reranked"]} <= set(F.PIDS)
    assert all("geo_mult" not in it for it in d["reranked"])


def test_user_radius_ignored_when_place_in_query(world):
    """«рядом со мной 1 км» из дома в Бутово + «шаурма у покровки» — радиус от юзера не скрывает
    выдачу у Покровки: место из запроса важнее, в ответе это видно."""
    far_user = {"max_dist_km": 1, "user_lat": 55.55, "user_lng": 37.55}
    d = run(Q, geo=True, filters=far_user)
    assert d["geo"]["user_radius_ignored"] is True
    assert d["reranked"] and not d.get("filtered_out")
    # без места в запросе фильтр радиуса работает как раньше
    d = run("тихая кофейня", geo=True, filters=dict(far_user, user_lat=55.0))
    assert "geo" not in d and d["filter_stats"]["hidden"] > 0


def test_no_place_in_query_keeps_old_path_even_with_geo(world):
    d = run("тихая кофейня", geo=True)
    assert world.calls["rank_for_query"] == ["тихая кофейня"]
    assert world.calls["full_rankings"] == []
    assert "geo" not in d


def test_api_passes_geo_flag(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from apps.api import main as api
    seen = {}

    def fake(query, label, pool_size, top_n, **kw):
        seen.update(kw)
        return {"query": query, "reranked": []}
    monkeypatch.setattr(svc, "cascade_data", fake)
    client = TestClient(api.app)
    client.post("/search", json={"query": Q})
    assert seen["geo"] is True                                  # по умолчанию API включает гео
    client.post("/search", json={"query": Q, "geo": False})
    assert seen["geo"] is False


# ── place_search.retrieval.hybrid.fuse: RRF внутри района (чистая функция) ──
def test_fuse_filters_then_truncates_then_rrf():
    rankings = {"semantic": [1, 2, 3, 4], "fulltext": [4, 3], "photo": []}
    w = {"semantic": 1.0, "fulltext": 1.0, "photo": 0.4}
    # без района: ветки режутся до k, RRF как в rank_for_query, объединение (4 места) — тоже до k
    order, branches = R.fuse(rankings, w, k=2)
    assert branches == {"semantic": [1, 2], "fulltext": [4, 3]}
    assert order == [pid for pid, _, _ in R.weighted_rrf({"semantic": [1, 2], "fulltext": [4, 3]}, w)][:2]
    # район {2, 3}: сначала фильтр, потом обрезка — 3 в обеих ветках обгоняет 2
    order, branches = R.fuse(rankings, w, k=2, allowed={2, 3})
    assert branches == {"semantic": [2, 3], "fulltext": [3]}
    assert order == [3, 2]
