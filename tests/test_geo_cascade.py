# -*- coding: utf-8 -*-
"""Каскад с разбором «что + где» (src.service.cascade_data(geo=...)) — без моделей.

Подменены: контекст (CTX), ветки ретривера (src.retrieval), реранкер, карточки мест.
Справочник мест — настоящий data/gazetteer.json. Проверяем ветвление каскада и сборку
ответа; живая выдача на моделях — задача на кластере (scripts/stress_a100.sbatch)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pymorphy3")

import src.service as svc                                # noqa: E402
from src.service import items, rerankers, resources      # noqa: E402
from src import retrieval as R                           # noqa: E402
from src.geo_intent import load_gazetteer                # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LABEL = "v3-glm"


@pytest.fixture(scope="module")
def gaz():
    return load_gazetteer(str(ROOT / "data" / "gazetteer.json"))


@pytest.fixture
def world(monkeypatch, gaz):
    """Синтетический корпус вокруг Покровки: 40 мест в ~0.1-0.4 км, 20 — в ~10 км.
    Ветки ретривера ставят ДАЛЬНИЕ места первыми (как BM25 на «покровка» без шаурмы)."""
    loc = next(l for l in gaz.locations.values() if l["name"] == "Покровка")
    lat0, lng0 = loc["points"][0]
    geo = {}
    for i in range(40):                                  # pid 0..39 — рядом
        geo[i] = (round(lat0 + 0.0009 * (i % 4), 6), round(lng0 + 0.0012 * (i // 10), 6))
    for i in range(40, 60):                              # pid 40..59 — в ~10 км к северу
        geo[i] = (round(lat0 + 0.09 + 0.001 * (i - 40), 6), lng0)
    calls = {"rank_for_query": [], "full_rankings": [], "scorer": []}

    def fake_rank_for_query(ctx, query, mode="all", weights=None, k=100):
        calls["rank_for_query"].append(query)
        return list(range(59, -1, -1))[:k]

    def fake_full_rankings(ctx, query):
        calls["full_rankings"].append(query)
        far_first = list(range(59, -1, -1))
        return {"semantic": far_first, "photo": far_first, "fulltext": far_first}

    def fake_scorer(query, docs):
        calls["scorer"].append(query)
        # скор = «подходит»: у pid 5 и pid 45 максимальный, остальным — по убыванию pid
        out = []
        for d in docs:
            pid = int(d.split(":")[1])
            out.append(0.95 if pid in (5, 45) else 0.5 - 0.005 * pid)
        return np.asarray(out, dtype=np.float32)

    ctx = SimpleNamespace(
        cfg={"rrf_weights": {"semantic": 1.0, "fulltext": 1.0, "photo": 0.4}},
        tokenize=lambda t: [w for w in t.lower().split() if len(w) > 1],
        cards=SimpleNamespace(document=lambda pid, kind: f"doc:{pid}"),
    )
    monkeypatch.setattr(resources, "boot", lambda: None)
    monkeypatch.setattr(resources, "CTX", ctx)
    monkeypatch.setattr(resources, "_GEO", geo)
    monkeypatch.setattr(resources, "_GEO_ARR", None)
    monkeypatch.setattr(resources, "_GAZ", gaz)
    monkeypatch.setattr(items, "card_dict", lambda pid: {"pid": int(pid), "title": f"t{pid}"})
    monkeypatch.setattr(items, "title_key", lambda pid: f"pid{pid}")
    monkeypatch.setitem(rerankers._CACHE, rerankers.RERANKERS_UI[LABEL], (None, None, fake_scorer))
    monkeypatch.setattr(R, "rank_for_query", fake_rank_for_query)
    monkeypatch.setattr(R, "full_rankings", fake_full_rankings)
    return SimpleNamespace(calls=calls, geo=geo)


def run(query, geo, **kw):
    return svc.cascade_data(query, LABEL, pool_size=100, top_n=20, why=False, geo=geo, **kw)


def test_geo_off_is_old_path(world):
    d = run("шаурма у покровки", geo=False)
    assert world.calls["rank_for_query"] == ["шаурма у покровки"]
    assert world.calls["full_rankings"] == []
    assert world.calls["scorer"] == ["шаурма у покровки"]
    assert "geo" not in d and "rerank_query" not in d
    assert all("dist_geo_km" not in it for it in d["reranked"])


def test_geo_on_searches_what_inside_area(world):
    stages = []
    d = run("шаурма у покровки", geo=True, on_stage=lambda n, info: stages.append((n, info)))
    assert world.calls["full_rankings"] == ["шаурма"]           # поиск — по «что»
    assert world.calls["scorer"] == ["шаурма"]                  # реранкер — по «что»
    assert world.calls["rank_for_query"] == []
    assert d["rerank_query"] == "шаурма" and d["query"] == "шаурма у покровки"
    g = d["geo"]
    assert (g["where"], g["kind"], g["status"], g["span"]) == ("Покровка", "street", "ok", "у покровки")
    assert g["n_in_area"] == 40 and g["expanded"] == 0
    pids = [it["pid"] for it in d["reranked"]]
    assert all(p < 40 for p in pids)                            # дальние (40..59) вне района
    assert pids[0] == 5                                         # самый подходящий из района
    assert all(it["dist_geo_km"] < g["rmax_km"] for it in d["reranked"])
    assert ("retrieval", {"where": "Покровка"}) in stages


def test_geo_order_prefers_near_among_equal_scores(world, monkeypatch):
    """Одинаковый скор → ближе выше: множитель близости, а не порядок ретривера."""
    def flat_scorer(query, docs):
        return np.full(len(docs), 0.8, dtype=np.float32)
    monkeypatch.setitem(rerankers._CACHE, rerankers.RERANKERS_UI[LABEL], (None, None, flat_scorer))
    d = run("шаурма у покровки", geo=True)
    dists = [it["dist_geo_km"] for it in d["reranked"]]
    assert dists == sorted(dists)


def test_geo_empty_area_falls_back_to_global(world, monkeypatch):
    """Вокруг места нет мест корпуса → обычный поиск по «что», статус empty_area."""
    far_only = {p: ll for p, ll in world.geo.items() if p >= 40}
    monkeypatch.setattr(resources, "_GEO", far_only)
    monkeypatch.setattr(resources, "_GEO_ARR", None)
    d = run("шаурма у покровки", geo=True)
    assert d["geo"]["status"] == "empty_area" and d["geo"]["n_in_area"] == 0
    assert d["rerank_query"] == "шаурма"
    assert {it["pid"] for it in d["reranked"]} <= set(range(60))
    assert all("geo_mult" not in it for it in d["reranked"])


def test_user_radius_ignored_when_place_in_query(world):
    """«рядом со мной 1 км» из дома в Бутово + «шаурма у покровки» — радиус от юзера не скрывает
    выдачу у Покровки: место из запроса важнее, в ответе это видно."""
    far_user = {"max_dist_km": 1, "user_lat": 55.55, "user_lng": 37.55}
    d = run("шаурма у покровки", geo=True, filters=far_user)
    assert d["geo"]["user_radius_ignored"] is True
    assert d["reranked"] and not d.get("filtered_out")
    # без места в запросе фильтр радиуса работает как раньше
    d = run("тихая кофейня", geo=True, filters=dict(far_user, user_lat=55.0))
    assert "geo" not in d


def test_no_place_in_query_keeps_old_path_even_with_geo(world):
    d = run("тихая кофейня", geo=True)
    assert world.calls["rank_for_query"] == ["тихая кофейня"]
    assert world.calls["full_rankings"] == []
    assert "geo" not in d


def test_api_passes_geo_flag(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from backend import api
    seen = {}

    def fake(query, label, pool_size, top_n, **kw):
        seen.update(kw)
        return {"query": query, "reranked": []}
    monkeypatch.setattr(svc, "cascade_data", fake)
    client = TestClient(api.app)
    client.post("/search", json={"query": "шаурма у покровки"})
    assert seen["geo"] is True                                  # по умолчанию API включает гео
    client.post("/search", json={"query": "шаурма у покровки", "geo": False})
    assert seen["geo"] is False


# ── src.retrieval.fuse: RRF внутри района (чистая функция) ──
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
