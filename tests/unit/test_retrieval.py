# -*- coding: utf-8 -*-
"""Поиск отдаёт ровно столько мест, сколько просили (place_search.retrieval.hybrid.rank_for_query) — без моделей.

Ветки поиска (по смыслу, по словам, по фото) подменены готовыми списками: проверяем контракт
слияния, а не качество поиска. Живая выдача на моделях — задача на кластере."""
from types import SimpleNamespace

import pytest

from place_search.retrieval import hybrid as R

W = {"semantic": 1.0, "fulltext": 1.0, "photo": 0.4}
CTX = SimpleNamespace(cfg={"rrf_weights": W})
# ветки пересекаются частично и в разном порядке → объединение на глубине k заметно больше k
SEM = list(range(0, 40))                    # 0..39
BM = list(range(59, 19, -1))                # 59..20 — с семантикой общие 20..39, в обратном порядке
PH = list(range(0, 80, 2))                  # чётные 0..78 — пересекается с обеими
LISTS = {"semantic": SEM, "fulltext": BM, "photo": PH}


@pytest.fixture
def calls(monkeypatch):
    """Ветки отдают первые top_k своего списка и запоминают, на какую глубину их спросили."""
    seen = []

    def branch(name):
        def search(ctx, query, top_k=100):
            seen.append((name, top_k))
            return LISTS[name][:top_k]
        return search
    monkeypatch.setattr(R, "semantic_search", branch("semantic"))
    monkeypatch.setattr(R, "fulltext_search", branch("fulltext"))
    monkeypatch.setattr(R, "photo_search", branch("photo"))
    return seen


def union(k, names=("semantic", "fulltext", "photo")):
    """Слияние веток глубины k целиком — то, что rank_for_query отдавал до 2026-10 (~3×k)."""
    return [pid for pid, _, _ in R.weighted_rrf({n: LISTS[n][:k] for n in names}, W)]


@pytest.mark.parametrize("k", [1, 10, 25])
def test_all_returns_k_places_in_fused_order(calls, k):
    out = R.rank_for_query(CTX, "q", mode="all", k=k)
    assert len(union(k)) > k                # без среза наружу ушло бы больше k
    assert out == union(k)[:k]              # те же места в том же порядке, что «слить и обрезать»
    assert sorted(calls) == sorted([("semantic", k), ("fulltext", k), ("photo", k)])  # глубина ветки = k


def test_two_branch_mode_is_cut_too(calls):
    out = R.rank_for_query(CTX, "q", mode="text+bm25", k=10)
    assert out == union(10, ("semantic", "fulltext"))[:10]
    assert {name for name, _ in calls} == {"semantic", "fulltext"}


@pytest.mark.parametrize("mode,name", [("text", "semantic"), ("bm25", "fulltext"), ("photo", "photo")])
def test_single_mode_is_branch_as_is(calls, mode, name):
    assert R.rank_for_query(CTX, "q", mode=mode, k=7) == LISTS[name][:7]
    assert calls == [(name, 7)]


def test_fewer_places_than_k_are_returned_as_is(monkeypatch):
    """Ветки нашли мало (BM25 без совпадений, пустой фото-индекс) — отдаём что есть, не дополняем."""
    monkeypatch.setattr(R, "semantic_search", lambda ctx, query, top_k=100: [1, 2][:top_k])
    monkeypatch.setattr(R, "fulltext_search", lambda ctx, query, top_k=100: [2, 3][:top_k])
    monkeypatch.setattr(R, "photo_search", lambda ctx, query, top_k=100: [])
    out = R.rank_for_query(CTX, "q", mode="all", k=10)
    assert sorted(out) == [1, 2, 3]
    assert out[0] == 2                      # нашли две ветки → выше всех по RRF
