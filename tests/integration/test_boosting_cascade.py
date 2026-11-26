"""Оба режима через тот же обработчик поиска, которым пользуется фронт."""
from types import SimpleNamespace

import numpy as np
import pytest

import fake_service as F
from apps.api import main as api
from place_search.core.revisions import pin
from place_search.reranking.boosting import feature_names
from place_search.retrieval import hybrid
from place_search.retrieval.geo_intent import geo_order
from place_search.service import rerankers


@pytest.mark.parametrize("label,variant", [("catboost-ce", "a"), ("catboost-fast", "b")])
@pytest.mark.parametrize("geo", [False, True])
def test_boosting_modes(monkeypatch, tmp_path, label, variant, geo):
    _, world = F.install(monkeypatch, tmp_path, F.load_gaz())
    monkeypatch.setattr(hybrid, "rank_with_branches", lambda ctx, query, k:
                        hybrid.fuse(F.full_branches(query), ctx.cfg["rrf_weights"], k=k))
    monkeypatch.setenv(f"PLACE_SEARCH_CATBOOST_{variant.upper()}", str(tmp_path / "model.cbm"))
    calls = []

    def encode(query, docs):
        calls.append(query)
        return np.full(len(docs), 0.55)

    ref = rerankers.RERANKERS_UI["v3-glm"]

    def get_encoder(hf_id):
        assert variant == "a" and hf_id == ref
        return None, None, encode

    def predict(rows):
        matrix = np.asarray(rows)
        assert matrix.shape[1] == len(feature_names(variant))
        if variant == "a":
            assert np.all(matrix[:, -1] == 0.55)
        return -matrix[:, 0]

    model = SimpleNamespace(predict=predict, cross_encoder_id=pin(ref) if variant == "a" else None)
    monkeypatch.setattr(rerankers, "get_boost_model", lambda label, path: model)
    monkeypatch.setattr(rerankers, "get_reranker", get_encoder)
    if variant == "b":
        monkeypatch.setattr(world.ctx.cards, "document", lambda *args: pytest.fail("B запросил документ CE"))
    assert label in api.rerankers()["rerankers"]
    result = api.search(api.SearchReq(query=F.GOLD["g001"], reranker=label, pool_size=12,
                                      top_n=8, geo=geo, why=False))
    assert result["reranker"] == label
    assert len(result["reranked"]) > 0
    assert all(item["score_kind"] == "catboost" and item["score"] < 0 for item in result["reranked"])
    assert len(calls) == (1 if variant == "a" else 0)


def test_negative_scores_keep_order_for_equal_distances():
    order, _ = geo_order([-4.0, -2.0], [1, 1], 1, raw_scores=True)
    assert order == [1, 0]


def test_skip_cross_encoder_preload(monkeypatch):
    booted = []
    monkeypatch.setenv("PLACE_SEARCH_PRELOAD_CE", "0")
    monkeypatch.setattr(api.svc, "boot", lambda: booted.append(True))
    monkeypatch.setattr(api.svc, "get_reranker", lambda *args: pytest.fail("Загрузился CE"))
    api._preload_and_warm()
    assert booted == [True]
