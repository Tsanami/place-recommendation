# -*- coding: utf-8 -*-
"""triplet_stats: доли негативов «из разметки судьи» и «добор» по debug-файлам триплетов (v2, v3, BM25+Gold)."""
import pytest

from pipelines.training.triplets.triplet_stats import label_for, stats_for


def neg(pid, rank, grade, field, filled):
    return {"pid": pid, "rank": rank, "grade": grade, field: filled}


def test_v2_random_fill_shares():
    f = "random_filled"
    rows = [{"query": "a", "pos": [{"pid": 1}], "neg": [neg(2, 3, 0, f, False), neg(3, -1, 0, f, True)],
             "random_filled": True, "n_random": 1},
            {"query": "b", "pos": [{"pid": 4}], "neg": [neg(5, 1, 0, f, False), neg(6, 7, 0, f, False)],
             "random_filled": False, "n_random": 0}]
    s = stats_for(rows)
    assert s["kind"] == "v2_random_fill" and s["n_neg"] == 4 and s["neg_filled"] == 1
    assert s["share_neg_filled"] == 0.25 and s["share_triplets_with_fill"] == 0.5 and s["triplets_fully_filled"] == 0
    assert s["judge_neg_grades"] == {"0": 3} and s["judge_neg_rank_median"] == 3


def test_v3_deep_fill():
    f = "deep_filled"
    rows = [{"query": "a", "pos": [{"pid": 1}], "neg": [neg(2, -1, None, f, True), neg(3, -1, None, f, True)],
             "n_hard": 0, "n_deep": 2},
            {"query": "b", "pos": [{"pid": 4}], "neg": [neg(5, 2, 1, f, False), neg(6, 4, 0, f, False)],
             "n_hard": 2, "n_deep": 0}]
    s = stats_for(rows)
    assert s["kind"] == "v3_deep_fill" and s["triplets_fully_filled"] == 1 and s["share_neg_from_judge"] == 0.5
    assert s["judge_neg_grades"] == {"0": 1, "1": 1} and s["judge_neg_rank_median"] == 3


def test_bm25gold():
    s = stats_for([{"query": "a", "n_bm25": 4, "n_gold": 3, "n_neg": 7},
                   {"query": "b", "n_bm25": 3, "n_gold": 4, "n_neg": 7}])
    assert s["kind"] == "bm25gold" and s["share_bm25"] == 0.5 and s["share_gold"] == 0.5
    assert s["neg_per_triplet"] == {7: 2}


def test_labels_have_no_dots():
    assert label_for("artifacts/training/reranker/v2/train_llm03_glm_debug.jsonl") == "v2-llm03_glm"
    assert label_for("artifacts/training/reranker/v2/train_bm25gold_debug.jsonl") == "v2-bm25gold"


def test_unknown_format_is_an_error():
    with pytest.raises(ValueError):
        stats_for([{"query": "a", "pos": [], "neg": [{"pid": 1}]}])
    with pytest.raises(ValueError):
        stats_for([])
