"""Защита gold и группировки при обучении ранжированию."""
import json
from types import SimpleNamespace

import pytest

from pipelines.training.boosting import __main__ as cli


def test_same_query_under_another_id_stays_in_one_split():
    groups = [({"qid": str(i), "query": q}, []) for i, q in enumerate(
        ["КАФЕ у ёлки", "кафе   у елки", "парк", "завтрак", "веранда"]
    )]
    train, valid = cli._split(groups, seed=3, validation_fraction=0.5)
    train_hashes = {cli._query_hash(q["query"]) for q, _ in train}
    valid_hashes = {cli._query_hash(q["query"]) for q, _ in valid}
    assert train_hashes and valid_hashes and train_hashes.isdisjoint(valid_hashes)
    with pytest.raises(ValueError):
        cli._ensure_disjoint({"новый id": "кафе у елки"}, set(), {cli._query_hash("КАФЕ у ёлки")})


@pytest.mark.parametrize("pool,grades", [([1, 2], {1: 0}), ([1, 3], {1: 0, 3: 3}),
                                          ([1, 2, 1], {1: 0, 2: 3})])
def test_evaluation_refuses_changed_or_partly_judged_pool(pool, grades):
    with pytest.raises(ValueError):
        cli._check_pool("g001", pool, {1, 2}, grades)


def test_prepare_fixed_gold_preserves_archived_order(tmp_path, monkeypatch):
    from place_search import artifacts
    from place_search.retrieval import hybrid

    def data(name, rows):
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    queries = data("queries", [{"qid": "g002", "query": "test"}])
    pool = data("pool", [{"qid": "g002", "pid": pid} for pid in (20, 10)])
    grades = data("grades", [{"q": "g002", "pid": pid, "g": 3} for pid in (10, 20)])
    out = tmp_path / "out.json"
    monkeypatch.setattr(artifacts, "load_context", lambda _: SimpleNamespace(cfg={"pool_size": 2}))
    monkeypatch.setattr(hybrid, "rank_with_branches", lambda *a, **kw: ([30, 10], {"semantic": [30, 10]}))
    monkeypatch.setattr(cli.boosting, "feature_rows", lambda ctx, query, pids, branches: [[p] for p in pids])
    args = SimpleNamespace(out=out, tasks=None, queries=queries, fixed_gold_pool=False, grades=grades,
                           max_queries=None, gold_queries=queries, gold_pool=pool, config=queries,
                           pool_size=2, cross_encoder=None)
    with pytest.raises(ValueError, match="общих=1"):
        cli.prepare(args)
    args.fixed_gold_pool = True
    cli.prepare(args)
    report = json.loads(out.read_text())
    assert report["pool_source"] == "fixed_gold"
    group, = report["groups"]
    assert group["pool"] == [20, 10]
    assert group["features"] == [[20], [10]]
    assert group["live_pool_overlap"] == 1
