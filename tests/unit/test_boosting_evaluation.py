"""Защита gold и группировки при обучении ранжированию."""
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
