# -*- coding: utf-8 -*-
"""Скрипты согласия судей: каппы judge_core.cohen_kappa (веса), calibrate_judge --out, judge_agreement --out.
Эти JSON — источник metrics.json экспериментов (EXP-028…032), поэтому числа в них сверяются с ручным счётом."""
import json
import sys

import numpy as np
import pytest

from pipelines.evaluation.calibration import calibrate_judge, judge_agreement
from pipelines.evaluation.judge import judge_core

# «70b (строка) → 8b (столбец)» на eval_llm, 1338 пар (EXP-008 → EXP-028).
# Эталонные значения — sklearn.metrics.cohen_kappa_score (weights=quadratic / linear / None).
M_8B_VS_70B = [[175, 7, 18, 25], [89, 37, 41, 33], [65, 30, 133, 235], [14, 10, 44, 382]]


def from_matrix(m):
    a, b = [], []
    for i, row in enumerate(m):
        for j, c in enumerate(row):
            a += [i] * c
            b += [j] * c
    return np.array(a), np.array(b)


def write_cache(path, grades):
    path.write_text("".join(json.dumps({"q": q, "pid": pid, "g": g}) + "\n" for (q, pid), g in grades.items()),
                    encoding="utf-8")


def test_cohen_kappa_weights_match_sklearn():
    a, b = from_matrix(M_8B_VS_70B)
    assert abs(judge_core.cohen_kappa(a, b) - 0.6438) < 5e-5                  # умолчание — quadratic, как раньше
    assert abs(judge_core.cohen_kappa(a, b, weights="linear") - 0.5218) < 5e-5
    assert abs(judge_core.cohen_kappa(a, b, weights=None) - 0.3629) < 5e-5    # «κ 0.36» из старых заметок
    with pytest.raises(ValueError):
        judge_core.cohen_kappa(a, b, weights="cubic")


def test_calibrate_judge_out(tmp_path, monkeypatch):
    ref = {("q1", 1): 3, ("q1", 2): 2, ("q2", 3): 0, ("q2", 4): 1}
    cand = {("q1", 1): 3, ("q1", 2): 0, ("q2", 3): 0, ("q2", 4): 3, ("q3", 9): 2}   # q3 нет у эталона
    write_cache(tmp_path / "ref.jsonl", ref)
    write_cache(tmp_path / "cand.jsonl", cand)
    out = tmp_path / "res" / "kappa.json"
    monkeypatch.setattr(sys, "argv", ["calibrate_judge.py", "--ref", str(tmp_path / "ref.jsonl"),
                                      "--cand", str(tmp_path / "cand.jsonl"), "--out", str(out)])
    calibrate_judge.main()
    r = json.loads(out.read_text(encoding="utf-8"))
    a, b = np.array([3, 2, 0, 1]), np.array([3, 0, 0, 3])                          # общие пары в порядке (q, pid)
    assert r["n_pairs"] == 4 and r["n_queries"] == 2 and r["exact"] == 0.5
    assert r["kappa_quadratic"] == round(judge_core.cohen_kappa(a, b), 4)
    assert r["kappa_unweighted"] == round(judge_core.cohen_kappa(a, b, weights=None), 4)
    assert (r["false_neg"], r["false_neg_of_relevant"], r["false_neg_share"]) == (1, 2, 0.5)  # эталон 2 → кандидат 0
    assert (r["lost_pos"], r["lost_pos_of"], r["lost_pos_share"]) == (0, 1, 0.0)
    assert (r["extreme_share_ref"], r["extreme_share_cand"]) == (0.5, 1.0)
    assert r["confusion_ref_x_cand"][2][0] == 1 and r["confusion_ref_x_cand"][1][3] == 1
    assert len(r["inputs"]["ref"]["md5"]) == 32


def test_judge_agreement_out(tmp_path, monkeypatch):
    base = {("q1", p): g for p, g in enumerate([0, 1, 2, 3, 3, 2, 1, 0])}
    write_cache(tmp_path / "r1.jsonl", base)
    write_cache(tmp_path / "r2.jsonl", base)
    perm = dict(base)
    perm[("q1", 1)] = 2                    # 1 → 2: перескок порога g≥2
    perm[("q1", 2)] = 3                    # 2 → 3: только graded
    write_cache(tmp_path / "perm.jsonl", perm)
    out = tmp_path / "agree.json"
    monkeypatch.setattr(sys, "argv", ["judge_agreement.py", "--runs", str(tmp_path / "r1.jsonl"),
                                      str(tmp_path / "r2.jsonl"), "--perm", str(tmp_path / "perm.jsonl"),
                                      "--out", str(out)])
    judge_agreement.main()
    r = json.loads(out.read_text(encoding="utf-8"))
    sa, ob = r["self_agreement"], r["order_bias"]
    assert r["n_common"] == 8 and sa["stable_share"] == 1.0 and sa["threshold_flips"] == 0
    assert sa["fleiss_graded"] == 1.0 and sa["pairwise"] == [
        {"a": "r1.jsonl", "b": "r2.jsonl", "exact": 1.0, "quad_kappa": 1.0, "binary": 1.0}]
    assert ob["n"] == 8 and ob["exact"] == 0.75 and ob["binary"] == 0.875 and ob["mean_shift"] == 0.25
    assert ob["confusion"][1][2] == 1 and ob["confusion"][2][3] == 1
    assert r["inputs"]["runs"][0]["md5"] == r["inputs"]["runs"][1]["md5"]
