# -*- coding: utf-8 -*-
"""Стресс-оценка без моделей: задачи судье (scripts/stress_tasks.py) и отчёт (scripts/stress_report.py)
на синтетическом мире. Живые прогоны — задача на кластере (scripts/stress_a100.sbatch)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tasks_mod = _load("stress_tasks")
rep = _load("stress_report")


# ── часы и цены ──
def test_parse_hours_formats():
    h = rep.parse_hours("пн-чт 12:00–23:00; пт,сб 12:00–03:00; вс 12:00–23:00")
    assert h["пн"] == [(720, 1380)] and h["пт"] == [(720, 180 + 1440)] and "вс" in h
    assert rep.parse_hours("ежедневно, круглосуточно") == {d: "24h" for d in rep.DAYS}
    h = rep.parse_hours("вт-вс 10:00–18:00")
    assert "пн" not in h and h["вт"] == [(600, 1080)]
    h = rep.parse_hours("ежедневно, 09:00–21:00, перерыв 14:00–15:00")
    assert h["ср"] == [(540, 1260)]
    assert rep.parse_hours("Нет информации") is None and rep.parse_hours(None) is None


def test_hours_ok_checks():
    late = rep.parse_hours("пн-чт 12:00–23:00; пт,сб 12:00–03:00")
    assert rep.hours_ok(late, {"type": "close_after", "t": "02:00"}) is True     # пт до 3 ночи
    assert rep.hours_ok(late, {"type": "close_after", "t": "05:00"}) is False
    assert rep.hours_ok(late, {"type": "open_before", "t": "07:00"}) is False
    early = rep.parse_hours("ежедневно, 06:30–22:00")
    assert rep.hours_ok(early, {"type": "open_before", "t": "07:00"}) is True
    museum = rep.parse_hours("вт-вс 10:00–18:00")
    assert rep.hours_ok(museum, {"type": "open_on", "day": "пн"}) is False
    allday = rep.parse_hours("ежедневно, круглосуточно")
    assert rep.hours_ok(allday, {"type": "24h"}) and rep.hours_ok(allday, {"type": "close_after", "t": "05:00"})
    assert rep.hours_ok(None, {"type": "24h"}) is None                             # молчит ≠ нарушил


def test_price_checks():
    cheap = "особенности: цены: низкие; средний счёт: 300–500 ₽"
    pricey = "особенности: средний счёт: 3000–5000 ₽"
    assert rep.price_ok(cheap, {"level": "low"}) and not rep.price_ok(pricey, {"level": "low"})
    assert rep.price_ok(pricey, {"level": "high"}) and not rep.price_ok(cheap, {"level": "high"})
    assert rep.price_ok(cheap, {"max_bill": 400}) and not rep.price_ok(pricey, {"max_bill": 400})
    assert rep.price_ok("ничего про цены", {"level": "low"}) is None


# ── синтетический мир: контроль, близнец, гео, отрицание, вне корпуса ──
@pytest.fixture
def world(tmp_path):
    pts = [(55.76, 37.64)]
    near = {p: (55.76 + 0.001 * (p % 5), 37.64) for p in range(1, 21)}       # ≤ 0.5 км
    far = {p: (55.90 + 0.001 * p, 37.64) for p in range(21, 41)}              # ~15 км
    geo = {**near, **far}
    meta = {p: {"title": f"место {p}", "categories": "кафе", "rating": 4.8, "reviews": 200,
                "body": ("шаурма; кальян" if p % 2 else "кофе")} for p in geo}
    meta[40]["title"] = meta[39]["title"] = meta[38]["title"] = "Сеть"
    places = rep.Places(meta, geo, {p: rep.parse_hours("ежедневно, 10:00–22:00") for p in geo})
    queries = [
        {"qid": "s000", "cluster": "control", "query": "кофейня", "judge_query": "кофейня", "base_qid": "g001"},
        {"qid": "s001", "cluster": "english", "query": "coffee shop", "judge_query": "кофейня",
         "base_qid": "g001", "checks": {"overlap_with": "g001"}},
        {"qid": "s002", "cluster": "geo", "query": "шаурма у покровки", "judge_query": "шаурма у покровки",
         "checks": {"where": {"name": "Покровка", "points": [list(p) for p in pts], "near_km": 1.0},
                    "geo_expected": "Покровка"}},
        {"qid": "s003", "cluster": "negation", "query": "бар без кальяна", "judge_query": "бар без кальяна",
         "checks": {"absent": "кальян"}},
        {"qid": "s004", "cluster": "out_of_corpus", "query": "аптека", "judge_query": "аптека",
         "checks": {"category": "аптек"}},
    ]
    rr = lambda pids: [{"pid": p, "score": 0.5} for p in pids]  # noqa: E731
    runs = {
        ("off", "s000"): {"qid": "s000", "variant": "off", "reranked": rr(range(2, 22, 2)), "retriever": list(range(2, 22, 2))},
        ("off", "s001"): {"qid": "s001", "variant": "off", "reranked": rr(range(21, 31)), "retriever": list(range(21, 31))},
        # гео без разбора: дальние наверху, ближние глубже (как «покровка» без шаурмы)
        ("off", "s002"): {"qid": "s002", "variant": "off", "reranked": rr(list(range(21, 41)) + list(range(1, 21))),
                          "retriever": list(range(21, 31))},
        ("on", "s002"): {"qid": "s002", "variant": "on", "parsed": {"where": "Покровка"},
                         "reranked": rr(range(1, 21, 2)), "retriever": list(range(1, 11))},
        ("off", "s003"): {"qid": "s003", "variant": "off", "reranked": rr(range(1, 11)), "retriever": list(range(1, 11))},
        ("off", "s004"): {"qid": "s004", "variant": "off", "reranked": rr(range(1, 11)), "retriever": list(range(1, 11))},
    }
    gold_q = tmp_path / "gold_queries.jsonl"
    gold_q.write_text(json.dumps({"qid": "g001", "query": "кофейня"}, ensure_ascii=False) + "\n", encoding="utf-8")
    gold_cache = tmp_path / "gold_cache.jsonl"       # кофейня: чётные места — 3, нечётные — 0
    gold_cache.write_text("".join(json.dumps({"q": "g001", "pid": p, "g": 3 if p % 2 == 0 else 0}) + "\n"
                                  for p in range(1, 41)), encoding="utf-8")
    stress_cache = tmp_path / "stress_cache.jsonl"   # шаурма: нечётные — 3; бар без кальяна: всё 1
    lines = [{"q": "шаурма у покровки", "pid": p, "g": 3 if p % 2 else 0} for p in range(1, 41)]
    lines += [{"q": "бар без кальяна", "pid": p, "g": 1} for p in range(1, 41)]
    lines += [{"q": "аптека", "pid": p, "g": 0} for p in range(1, 41)]
    lines += [{"q": "кофейня", "pid": 2, "g": 2}]    # дрейф: в gold было 3
    stress_cache.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines), encoding="utf-8")
    grades = rep.Grades(str(gold_cache), str(gold_q), str(stress_cache))
    return {"queries": queries, "runs": runs, "grades": grades, "places": places, "geo": geo,
            "paths": (gold_cache, gold_q, stress_cache)}


def test_grades_gold_wins_and_drift(world):
    g = world["grades"]
    assert g.get("кофейня", 2) == 3                       # gold важнее повторной оценки
    assert g.drift() == {"pairs": 1, "exact": 0.0, "binary": 1.0}


def test_per_query_metrics_and_checks(world):
    rows = {r["qid"]: r for r in rep.per_query(world["queries"], world["runs"], world["grades"], world["places"])}
    assert rows["s000"]["off"]["prec10"] == 1.0                # контроль: все чётные — релевантны
    tw = rows["s001"]
    assert tw["off"]["prec10"] == 0.5 and tw["checks"]["overlap_base"]["value"] == 0.0
    g = rows["s002"]["geo"]
    assert g["off"]["near10"] == 0.0 and g["off"]["joint10"] == 0.0     # без разбора — всё далеко
    assert g["post"]["near10"] == 1.0 and g["post"]["joint10"] == 0.5   # фильтр: рядом, но через одно
    assert g["on"]["near10"] == 1.0 and g["on"]["joint10"] == 1.0       # разбор: рядом и шаурма
    assert rows["s002"]["checks"]["geo_parse"]["fail"] is False
    neg = rows["s003"]
    assert neg["checks"]["absent"]["value"] == 0.5 and neg["checks"]["absent"]["fail"] is True
    ood = rows["s004"]
    assert ood["off"]["prec10"] == 0.0 and ood["n_relevant_known"] == 0  # не выпал из средних


def test_cluster_table_tiers_and_ranking(world):
    rows = rep.per_query(world["queries"], world["runs"], world["grades"], world["places"])
    cl = rep.cluster_table(rows)
    assert cl["english"]["delta"]["kind"].startswith("парная") and cl["english"]["delta"]["mean"] == -0.5
    assert cl["negation"]["tier"] == "тяжёлый"            # проверка «без кальяна» провалена
    assert cl["geo"]["tier"] == "тяжёлый" and cl["geo"]["geo"]["delta_joint_on_off"]["mean"] == 1.0
    assert cl["out_of_corpus"]["tier"] == "нет в корпусе"
    rank = rep.ranking(cl)
    assert rank[-1] == "control" and rank.index("out_of_corpus") > rank.index("negation")
    md = rep.render_md(rows, cl, rank, world["grades"].drift(), world["places"], world["grades"],
                       {"generated": "test", "judge": "synthetic"})
    assert "## 2. Гео" in md and "| geo |" in md


def test_build_tasks_only_missing_pairs(world):
    gold_cache, gold_q, stress_cache = world["paths"]
    known, gold_pairs, qid2text = tasks_mod.known_grades(str(gold_cache), str(gold_q), str(stress_cache))
    # стресс-кэш «знает» шаурму, бар и аптеку целиком → новых пар нет; английский судится текстом gold
    tasks, qout, stats = tasks_mod.build_tasks(world["queries"], world["runs"], world["geo"], known,
                                               gold_pairs, qid2text, depth=10, drift=5, seed=1)
    assert stats["pairs_new"] == 0 and stats["pairs_drift"] == 5
    assert all(t["qid"] == "g001" and t["query"] == "кофейня" and t.get("drift") for t in tasks)
    assert qout == [{"qid": "g001", "query": "кофейня"}]
    # пустой стресс-кэш → судим топ-10 выдачи ∪ ретривера (+ пост-фильтр у гео), gold-пары — нет
    known2, gp2, q2t = tasks_mod.known_grades(str(gold_cache), str(gold_q), str(Path(gold_q).with_name("none.jsonl")))
    tasks, qout, stats = tasks_mod.build_tasks(world["queries"], world["runs"], world["geo"], known2,
                                               gp2, q2t, depth=10, drift=0)
    by_q = {}
    for t in tasks:
        by_q.setdefault(t["query"], set()).add(t["pid"])
    assert "кофейня" not in by_q                          # близнец и контроль покрыты gold-кэшем
    assert by_q["шаурма у покровки"] == set(range(21, 31)) | set(range(1, 21, 2)) | set(range(1, 11))
    assert {r["qid"] for r in qout} == {"s002", "s003", "s004"}
