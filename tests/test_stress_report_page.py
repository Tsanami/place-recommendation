# -*- coding: utf-8 -*-
"""Dev-страница «Трудные сценарии»: выгрузка results/problem_clusters.json →
frontend-html/stress_report.json (scripts/export_stress_report.py) и маршруты бэкенда.

Без моделей: источник — замороженный отчёт стресс-прогона, лежащий в репо."""
import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "problem_clusters.json"
OUT = ROOT / "frontend-html" / "stress_report.json"


def load_exporter():
    spec = importlib.util.spec_from_file_location("export_stress_report",
                                                  ROOT / "scripts" / "export_stress_report.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EXP = load_exporter()


@pytest.fixture(scope="module")
def src():
    return json.loads(SRC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def report(src):
    return EXP.build(src)


def own_rows(src, cluster):
    """Запросы сценария без зеркальных «с X» (контроль внутри «Отрицания», не сам сценарий)."""
    return [q for q in src["per_query"]
            if q["cluster"] == cluster and "flip" not in (q.get("checks") or {})]


def test_every_scenario_named_in_severity_order(src, report):
    ids = [s["id"] for s in report["scenarios"]]
    assert ids == src["ranking"] and ids[-1] == "control"      # порядок тяжести, контроль последним
    assert all(s["name"] and s["what"] for s in report["scenarios"])
    assert report["run"]["n_queries"] == len(src["per_query"])


def test_numbers_match_source(src, report):
    for s in report["scenarios"]:
        c = src["clusters"][s["id"]]
        assert (s["n"], s["tier"]) == (c["n"], c["tier"]), s["id"]
        assert s["prec10"] == pytest.approx(c["prec10"], abs=5e-4)
        assert s["s1"] == pytest.approx(c["s1"], abs=5e-4)


def test_two_distinct_examples_from_own_scenario(src, report):
    for s in report["scenarios"]:
        rows = {q["query"]: q for q in own_rows(src, s["id"])}
        qs = [e["query"] for e in s["examples"]]
        assert len(qs) == 2 and len(set(qs)) == 2, s["id"]
        for e in s["examples"]:
            assert e["query"] in rows, (s["id"], e["query"])   # из своего сценария и не зеркальный
            assert e["prec10"] == pytest.approx(rows[e["query"]]["off"]["prec10"], abs=5e-4)


def test_first_example_is_worst_by_own_check(src, report):
    """Провал — худший по своей проверке сценария (её судья не видит); нет проверки или она у всех
    одинаковая — худший по prec@10."""
    for s in report["scenarios"]:
        rows = own_rows(src, s["id"])
        check = src["clusters"][s["id"]]["main_check"]
        first = next(q for q in rows if q["query"] == s["examples"][0]["query"])
        known = [v for v in (EXP._check_value(q, check) for q in rows) if v is not None] if check else []
        if known and len(set(known)) > 1:
            worse_high = EXP.CHECKS.get(check, (None, None))[1]
            assert EXP._check_value(first, check) == (max(known) if worse_high else min(known)), s["id"]
        else:
            assert first["off"]["prec10"] == min(q["off"]["prec10"] for q in rows), s["id"]


def test_unnamed_scenario_fails_loudly(src):
    """Новый сценарий в следующем прогоне без названия — ошибка, а не голый id на странице."""
    bad = copy.deepcopy(src)
    bad["clusters"]["new_cluster"] = dict(src["clusters"]["long"])
    with pytest.raises(ValueError, match="new_cluster"):
        EXP.build(bad)


def test_committed_json_is_fresh(report):
    """stress_report.json собран из текущего problem_clusters.json — иначе:
    python scripts/export_stress_report.py"""
    assert json.loads(OUT.read_text(encoding="utf-8")) == report


@pytest.fixture
def client():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")                  # нужен TestClient
    from fastapi.testclient import TestClient
    from backend import api
    return TestClient(api.app)                    # без with: lifespan (загрузка моделей) не стартует


def test_backend_serves_report_page_and_data(client, report):
    r = client.get("/report.html")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "stress_report.json" in r.text
    d = client.get("/stress_report.json")
    assert d.status_code == 200 and d.json() == report
