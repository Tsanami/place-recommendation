# -*- coding: utf-8 -*-
"""Поэтапная выдача: поток /search/stream, «почему подходит» порциями (/why), быстрый путь реранкера.

Без моделей: каскад и кодировщик подменены — проверяем протокол потока и сборку ответов.
Живая проверка на моделях — вручную (см. docs/search_contract.md §10)."""
import json
import threading
import time

import pytest

import src.service as svc
from src.service import rerankers, resources, why

BODY = {"query": "тихая кофейня", "reranker": "v3-glm", "pool_size": 3, "top_n": 3}
RESULT = {"query": "тихая кофейня", "reranker": "v3-glm", "pool_size": 3,
          "timing_ms": {"retrieval": 1, "rerank": 2, "why": 0, "total": 3, "model_load": 0},
          "reranked": [{"pid": 1, "rank": 1}, {"pid": 2, "rank": 2}]}


@pytest.fixture
def api():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")              # нужен TestClient
    from backend import api as module
    return module


@pytest.fixture
def client(api):
    from fastapi.testclient import TestClient
    return TestClient(api.app)                # без with: lifespan (загрузка моделей) не стартует


def parse_sse(text):
    """Кадры SSE → [(event, data)]; комментарии («: ping») → ("comment", текст)."""
    out = []
    for frame in text.replace("\r", "").split("\n\n"):
        if not frame.strip():
            continue
        event, data = "message", []
        for line in frame.split("\n"):
            if line.startswith(":"):
                out.append(("comment", line[1:].strip()))
            elif line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            out.append((event, json.loads("\n".join(data))))
    return out


def events_of(text):
    return [e for e in parse_sse(text) if e[0] != "comment"]


def fake_cascade(delay=0.0, result=RESULT):
    """Подмена cascade_data: два этапа (между ними — delay) и готовый ответ."""
    def run(query, label, pool_size, top_n, on_stage=None, **kw):
        if on_stage:
            on_stage("retrieval", {})
        time.sleep(delay)
        if on_stage:
            on_stage("rerank", {"n": pool_size})
        return dict(result)
    return run


# ───────────────────────── /search/stream ─────────────────────────

def test_stream_sends_stages_then_result_equal_to_search(client, monkeypatch):
    monkeypatch.setattr(svc, "cascade_data", fake_cascade())
    r = client.post("/search/stream", json=BODY)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = events_of(r.text)
    assert events == [("stage", {"stage": "retrieval"}),
                      ("stage", {"stage": "rerank", "n": 3}),
                      ("result", client.post("/search", json=BODY).json())]


def test_events_do_not_wait_for_ping(client, api, monkeypatch):
    monkeypatch.setattr(api, "STREAM_PING_S", 10)
    monkeypatch.setattr(svc, "cascade_data", fake_cascade())
    t = time.perf_counter()
    r = client.post("/search/stream", json=BODY)
    assert time.perf_counter() - t < 1.0      # пинг — не задержка: поток кончился сразу после result
    assert ("comment", "ping") not in parse_sse(r.text)


def test_ping_only_while_cascade_is_silent(client, api, monkeypatch):
    monkeypatch.setattr(api, "STREAM_PING_S", 0.05)
    monkeypatch.setattr(svc, "cascade_data", fake_cascade(delay=0.3))
    frames = parse_sse(client.post("/search/stream", json=BODY).text)
    pings = [i for i, f in enumerate(frames) if f == ("comment", "ping")]
    stages = [i for i, f in enumerate(frames) if f[0] == "stage"]
    assert pings and stages[0] < pings[0] < stages[1]    # пинги — внутри долгого этапа
    assert frames[-1][0] == "result"


def test_cascade_exception_becomes_error_result(client, monkeypatch):
    def boom(*a, **kw):
        raise RuntimeError("MPS упал")
    monkeypatch.setattr(svc, "cascade_data", boom)
    events = events_of(client.post("/search/stream", json=BODY).text)
    assert events == [("result", {"error": "server_error: RuntimeError: MPS упал"})]


def test_nan_in_result_is_error_not_broken_stream(client, monkeypatch):
    monkeypatch.setattr(svc, "cascade_data", fake_cascade(result={"score": float("nan")}))
    events = events_of(client.post("/search/stream", json=BODY).text)
    assert events[-1][0] == "result"
    assert events[-1][1]["error"].startswith("server_error: ValueError")


# ───────────────────────── /why и why_data ─────────────────────────

def fake_attach(calls):
    def run(query, items, q_vec=None):
        calls.append([it["pid"] for it in items])
        for it in items:
            frag = f"фрагмент {it['pid']}"
            it["why"], it["why_meta"] = [frag], [{"text": frag, "source": "review", "score": 0.5}]
    return run


def test_why_data_dedups_caps_and_keeps_order(monkeypatch):
    monkeypatch.setattr(resources, "boot", lambda: None)
    calls = []
    monkeypatch.setattr(why, "attach", fake_attach(calls))
    d = svc.why_data(" тихая кофейня ", [5, 3, 5, "7"] + list(range(100, 140)))
    pids = [it["pid"] for it in d["items"]]
    assert d["query"] == "тихая кофейня"
    assert pids[:3] == [5, 3, 7] and len(pids) == why.WHY_MAX_PIDS
    assert calls == [pids]                    # кодируем один раз, уже без дублей и в пределах капа
    assert d["items"][0]["why"] == ["фрагмент 5"]
    assert d["timing_ms"]["why"] >= 0


def test_why_data_encoder_failure_gives_empty_why(monkeypatch):
    monkeypatch.setattr(resources, "boot", lambda: None)

    def boom(query, items, q_vec=None):
        raise RuntimeError("MPS backend out of memory")
    monkeypatch.setattr(why, "attach", boom)
    d = svc.why_data("кофейня", [1, 2])
    assert d["items"] == [{"pid": 1, "why": [], "why_meta": []},
                          {"pid": 2, "why": [], "why_meta": []}]


def test_why_data_empty_query(monkeypatch):
    monkeypatch.setattr(resources, "boot", lambda: None)
    assert svc.why_data("  ", [1]) == {"error": "empty_query"}


def test_why_endpoint(client, monkeypatch):
    monkeypatch.setattr(resources, "boot", lambda: None)
    monkeypatch.setattr(why, "attach", fake_attach([]))
    d = client.post("/why", json={"query": "кофейня", "pids": [3, 1]}).json()
    assert [(it["pid"], it["why"]) for it in d["items"]] == [(3, ["фрагмент 3"]), (1, ["фрагмент 1"])]


# ───────────────────────── get_reranker ─────────────────────────

def test_loaded_reranker_does_not_wait_for_lock(monkeypatch):
    """Фон-догрев держит _RR_LOCK, пока грузит ДРУГУЮ арку, — загруженная отдаётся без ожидания."""
    monkeypatch.setitem(rerankers._CACHE, "org/model@rev", ("tok", "model", "scorer"))
    got = []
    t = threading.Thread(target=lambda: got.append(rerankers.get_reranker("org/model@rev")), daemon=True)
    with rerankers._LOCK:
        t.start()
        t.join(timeout=1)
    assert got == [("tok", "model", "scorer")]
