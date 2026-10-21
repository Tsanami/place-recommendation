# -*- coding: utf-8 -*-
"""Однократная загрузка сервиса (src/service/resources.py) — без моделей: загрузчик контекста и карт
подменён, проверяем порядок и идемпотентность (тест-снимок boot не видит — там он заглушен)."""
from types import SimpleNamespace

import src.artifacts
from src.service import resources


def test_boot_loads_context_once_and_maps_on_every_call(monkeypatch):
    calls, ctx = [], SimpleNamespace(device="cpu", meta_by_pid=[1, 2, 3])
    monkeypatch.setattr(src.artifacts, "load_context", lambda cfg: calls.append(("ctx", cfg)) or ctx)
    monkeypatch.setattr(resources, "CTX", None)
    for name in ("_load_photos", "_load_geo", "_load_gaz"):
        monkeypatch.setattr(resources, name, lambda n=name: calls.append(n))
    resources.boot()
    resources.boot()                                  # модели не грузятся второй раз, карты — догружаются
    assert resources.CTX is ctx
    assert calls == [("ctx", resources.CONFIG), "_load_photos", "_load_geo", "_load_gaz",
                     "_load_photos", "_load_geo", "_load_gaz"]


def test_photos_and_coords_without_maps(monkeypatch):
    monkeypatch.setattr(resources, "_PHOTOS", None)
    monkeypatch.setattr(resources, "_GEO", None)
    assert resources.photos(7) == [] and resources.coords(7) is None
    monkeypatch.setattr(resources, "_PHOTOS", {7: ["u1", "u2"]})
    monkeypatch.setattr(resources, "_GEO", {7: (55.7, 37.6)})
    assert resources.photos("7") == ["u1", "u2"] and resources.coords("7") == (55.7, 37.6)
