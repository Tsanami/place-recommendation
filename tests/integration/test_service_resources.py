# -*- coding: utf-8 -*-
"""Однократная загрузка сервиса (src/place_search/service/resources.py) и горячая перезагрузка кода (svc.reload) —
без моделей: загрузчик контекста и карт подменён, проверяем порядок и идемпотентность (тест-снимок boot
не видит — там он заглушен)."""
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import place_search.artifacts
from place_search.service import resources

ROOT = Path(__file__).resolve().parents[2]


def test_boot_loads_context_once_and_maps_on_every_call(monkeypatch):
    calls, ctx = [], SimpleNamespace(device="cpu", meta_by_pid=[1, 2, 3])
    monkeypatch.setattr(place_search.artifacts, "load_context", lambda cfg: calls.append(("ctx", cfg)) or ctx)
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


# Перезагрузка модулей задела бы ссылки других тестов этого процесса — гоняем её в отдельном,
# как в ячейке Colab: модели (контекст, арки) на месте, код и кэши — свежие, карты — с диска.
RELOAD_CHECK = r'''
import sys
from types import SimpleNamespace
sys.path[:0] = ["src", "."]
import place_search.service as svc
ctx = SimpleNamespace(device="cpu", meta_by_pid=[1], cfg={})
svc.resources.CTX = ctx
svc.rerankers._CACHE["org/model@rev"] = ("tok", "model", "scorer")
svc.why._WHY_EMB["текст до перезагрузки"] = 1
old_cascade, old_why = svc.cascade_data, svc.why.attach
pkg = svc.reload(cards=False)
assert pkg is svc, "reload вернул не тот пакет"
assert svc.resources.CTX is ctx, "контекст (модели) потерян"
assert svc.rerankers._CACHE == {"org/model@rev": ("tok", "model", "scorer")}, "загруженные арки потеряны"
assert svc.cascade_data is not old_cascade and svc.why.attach is not old_why, "код не перезагружен"
assert svc.why._WHY_EMB == {}, "кэш эмбеддингов пережил перезагрузку"
assert svc.resources._PHOTOS is not None and svc.resources._GEO is not None, "карты не дочитаны"
assert svc.resources._GAZ_STATUS != "not_loaded", "справочник мест не дочитан"
print("ok")
'''


def test_reload_keeps_models_and_refreshes_code():
    r = subprocess.run([sys.executable, "-c", RELOAD_CHECK], cwd=ROOT, capture_output=True, text=True,
                       timeout=180)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), r.stderr[-3000:]
