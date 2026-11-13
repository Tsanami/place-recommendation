# -*- coding: utf-8 -*-
"""Тест-снимок поведения сервиса поиска на фейковом мире без моделей (tests/integration/fake_service.py):
cascade_data по ~35 сценариям (обычный и гео-поиск, пустой район, фильтры, сортировки, судья,
«почему подходит», ошибки, этапы лоадера), why_data, статусы, /health, /rerankers, /categories,
/search, /why.

Снимок записан ДО распила app_demo (2026-10-21): перенос кода обязан давать те же ответы.
Намеренная смена поведения → перезаписать снимок и посмотреть diff глазами:
    python tests/integration/test_service_snapshot.py"""
import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "tests" / "fixtures" / "service_snapshot.json"
for p in (ROOT / "src", ROOT, ROOT / "tests" / "integration"):   # запуск скриптом: ядро, корень, каталог теста
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

pytest.importorskip("pymorphy3")                 # разбор «что + где» по справочнику мест
pytest.importorskip("fastapi")
pytest.importorskip("httpx")                     # TestClient

import fake_service as F                         # noqa: E402


def test_service_matches_snapshot(monkeypatch, tmp_path):
    got = F.snapshot(monkeypatch, tmp_path)
    want = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert sorted(got) == sorted(want), "набор сценариев изменился — перезапиши снимок (см. докстринг)"
    for name in want:                            # по одному: в ошибке видно, какой сценарий разошёлся
        assert got[name] == want[name], f"сценарий «{name}» разошёлся со снимком"


if __name__ == "__main__":
    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as td:
        data = F.snapshot(mp, Path(td))
    SNAPSHOT.write_text(json.dumps(data, ensure_ascii=False, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"снимок перезаписан: {SNAPSHOT} — {len(data)} сценариев, {SNAPSHOT.stat().st_size // 1024} КБ")
