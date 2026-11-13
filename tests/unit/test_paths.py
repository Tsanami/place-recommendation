# -*- coding: utf-8 -*-
"""Пути от корня репо, а не от папки запуска: сервис, ядро и конвейеры одинаково работают из корня,
из /tmp и из ячейки Colab (place_search.core.paths)."""
from pathlib import Path

from place_search.core import paths
from place_search.documents import place_cards
from place_search.service import judge_view, resources

ROOT = Path(__file__).resolve().parents[2]


def test_repo_root_is_this_repo():
    assert paths.REPO_ROOT == ROOT
    assert (paths.REPO_ROOT / "src" / "place_search" / "core" / "paths.py").exists()


def test_repo_path_and_resolve_from_foreign_cwd(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert paths.repo_path("configs/pipeline.yaml") == ROOT / "configs" / "pipeline.yaml"
    assert paths.repo_path("/abs/x") == Path("/abs/x")
    # умолчание находится от корня, хотя в CWD его нет
    assert paths.resolve("configs/pipeline.yaml") == ROOT / "configs" / "pipeline.yaml"
    # явный путь от CWD значит то же, что и раньше
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "pipeline.yaml").write_text("x: 1\n", encoding="utf-8")
    assert paths.resolve("configs/pipeline.yaml") == Path("configs/pipeline.yaml")


def test_service_defaults_are_absolute():
    for p in [resources.CONFIG, resources.GAZETTEER, resources.PHOTOS_CSV, resources.GEO_CSV,
              judge_view.GOLD_QUERIES, *judge_view.JUDGE_CACHES, place_cards.DEFAULT_EXTRA_MAP]:
        assert Path(p).is_absolute() and str(p).startswith(str(ROOT)), p


def test_config_paths_resolved_from_repo_root(monkeypatch, tmp_path):
    from place_search import artifacts
    monkeypatch.chdir(tmp_path)
    cfg = artifacts._load_config("configs/pipeline.yaml")
    for k in artifacts.CONFIG_PATH_KEYS:
        if k in cfg:
            assert Path(cfg[k]).is_absolute() and cfg[k].startswith(str(ROOT)), (k, cfg[k])
