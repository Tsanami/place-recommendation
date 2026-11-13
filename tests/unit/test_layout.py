# -*- coding: utf-8 -*-
"""Правила раскладки репозитория (docs/architecture/repository_structure.md):
ядро place_search не зависит от приложений, конвейеров и исследований; скрипты не грузят друг друга
по пути к файлу (общая логика — в импортируемых модулях); весь код разбирается без синтаксических ошибок."""
import ast
import subprocess
from pathlib import Path

import place_search

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN_IN_CORE = ("apps", "pipelines", "research", "tools", "fastapi", "starlette", "uvicorn")


def tracked_py():
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "*.py"],
                         capture_output=True, text=True, check=True).stdout.split()
    return [ROOT / f for f in out if (ROOT / f).exists()]


def imports(tree):
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            yield from (a.name for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            yield n.module


def test_all_python_files_parse():
    bad = []
    for f in tracked_py():
        try:
            ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError as e:
            bad.append(f"{f.relative_to(ROOT)}:{e.lineno}: {e.msg}")
    assert not bad, bad


def test_core_does_not_import_apps_pipelines_research():
    bad = []
    for f in (ROOT / "src" / "place_search").rglob("*.py"):
        for mod in imports(ast.parse(f.read_text(encoding="utf-8"))):
            if mod.split(".")[0] in FORBIDDEN_IN_CORE:
                bad.append(f"{f.relative_to(ROOT)}: import {mod}")
    assert not bad, bad


def test_place_search_comes_from_this_repo():
    assert Path(place_search.__file__).resolve().is_relative_to(ROOT / "src")


def test_no_script_loading_by_file_path():
    bad = []
    for f in tracked_py():
        rel = f.relative_to(ROOT).as_posix()
        if rel.startswith(("research/legacy_code/", "docs/history/")) or rel == "tests/unit/test_layout.py":   # архив
            continue
        text = f.read_text(encoding="utf-8")
        if "spec_from_file_location" in text or "SourceFileLoader" in text:
            bad.append(rel)
    assert not bad, f"общую логику — в импортируемый модуль, а не загрузку по пути: {bad}"
