# -*- coding: utf-8 -*-
"""Пути репозитория. Всё, что лежит в репо, считается от его корня, а не от папки запуска:
сервис, конвейеры и тесты одинаково работают из корня, из /tmp и из ячейки Colab.

REPO_ROOT — корень репозитория (здесь лежат configs/, data/, artifacts/). Переопределяется
переменной окружения PLACE_SEARCH_ROOT — на случай, если пакет стоит не из самого репо.
repo_path(p) — путь от корня; абсолютный путь возвращается как есть. Им резолвятся пути по
умолчанию и пути из конфигов; путь, который человек передал в CLI, остаётся относительным к CWD."""
import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("PLACE_SEARCH_ROOT") or Path(__file__).resolve().parents[3])
CONFIGS_DIR = REPO_ROOT / "configs"
DATA_DIR = REPO_ROOT / "data"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"


def repo_path(p) -> Path:
    """Путь от корня репо (абсолютный — как есть)."""
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def resolve(p) -> Path:
    """Путь, как его дали (от CWD), если такой файл есть; иначе — от корня репо.
    Умолчания вида "configs/pipeline.yaml" работают из любой папки, а явный путь от CWD
    значит то же, что и раньше."""
    p = Path(p)
    return p if p.is_absolute() or p.exists() else REPO_ROOT / p
