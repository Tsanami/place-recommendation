# -*- coding: utf-8 -*-
"""Гигиена репозитория (tools/check_repo.py): данные — под DVC, в git только их .dvc-метаданные; нет больших
файлов, чувствительных путей (ключ слепой разметки, ручные метки, сырые отзывы, .env) и секретов."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import check_repo  # noqa: E402


def test_repo_hygiene():
    res = check_repo.run_all()
    assert not any(res.values()), {k: v[:10] for k, v in res.items() if v}
