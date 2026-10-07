# -*- coding: utf-8 -*-
"""JS-двойник метрик (frontend-html/ranking_metrics.js) совпадает с Python-модулем на тест-векторах."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

CHECK = Path(__file__).parent / "check_ranking_metrics.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node не установлен — JS-двойник не проверен")
def test_js_twin_matches_python_vectors():
    r = subprocess.run(["node", str(CHECK)], capture_output=True, text=True, timeout=60)
    lines = r.stdout.strip().splitlines()
    report = json.loads(lines[-1]) if lines else {}
    assert r.returncode == 0 and report.get("mismatches") == 0, r.stdout + r.stderr
    assert report["cases"] > 50
