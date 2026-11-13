# -*- coding: utf-8 -*-
"""Полная архивация эксперимента (уточнение: completed — только после dvc push и восстановления в чистой копии).
Временный git-репозиторий + DVC с ЛОКАЛЬНЫМ хранилищем во временной папке: run → finalize (папка не закоммичена →
восстановление не подтверждено) → commit → finalize → completed / restore_verified. Без dvc — разрешённый пропуск."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(shutil.which("dvc") is None,
                                reason="dvc CLI не установлен — полная архивация не проверена")


def sh(root, *args):
    r = subprocess.run(list(args), cwd=root, capture_output=True, text=True, env={**os.environ, "DVC_NO_ANALYTICS": "1"})
    assert r.returncode == 0, (args, r.stdout, r.stderr)
    return r.stdout


def cli(root, *args):
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}", "PYTHONDONTWRITEBYTECODE": "1", "DVC_NO_ANALYTICS": "1"}
    return subprocess.run([sys.executable, "-m", "tools.experiments", "--root", str(root), *args],
                          cwd=REPO, env=env, capture_output=True, text=True)


def test_full_archive_requires_push_and_clean_restore(tmp_path):
    root, store = tmp_path / "proj", tmp_path / "dvc-store"
    root.mkdir(); store.mkdir()
    (root / "configs").mkdir()
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({"encoders": {"jina-clip-v2": {
        "repo": "jinaai/jina-clip-v2", "revision": "c" * 40}}}), encoding="utf-8")
    (root / "data").mkdir()
    (root / "data" / "queries.txt").write_text("кофейня\n", encoding="utf-8")
    (root / "make.py").write_text(
        "import json, os\nd = os.environ['RUN_DIR']; os.makedirs(d, exist_ok=True)\n"
        "json.dump({'metrics': {'success@1': 0.8}}, open(d + '/out.json', 'w'))\n"
        "open(d + '/big.bin', 'wb').write(os.urandom(4096))\n", encoding="utf-8")
    sh(root, "git", "init", "-q"); sh(root, "git", "config", "user.email", "t@t"); sh(root, "git", "config", "user.name", "t")
    sh(root, "dvc", "init", "-q")
    sh(root, "dvc", "remote", "add", "-d", "local", str(store))
    sh(root, "git", "add", "-A"); sh(root, "git", "commit", "-qm", "init")

    assert cli(root, "create", "--name", "archived", "--category", "retrieval").returncode == 0
    d = root / "research" / "experiments" / "retrieval" / "EXP-001-archived"
    text = (d / "README.md").read_text(encoding="utf-8").replace("_заполнить_", "заполнено")
    (d / "README.md").write_text("\n".join("заполнено" if ln.startswith("_заполнить") else ln
                                           for ln in text.splitlines()), encoding="utf-8")
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(research_question="?", hypothesis="!", baseline="нет", command="python make.py",
               inputs=["data/queries.txt"])
    cfg["outputs"]["metrics"] = "{run_dir}/out.json:metrics"
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    sh(root, "git", "add", "-A"); sh(root, "git", "commit", "-qm", "EXP-001")
    assert cli(root, "run", "--id", "EXP-001").returncode == 0

    sh(root, "dvc", "add", "-q", "artifacts/evaluation/runs/EXP-001")       # тяжёлые выходы — под DVC
    r = cli(root, "finalize", "--id", "EXP-001")
    assert r.returncode == 2 and "не закоммичена" in r.stdout, r.stdout + r.stderr   # push прошёл, восстановления нет

    sh(root, "git", "add", "-A"); sh(root, "git", "commit", "-qm", "EXP-001 results")
    r = cli(root, "finalize", "--id", "EXP-001")
    assert r.returncode == 0 and "completed" in r.stdout, r.stdout + r.stderr
    import csv
    row = next(csv.DictReader(open(root / "research" / "experiment_registry.csv", encoding="utf-8")))
    assert row["status"] == "completed" and row["archive_status"] == "restore_verified"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert man["artifacts"][0]["dvc_target"] == "artifacts/evaluation/runs/EXP-001.dvc"
    assert any(store.rglob("*")), "в хранилище DVC ничего не уехало"
