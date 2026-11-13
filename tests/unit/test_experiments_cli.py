# -*- coding: utf-8 -*-
"""CLI учёта экспериментов (tools/experiments) на временном git-репозитории: create → run (отказ на «грязном»,
--allow-dirty с полным diff) → validate → finalize без хранилища DVC (явно «не завершено») → compare."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
SHA_ENC, SHA_RR = "a" * 40, "b" * 40


def cli(root, *args, check=True):
    env = {**os.environ, "PYTHONPATH": f"{REPO}:{REPO / 'src'}", "PYTHONDONTWRITEBYTECODE": "1"}
    r = subprocess.run([sys.executable, "-m", "tools.experiments", "--root", str(root), *args],
                       cwd=REPO, env=env, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise AssertionError(f"exit {r.returncode}\n{r.stdout}\n{r.stderr}")
    return r


def git(root, *args):
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "models.yaml").write_text(yaml.safe_dump({
        "encoders": {"jina-clip-v2": {"repo": "jinaai/jina-clip-v2", "revision": SHA_ENC}},
        "rerankers": {"v3-glm": {"repo": "org/rr", "ref": "v3-glm", "revision": SHA_RR}}}), encoding="utf-8")
    (root / "data").mkdir()
    (root / "data" / "queries.txt").write_text("кофейня\nпарк\n", encoding="utf-8")
    # «конвейер»: пишет метрики и оценки по запросам в папку прогона
    (root / "make_metrics.py").write_text(
        "import json, os, sys\n"
        "d = os.environ['RUN_DIR']; os.makedirs(d, exist_ok=True)\n"
        "s = float(sys.argv[1])\n"
        "pq = {f'q{i}': {'success@1': int(i < 10 * s)} for i in range(10)}\n"
        "json.dump({'metrics': {'success@1': s, 'map@10': s / 2}, 'per_query': pq}, open(d + '/out.json', 'w'))\n",
        encoding="utf-8")
    git(root, "init", "-q")
    git(root, "config", "user.email", "t@t"); git(root, "config", "user.name", "t")
    git(root, "add", "-A"); git(root, "commit", "-qm", "init")
    return root


def fill(root, exp_id, score):
    """Заполнить README (все 13 разделов) и config.yaml созданного эксперимента."""
    d = next((root / "research" / "experiments" / "retrieval").glob(f"{exp_id}-*"))
    text = (d / "README.md").read_text(encoding="utf-8")
    text = "\n".join("заполнено" if ln.startswith("_заполнить") else ln for ln in text.splitlines())
    (d / "README.md").write_text(text.replace("_заполнить_", "заполнено"), encoding="utf-8")
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
    cfg.update(research_question="Помогает ли X?", hypothesis="X поднимет success@1", baseline="EXP-001",
               command=f"python make_metrics.py {score}", inputs=["data/queries.txt"],
               models={"encoder": "jina-clip-v2", "reranker": "v3-glm"})
    cfg["outputs"] = {"metrics": "{run_dir}/out.json:metrics", "variants": {}, "per_query": None, "artifacts": []}
    (d / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return d


def registry_row(root, exp_id):
    import csv
    with open(root / "research" / "experiment_registry.csv", encoding="utf-8") as f:
        return next(r for r in csv.DictReader(f) if r["experiment_id"] == exp_id)


def test_create_makes_folder_and_registry_row(repo):
    r = cli(repo, "create", "--name", "hybrid-rrf", "--category", "retrieval")
    assert "EXP-001 создан" in r.stdout
    d = repo / "research" / "experiments" / "retrieval" / "EXP-001-hybrid-rrf"
    assert {p.name for p in d.iterdir()} == {"README.md", "config.yaml"}
    row = registry_row(repo, "EXP-001")
    assert row["status"] == "planned" and row["archive_status"] == "not_archived"
    # шаблон не заполнен → validate показывает, чего не хватает
    v = cli(repo, "validate", "--id", "EXP-001", check=False)
    assert v.returncode == 1 and "не заполнен" in v.stdout and "нет файла manifest.json" in v.stdout


def test_run_refuses_dirty_tree_and_records_manifest(repo):
    cli(repo, "create", "--name", "hybrid-rrf", "--category", "retrieval")
    fill(repo, "EXP-001", 0.9)
    r = cli(repo, "run", "--id", "EXP-001", check=False)            # папка эксперимента не закоммичена
    assert r.returncode == 1 and "--allow-dirty" in r.stderr
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "EXP-001")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cli(repo, "run", "--id", "EXP-001")
    d = repo / "research" / "experiments" / "retrieval" / "EXP-001-hybrid-rrf"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert man["git_commit"] == head and man["git_dirty"] is False and man["exit_code"] == 0
    assert man["encoder_revision"] == SHA_ENC and man["reranker_revision"] == SHA_RR
    assert man["dataset_version"].startswith("sha256:") and man["inputs"][0]["path"] == "data/queries.txt"
    for k in ("config_hash", "python_version", "dependencies_hash", "hardware", "started_at", "completed_at"):
        assert man[k], k
    assert registry_row(repo, "EXP-001")["status"] == "running"
    assert (d / "run.log").exists()


def test_allow_dirty_saves_full_diff_and_new_files(repo):
    cli(repo, "create", "--name", "dirty-run", "--category", "retrieval")
    fill(repo, "EXP-001", 0.5)
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "EXP-001")
    (repo / "make_metrics.py").write_text((repo / "make_metrics.py").read_text() + "# правка\n", encoding="utf-8")
    (repo / "new_helper.py").write_text("X = 1\n", encoding="utf-8")
    cli(repo, "run", "--id", "EXP-001", "--allow-dirty")
    d = repo / "research" / "experiments" / "retrieval" / "EXP-001-dirty-run"
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert man["git_dirty"] is True
    assert "# правка" in (d / "provenance" / "git_diff.patch").read_text(encoding="utf-8")
    listed = {x["path"] for x in json.loads((d / "provenance" / "untracked_files.json").read_text(encoding="utf-8"))}
    assert "new_helper.py" in listed
    assert "X = 1" in (d / "provenance" / "untracked.patch").read_text(encoding="utf-8")



def test_allow_dirty_does_not_nest_other_experiments_provenance(repo):
    """Два прогона подряд на «грязном» дереве: снимок второго перечисляет provenance первого (путь, md5),
    но не вкладывает его содержимое — иначе патчи растут вдвое с каждым прогоном."""
    for name in ("first", "second"):
        cli(repo, "create", "--name", name, "--category", "retrieval")
    fill(repo, "EXP-001", 0.5)
    fill(repo, "EXP-002", 0.6)
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "two")
    (repo / "new_helper.py").write_text("X = 1\n", encoding="utf-8")
    cli(repo, "run", "--id", "EXP-001", "--allow-dirty")
    cli(repo, "run", "--id", "EXP-002", "--allow-dirty")
    d2 = repo / "research" / "experiments" / "retrieval" / "EXP-002-second"
    listing = {x["path"]: x for x in json.loads((d2 / "provenance" / "untracked_files.json").read_text(encoding="utf-8"))}
    nested = [p for p in listing if p.startswith("research/experiments/retrieval/EXP-001-first/provenance/")]
    assert nested and not any(listing[p]["in_patch"] for p in nested)
    assert listing["new_helper.py"]["in_patch"]
    assert (d2 / "provenance" / "untracked.patch").read_text(encoding="utf-8").count("X = 1") == 1

def test_finalize_without_dvc_remote_says_not_complete(repo):
    cli(repo, "create", "--name", "hybrid-rrf", "--category", "retrieval")
    fill(repo, "EXP-001", 0.9)
    git(repo, "add", "-A"); git(repo, "commit", "-qm", "EXP-001")
    cli(repo, "run", "--id", "EXP-001")
    r = cli(repo, "finalize", "--id", "EXP-001", check=False)
    assert r.returncode == 2 and "УДАЛЁННОЕ ВЕРСИОНИРОВАНИЕ НЕ ЗАВЕРШЕНО" in r.stdout
    row = registry_row(repo, "EXP-001")
    assert row["status"] == "running" and row["archive_status"] == "local_only"
    d = repo / "research" / "experiments" / "retrieval" / "EXP-001-hybrid-rrf"
    assert json.loads((d / "metrics.json").read_text(encoding="utf-8"))["metrics"]["success@1"] == 0.9
    assert cli(repo, "validate", "--id", "EXP-001").returncode == 0    # полон, хоть и не заархивирован


def test_compare_against_baseline_with_paired_test(repo):
    for i, (name, s) in enumerate((("base", 0.5), ("better", 0.9)), start=1):
        cli(repo, "create", "--name", name, "--category", "retrieval")
        d = fill(repo, f"EXP-00{i}", s)
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))
        cfg["outputs"]["per_query"] = None
        (d / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        git(repo, "add", "-A"); git(repo, "commit", "-qm", name)
        cli(repo, "run", "--id", f"EXP-00{i}")
        out = json.loads((repo / f"artifacts/evaluation/runs/EXP-00{i}/out.json").read_text())
        (d / "results").mkdir()
        (d / "results" / "per_query.json").write_text(json.dumps(out["per_query"]), encoding="utf-8")
        (d / "metrics.json").write_text(json.dumps({"metrics": out["metrics"], "per_query": "results/per_query.json"}),
                                        encoding="utf-8")
    r = cli(repo, "compare", "EXP-002", "--baseline", "EXP-001", "--metrics", "success@1,map@10")
    assert "| EXP-001 (бейзлайн) | 0.5000 | 0.2500 |" in r.stdout
    assert "0.9000 (+0.4000)" in r.stdout
    assert "Мак-Немар" in r.stdout and "лучше у сравниваемого 4" in r.stdout


def test_mcnemar_exact_matches_known_value():
    sys.path.insert(0, str(REPO))
    from tools.experiments.compare import mcnemar_exact
    p, n10, n01 = mcnemar_exact([0, 0, 0, 0, 1], [1, 1, 1, 1, 1])     # 4:0 → p = 2 * 0.5^4 = 0.125
    assert (n10, n01) == (0, 4) and abs(p - 0.125) < 1e-12
