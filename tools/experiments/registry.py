# -*- coding: utf-8 -*-
"""Реестр экспериментов: research/experiment_registry.csv — одна строка на эксперимент.

Статусы (status):  planned → running → completed | failed;  archived — прошлые (legacy) эксперименты.
Архивация (archive_status):  not_archived → local_only (результаты только тут) → pushed (dvc push прошёл)
→ restore_verified (артефакты восстановлены в чистой копии и сверены). completed — только при restore_verified."""
import csv
import re
from pathlib import Path

FIELDS = ["experiment_id", "name", "category", "research_question", "hypothesis", "baseline", "status",
          "created_at", "completed_at", "git_commit", "dataset_version", "model_revision", "config_path",
          "metrics_path", "report_path", "artifacts_path", "archive_status", "legacy_id", "notes"]
STATUSES = ("planned", "running", "completed", "failed", "archived")
ARCHIVE_STATUSES = ("not_archived", "local_only", "pushed", "restore_verified")
CATEGORIES = ("retrieval", "reranking", "evaluation", "data")
ID_RE = re.compile(r"^EXP-(\d{3,})$")
REGISTRY_REL = "research/experiment_registry.csv"
EXPERIMENTS_REL = "research/experiments"


def registry_path(root):
    return Path(root) / REGISTRY_REL


def load(root):
    p = registry_path(root)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return [dict(r) for r in csv.DictReader(f)]


def save(root, rows):
    rows = sorted(rows, key=lambda r: int(ID_RE.match(r["experiment_id"]).group(1)))
    p = registry_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n", extrasaction="raise")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


def get(rows, exp_id):
    for r in rows:
        if r["experiment_id"] == exp_id:
            return r
    raise KeyError(f"нет эксперимента {exp_id} в {REGISTRY_REL}")


def next_id(rows):
    nums = [int(ID_RE.match(r["experiment_id"]).group(1)) for r in rows if ID_RE.match(r["experiment_id"])]
    return f"EXP-{(max(nums) + 1 if nums else 1):03d}"


def update(root, exp_id, **fields):
    rows = load(root)
    row = get(rows, exp_id)
    for k, v in fields.items():
        if k not in FIELDS:
            raise KeyError(f"нет поля {k} в реестре")
        if k == "status" and v not in STATUSES:
            raise ValueError(f"статус {v!r} не из {STATUSES}")
        if k == "archive_status" and v not in ARCHIVE_STATUSES:
            raise ValueError(f"archive_status {v!r} не из {ARCHIVE_STATUSES}")
        row[k] = "" if v is None else str(v)
    save(root, rows)
    return row


def exp_dir(root, row):
    """research/experiments/<category>/<EXP-XXX>-<name>/"""
    return Path(root) / EXPERIMENTS_REL / row["category"] / f'{row["experiment_id"]}-{row["name"]}'


def slug_ok(name):
    return bool(re.fullmatch(r"[a-z0-9][a-z0-9-]*", name))
