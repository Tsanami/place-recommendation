# -*- coding: utf-8 -*-
"""manifest.json эксперимента: автоматическое заполнение сведений о версиях кода, данных, моделей и окружения.

Версия кода — git (на кластере без .git — CODE_VERSION.json от tools/cluster_sync.sh). Незакоммиченные правки
по умолчанию запрещены (run); с --allow-dirty в provenance/ сохраняются полный diff и опись новых файлов.
Модели — только неизменяемые SHA коммитов HF из configs/models.yaml (алиас ветки сам по себе не идентификатор)."""
import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import yaml

UNKNOWN = "unknown"
SHA_LEN = 40
SPEC_FIELDS = ["experiment_id", "git_commit", "git_dirty", "dataset_version", "encoder_name", "encoder_revision",
               "reranker_name", "reranker_revision", "config_hash", "random_seed", "python_version",
               "dependencies_hash", "hardware", "command", "started_at", "completed_at"]
UNTRACKED_TEXT_MAX = 1 << 20      # содержимое новых файлов кладём в патч, если файл текстовый и ≤ 1 МБ
EXPERIMENTS_DIR = "research/experiments/"


def _other_provenance(rel):
    """Снимок правок ДРУГОГО эксперимента (его provenance/): в опись — да, в патч — нет, иначе при нескольких
    прогонах подряд на «грязном» дереве патчи вкладываются друг в друга и растут вдвое с каждым прогоном."""
    return rel.startswith(EXPERIMENTS_DIR) and "/provenance/" in rel


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _git(root, *args):
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def md5_file(path, buf=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def md5_path(path):
    """md5 файла; для папки — md5 по отсортированным (относительный путь, md5) всех файлов."""
    p = Path(path)
    if p.is_file():
        return md5_file(p)
    h = hashlib.md5()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        h.update(f"{f.relative_to(p).as_posix()}:{md5_file(f)}\n".encode())
    return h.hexdigest()


def git_state(root):
    """{commit, dirty, branch, source}. Грязное = изменённые отслеживаемые ИЛИ новые неигнорируемые файлы."""
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        cv = Path(root) / "CODE_VERSION.json"          # кластер: код привезён rsync'ом без .git
        if cv.exists():
            d = json.loads(cv.read_text(encoding="utf-8"))
            return {"commit": d.get("git_commit", UNKNOWN), "dirty": bool(d.get("git_dirty")),
                    "branch": UNKNOWN, "source": "CODE_VERSION.json", "diff_sha256": d.get("diff_sha256")}
        return {"commit": UNKNOWN, "dirty": True, "branch": UNKNOWN, "source": "none"}
    status = _git(root, "status", "--porcelain", "--untracked-files=normal") or ""
    branch = (_git(root, "rev-parse", "--abbrev-ref", "HEAD") or "").strip()
    return {"commit": head.strip(), "dirty": bool(status.strip()), "branch": branch, "source": "git"}


def save_dirty_provenance(root, outdir):
    """Полный diff отслеживаемого и опись новых файлов → outdir. Возвращает пути и sha256 для manifest."""
    outdir = Path(outdir)
    # снимок состояния — ДО записи файлов provenance (иначе они попадут в опись сами)
    diff = subprocess.run(["git", "-C", str(root), "diff", "HEAD", "--binary"], capture_output=True).stdout
    prov_rel = outdir.resolve().relative_to(Path(root).resolve()).as_posix() + "/"
    untracked = [u for u in (_git(root, "ls-files", "--others", "--exclude-standard") or "").splitlines()
                 if not u.startswith(prov_rel)]
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "git_diff.patch").write_bytes(diff)
    listing, patch = [], b""
    for rel in untracked:
        p = Path(root) / rel
        if not p.is_file():
            continue
        entry = {"path": rel, "bytes": p.stat().st_size, "md5": md5_file(p), "in_patch": False}
        listing.append(entry)
        if p.stat().st_size <= UNTRACKED_TEXT_MAX and not _other_provenance(rel):
            try:
                p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            r = subprocess.run(["git", "-C", str(root), "diff", "--no-index", "--binary", "/dev/null", rel],
                               capture_output=True)
            patch += r.stdout
            entry["in_patch"] = True
    (outdir / "untracked_files.json").write_text(json.dumps(listing, ensure_ascii=False, indent=1), encoding="utf-8")
    (outdir / "untracked.patch").write_bytes(patch)
    return {"git_diff_patch": "provenance/git_diff.patch", "git_diff_sha256": hashlib.sha256(diff).hexdigest(),
            "untracked_files": "provenance/untracked_files.json", "untracked_patch": "provenance/untracked.patch",
            "untracked_count": len(listing)}


def dependencies():
    """Установленные пакеты name==version (без импорта самих библиотек) и их sha256."""
    pkgs = sorted({f"{d.metadata['Name'].lower()}=={d.version}" for d in importlib.metadata.distributions()
                   if d.metadata["Name"]})
    return hashlib.sha256("\n".join(pkgs).encode()).hexdigest(), pkgs


def hardware():
    parts = [f"{platform.system()} {platform.machine()}", platform.processor() or ""]
    if shutil.which("nvidia-smi"):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            parts.append("GPU: " + "; ".join(x.strip() for x in r.stdout.strip().splitlines()))
    return " | ".join(p for p in parts if p)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def load_models(root):
    p = Path(root) / "configs" / "models.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8")) if p.exists() else {}


def resolve_model(models, kind, alias):
    """Алиас модели → {name, revision}; revision — неизменяемый SHA из configs/models.yaml или 'unknown'."""
    if not alias:
        return {"name": "n/a", "revision": "n/a"}
    group = models.get("encoders" if kind == "encoder" else "rerankers", {}) or {}
    m = group.get(alias)
    if not m:
        return {"name": alias, "revision": UNKNOWN, "note": "нет в configs/models.yaml"}
    out = {"name": f'{m["repo"]}' + (f'@{m["ref"]}' if m.get("ref") else ""), "revision": m.get("revision", UNKNOWN)}
    if m.get("code_revision"):
        out["code_revision"] = m["code_revision"]
    return out


def is_immutable(rev):
    return isinstance(rev, str) and len(rev) == SHA_LEN and all(c in "0123456789abcdef" for c in rev)


def inputs_info(root, paths):
    info, lines = [], []
    for rel in paths or []:
        p = Path(root) / rel
        if not p.exists():
            info.append({"path": rel, "md5": None, "exists": False})
            continue
        h = md5_path(p)
        info.append({"path": rel, "md5": h, "exists": True})
        lines.append(f"{rel}:{h}")
    ver = "sha256:" + hashlib.sha256("\n".join(sorted(lines)).encode()).hexdigest()[:16] if lines else UNKNOWN
    return info, ver


def build(root, exp_id, cfg, command, started_at, git=None, dirty_prov=None):
    git = git or git_state(root)
    models = load_models(root)
    enc = resolve_model(models, "encoder", (cfg.get("models") or {}).get("encoder"))
    rr = resolve_model(models, "reranker", (cfg.get("models") or {}).get("reranker"))
    dep_hash, _ = dependencies()
    inputs, data_ver = inputs_info(root, cfg.get("inputs"))
    return {
        "experiment_id": exp_id,
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "dataset_version": data_ver,
        "encoder_name": enc["name"], "encoder_revision": enc["revision"],
        "reranker_name": rr["name"], "reranker_revision": rr["revision"],
        "config_hash": config_hash(cfg),
        "random_seed": cfg.get("seed"),
        "python_version": sys.version.split()[0],
        "dependencies_hash": dep_hash,
        "hardware": hardware(),
        "command": command,
        "started_at": started_at,
        "completed_at": None,
        # ── сверх схемы ТЗ ──
        "code_version_source": git.get("source"),
        "git_branch": git.get("branch"),
        "git_dirty_provenance": dirty_prov,
        "encoder_code_revision": enc.get("code_revision"),
        "inputs": inputs,
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "exit_code": None,
    }
