# -*- coding: utf-8 -*-
"""Гигиена репозитория: что лежит в git и что версионирует DVC.

Проверки (каждая — список нарушений; пустой список = ок):
  tracked_data      — в git под data/ и artifacts/ только .dvc и .gitignore (сами данные — под DVC);
  unversioned_data  — каждый файл под data/ и artifacts/ либо под DVC, либо явно игнорируется git;
  big_files         — нет отслеживаемых файлов больше BIG_MB;
  dvc_ignored       — ни один .dvc-файл не попал под .gitignore (иначе версия данных не уедет в git);
  sensitive_tracked — чувствительные файлы (ключ слепой разметки, ручные метки, сырые отзывы, .env) не в git;
  secrets           — в отслеживаемом тексте нет токенов и ключей (HF, Groq, OpenAI, AWS, приватные ключи).

Запуск:  python tools/check_repo.py        (выход 1 при нарушениях; им же пользуется tests/unit/test_check_repo.py)
"""
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA_DIRS = ("data/", "artifacts/")
BIG_MB = 5
SENSITIVE = ["*calib_200_key*", "*human_labels*", "data/raw/*", "*extra_photos_reviews*", ".env", "*.pem", "*.key"]
SECRET_PATTERNS = {
    "HF-токен": r"\bhf_[A-Za-z0-9]{30,}\b",
    "Groq-ключ": r"\bgsk_[A-Za-z0-9]{30,}\b",
    "OpenAI-подобный ключ": r"\bsk-[A-Za-z0-9_-]{20,}\b",
    "AWS-ключ": r"\bAKIA[0-9A-Z]{16}\b",
    "приватный ключ": r"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
}


def git(*args, inp=None):
    return subprocess.run(["git", "-C", str(REPO), *args], input=inp, capture_output=True, text=True).stdout


def tracked():
    """Отслеживаемые и застейдженные файлы (без удалённых из индекса)."""
    return [f for f in git("ls-files", "--cached").splitlines() if (REPO / f).exists()]


def dvc_files():
    """Файлы *.dvc рабочей копии (без служебной папки .dvc/ и .git/)."""
    return [f for f in REPO.rglob("*.dvc") if f.is_file()
            and not {".dvc", ".git"} & set(f.relative_to(REPO).parts[:-1])]


def dvc_tracked_paths():
    """Пути под DVC: из *.dvc (outs) и dvc.lock/dvc.yaml (outs стадий). Без установленного dvc — по тексту."""
    paths = []
    for f in dvc_files():
        for m in re.finditer(r"^\s*-?\s*path:\s*(.+?)\s*$", f.read_text(encoding="utf-8"), flags=re.M):
            paths.append((f.parent / m.group(1)).relative_to(REPO).as_posix())
    lock = REPO / "dvc.lock"
    if lock.exists():
        for m in re.finditer(r"^\s*-\s*path:\s*(.+?)\s*$", lock.read_text(encoding="utf-8"), flags=re.M):
            paths.append(m.group(1))
    return paths


def check_tracked_data(files):
    return [f for f in files if f.startswith(DATA_DIRS) and not f.endswith((".dvc", ".gitignore"))]


def check_unversioned_data(files):
    dvc = dvc_tracked_paths()
    tracked_set = set(files)
    cand = []
    for d in DATA_DIRS:
        root = REPO / d
        if root.exists():
            cand += [p.relative_to(REPO).as_posix() for p in root.rglob("*") if p.is_file()]
    cand = [c for c in cand if c not in tracked_set and not any(c == p or c.startswith(p.rstrip("/") + "/") for p in dvc)]
    if not cand:
        return []
    ignored = set(git("check-ignore", "--stdin", inp="\n".join(cand)).splitlines())
    return [c for c in cand if c not in ignored]


def check_big_files(files):
    return [f"{f} ({(REPO / f).stat().st_size / 2**20:.1f} МБ)" for f in files
            if (REPO / f).stat().st_size > BIG_MB * 2**20]


def check_dvc_ignored():
    dvcs = [p.relative_to(REPO).as_posix() for p in dvc_files()]
    if not dvcs:
        return []
    return git("check-ignore", "--stdin", inp="\n".join(dvcs)).splitlines()


def check_sensitive_tracked(files):
    return [f for f in files if any(fnmatch.fnmatch(f, pat) or fnmatch.fnmatch(Path(f).name, pat) for pat in SENSITIVE)
            and not f.endswith((".dvc", ".gitignore"))]


def check_secrets(files):
    bad = []
    for f in files:
        p = REPO / f
        if p.stat().st_size > BIG_MB * 2**20:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for name, pat in SECRET_PATTERNS.items():
            if re.search(pat, text):
                bad.append(f"{f}: {name}")
    return bad


def run_all():
    files = tracked()
    return {
        "tracked_data": check_tracked_data(files),
        "unversioned_data": check_unversioned_data(files),
        "big_files": check_big_files(files),
        "dvc_ignored": check_dvc_ignored(),
        "sensitive_tracked": check_sensitive_tracked(files),
        "secrets": check_secrets(files),
    }


def main():
    res = run_all()
    for name, bad in res.items():
        print(f"{'ok  ' if not bad else 'FAIL'} {name}: {len(bad)}")
        for b in bad[:15]:
            print("     ", b)
        if len(bad) > 15:
            print(f"      … и ещё {len(bad) - 15}")
    sys.exit(1 if any(res.values()) else 0)


if __name__ == "__main__":
    main()
