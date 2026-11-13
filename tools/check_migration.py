# -*- coding: utf-8 -*-
"""Проверка «при переезде ничего не потеряно»: каждый файл исходного проекта учтён в этом репо.

Файл исходного проекта считается сохранённым, если:
  1) файл с тем же md5 есть в рабочей копии этого репо (в git, под DVC или как игнорируемая копия, например .env);
  2) или его исходная версия есть в истории git этого репо (код, перенесённый и поправленный при переезде);
  3) или это zip, всё содержимое которого (по md5 файлов) есть в рабочей копии;
  4) или он в списке исключений с причиной (окружение, кэши, служебные файлы).
Иначе — НЕ УЧТЁН, выход с ошибкой. Итог по файлам — CSV (по умолчанию research/reports/migration_inventory.csv).

Запуск:
    python tools/check_migration.py --source ~/Documents/vk-job
"""
import argparse
import csv
import fnmatch
import hashlib
import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

# каталоги/файлы исходного проекта, которые сознательно не переносились (причина — в отчёт)
EXCLUDE_DIRS = {
    ".git": "история git — склонирована целиком",
    "venv": "окружение; восстанавливается из requirements/ (lock — requirements/locks/)",
    "venv_st": "окружение",
    "__pycache__": "кэш байткода",
    ".pytest_cache": "кэш pytest",
    ".ipynb_checkpoints": "автосохранения Jupyter",
    ".claude": "локальные worktree сессий Claude (чистые; их коммиты есть в истории)",
    "node_modules": "зависимости npm",
}
EXCLUDE_NAMES = {".DS_Store": "служебный файл macOS"}
EXCLUDE_FILES = {
    "vectorized_output/_ckpt_pos.txt": "служебный чекпоинт ноутбука векторизации (позиция обхода); индекс достроен",
}
SKIP_IN_REPO = {".git", "__pycache__", ".pytest_cache", "cache", "tmp"}   # .dvc/cache, .dvc/tmp
EXCLUDED_BASENAMES = {Path(k).name for k in EXCLUDE_FILES}


def md5(path, buf=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(buf), b""):
            h.update(b)
    return h.hexdigest()


def git_blob_sha(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def walk(root, skip_dirs):
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if any(part in skip_dirs for part in rel.parts[:-1]) or (p.is_dir() and p.name in skip_dirs):
            continue
        if p.is_file() and not p.is_symlink():
            yield rel


def repo_md5_index():
    idx = {}
    for rel in walk(REPO, SKIP_IN_REPO):
        idx.setdefault(md5(REPO / rel), []).append(str(rel))
    return idx


def blobs_in_history(shas):
    if not shas:
        return set()
    r = subprocess.run(["git", "-C", str(REPO), "cat-file", "--batch-check"], input="\n".join(shas) + "\n",
                       capture_output=True, text=True, check=True)
    return {ln.split()[0] for ln in r.stdout.splitlines() if ln and not ln.endswith("missing")}


def zip_members_present(path, idx):
    try:
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.is_dir() or Path(info.filename).name in EXCLUDED_BASENAMES:   # исключён и вне архива
                    continue
                h = hashlib.md5()
                with z.open(info) as f:
                    for b in iter(lambda: f.read(1 << 20), b""):
                        h.update(b)
                if h.hexdigest() not in idx:
                    return False, info.filename
        return True, None
    except zipfile.BadZipFile:
        return False, "не zip"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, help="исходный проект (только читается)")
    ap.add_argument("--out", default=str(REPO / "research/reports/migration_inventory.csv"))
    args = ap.parse_args()
    src = Path(args.source).expanduser().resolve()

    print("индекс md5 рабочей копии репо…", flush=True)
    idx = repo_md5_index()
    rows, excluded_dirs = [], {}
    files = []
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        hit = next((part for part in rel.parts if part in EXCLUDE_DIRS), None)
        if hit:
            if p.is_file():
                excluded_dirs.setdefault(hit, [0, 0])
                excluded_dirs[hit][0] += 1
                excluded_dirs[hit][1] += p.stat().st_size if not p.is_symlink() else 0
            continue
        if p.is_file() and not p.is_symlink():
            files.append(rel)
    blob_of = {str(rel): git_blob_sha(src / rel) for rel in files}
    in_hist = blobs_in_history(sorted(set(blob_of.values())))

    missing = 0
    for rel in files:
        r, path = str(rel), src / rel
        row = {"source_path": r, "bytes": path.stat().st_size, "md5": "", "status": "", "where": ""}
        if rel.name in EXCLUDE_NAMES:
            row.update(status="исключён", where=EXCLUDE_NAMES[rel.name]); rows.append(row); continue
        h = md5(path)
        row["md5"] = h
        if h in idx:
            row.update(status="есть (md5)", where="; ".join(idx[h][:3]))
        elif blob_of[r] in in_hist:
            row.update(status="в истории git", where="код перенесён/поправлен; исходная версия — в истории")
        elif r.endswith(".zip") and zip_members_present(path, idx)[0]:
            row.update(status="содержимое zip есть (md5)", where="все файлы архива лежат в репо (кроме исключённых служебных)")
        elif any(fnmatch.fnmatch(r, pat) for pat in EXCLUDE_FILES):
            row.update(status="исключён", where=next(v for k, v in EXCLUDE_FILES.items() if fnmatch.fnmatch(r, k)))
        else:
            row.update(status="НЕ УЧТЁН"); missing += 1
        rows.append(row)
    for d, (n, size) in sorted(excluded_dirs.items()):
        rows.append({"source_path": f"{d}/ (каталоги)", "bytes": size, "md5": "", "status": "исключён",
                     "where": f"{EXCLUDE_DIRS[d]}; файлов: {n}"})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader(); w.writerows(rows)
    by = {}
    for r in rows:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print("итог:", ", ".join(f"{k}: {v}" for k, v in sorted(by.items())))
    for r in rows:
        if r["status"] == "НЕ УЧТЁН":
            print("  НЕ УЧТЁН:", r["source_path"], r["bytes"])
    print(f"опись → {out}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
