# -*- coding: utf-8 -*-
"""Архивация эксперимента: dvc push артефактов и проверка восстановления в ЧИСТОЙ копии.

Эксперимент считается восстановимым, если в отдельном клоне репозитория (только git + хранилище DVC):
  1) папка эксперимента (README, config, manifest, метрики) есть и побайтно равна рабочей;
  2) коммит кода из manifest есть в истории; для запуска с --allow-dirty сохранённый diff накладывается;
  3) dvc pull возвращает каждый артефакт с тем же md5, что записан в manifest.
Пока хранилище DVC не настроено, архивация не выполняется — это сообщается явно."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from tools.experiments.manifest import md5_path


def dvc_bin():
    return shutil.which("dvc")


def _run(args, cwd):
    env = {**os.environ, "DVC_NO_ANALYTICS": "1"}          # без анонимной телеметрии DVC
    r = subprocess.run(args, cwd=cwd, capture_output=True, text=True, env=env)
    return r.returncode, (r.stdout + r.stderr).strip()


def remote_status(root):
    """(ok, причина). ok — есть dvc и хранилище по умолчанию."""
    if not dvc_bin():
        return False, "не установлен dvc (uv tool install 'dvc[ssh]')"
    if not (Path(root) / ".dvc").exists():
        return False, "в репо не выполнен dvc init"
    code, out = _run(["dvc", "remote", "default"], root)
    if code != 0 or not out.strip():
        return False, "не настроено хранилище DVC (dvc remote add -d …) — удалённое версионирование не завершено"
    return True, out.strip()


def dvc_target(root, rel):
    """Цель для dvc push/pull: <путь>.dvc, если путь добавлен через dvc add; сам путь — если он выход стадии dvc.yaml."""
    root = Path(root).resolve()
    p = (root / rel).resolve()
    for q in [p, *[q for q in p.parents if root in q.parents]]:      # вверх только внутри репо
        cand = q.with_name(q.name + ".dvc")
        if cand.exists():
            return cand.relative_to(root).as_posix()
    lock = root / "dvc.lock"
    if lock.exists() and f"path: {rel}" in lock.read_text(encoding="utf-8"):
        return rel
    return None


def push(root, targets):
    code, out = _run(["dvc", "push", *targets], root)
    return code == 0, out


def git_clean_for(root, rel_paths):
    code, out = _run(["git", "status", "--porcelain", "--", *rel_paths], root)
    return code == 0 and not out.strip(), out


def restore_check(root, exp_rel, manifest, targets):
    """→ (ok, [сообщения]). exp_rel — папка эксперимента относительно корня репо."""
    root, msgs = Path(root), []
    clean, out = git_clean_for(root, [exp_rel])
    if not clean:
        return False, [f"папка эксперимента не закоммичена (git status: {out[:200]}) — восстановить её из git нельзя"]
    tmp = Path(tempfile.mkdtemp(prefix="restore_"))
    try:
        clone = tmp / "repo"
        code, out = _run(["git", "clone", "-q", "--no-hardlinks", str(root), str(clone)], tmp)
        if code != 0:
            return False, [f"git clone: {out[-300:]}"]
        # 1. папка эксперимента — та же, что в рабочей копии
        for f in sorted((root / exp_rel).rglob("*")):
            if f.is_file():
                g = clone / f.relative_to(root)
                if not g.exists() or md5_path(g) != md5_path(f):
                    msgs.append(f"в клоне нет или другой: {f.relative_to(root)}")
        # 2. коммит кода и (для «грязного» запуска) накладываемость сохранённого diff
        commit = manifest.get("git_commit")
        code, _ = _run(["git", "cat-file", "-e", f"{commit}^{{commit}}"], clone)
        if code != 0:
            msgs.append(f"коммита кода {commit} нет в истории")
        elif manifest.get("git_dirty"):
            prov = manifest.get("git_dirty_provenance") or {}
            wt = tmp / "code_at_run"
            _run(["git", "worktree", "add", "-q", "--detach", str(wt), commit], clone)
            for key in ("git_diff_patch", "untracked_patch"):
                patch = clone / exp_rel / (prov.get(key) or "")
                if prov.get(key) and patch.exists() and patch.stat().st_size:
                    code, out = _run(["git", "apply", "--check", str(patch)], wt)
                    if code != 0:
                        msgs.append(f"{prov[key]} не накладывается на {commit[:10]}: {out[-200:]}")
        # 3. артефакты из хранилища DVC
        if targets:
            local_cfg = root / ".dvc" / "config.local"
            if local_cfg.exists():
                shutil.copy(local_cfg, clone / ".dvc" / "config.local")
            code, out = _run(["dvc", "pull", "-q", *targets], clone)
            if code != 0:
                msgs.append(f"dvc pull: {out[-300:]}")
            for a in manifest.get("artifacts") or []:
                g = clone / a["path"]
                if not g.exists() or md5_path(g) != a["md5"]:
                    msgs.append(f"артефакт не восстановился или другой md5: {a['path']}")
        return not msgs, msgs or ["восстановление в чистой копии: ок"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def artifacts_info(root, paths):
    out = []
    for rel in paths:
        p = Path(root) / rel
        out.append({"path": rel, "md5": md5_path(p) if p.exists() else None, "dvc_target": dvc_target(root, rel)})
    return out


def write_manifest(path, manifest):
    Path(path).write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
