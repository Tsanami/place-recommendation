# -*- coding: utf-8 -*-
"""Проверка после переноса: (1) в импортах и строках нет старых модулей src./backend./rerank_stage3;
(2) каждый импорт проекта (place_search, pipelines, apps, tools) разрешается find_spec в чистом процессе."""
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
OLD = ("src", "backend", "rerank_stage3", "scripts", "utils")
PROJECT = ("place_search", "pipelines", "apps", "tools")
files = [ROOT / f for f in subprocess.run(["git", "ls-files", "*.py"], capture_output=True, text=True).stdout.split()
         if not f.startswith("research/legacy_code/")]
bad, mods = [], set()
for f in files:
    tree = ast.parse(f.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        names = []
        if isinstance(n, ast.Import):
            names = [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            names = [n.module] + [f"{n.module}.{a.name}" for a in n.names]
        for nm in names:
            top = nm.split(".")[0]
            if top in OLD:
                bad.append(f"{f.relative_to(ROOT)}:{n.lineno} импорт {nm}")
            if top in PROJECT:
                mods.add(nm)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith(("src.", "backend.", "rerank_stage3")):
            bad.append(f"{f.relative_to(ROOT)}:{n.lineno} строка {n.value[:50]!r}")
print(f"файлов: {len(files)}, импортов проекта: {len(mods)}")
for b in bad:
    print("СТАРОЕ:", b)
code = ("import importlib.util, sys\nbad=[]\n"
        f"for m in {sorted(mods)!r}:\n"
        "    try:\n        ok = importlib.util.find_spec(m) is not None\n"
        "    except ModuleNotFoundError:\n        ok = False\n"
        "    if not ok:\n"
        "        parent, _, attr = m.rpartition('.')\n"
        "        try:\n            ok = bool(parent) and importlib.util.find_spec(parent) is not None\n"
        "        except ModuleNotFoundError:\n            ok = False\n"
        "    if not ok: bad.append(m)\n"
        "print('НЕ РАЗРЕШАЮТСЯ:', bad or 'нет')\n")
r = subprocess.run([sys.executable, "-c", code], cwd="/tmp", capture_output=True, text=True,
                   env={"PYTHONPATH": f"{ROOT/'src'}:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1"})
print(r.stdout.strip(), r.stderr.strip()[-2000:])
sys.exit(1 if bad or "НЕ РАЗРЕШАЮТСЯ: нет" not in r.stdout else 0)
