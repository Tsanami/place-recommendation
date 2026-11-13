# -*- coding: utf-8 -*-
"""--help у каждого CLI-скрипта (argparse) из корня репо и из /tmp: ловит сломанные импорты и пути от CWD.
Модели не грузятся — argparse выходит до main()."""
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()
files = subprocess.run(["git", "grep", "-l", "argparse", "--", "pipelines/*.py", "tools/*.py"],
                       capture_output=True, text=True).stdout.split()
env = {"PYTHONPATH": f"{ROOT/'src'}:{ROOT}", "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin"}
fails = 0
for f in files:
    for cwd in (ROOT, Path("/tmp")):
        try:
            r = subprocess.run([sys.executable, str(ROOT / f), "--help"], cwd=cwd, env=env,
                               capture_output=True, text=True, timeout=180)
            ok, msg = r.returncode == 0, (r.stderr or r.stdout).strip().splitlines()[-1:]
        except subprocess.TimeoutExpired:
            ok, msg = False, ["таймаут 180 с"]
        if not ok:
            fails += 1
            print(f"FAIL ({'корень' if cwd == ROOT else '/tmp'}) {f}: {' '.join(msg)}")
print(f"--help: {len(files)} скриптов × 2 папки, падений: {fails}")
sys.exit(1 if fails else 0)
