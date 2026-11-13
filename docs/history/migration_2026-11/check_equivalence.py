# -*- coding: utf-8 -*-
"""Проверки эквивалентности после переезда — на реальных данных, БЕЗ моделей.
Старый код (vk-job) только читается: отдельный процесс, cwd=vk-job, без записи байткода."""
import filecmp
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

NEW = Path.cwd()
OLD = Path("/Users/ildarkhamaganov/Documents/vk-job")
PY = sys.executable
TMP = Path(tempfile.mkdtemp(prefix="equiv_"))
ENV_NEW = {**os.environ, "PYTHONPATH": f"{NEW/'src'}:{NEW}", "PYTHONDONTWRITEBYTECODE": "1"}
ENV_OLD = {**os.environ, "PYTHONPATH": str(OLD), "PYTHONDONTWRITEBYTECODE": "1"}
results = []


def check(name, ok, detail=""):
    results.append((name, ok))
    print(f"{'OK  ' if ok else 'FAIL'} {name}{' — ' + detail if detail else ''}")


def run(args, env, cwd):
    r = subprocess.run(args, env=env, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-3000:])
    return r


# 1. документы мест: старый код ↔ новый, все виды, все места
DOCS = r'''
import hashlib, sys, pandas as pd
MOD, META = sys.argv[1], sys.argv[2]
pc = __import__(MOD, fromlist=["PlaceCards", "KINDS"])
cards = pc.PlaceCards.from_csv(META)
pids = pd.read_csv(META, usecols=["place_id"])["place_id"].tolist()
out = {}
for kind in pc.KINDS:
    h = hashlib.md5()
    for p in pids:
        h.update(str(p).encode()); h.update(b"\x00"); h.update(cards.document(p, kind).encode()); h.update(b"\x01")
    out[kind] = h.hexdigest()
print(len(pids), out)
'''
r_old = run([PY, "-c", DOCS, "src.place_cards", "vectorized_output/places_metadata.csv"], ENV_OLD, OLD)
r_new = run([PY, "-c", DOCS, "place_search.documents.place_cards",
             str(NEW / "artifacts/indexes/jina-clip-v2/places_metadata.csv")], ENV_NEW, "/tmp")
lo, ln = r_old.stdout.strip().splitlines()[-1:], r_new.stdout.strip().splitlines()[-1:]
check("документы мест (все виды × все pid) побайтно как в старом коде", bool(lo) and lo == ln, (ln or ["нет вывода"])[0][:120])

# 2. карты фото и координат
r = run([PY, str(NEW / "pipelines/data/enrichment/build_place_maps.py"), "--out-dir", str(TMP / "maps")], ENV_NEW, "/tmp")
for f in ("photo_map.csv", "geo_map.csv"):
    check(f"{f} воспроизводится побайтно", r.returncode == 0 and filecmp.cmp(TMP / "maps" / f, NEW / "data/reference" / f, shallow=False))

# 3. карта Часы/Аспекты
out = TMP / "aspects_hours_map.csv"
r = run([PY, str(NEW / "pipelines/data/enrichment/build_aspects_hours_map.py"), "--out", str(out)], ENV_NEW, "/tmp")
check("aspects_hours_map.csv воспроизводится побайтно", r.returncode == 0 and filecmp.cmp(out, NEW / "data/reference/aspects_hours_map.csv", shallow=False))

# 4. справочник мест
out = TMP / "gazetteer.json"
r = run([PY, str(NEW / "pipelines/data/enrichment/build_gazetteer.py"), "--out", str(out)], ENV_NEW, "/tmp")
check("gazetteer.json воспроизводится побайтно", r.returncode == 0 and filecmp.cmp(out, NEW / "data/reference/gazetteer.json", shallow=False))

# 5. отчёт стресс-набора (EXP-026)
oj, om = TMP / "problem_clusters.json", TMP / "problem_clusters_numbers.md"
r = run([PY, str(NEW / "pipelines/evaluation/stress/stress_report.py"), "--out-json", str(oj), "--out-md", str(om)], ENV_NEW, "/tmp")
ok = False
if r.returncode == 0:
    a = json.loads(oj.read_text(encoding="utf-8"))
    b = json.loads((NEW / "research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json").read_text(encoding="utf-8"))
    for d in (a, b):
        d.get("info", {}).pop("generated", None)
        for k in ("gold_cache", "stress_cache", "run"):    # пути к входам сменились; run — новое поле
            d.get("info", {}).pop(k, None)
    ok = a == b
check("отчёт стресс-набора совпадает с архивом EXP-026 (кроме даты и путей к входам)", ok)

# 6. κ на аудированном якоре (EXP-021): Llama
out = TMP / "kappa_audited_llama.json"
r = run([PY, str(NEW / "pipelines/evaluation/calibration/calc_calib_kappa.py"),
         "--human", str(NEW / "data/gold/calibration/human_labels_rich_audited.jsonl"),
         "--cache", str(NEW / "artifacts/evaluation/judge/calibration/labels/llama-3.3-70b-awq_cot.jsonl"),
         "--out", str(out)], ENV_NEW, "/tmp")
ok, detail = False, ""
if r.returncode == 0:
    a = json.loads(out.read_text(encoding="utf-8"))["kappa"]
    b = json.loads((NEW / "research/experiments/evaluation/EXP-021-anchor-audit/results/calib_kappa_rich_llama_cot_audited.json").read_text(encoding="utf-8"))["kappa"]
    ok = a == b
    detail = f"κ all_200 = {a['all_200']['kappa']}"
check("κ на аудированном якоре = архив EXP-021", ok, detail)

# 7. сервис видит оценки судьи по gold
r = run([PY, "-c", "from place_search.service import judge_view as jv; jv._load_judge(); "
         "print(jv._JUDGE_STATUS, jv._JUDGE_SRC, len(jv._JUDGE))"], ENV_NEW, "/tmp")
st = r.stdout.strip().splitlines()[-1:] if r.stdout.strip() else ["нет вывода"]
check("judge_view: оценки судьи загружены", r.returncode == 0 and st[0].startswith("ok") and st[0].endswith(" 67"), st[0])

print(f"\n{sum(ok for _, ok in results)}/{len(results)} проверок прошли; временные файлы: {TMP}")
sys.exit(0 if all(ok for _, ok in results) else 1)
