# -*- coding: utf-8 -*-
"""CLI учёта экспериментов (python -m tools.experiments …). Протокол — docs/methodology/experimental_protocol.md."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

from tools.experiments import archive, compare, manifest, registry, validate

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = Path(__file__).with_name("templates") / "README.md"
CONFIG_HEADER = """\
# Конфигурация эксперимента. Её хеш попадает в manifest.json (config_hash).
# command — запуск из корня репо; подстановки {exp_dir} (папка эксперимента), {run_dir}
#   (тяжёлые выходы: artifacts/evaluation/runs/<EXP>), {exp_id}; в окружении команды — EXP_ID, EXP_DIR, RUN_DIR.
# inputs — данные, от которых зависит результат (их md5 → manifest: inputs, dataset_version).
# models — алиасы из configs/models.yaml (там неизменяемые SHA коммитов HF).
# outputs.metrics / outputs.variants — «путь:ключ.в.json» для metrics.json (finalize; элемент списка — номером: pairwise.0);
# outputs.per_query — оценки по запросам (для парной статистики в compare); outputs.artifacts — под DVC.
"""


def die(msg, code=1):
    print(f"[ошибка] {msg}", file=sys.stderr)
    sys.exit(code)


def ctx(root, exp_id):
    rows = registry.load(root)
    row = registry.get(rows, exp_id)
    d = registry.exp_dir(root, row)
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) if (d / "config.yaml").exists() else {}
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8")) if (d / "manifest.json").exists() else {}
    return row, d, cfg or {}, man


def run_dir_rel(exp_id):
    return f"artifacts/evaluation/runs/{exp_id}"


def expand(s, root, d, exp_id):
    return (s.replace("{exp_dir}", d.relative_to(root).as_posix())
             .replace("{run_dir}", run_dir_rel(exp_id)).replace("{exp_id}", exp_id))


# ───────────────────────────── create ─────────────────────────────
def cmd_create(a):
    root = Path(a.root)
    rows = registry.load(root)
    if not registry.slug_ok(a.name):
        die("имя — латиница в нижнем регистре, цифры и дефисы (hybrid-rrf)")
    if a.category not in registry.CATEGORIES:
        die(f"категория — одна из {registry.CATEGORIES}")
    exp_id = a.id or registry.next_id(rows)
    if any(r["experiment_id"] == exp_id for r in rows):
        die(f"{exp_id} уже есть в реестре")
    row = {"experiment_id": exp_id, "name": a.name, "category": a.category, "research_question": a.question or "",
           "hypothesis": a.hypothesis or "", "baseline": a.baseline or "", "status": "planned",
           "created_at": manifest.now(), "archive_status": "not_archived", "legacy_id": a.legacy_id or ""}
    d = registry.exp_dir(root, row)
    if d.exists():
        die(f"папка уже существует: {d.relative_to(root)}")
    d.mkdir(parents=True)
    fill = lambda s: s or "_заполнить_"
    (d / "README.md").write_text(TEMPLATE.read_text(encoding="utf-8").format(
        experiment_id=exp_id, title=a.name, category=a.category, baseline=fill(a.baseline),
        research_question=fill(a.question), hypothesis=fill(a.hypothesis)), encoding="utf-8")
    cfg = {"experiment_id": exp_id, "name": a.name, "category": a.category,
           "research_question": a.question or "", "hypothesis": a.hypothesis or "", "baseline": a.baseline or "",
           "seed": 42, "command": "", "inputs": [], "models": {"encoder": "jina-clip-v2", "reranker": None},
           "params": {}, "outputs": {"metrics": None, "variants": {}, "per_query": None,
                                     "artifacts": [run_dir_rel(exp_id)]}}
    (d / "config.yaml").write_text(CONFIG_HEADER + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                                   encoding="utf-8")
    rel = d.relative_to(root).as_posix()
    row.update(config_path=f"{rel}/config.yaml", report_path=f"{rel}/README.md", artifacts_path=run_dir_rel(exp_id))
    rows.append(row)
    registry.save(root, rows)
    print(f"{exp_id} создан: {rel}\n"
          f"дальше: заполнить README.md и config.yaml (command, inputs, models, outputs) → git commit →\n"
          f"        python -m tools.experiments run --id {exp_id}")


# ───────────────────────────── run ─────────────────────────────
def cmd_run(a):
    root = Path(a.root)
    row, d, cfg, _ = ctx(root, a.id)
    if row["status"] in ("completed", "archived"):
        die(f"{a.id} уже {row['status']} — новый прогон = новый эксперимент (create)")
    cmd = " ".join(a.command[1:] if a.command[:1] == ["--"] else a.command) or (cfg.get("command") or "")
    if not cmd.strip():
        die("нет команды: config.yaml → command или после --")
    cmd = expand(cmd, root, d, a.id)
    git = manifest.git_state(root)
    prov = None
    if git["dirty"]:
        if not a.allow_dirty:
            die("в рабочей копии есть незакоммиченные изменения или новые файлы — результат нельзя будет связать "
                "с версией кода.\nЗакоммить их (git status) или запусти с --allow-dirty: тогда полный diff и опись "
                "новых файлов сохранятся в provenance/ эксперимента.")
        if git["source"] == "git":
            prov = manifest.save_dirty_provenance(root, d / "provenance")
            print(f"[--allow-dirty] diff и новые файлы ({prov['untracked_count']}) сохранены в provenance/")
    man = manifest.build(root, a.id, cfg, cmd, manifest.now(), git=git, dirty_prov=prov)
    archive.write_manifest(d / "manifest.json", man)
    short = lambda r: r[:12] if manifest.is_immutable(r) else r
    registry.update(root, a.id, status="running", git_commit=man["git_commit"], dataset_version=man["dataset_version"],
                    model_revision=f"encoder={man['encoder_name']}@{short(man['encoder_revision'])}; "
                                   f"reranker={man['reranker_name']}@{short(man['reranker_revision'])}",
                    config_path=f"{d.relative_to(root).as_posix()}/config.yaml")
    env = {**os.environ, "EXP_ID": a.id, "EXP_DIR": str(d), "RUN_DIR": str(root / run_dir_rel(a.id))}
    print(f"[run] {a.id}: {cmd}")
    with open(d / "run.log", "a", encoding="utf-8") as log:
        log.write(f"### {man['started_at']} {cmd}\n")
        p = subprocess.Popen(cmd, shell=True, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, bufsize=1)
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
        code = p.wait()
    man.update(completed_at=manifest.now(), exit_code=code)
    archive.write_manifest(d / "manifest.json", man)
    if code != 0:
        registry.update(root, a.id, status="failed")
        die(f"команда завершилась с кодом {code} — статус failed (лог: {d.relative_to(root)}/run.log)", code)
    print(f"[run] готово. Дальше: python -m tools.experiments finalize --id {a.id}")


# ───────────────────────────── finalize ─────────────────────────────
def _value(root, d, exp_id, spec):
    path, _, key = expand(spec, root, d, exp_id).partition(":")
    data = json.loads((root / path).read_text(encoding="utf-8"))
    for k in [k for k in key.split(".") if k]:
        data = data[int(k)] if isinstance(data, list) else data[k]      # «pairwise.0» — элемент списка
    return data, path


def cmd_finalize(a):
    root = Path(a.root)
    row, d, cfg, man = ctx(root, a.id)
    if row["status"] == "completed":
        print(f"{a.id} уже completed ({row['archive_status']})")
        return
    if row["status"] != "running" or not man:
        die(f"{a.id}: статус {row['status']} — сначала run")
    if man.get("exit_code") != 0:
        die(f"{a.id}: прогон не завершился успешно (exit_code={man.get('exit_code')})")
    outs = cfg.get("outputs") or {}
    if not (d / "metrics.json").exists():
        metrics = {"primary": (cfg.get("params") or {}).get("primary_metric"), "source": {}}
        if outs.get("variants"):
            metrics["variants"] = {}
            for name, spec in outs["variants"].items():
                metrics["variants"][name], metrics["source"][name] = _value(root, d, a.id, spec)
        elif outs.get("metrics"):
            metrics["metrics"], metrics["source"]["metrics"] = _value(root, d, a.id, outs["metrics"])
        else:
            die("нет metrics.json и не задано outputs.metrics / outputs.variants в config.yaml")
        if outs.get("per_query"):
            metrics["per_query"] = outs["per_query"]
        (d / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    arts = [expand(p, root, d, a.id) for p in (outs.get("artifacts") or [])]
    man["artifacts"] = archive.artifacts_info(root, arts)
    archive.write_manifest(d / "manifest.json", man)
    rel = d.relative_to(root).as_posix()
    row = registry.update(root, a.id, metrics_path=f"{rel}/metrics.json", report_path=f"{rel}/README.md",
                          artifacts_path=";".join(arts))
    problems = validate.check(root, row)
    if problems:
        print(f"{a.id} неполон — finalize остановлен:")
        for p in problems:
            print("  -", p)
        sys.exit(1)
    ok, why = archive.remote_status(root)
    if not ok:
        registry.update(root, a.id, archive_status="local_only")
        print(f"{a.id}: результаты собраны, но УДАЛЁННОЕ ВЕРСИОНИРОВАНИЕ НЕ ЗАВЕРШЕНО — {why}.\n"
              f"Статус остаётся running (archive_status=local_only), пока не пройдут dvc push и проверка восстановления.")
        sys.exit(2)
    targets = [x["dvc_target"] for x in man["artifacts"] if x.get("dvc_target")]
    if targets:
        okp, out = archive.push(root, targets)
        if not okp:
            registry.update(root, a.id, archive_status="local_only")
            die(f"dvc push не прошёл: {out[-500:]}", 2)
    registry.update(root, a.id, archive_status="pushed")
    ok, msgs = archive.restore_check(root, rel, man, targets)
    if not ok:
        print(f"{a.id}: артефакты в хранилище, но восстановление в чистой копии не подтверждено:")
        for m in msgs:
            print("  -", m)
        print("Закоммить папку эксперимента (и .dvc-файлы) и повтори finalize.")
        sys.exit(2)
    registry.update(root, a.id, status="completed", completed_at=manifest.now(), archive_status="restore_verified")
    print(f"{a.id}: completed — код, конфигурация, результаты, документация и артефакты сохранены и восстанавливаются.")


# ───────────────────────────── validate / compare / list ─────────────────────────────
def cmd_validate(a):
    root = Path(a.root)
    rows = registry.load(root)
    todo = rows if a.all else [registry.get(rows, a.id)]
    failed = 0
    for row in todo:
        problems = validate.check(root, row, restore=a.restore_check)
        legacy = row["status"] == "archived"
        mark = "ок" if not problems else ("legacy: не хватает" if legacy else "НЕПОЛОН")
        print(f"{row['experiment_id']} [{row['status']}/{row['archive_status'] or '—'}] {row['name']}: {mark}"
              + (f" ({len(problems)})" if problems else ""))
        for p in problems if (a.verbose or not a.all) else []:
            print("   -", p)
        if problems and (not a.all or row["status"] == "completed"):
            failed += 1
    sys.exit(1 if failed else 0)


def cmd_compare(a):
    out = compare.compare(Path(a.root), a.refs, a.baseline,
                          metrics=[m for m in (a.metrics or "").split(",") if m] or None, fmt=a.format)
    if a.out:
        Path(a.out).write_text(out + "\n", encoding="utf-8")
        print(f"→ {a.out}")
    else:
        print(out)


def cmd_list(a):
    for r in registry.load(Path(a.root)):
        print(f"{r['experiment_id']}  {r['status']:<9} {r['archive_status'] or '—':<16} {r['category']:<10} {r['name']}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m tools.experiments", description=__doc__)
    ap.add_argument("--root", default=str(ROOT), help=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create", help="новый эксперимент: папка из шаблона + строка в реестре")
    c.add_argument("--name", required=True); c.add_argument("--category", required=True, choices=registry.CATEGORIES)
    c.add_argument("--question"); c.add_argument("--hypothesis"); c.add_argument("--baseline")
    c.add_argument("--id", help="задать номер (перенос старых экспериментов)"); c.add_argument("--legacy-id")
    c.set_defaults(func=cmd_create)
    r = sub.add_parser("run", help="запуск со штампом версий (manifest.json) и логом")
    r.add_argument("--id", required=True); r.add_argument("--allow-dirty", action="store_true")
    r.add_argument("command", nargs=argparse.REMAINDER)
    r.set_defaults(func=cmd_run)
    f = sub.add_parser("finalize", help="метрики → проверка полноты → dvc push → восстановление в чистой копии")
    f.add_argument("--id", required=True); f.set_defaults(func=cmd_finalize)
    v = sub.add_parser("validate", help="проверка полноты эксперимента")
    g = v.add_mutually_exclusive_group(required=True)
    g.add_argument("--id"); g.add_argument("--all", action="store_true")
    v.add_argument("--restore-check", action="store_true", help="плюс восстановление в чистой копии (git + dvc pull)")
    v.add_argument("-v", "--verbose", action="store_true")
    v.set_defaults(func=cmd_validate)
    k = sub.add_parser("compare", help="метрики нескольких экспериментов относительно бейзлайна")
    k.add_argument("refs", nargs="+", help="EXP-024 или EXP-024:вариант")
    k.add_argument("--baseline", required=True); k.add_argument("--metrics")
    k.add_argument("--format", choices=["md", "csv"], default="md"); k.add_argument("--out")
    k.set_defaults(func=cmd_compare)
    sub.add_parser("list", help="реестр кратко").set_defaults(func=cmd_list)
    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
