# -*- coding: utf-8 -*-
"""Проверка полноты эксперимента (validate). Возвращает список проблем; пустой список — эксперимент полон.

Прошлые (legacy) эксперименты со статусом archived проверяются теми же правилами, но их проблемы — это
честный список того, чего у них нет (ограничения), а не ошибка: выдумывать недостающее нельзя."""
import json
import re
from pathlib import Path

import yaml

from tools.experiments import archive, registry
from tools.experiments.manifest import SPEC_FIELDS, is_immutable

REQUIRED_FILES = ("README.md", "config.yaml", "manifest.json", "metrics.json")
SECTIONS = [("Исследовательский вопрос", "Research question"), ("Гипотеза", "Hypothesis"),
            ("Мотивация", "Motivation"), ("Бейзлайн", "Baseline"), ("Данные", "Dataset"),
            ("Методология", "Methodology"), ("Постановка эксперимента", "Experimental setup"),
            ("Метрики", "Metrics"), ("Результаты", "Results"), ("Анализ", "Analysis"),
            ("Вывод", "Conclusion"), ("Ограничения", "Limitations"),
            ("Как воспроизвести", "Reproduction instructions")]
PLACEHOLDER = "_заполнить"
REQUIRED_CONFIG = ("experiment_id", "name", "category", "research_question", "hypothesis", "baseline")
LEGACY_VALUES = ("unknown", "legacy", "n/a")


def readme_sections(text):
    """{английское имя раздела: текст раздела} по заголовкам «## N. … (English)»."""
    out, cur, buf = {}, None, []
    for line in text.splitlines():
        m = re.match(r"^##\s+\d+\.\s+.*\(([^)]+)\)\s*$", line)
        if m:
            if cur:
                out[cur] = "\n".join(buf).strip()
            cur, buf = m.group(1).strip(), []
        elif cur:
            buf.append(line)
    if cur:
        out[cur] = "\n".join(buf).strip()
    return out


def check(root, row, restore=False):
    root = Path(root)
    d = registry.exp_dir(root, row)
    legacy = row.get("status") == "archived"
    problems = []
    if not d.exists():
        return [f"нет папки эксперимента {d.relative_to(root)}"]
    for f in REQUIRED_FILES:
        if not (d / f).exists():
            problems.append(f"нет файла {f}")
    # README: 13 разделов, без заглушек
    if (d / "README.md").exists():
        secs = readme_sections((d / "README.md").read_text(encoding="utf-8"))
        for ru, en in SECTIONS:
            body = secs.get(en)
            if body is None:
                problems.append(f"README: нет раздела «{ru} ({en})»")
            elif not body or body.startswith(PLACEHOLDER):
                problems.append(f"README: раздел «{ru}» не заполнен")
    # config
    cfg = {}
    if (d / "config.yaml").exists():
        cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) or {}
        for k in REQUIRED_CONFIG:
            if not str(cfg.get(k) or "").strip():
                problems.append(f"config.yaml: пусто поле {k}")
        if cfg.get("experiment_id") and cfg["experiment_id"] != row["experiment_id"]:
            problems.append("config.yaml: experiment_id не совпадает с реестром")
    # manifest
    man = {}
    if (d / "manifest.json").exists():
        man = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        for k in SPEC_FIELDS:
            v = man.get(k)
            if v is None or v == "":
                problems.append(f"manifest.json: пусто поле {k}")
            elif not legacy and isinstance(v, str) and v in ("unknown", "legacy"):
                problems.append(f"manifest.json: {k} = {v}")
        for k in ("encoder_revision", "reranker_revision"):
            v = man.get(k)
            if v and v not in LEGACY_VALUES and not is_immutable(v):
                problems.append(f"manifest.json: {k} = {v!r} — нужен неизменяемый SHA коммита HF, не алиас")
        if man.get("git_dirty") is True:
            prov = man.get("git_dirty_provenance") or {}
            for key in ("git_diff_patch", "untracked_files"):
                if not prov.get(key) or not (d / prov[key]).exists():
                    problems.append(f"manifest.json: запуск с правками, но нет {key} в provenance/")
        if not legacy and man.get("exit_code") not in (0, None):
            problems.append(f"manifest.json: команда завершилась с кодом {man.get('exit_code')}")
    # метрики
    if (d / "metrics.json").exists():
        m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if not (m.get("metrics") or m.get("variants")):
            problems.append("metrics.json: нет метрик (metrics или variants)")
    # артефакты под DVC
    for rel in ((cfg.get("outputs") or {}).get("artifacts") or []):
        if not (root / rel).exists():
            problems.append(f"артефакт не найден: {rel}")
        elif not archive.dvc_target(root, rel):
            problems.append(f"артефакт не под DVC: {rel} (dvc add {rel})")
    # реестр
    for k in ("config_path", "metrics_path", "report_path"):
        if not row.get(k):
            problems.append(f"реестр: пусто поле {k}")
    # legacy: чего у прошлого эксперимента нет (честный список, а не ошибка)
    if legacy:
        missing = [k for k in SPEC_FIELDS if isinstance(man.get(k), str) and man.get(k) in ("unknown", "legacy")]
        if missing:
            problems.append("не зафиксировано при прогоне: " + ", ".join(missing))
    # правило завершения: сохранено и проверено на восстановление
    if (legacy or row.get("status") == "completed") and row.get("archive_status") != "restore_verified":
        problems.append(f"архив не подтверждён (archive_status={row.get('archive_status') or '—'}): нет dvc push "
                        f"и восстановления в чистой копии — удалённое версионирование не завершено")
    if restore and not problems:
        targets = [a["dvc_target"] for a in man.get("artifacts") or [] if a.get("dvc_target")]
        ok, msgs = archive.restore_check(root, d.relative_to(root).as_posix(), man, targets)
        if not ok:
            problems += [f"восстановление: {x}" for x in msgs]
    return problems
