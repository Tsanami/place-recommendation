

# ─────────────────────────────────────────────────────────────────────
# Сайдкар <out>.meta.json: настройки судьи и история запусков. Кэш оценок копится между прогонами
# (resume) — дописывать его можно ТОЛЬКО при тех же настройках, от которых зависит смысл оценки
# (иначе в одном файле смешаются, например, CoT и не-CoT или две рубрики).
# ─────────────────────────────────────────────────────────────────────
JUDGE_META_STRICT = ("model", "criteria_md5", "cot", "temperature", "doc")
JUDGE_META_SOFT = ("chunk", "max_tokens")


def _md5_bytes(b):
    import hashlib
    return hashlib.md5(b).hexdigest()


def judge_settings(model, criteria_text, cot, temperature, chunk, max_tokens, tasks_path):
    tmeta = Path(str(tasks_path) + ".meta.json")
    doc = json.loads(tmeta.read_text(encoding="utf-8")).get("doc") if tmeta.exists() else None
    return {"model": model, "criteria_md5": _md5_bytes(criteria_text.encode()) if criteria_text else None,
            "cot": bool(cot), "temperature": temperature, "doc": doc, "chunk": chunk, "max_tokens": max_tokens}


def judge_meta_start(out_path, settings, tasks_path, n_pairs, allow_mixed=False):
    """Проверить совместимость с уже накопленным кэшем и дописать запуск в <out>.meta.json."""
    import datetime, platform, importlib.metadata
    mp = Path(str(out_path) + ".meta.json")
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"settings": settings, "runs": []}
    prev = meta.get("settings") or {}
    strict = {k: (prev.get(k), settings.get(k)) for k in JUDGE_META_STRICT if k in prev and prev.get(k) != settings.get(k)}
    soft = {k: (prev.get(k), settings.get(k)) for k in JUDGE_META_SOFT if k in prev and prev.get(k) != settings.get(k)}
    if strict and Path(out_path).exists() and not allow_mixed:
        raise SystemExit(f"[{out_path}] накоплен при других настройках судьи {strict} — дописывать нельзя "
                         f"(смешаются несравнимые оценки). Новый --out или --allow-mixed-settings, если осознанно.")
    if soft:
        log.warning("Кэш %s дописывается при других %s — оценки сравнимы, но шум судьи может отличаться", out_path, soft)
    try:
        engine = {"vllm": importlib.metadata.version("vllm")}
    except importlib.metadata.PackageNotFoundError:
        engine = {}
    tp = Path(tasks_path)
    meta["runs"].append({"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         "settings": settings, "tasks": {"path": str(tasks_path), "pairs": n_pairs,
                                                         "md5": _md5_bytes(tp.read_bytes()) if tp.exists() else None},
                         "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **engine})
    if not prev:
        meta["settings"] = settings
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return mp


def judge_meta_finish(meta_path, written):
    import datetime
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    meta["runs"][-1].update(finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            written=written)
    Path(meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
