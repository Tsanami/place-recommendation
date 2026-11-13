#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_local_kaggle.py — LLM-судья 0-3 ЛОКАЛЬНО через vLLM (Kaggle 2×T4).
======================================================================
Замена облачного Groq: локальная Qwen2.5-7B-Instruct судит пары БЕЗ рейт-лимитов
и суточных токен-лимитов. Все промпты уходят в vLLM одним батчем → быстро.

Стадии конвейера (jina и vLLM в одном ядре конфликтуют по transformers, поэтому раздельно):
  1. НА MAC:   python pipelines/training/triplets/01_build_train_data.py --export-tasks judge_tasks.jsonl [--limit N]
               → выгружает {query, pid, rank, brief} (ретрив + карточки).
  2. НА KAGGLE (это скрипт): судит задачи → judge_cache_local.jsonl {q, pid, g}.
  3. НА MAC:   python pipelines/training/triplets/01_build_train_data.py --cache judge_cache_local.jsonl
               → все пары в кэше → собирает train_llm03.jsonl (0 вызовов LLM).

Kaggle-настройка:
  • Accelerator: GPU T4 x2. Интернет: включить (скачать веса Qwen).
  • Загрузить judge_tasks.jsonl (и опц. gold_criteria.md) как Kaggle-инпут.
  • Первая ячейка:  !pip -q install vllm
  • Гнать как Save & Run All (Commit); результат сразу в /kaggle/working (скачать после).
  • T4 (SM 7.5): fp16 (не bf16), enforce_eager=True (CUDA-графы/torch.compile ловят OOM+libnvrtc).
    Если TP=2 всё равно OOM/капризит с NCCL — надёжнее AWQ на ОДНОЙ карте:
      --model Qwen/Qwen2.5-7B-Instruct-AWQ --tensor-parallel 1
    (int4 ~5 ГБ → влезает в один T4 с запасом, без NCCL/P2P).

Запуск:
    python judge_local_kaggle.py \
        --tasks /kaggle/input/.../judge_tasks.jsonl \
        --out /kaggle/working/judge_cache_local.jsonl \
        --criteria /kaggle/input/.../gold_criteria.md   # опц.
"""
import os
# Меньше фрагментации VRAM на T4 (совет из текста OOM). До импорта torch/vllm.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import re, json, argparse, logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ─────────────────────────── ПАРАМЕТРЫ ───────────────────────────
MODEL         = "Qwen/Qwen2.5-7B-Instruct"
TENSOR_PARALLEL = 2        # 2×T4: 7B fp16 (~14 ГБ) НЕ влезает в один T4 c KV-кэшем → split на 2
DTYPE         = "float16"  # T4 не умеет bf16
MAX_MODEL_LEN = 4096       # промпт (чанк=8) ~3.3k токенов; 4096 хватает, а KV-кэш вдвое меньше 8192
GPU_UTIL      = 0.85       # запас под пики (на T4 0.90 упирался в потолок при захвате графов)
ENFORCE_EAGER = True       # T4: отключить CUDA-графы+torch.compile (минус ~1.2 ГБ и обход libnvrtc)
CHUNK         = 8          # мест в одном промпте (для 7B меньше, чем 15 у 70b — надёжнее + влезает в 4096)
BATCH_PROMPTS = 2000       # промптов на один llm.chat → прогресс в логах + инкрементальная запись кэша
MAX_TOKENS    = 512        # ответ — короткий JSON; reasoning не нужен
TEMPERATURE   = 0.0

# Дефолтная шкала — синхронна с pipelines/evaluation/judge/08_llm_judge.py (_DEFAULT_SCALE)
_DEFAULT_SCALE = """Шкала релевантности:
3 — идеально отвечает запросу (то, что человек и искал)
2 — релевантно, подходит с небольшими оговорками
1 — слабо связано, отдалённо подходит
0 — не подходит / нерелевантно

Оценивай по сути запроса, а не по красоте описания. Отсутствие данных ≠ нерелевантность."""


def build_judge_prompt(query, briefs, criteria=None, cot=False):
    """Тот же промпт, что в 08_llm_judge.py (шкала/criteria + карточки).
    cot=True → CoT-режим: судья возвращает батч per-place объектов
    {idx:{parsing,reasoning,score}} по «Формату ответа» из gold_criteria.md
    (разбор ДО балла). cot=False → плоский {idx:score} (байт-в-байт как раньше)."""
    places = "\n".join(f"[{i}] {b}" for i, b in enumerate(briefs))
    scale = criteria.strip() if criteria else _DEFAULT_SCALE
    head = (f"Ты — асессор релевантности для поиска мест. Оцени, насколько каждое место "
            f"подходит под запрос пользователя.\n\n"
            f"Запрос: «{query}»\n\nМеста:\n{places}\n\n{scale}\n")
    if cot:
        n = len(briefs)
        return head + (
            f"Оцени ВСЕ {n} мест. Верни ОДИН JSON-объект: ключ верхнего уровня — индекс места "
            f"(строка '0'..'{n-1}'), значение — объект разбора ЭТОГО места "
            f'{{"parsing":..., "reasoning":..., "score":N}} по «Формату ответа» выше. '
            f"Никакого текста вне JSON.\n"
            f'Пример: {{"0": {{"parsing":"тип: кофейня; подтип: нет; удобства:[тихо]",'
            f'"reasoning":"тип подтв; тихо молчит","score":2}}, '
            f'"1": {{"parsing":"...","reasoning":"...","score":0}}}}')
    return head + (
        "Верни ТОЛЬКО JSON-объект {индекс: оценка} для всех мест, без пояснений и markdown.\n"
        'Пример: {"0": 3, "1": 0, "2": 2}')


def _load_json(text):
    """Снять markdown-обёртку, вытащить {...}, распарсить. dict или None."""
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*", "", text.strip())
    t = re.sub(r"\s*```$", "", t).strip()
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except Exception:
        return None
    return d if isinstance(d, dict) else None


def parse_grades(text, n):
    """{индекс: оценка 0-3}. Понимает и плоский {idx:int}, и CoT {idx:{...,"score":int}}
    → защита от регресса формата (как в 08_llm_judge.py)."""
    d = _load_json(text)
    if d is None:
        return {}
    out = {}
    for k, v in d.items():
        try:
            idx = int(k)
        except (ValueError, TypeError):
            continue
        if not (0 <= idx < n):
            continue
        g = v.get("score") if isinstance(v, dict) else v
        try:
            g = int(g)
        except (ValueError, TypeError):
            continue
        if 0 <= g <= 3:
            out[idx] = g
    return out


def parse_cot(text, n):
    """CoT-разбор {idx: {parsing, reasoning, score}} — для аудита (почему такой балл)."""
    d = _load_json(text)
    if d is None:
        return {}
    out = {}
    for k, v in d.items():
        try:
            idx = int(k)
        except (ValueError, TypeError):
            continue
        if 0 <= idx < n and isinstance(v, dict):
            out[idx] = v
    return out


def read_jsonl(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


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


def main():
    ap = argparse.ArgumentParser(description="Локальный vLLM-судья 0-3 (Kaggle)")
    ap.add_argument("--tasks", required=True, help="judge_tasks.jsonl из 01 --export-tasks")
    ap.add_argument("--out", default="/kaggle/working/judge_cache_local.jsonl")
    ap.add_argument("--criteria", default=None, help="gold_criteria.md (единая шкала train==eval)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--allow-mixed-settings", action="store_true",
                    help="дописать кэш, накопленный при других настройках судьи (модель/рубрика/CoT/документ)")
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--tensor-parallel", type=int, default=TENSOR_PARALLEL)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--batch-prompts", type=int, default=BATCH_PROMPTS,
                    help="промптов на один llm.chat (лог+запись каждые N; меньше = чаще прогресс)")
    ap.add_argument("--cuda-graphs", action="store_true",
                    help="ВКЛючить CUDA-графы (быстрее в 2-4×). Влезает при запасе VRAM — "
                         "т.е. с AWQ на одной карте. Для fp16 TP=2 НЕ ставить (ловит OOM).")
    ap.add_argument("--cot", action="store_true",
                    help="CoT-режим: судья возвращает {idx:{parsing,reasoning,score}} (разбор ДО балла); "
                         "reasoning пишется в сайдкар <out>.cot.jsonl. Дороже по токенам → снизь --chunk "
                         "(~6-8) и подними --max-tokens (~2000-3000).")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help=f"лимит выходных токенов (дефолт {MAX_TOKENS}; для --cot ставь 2000-3000).")
    args = ap.parse_args()

    if args.criteria and not Path(args.criteria).exists():
        raise SystemExit(f"нет файла критериев {args.criteria} — без него судья молча взял бы дефолтную шкалу")
    criteria = Path(args.criteria).read_text(encoding="utf-8") if args.criteria else None
    log.info("Критерий: %s | режим: %s | max_tokens=%d", "gold_criteria.md" if criteria else "дефолтная шкала",
             "CoT (разбор→score)" if args.cot else "плоский {idx:score}", args.max_tokens)
    if args.cot and args.max_tokens < 1500:
        log.warning("CoT с max_tokens=%d — мало на %d карточек, ответ обрежется → нули. Ставь 2000-3000.",
                    args.max_tokens, args.chunk)

    # группируем задачи по запросу, сохраняя порядок ранга
    tasks = read_jsonl(args.tasks)
    by_q = {}
    for t in tasks:
        by_q.setdefault(t["query"], []).append((int(t["pid"]), t["brief"]))
    log.info("Задачи: %d пар, %d запросов", len(tasks), len(by_q))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    meta_path = judge_meta_start(args.out, judge_settings(args.model, criteria, args.cot, TEMPERATURE, args.chunk,
                                                          args.max_tokens, args.tasks),
                                 args.tasks, len(tasks), args.allow_mixed_settings)

    # resume: уже оценённые (q, pid)
    done = set()
    if Path(args.out).exists():
        for r in read_jsonl(args.out):
            done.add((r["q"], int(r["pid"])))
        log.info("Resume: уже оценено %d пар", len(done))

    # формируем промпты по чанкам (только неоценённые пары)
    prompts, meta = [], []     # meta[i] = (query, [pid,...])
    for q, items in by_q.items():
        need = [(pid, brief) for pid, brief in items if (q, pid) not in done]
        for i in range(0, len(need), args.chunk):
            chunk = need[i:i + args.chunk]
            prompts.append(build_judge_prompt(q, [b for _, b in chunk], criteria, cot=args.cot))
            meta.append((q, [pid for pid, _ in chunk]))
    if not prompts:
        log.info("Все пары уже оценены — нечего судить.")
        judge_meta_finish(meta_path, 0)
        return
    log.info("К оценке: %d промптов (чанк=%d)", len(prompts), args.chunk)

    # vLLM
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, dtype=DTYPE, tensor_parallel_size=args.tensor_parallel,
              max_model_len=args.max_model_len, gpu_memory_utilization=GPU_UTIL,
              enforce_eager=not args.cuda_graphs, trust_remote_code=True)
    sp = SamplingParams(temperature=TEMPERATURE, max_tokens=args.max_tokens)
    messages = [[{"role": "user", "content": p}] for p in prompts]
    cot_out = (args.out + ".cot.jsonl") if args.cot else None   # сайдкар аудита: parsing/reasoning

    # Гоним батчами промптов: (1) прогресс виден в логах коммита (терминал не нужен),
    # (2) кэш пишется по ходу → переживает обрыв сессии, resume не потеряет сделанное.
    import time
    written, t0 = 0, time.time()
    for bs in range(0, len(messages), args.batch_prompts):
        batch_msg = messages[bs:bs + args.batch_prompts]
        batch_meta = meta[bs:bs + args.batch_prompts]
        outs = llm.chat(batch_msg, sp, use_tqdm=True)   # модель уже в памяти — без перезагрузки
        f = open(args.out, "a", encoding="utf-8")
        cf = open(cot_out, "a", encoding="utf-8") if cot_out else None
        try:
            for (q, pids), out in zip(batch_meta, outs):
                text = out.outputs[0].text if out.outputs else ""
                idx_g = parse_grades(text, len(pids))
                objs = parse_cot(text, len(pids)) if args.cot else {}
                for j, pid in enumerate(pids):
                    g = idx_g.get(j, 0)       # не оценил → 0 (консервативно)
                    f.write(json.dumps({"q": q, "pid": int(pid), "g": int(g)}) + "\n")
                    if cf is not None:
                        o = objs.get(j, {})
                        cf.write(json.dumps({"q": q, "pid": int(pid), "g": int(g),
                                             "parsing": o.get("parsing", ""),
                                             "reasoning": o.get("reasoning", "")}, ensure_ascii=False) + "\n")
                    written += 1
        finally:
            f.close()
            if cf is not None:
                cf.close()
        gpu = ""
        try:
            import torch
            gpu = f" | GPU {torch.cuda.memory_allocated()/1e9:.1f}/{torch.cuda.memory_reserved()/1e9:.1f} ГБ"
        except Exception:
            pass
        log.info("Прогресс: %d/%d промптов | оценок %d | %.0f сек%s",
                 min(bs + args.batch_prompts, len(messages)), len(messages), written, time.time() - t0, gpu)

    log.info("✅ Записано %d оценок → %s", written, args.out)
    judge_meta_finish(meta_path, written)
    log.info("Скачай %s и запусти на Mac: 01_build_train_data.py --cache <файл> (соберёт train).", args.out)


if __name__ == "__main__":
    main()
