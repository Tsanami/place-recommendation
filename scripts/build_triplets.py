#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_triplets.py — сборка триплетов (train) кросс-энкодера из ЗАДАЧ + ОЦЕНОК судьи.
====================================================================================
Финальная стадия конвейера LLM-0-3 негативов. Отвязана от ретрива/jina/Groq:
читает только judge_tasks.jsonl (query, pid, rank — из 01 --export-tasks), кэш оценок
{q, pid, g} (из judge_local_kaggle.py или Groq) и метаданные (text_block) →
train_llm03.jsonl в формате FlagEmbedding. Быстро, без GPU/сети.

Логика сборки — та же assemble() из 01_build_train_data.py (pos=оценка 3 топ-1 по рангу,
neg=оценка 0, отсортированные по рангу ретривера ↑, дедуп по названию, топ-7, добор
случайными при нехватке). Здесь она переиспользуется через shim-контекст (только
метаданные, без модели).

Запуск (после того как судья отдал кэш):
    python scripts/build_triplets.py \
        --tasks judge_tasks.jsonl \
        --grades judge_cache_local.jsonl \
        --meta vectorized_output/places_metadata.csv \
        --out train_llm03.jsonl
"""
import sys, json, random, argparse, logging, importlib.util
from pathlib import Path
from types import SimpleNamespace
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# переиспользуем assemble() и константы из 01 (модуль начинается с цифры → importlib)
_spec = importlib.util.spec_from_file_location("m01", ROOT / "scripts/01_build_train_data.py")
M01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M01)

UNGRADED = -1   # sentinel: пары без оценки судьи → не pos и не neg (исключаются)


def read_jsonl(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def main():
    ap = argparse.ArgumentParser(description="Сборка триплетов train из задач + оценок судьи")
    ap.add_argument("--tasks", default="judge_tasks.jsonl", help="из 01 --export-tasks (query,pid,rank)")
    ap.add_argument("--grades", required=True, help="кэш судьи {q,pid,g}")
    ap.add_argument("--meta", default="vectorized_output/places_metadata.csv")
    ap.add_argument("--out", default="train_llm03.jsonl")
    ap.add_argument("--out-debug", default="train_llm03_debug.jsonl")
    ap.add_argument("--doc-max-chars", type=int, default=1500, help="усечение text_block (как в проде)")
    args = ap.parse_args()

    # задачи → по запросу [(rank, pid)]
    by_q = defaultdict(list)
    for t in read_jsonl(args.tasks):
        by_q[t["query"]].append((int(t["rank"]), int(t["pid"])))
    log.info("Задачи: %d запросов", len(by_q))

    # оценки судьи
    grades_cache = {(r["q"], int(r["pid"])): int(r["g"]) for r in read_jsonl(args.grades)}
    log.info("Оценок судьи: %d", len(grades_cache))

    # метаданные (только для text_block триплетов и добора случайных) — БЕЗ jina/FAISS
    meta = pd.read_csv(args.meta)
    meta_by_pid = meta.set_index("place_id")
    pid_list = meta["place_id"].tolist()
    ctx = SimpleNamespace(meta_by_pid=meta_by_pid, pid_list=pid_list,
                          cfg={"doc_max_chars": args.doc_max_chars})
    rng = random.Random(M01.SEED)

    stats, missing = Counter(), 0
    train_recs, debug_recs = [], []
    for q, items in by_q.items():
        items.sort()                                  # по рангу ретривера ↑
        cand = [pid for _, pid in items]
        rank = {pid: rk for rk, pid in items}
        grades = {}
        for pid in cand:
            key = (q, pid)
            if key in grades_cache:
                grades[pid] = grades_cache[key]
            else:
                grades[pid] = UNGRADED                # нет оценки → исключаем из pos/neg
                missing += 1

        rec_train, rec_debug = M01.assemble(q, cand, rank, grades, ctx, rng)
        if rec_train is None:
            stats["skipped_no_pos"] += 1
            continue
        train_recs.append(rec_train)
        debug_recs.append(rec_debug)
        stats["written"] += 1
        stats["random_filled_recs"] += int(rec_debug["random_filled"])

    with open(args.out, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_debug, "w", encoding="utf-8") as f:
        for r in debug_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info("─" * 60)
    log.info("Триплетов записано: %d → %s", stats["written"], args.out)
    log.info("Пропущено (нет pos с оценкой %d): %d", M01.POS_GRADE, stats["skipped_no_pos"])
    if missing:
        log.warning("Пар без оценки судьи (исключены из pos/neg): %d — судья отработал не до конца?", missing)
    if stats["written"]:
        log.info("Записей с random-добором негативов: %d (%.1f%%)",
                 stats["random_filled_recs"], 100 * stats["random_filled_recs"] / stats["written"])
    log.info("Debug: %s", args.out_debug)


if __name__ == "__main__":
    main()
