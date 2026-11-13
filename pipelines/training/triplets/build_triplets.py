#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_triplets.py — сборка триплетов (train) кросс-энкодера из ЗАДАЧ + ОЦЕНОК судьи.
====================================================================================
Финальная стадия конвейера LLM-0-3 негативов. Отвязана от ретрива/jina/Groq:
читает только judge_tasks.jsonl (query, pid, rank — из 01 --export-tasks), кэш оценок
{q, pid, g} (из judge_local_kaggle.py или Groq) и метаданные (text_block) →
train_llm03.jsonl в формате FlagEmbedding. Быстро, без GPU/сети.

Логика сборки — та же assemble() из 01_build_train_data.py (pos=оценка 3 топ-MAX_POS по рангу,
neg=candgen с оценкой ≤ NEG_GRADE_MAX по рангу ретривера ↑, дедуп по названию, топ-N_NEG,
добор НИЗКОРАНГОВЫМИ candgen-нулями при нехватке; рандома корпуса больше НЕТ).

Два режима:
  • по умолчанию (shim-контекст, только метаданные, БЕЗ jina/FAISS) — быстро, но добор
    низкоранговыми нулями НЕДОСТУПЕН (нет ретривера): запросы, где candgen top-K не дал N_NEG
    негативов с оценкой ≤1, ДРОПАЮТСЯ (не рандомим). Годится, если нулей и так хватает.
  • --with-retriever (грузит load_context: jina+FAISS+BM25) — добирает хвостом candgen
    rank>K (on-distribution), как 01. Медленнее/нужен GPU, но триплеты полные.

Запуск (после того как судья отдал кэш):
    python pipelines/training/triplets/build_triplets.py \
        --tasks judge_tasks.jsonl \
        --grades judge_cache_local.jsonl \
        --meta artifacts/indexes/jina-clip-v2/places_metadata.csv \
        --with-retriever --deep-neg-k 100 \
        --out train_llm03.jsonl
"""
import sys, json, random, argparse, logging
from pathlib import Path
from types import SimpleNamespace
from collections import Counter, defaultdict

from place_search.core.paths import REPO_ROOT as ROOT

import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# assemble() и константы отбора — общий модуль (та же логика, что в 01_build_train_data)
from pipelines.training.triplets import triplets_core
from place_search.core.paths import REPO_ROOT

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
    ap.add_argument("--tasks", default=str(REPO_ROOT / "artifacts/training/judge/tasks_train_thin.jsonl"), help="из 01 --export-tasks (query,pid,rank)")
    ap.add_argument("--grades", required=True, help="кэш судьи {q,pid,g}")
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"))
    ap.add_argument("--out", default="train_llm03.jsonl")
    ap.add_argument("--out-debug", default="train_llm03_debug.jsonl")
    ap.add_argument("--doc", choices=["reranker", "raw"], default=triplets_core.TRIPLET_DOC,
                    help="документ места в триплетах (src/place_search/documents/place_cards): reranker — как в проде; "
                         "raw — как у арок v1–v3")
    ap.add_argument("--with-retriever", action="store_true",
                    help="грузить jina+FAISS+BM25 (load_context) для добора низкоранговых candgen-нулей")
    ap.add_argument("--config", default="configs/pipeline.yaml", help="для --with-retriever")
    ap.add_argument("--deep-neg-k", type=int, default=triplets_core.DEEP_NEG_K,
                    help="глубина candgen для добора нулей (только с --with-retriever)")
    args = ap.parse_args()

    # задачи → по запросу [(rank, pid)]
    by_q = defaultdict(list)
    for t in read_jsonl(args.tasks):
        by_q[t["query"]].append((int(t["rank"]), int(t["pid"])))
    log.info("Задачи: %d запросов", len(by_q))

    # оценки судьи
    grades_cache = {(r["q"], int(r["pid"])): int(r["g"]) for r in read_jsonl(args.grades)}
    log.info("Оценок судьи: %d", len(grades_cache))

    # контекст: с ретривером (добор хвостом candgen) или shim (только метаданные)
    if args.with_retriever:
        from place_search.artifacts import load_context
        log.info("Гружу ретривер (jina+FAISS+BM25) для добора низкоранговых нулей...")
        ctx = load_context(args.config)
    else:
        from place_search.documents.place_cards import PlaceCards, load_extra_map, DEFAULT_EXTRA_MAP
        meta = pd.read_csv(args.meta)
        ctx = SimpleNamespace(meta_by_pid=meta.set_index("place_id"),
                              pid_list=meta["place_id"].tolist(), cfg={},
                              cards=PlaceCards(meta, load_extra_map(DEFAULT_EXTRA_MAP),
                                               extra_source=DEFAULT_EXTRA_MAP))
        log.warning("Без --with-retriever: добор нулями НЕДОСТУПЕН → запросы без N_NEG негативов дропнутся")
    rng = random.Random(triplets_core.SEED)
    if args.with_retriever:
        from place_search.retrieval import hybrid as R    # импорт один раз, не в цикле

    import time
    t0 = time.time()
    n_total = len(by_q)
    n_retr = 0                            # сколько раз реально дёрнулся ретривер (добор)
    stats, missing = Counter(), 0
    train_recs, debug_recs = [], []
    for qi, (q, items) in enumerate(by_q.items(), 1):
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

        # ленивый источник добора: retrieval дёргается ТОЛЬКО когда hard-негативов не хватает
        # (assemble сам решает) → ~половина запросов ретрив не запускает.
        deep_src = None
        if args.with_retriever:
            cand_set = set(cand)
            def deep_src(q=q, cand_set=cand_set):
                nonlocal n_retr
                n_retr += 1
                return [
                p for p in R.rank_for_query(ctx, q, mode=triplets_core.RETRIEVE_MODE, k=args.deep_neg_k)
                if p not in cand_set]

        rec_train, rec_debug = triplets_core.assemble(q, cand, rank, grades, ctx, rng, deep_src, doc=args.doc)
        if rec_train is None:
            stats["skipped_no_pos_or_neg"] += 1
            continue
        train_recs.append(rec_train)
        debug_recs.append(rec_debug)
        stats["written"] += 1
        stats["neg_hard"] += rec_debug["n_hard"]      # из разметки судьи (g≤1)
        stats["neg_deep"] += rec_debug["n_deep"]      # добор низкоранговых нулей (БЕЗ оценки судьи)
        stats["deep_filled_recs"] += int(rec_debug["n_deep"] > 0)

        if qi % 200 == 0 or qi == n_total:
            el = time.time() - t0
            eta = el / qi * (n_total - qi)
            log.info("  %d/%d запросов | ретрив вызван %d раз | записано %d | %.0fс, ETA %.0fс",
                     qi, n_total, n_retr, stats["written"], el, eta)

    with open(args.out, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_debug, "w", encoding="utf-8") as f:
        for r in debug_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # происхождение триплетов → едет в ревизию HF вместе с весами (train_reranker_a100.sbatch)
    tasks_meta = Path(f"{args.tasks}.meta.json")
    judge_doc = (json.loads(tasks_meta.read_text(encoding="utf-8")).get("doc") if tasks_meta.exists()
                 else "thin (до 2026-09-28 не записывался)")
    with open(f"{args.out}.meta.json", "w", encoding="utf-8") as f:
        json.dump({"doc": args.doc, "judge_doc": judge_doc, "tasks": args.tasks, "grades": args.grades},
                  f, ensure_ascii=False)

    log.info("─" * 60)
    log.info("Триплетов записано: %d → %s (документ %s, судья видел %s)",
             stats["written"], args.out, args.doc, judge_doc)
    log.info("Пропущено (нет pos ИЛИ < %d on-distribution негативов): %d",
             triplets_core.N_NEG, stats["skipped_no_pos_or_neg"])
    if missing:
        log.warning("Пар без оценки судьи (исключены из pos/neg): %d — судья отработал не до конца?", missing)
    if stats["written"]:
        tot_neg = stats["neg_hard"] + stats["neg_deep"]
        log.info("Записей с добором низкоранговых нулей: %d/%d (%.1f%%)",
                 stats["deep_filled_recs"], stats["written"],
                 100 * stats["deep_filled_recs"] / stats["written"])
        log.info("Негативов всего: %d | из разметки судьи (g≤%d): %d (%.1f%%) | "
                 "добором низкоранговых candgen-нулей БЕЗ оценки судьи: %d (%.1f%%)",
                 tot_neg, triplets_core.NEG_GRADE_MAX,
                 stats["neg_hard"], 100 * stats["neg_hard"] / max(tot_neg, 1),
                 stats["neg_deep"], 100 * stats["neg_deep"] / max(tot_neg, 1))
    log.info("Debug: %s", args.out_debug)


if __name__ == "__main__":
    main()
