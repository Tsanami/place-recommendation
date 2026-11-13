#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
01b_neg_bm25_gold.py — триплеты реранкера с BM25+Gold негативами (без LLM-судьи).
==================================================================================
Альтернативный источник негативов (DPR, Karpukhin et al.), пока Qwen считает на Kaggle.
Совмещает два классических способа:

  (2) BM25-негативы: топ мест по BM25 на запрос, которые НЕ являются позитивом —
      лексически похожи (совпадают токены запроса), но нерелевантны → hard-негативы.
  (3) Gold-негативы: позитивы ДРУГИХ запросов трейна — чистые реальные карточки,
      но не под этот запрос (in-batch/gold negatives).

Позитив берётся готовым из train_data_clean.jsonl (запрос там сгенерён из своего места
→ судья не нужен). Позиция позитива и его pid НЕ требуются: исключаем по названию
(«Название:» из текста), дедуп сетевых мест — тоже по названию.

Смесь: N_NEG = N_BM25 + N_GOLD (по умолчанию 4+3=7). Если BM25 дал мало — добор из gold.

Запуск (jina НЕ грузится, GPU не нужен):
    python pipelines/training/triplets/01b_neg_bm25_gold.py --out train_bm25gold.jsonl
Абляция источников: тот же train, свой реранкер → сравнить с LLM-0-3 на общей eval.
"""
import sys, json, random, argparse, logging
from pathlib import Path
from collections import Counter

from place_search.core.paths import REPO_ROOT as ROOT

from place_search.artifacts import load_context
from place_search.retrieval import hybrid as R
from pipelines.training.triplets.sanitize_train_data import get_title

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# leak-фильтр запросов переиспользуем из 01 (norm/read_gold_queries)
from pipelines.training.triplets import triplets_core
from place_search.core.paths import REPO_ROOT

# ─────────────────────────── ПАРАМЕТРЫ ───────────────────────────
N_NEG      = 7
N_BM25     = 4       # негативов из BM25 (лексически похожие)
N_GOLD     = 3       # негативов из позитивов других запросов
BM25_TOPK  = 50      # глубина BM25, из которой отбираем негативы
GOLD_SAMPLE = 40     # сколько кандидатов gold перебрать на запрос (с запасом на дедуп)
SEED       = 42


def title_of(text):
    return get_title(text) or " ".join(str(text).split())[:60].lower()


def main():
    ap = argparse.ArgumentParser(description="BM25+Gold негативы для реранкера")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--train-src", default=str(REPO_ROOT / "artifacts/training/reranker/v1/train_data_clean.jsonl"))
    ap.add_argument("--gold-queries", default=str(REPO_ROOT / "data/gold/gold_set/gold_queries.txt"))
    ap.add_argument("--out", default="train_bm25gold.jsonl")
    ap.add_argument("--out-debug", default="train_bm25gold_debug.jsonl")
    ap.add_argument("--n-bm25", type=int, default=N_BM25)
    ap.add_argument("--n-gold", type=int, default=N_GOLD)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    n_neg = args.n_bm25 + args.n_gold

    # train: {query, pos:[text]} — источник запросов И позитивов
    records = []
    for line in open(args.train_src, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r.get("pos"):
            records.append({"query": r["query"], "pos": r["pos"][0]})

    # leak-фильтр: запросы не должны пересекаться по тексту с eval/gold
    ctx = load_context(args.config, with_model=False)   # jina НЕ нужна для BM25
    eval_q = {triplets_core.norm(e["query"]) for e in json.load(open(ctx.cfg["eval_path"], encoding="utf-8"))}
    gold_q = {triplets_core.norm(q) for q in triplets_core.read_gold_queries(args.gold_queries)}
    banned = eval_q | gold_q
    kept = [r for r in records if triplets_core.norm(r["query"]) not in banned]
    log.info("train: %d записей | после leak-фильтра: %d (выкинуто %d)",
             len(records), len(kept), len(records) - len(kept))
    if args.limit:
        kept = kept[:args.limit]

    # gold-пул: позитивы всех запросов (title, text) — источник gold-негативов
    gold_pool = [(title_of(r["pos"]), r["pos"]) for r in kept]
    rng = random.Random(SEED)

    stats = Counter()
    train_recs, debug_recs = [], []
    for i, r in enumerate(kept, 1):
        q, pos_text = r["query"], r["pos"]
        pos_title = title_of(pos_text)
        seen = {pos_title}                       # исключаем сам позитив (и сетевые дубли) по названию

        # (2) BM25-негативы: похожие по токенам, но не позитив
        bm25_negs = []
        for pid in R.fulltext_search(ctx, q, top_k=BM25_TOPK):
            # НАМЕРЕННО raw, а не reranker: позитив приходит готовым текстом из train_data_clean без pid,
            # его документ не сменить → негативы в другом формате дали бы модели подсказку «pos≠neg по формату»
            txt = ctx.cards.document(pid, "raw")
            t = title_of(txt)
            if not txt or t in seen:
                continue
            seen.add(t)
            bm25_negs.append(txt)
            if len(bm25_negs) >= args.n_bm25:
                break

        # (3) Gold-негативы: позитивы других запросов
        gold_negs = []
        for j in rng.sample(range(len(gold_pool)), min(GOLD_SAMPLE, len(gold_pool))):
            gt, gtxt = gold_pool[j]
            if gt in seen:
                continue
            seen.add(gt)
            gold_negs.append(gtxt)
            if len(gold_negs) >= args.n_gold:
                break

        negs = bm25_negs + gold_negs
        # добор до n_neg (если BM25 дал мало) — ещё из gold
        if len(negs) < n_neg:
            for j in rng.sample(range(len(gold_pool)), min(GOLD_SAMPLE * 2, len(gold_pool))):
                gt, gtxt = gold_pool[j]
                if gt in seen:
                    continue
                seen.add(gt)
                negs.append(gtxt)
                if len(negs) >= n_neg:
                    break

        if len(negs) < 2:
            stats["skipped_fewneg"] += 1
            continue
        negs = negs[:n_neg]
        train_recs.append({"query": q, "pos": [pos_text], "neg": negs})
        debug_recs.append({"query": q, "n_bm25": len(bm25_negs),
                           "n_gold": len(negs) - len(bm25_negs), "n_neg": len(negs)})
        stats["written"] += 1
        stats["sum_bm25"] += len(bm25_negs)
        if i % 500 == 0:
            log.info("  %d/%d запросов | примеров %d", i, len(kept), stats["written"])

    with open(args.out, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_debug, "w", encoding="utf-8") as f:
        for r in debug_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    log.info("─" * 60)
    log.info("Триплетов: %d → %s", stats["written"], args.out)
    log.info("Пропущено (мало негативов): %d", stats["skipped_fewneg"])
    if stats["written"]:
        avg_bm25 = stats["sum_bm25"] / stats["written"]
        log.info("Средний состав негативов: BM25 %.1f + Gold %.1f (из %d)",
                 avg_bm25, n_neg - avg_bm25, n_neg)
    log.info("Debug: %s", args.out_debug)


if __name__ == "__main__":
    main()
