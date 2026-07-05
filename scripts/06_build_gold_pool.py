#!/usr/bin/env python3
"""
Шаг 6 — сбор пула кандидатов для разметки gold-набора.
Берёт РУЧНЫЕ запросы (queries.txt, по одному на строку), для каждого собирает
пул из нескольких источников (семантика + BM25 + слияние) и пишет CSV на разметку.

Зачем пул из РАЗНЫХ источников: чтобы в разметку попало всё, что система
способна найти (иначе релевантные места, которые нашёл только BM25 или только
семантика, не попадут в оценку → смещение).

Запуск:
    python scripts/06_build_gold_pool.py --queries queries.txt --out gold_pool.csv --per-source 12

Дальше: человек открывает gold_pool.csv, в колонке `relevant` ставит 1/0.
Потом scripts/07_eval_gold.py читает размеченный CSV.
"""
import sys, argparse, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.artifacts import load_context
from src import retrieval as R

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--queries", required=True, help="txt с запросами (1 на строку)")
    ap.add_argument("--out", default="gold_pool.csv")
    ap.add_argument("--per-source", type=int, default=12, help="топ-N из каждого источника")
    args = ap.parse_args()

    queries = [q.strip() for q in open(args.queries, encoding="utf-8") if q.strip()]
    log.info("Запросов: %d", len(queries))

    ctx = load_context(args.config)
    # Источники для пула: разные модальности → широкое покрытие
    sources = ["text", "bm25", "all"]

    rows = []
    for q in queries:
        pool = {}
        for src in sources:
            for pid in R.rank_for_query(ctx, q, mode=src, k=args.per_source):
                pool.setdefault(pid, set()).add(src)
        for pid, srcs in pool.items():
            if pid not in ctx.meta_by_pid.index:
                continue
            r = ctx.meta_by_pid.loc[pid]
            snippet = str(r.get("text_block", "")).replace("\n", " ")[:180]
            rows.append({
                "query": q,
                "place_id": pid,
                "found_by": "+".join(sorted(srcs)),
                "title": r.get("title", ""),
                "categories": r.get("categories", ""),
                "address": r.get("address", ""),
                "metro": r.get("metro", ""),
                "snippet": snippet,
                "relevant": "",          # ← человек заполняет 1/0
            })

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    log.info("✅ Пул на разметку: %s", args.out)
    log.info("   %d пар (запрос×место), ~%d на запрос", len(df), len(df) // max(len(queries), 1))
    log.info("Открой в Excel/Sheets, проставь 1/0 в колонке relevant, сохрани CSV.")


if __name__ == "__main__":
    main()
