#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
inspect_cascade.py — ручной просмотр каскада retrieve → rerank на своих запросах.
НЕ пайплайн-шаг, а утилита «для себя»: вводишь запрос → видишь топ ретривера
(bi-encoder + BM25 + фото, RRF) и топ после реранкера, с указанием, с какой
глубины реранкер поднял место (Δ = движение вверх/вниз).

Запуск (интерактивно, REPL):
    python scripts/inspect_cascade.py
    python scripts/inspect_cascade.py --rerankers frozen,ft      # сравнить оба
    python scripts/inspect_cascade.py --mode text                # только семантика
Разовый запрос:
    python scripts/inspect_cascade.py --query "тихая кофейня поработать" --top 10

Заметка по скорости: реранкер грузится на CPU (см. rerank_stage3.load_reranker),
скоринг ~pool-size пар — десятки секунд/запрос на Mac. Для бодрого REPL можно
снизить --pool-size (напр. 60) — на топ-10 почти не влияет.
"""
import re, sys, argparse, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.artifacts import load_context
from src import retrieval as R

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# имя → HF-id/путь реранкера (те же, что в 06/08)
RERANKERS = {
    "frozen": "BAAI/bge-reranker-v2-m3",
    "ft":     "Tsanami/bge-reranker-msk-ft",
}


def place_line(ctx, pid, extra=""):
    """Строка описания места: [pid] Название — категории (усечённые)."""
    if pid not in ctx.meta_by_pid.index:
        return f"[pid {pid}] <нет в метаданных>{extra}"
    r = ctx.meta_by_pid.loc[pid]
    title = str(r.get("title", "")).strip() or "—"
    cats = str(r.get("categories", "")).split(";")[0].strip()
    return f"[pid {pid:>5}] {title}  ·  {cats}{extra}"


def show_query(ctx, query, scorers, doc_fn, mode, pool_size, top):
    from rerank_stage3 import rerank_pool

    # В режиме 'all' k — глубина на КАЖДЫЙ источник, фьюжн даёт union (крупнее k).
    # Обрезаем до pool_size, как generate_candidates в проде (реранкуется ровно столько).
    pool = R.rank_for_query(ctx, query, mode=mode, k=pool_size)[:pool_size]
    if not pool:
        print("  (пустой пул — ретривер ничего не вернул)")
        return
    retr_rank = {pid: i for i, pid in enumerate(pool)}  # pid → позиция у ретривера (0-based)

    print("\n" + "=" * 78)
    print(f"ЗАПРОС: «{query}»   (mode={mode}, пул={len(pool)})")
    print("-" * 78)
    print(f"РЕТРИВЕР — топ-{top}:")
    for i, pid in enumerate(pool[:top], 1):
        print(f"  {i:>2}. {place_line(ctx, pid)}")

    docs = [doc_fn(p) for p in pool]
    for name, scorer in scorers.items():
        scores = scorer(query, docs)
        order = np.argsort(-scores)
        print("-" * 78)
        print(f"РЕРАНКЕР [{name}] — топ-{top}  (score; #ретривера → Δ):")
        for i, idx in enumerate(order[:top], 1):
            pid = pool[idx]
            was = retr_rank[pid]                # позиция у ретривера (0-based)
            delta = was - (i - 1)              # >0 — поднялся вверх
            arrow = f"↑{delta}" if delta > 0 else (f"↓{-delta}" if delta < 0 else "=")
            extra = f"   score={scores[idx]:.3f}  #ретр={was+1} {arrow}"
            print(f"  {i:>2}. {place_line(ctx, pid, extra)}")
    print("=" * 78)


def main():
    ap = argparse.ArgumentParser(description="Просмотр каскада retrieve→rerank на своих запросах")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--query", default=None, help="разовый запрос; без него — интерактивный REPL")
    ap.add_argument("--rerankers", default="frozen",
                    help="какие реранкеры показать: frozen, ft или frozen,ft")
    ap.add_argument("--mode", default="all",
                    help="режим ретривера: all | text | bm25 | photo | text+bm25 ...")
    ap.add_argument("--pool-size", type=int, default=None, help="глубина пула (default: из конфига)")
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()

    ctx = load_context(args.config)
    pool_size = args.pool_size or ctx.cfg.get("pool_size", 100)

    from rerank_stage3 import load_reranker, make_rerank_scorer
    scorers = {}
    for name in [s.strip() for s in args.rerankers.split(",") if s.strip()]:
        if name not in RERANKERS:
            log.warning("Неизвестный реранкер '%s' (есть: %s) — пропуск", name, list(RERANKERS))
            continue
        tok, model = load_reranker(RERANKERS[name])
        scorers[name] = make_rerank_scorer(tok, model)
    if not scorers:
        sys.exit("Не загружено ни одного реранкера")
    doc_fn = lambda pid: ctx.cards.document(pid, "reranker")

    if args.query:
        show_query(ctx, args.query, scorers, doc_fn, args.mode, pool_size, args.top)
        return

    print("\nИнтерактивный режим. Вводи запрос (Enter/q — выход).")
    while True:
        try:
            q = input("\nзапрос> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q or q.lower() == "q":
            break
        show_query(ctx, q, scorers, doc_fn, args.mode, pool_size, args.top)


if __name__ == "__main__":
    main()
