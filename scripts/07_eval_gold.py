#!/usr/bin/env python3
"""
Шаг 7 — оценка на размеченном gold-наборе (многорелевантные метрики).
Читает размеченный gold_pool.csv → {query, relevant_pids}, гоняет пайплайн
(ретривер + опц. реранкер) и считает Recall@k / hit@k / MRR / nDCG@10.

Запуск:
    # только ретривер
    python scripts/07_eval_gold.py --gold gold_pool_labeled.csv
    # с реранкером
    python scripts/07_eval_gold.py --gold gold_pool_labeled.csv --reranker ./bge-reranker-ft
"""
import sys, json, argparse, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.artifacts import load_context
from src import retrieval as R

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def eval_multi(ranked_lists, relevant_sets, ks=(1, 5, 10)):
    def dcg(g): return sum(x / np.log2(i + 2) for i, x in enumerate(g))
    M = {f"recall@{k}": 0.0 for k in ks}
    M.update({f"hit@{k}": 0.0 for k in ks}); M["mrr@10"] = 0.0; M["ndcg@10"] = 0.0
    Q = sum(1 for r in relevant_sets if r)
    for ranked, rel in zip(ranked_lists, relevant_sets):
        rel = set(rel)
        if not rel:
            continue
        first = next((i for i, p in enumerate(ranked) if p in rel), 10**9)
        if first < 10:
            M["mrr@10"] += 1 / (first + 1)
        for k in ks:
            found = sum(1 for p in ranked[:k] if p in rel)
            M[f"recall@{k}"] += found / len(rel)
            M[f"hit@{k}"] += 1 if found > 0 else 0
        gains = [1 if p in rel else 0 for p in ranked[:10]]
        idcg = dcg([1] * min(len(rel), 10))
        M["ndcg@10"] += dcg(gains) / idcg if idcg > 0 else 0
    return {m: round(v / Q, 4) for m, v in M.items()}


def load_reranker(name, device):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    if device == "cuda":
        model = model.half()
    return tok, model


def rerank(tok, model, query, docs, device, batch=64):
    import torch
    if not docs:
        return np.zeros(0)
    out = []
    with torch.no_grad():
        for i in range(0, len(docs), batch):
            pairs = [[query, d] for d in docs[i:i+batch]]
            enc = tok(pairs, padding=True, truncation=True, max_length=512,
                      return_tensors="pt").to(device)
            out.append(torch.sigmoid(model(**enc).logits.view(-1).float()).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--gold", required=True, help="размеченный CSV (relevant=1/0)")
    ap.add_argument("--reranker", default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.gold)
    df["relevant"] = pd.to_numeric(df["relevant"], errors="coerce").fillna(0).astype(int)
    gold = df[df["relevant"] == 1].groupby("query")["place_id"].apply(set).to_dict()
    queries = sorted(gold.keys())
    log.info("Gold: %d запросов, релевантных пометок: %d", len(queries), int(df["relevant"].sum()))

    ctx = load_context(args.config)
    pool_size = ctx.cfg["pool_size"]

    reranker = None
    if args.reranker:
        log.info("Реранкер: %s", args.reranker)
        reranker = load_reranker(args.reranker, ctx.device)

    ranked_lists, rel_sets = [], []
    for q in queries:
        pool = R.rank_for_query(ctx, q, "all", k=pool_size)
        if reranker:
            tok, model = reranker
            docs = [R.doc_text(ctx, p) for p in pool]
            scores = rerank(tok, model, q, docs, ctx.device)
            pool = [pool[i] for i in np.argsort(-scores)]
        ranked_lists.append(pool)
        rel_sets.append(gold[q])

    m = eval_multi(ranked_lists, rel_sets)
    tag = f"с реранкером {args.reranker}" if args.reranker else "только ретривер"
    print(f"\n=== Gold-набор: {tag} ===")
    for k, v in m.items():
        print(f"  {k:<12} {v:.4f}")
    json.dump({"reranker": args.reranker, "metrics": m, "n_queries": len(queries)},
              open("gold_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
