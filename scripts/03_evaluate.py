#!/usr/bin/env python3
"""
Шаг 3 — замер реранкера на eval (до/после), сравнение моделей.
Запуск:
    python scripts/03_evaluate.py --config configs/pipeline.yaml \
        --reranker ./bge-reranker-ft        # или BAAI/bge-reranker-v2-m3 для baseline
"""
import os
# Отключаем параллелизм HF-токенизаторов до любых импортов:
# jina-clip-v2 инициализирует CLIP-токенизатор лениво, и если к тому моменту
# уже загружен fast-токенизатор bge-reranker, на macOS возникает SIGSEGV (fork + Rust-потоки).
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# pip-сборка faiss-cpu (kyamagu/faiss-wheels) бандлит свою libomp.dylib, отдельную
# от той, что использует PyTorch. Две независимые рантайм-копии OpenMP в одном
# процессе на macOS дают SIGSEGV на стыке torch-инференса и faiss.search().
# KMP_DUPLICATE_LIB_OK разрешает их сосуществование; thread-cap ниже снижает риск гонок.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys, json, argparse, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.artifacts import load_context
from src import retrieval as R

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def _dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))

def _metrics(ranked_lists, rel, ks=(1, 5, 10, 100)):
    M = {f"recall@{k}": 0.0 for k in ks}; M["mrr@10"] = 0.0; M["ndcg@10"] = 0.0
    Q = len(rel)
    for ranked, r in zip(ranked_lists, rel):
        rk = ranked.index(r) if r in ranked else 10**9
        for k in ks:
            if rk < k: M[f"recall@{k}"] += 1
        if rk < 10:
            M["mrr@10"] += 1.0 / (rk + 1)
            M["ndcg@10"] += _dcg([1 if j == rk else 0 for j in range(10)])
    return {m: round(v / Q, 4) for m, v in M.items()}


def load_reranker(name, device):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
    if device == "cuda":
        model = model.half()
    return tok, model


def score_pairs(tok, model, query, docs, device, batch=64, max_length=512):
    import torch
    if not docs:
        return np.zeros(0, dtype=np.float32)
    out = []
    with torch.no_grad():
        for i in range(0, len(docs), batch):
            pairs = [[query, d] for d in docs[i:i+batch]]
            enc = tok(pairs, padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
            logits = torch.sigmoid(model(**enc).logits.view(-1).float())
            out.append(logits.cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--reranker", default=None, help="путь/имя реранкера (default: baseline из конфига)")
    ap.add_argument("--out", default="eval_result.json")
    args = ap.parse_args()

    ctx = load_context(args.config)
    eval_set = json.load(open(ctx.cfg["eval_path"], encoding="utf-8"))
    rel = [e["relevant_pid"] for e in eval_set]
    pool_size = ctx.cfg["pool_size"]

    reranker_name = args.reranker or ctx.cfg["reranker_baseline"]
    log.info("Реранкер: %s", reranker_name)
    tok, model = load_reranker(reranker_name, ctx.device)

    from tqdm import tqdm
    before, after = [], []
    for e in tqdm(eval_set, desc="Eval"):
        pool = R.rank_for_query(ctx, e["query"], "all", k=pool_size)
        before.append(pool)
        docs = [ctx.cards.document(p, "raw") for p in pool]    # eval_llm-эпоха: сырой документ
        scores = score_pairs(tok, model, e["query"], docs, ctx.device)
        order = np.argsort(-scores)
        after.append([pool[i] for i in order])

    m_before, m_after = _metrics(before, rel), _metrics(after, rel)
    print(f"\n{'метрика':<12}{'до':>12}{'после':>12}{'Δ':>10}")
    print("─" * 46)
    for k in m_after:
        print(f"{k:<12}{m_before[k]:>12.4f}{m_after[k]:>12.4f}{m_after[k]-m_before[k]:>+10.4f}")

    json.dump({"reranker": reranker_name, "before": m_before, "after": m_after},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Сохранено: %s", args.out)


if __name__ == "__main__":
    main()
