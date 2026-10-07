"""
Ретривер (Этап 2) на Context — без глобалей ноутбука
=====================================================
Все функции принимают ctx (из artifacts.load_context).
Семантика + BM25 + фото (text→image) + взвешенный RRF.
"""
import re
import numpy as np


def _safety_check(query, blocklist=("наркотик", "оружие", "взрыв")):
    if not query or not query.strip():
        return False, "пустой запрос"
    low = query.lower()
    for b in blocklist:
        if b in low:
            return False, f"отклонено политикой: «{b}»"
    return True, None


def encode_query(ctx, query):
    import faiss, torch
    # omp_set_num_threads действует только на ВЫЗЫВАЮЩИЙ поток (ICV OpenMP): load_context ставит 1
    # в главном, а бэкенд ищет в рабочих (threadpool /search, поток /search/stream, Gradio). Там faiss
    # брал все ядра, и на macOS (две копии libomp: faiss + torch) normalize_L2 и search висли на
    # барьере OpenMP или падали SIGSEGV. Это запись переменной потока — ставим на каждый запрос.
    faiss.omp_set_num_threads(1)
    kw = {"max_length": ctx.cfg["max_text_len"]}
    if ctx.cfg.get("truncate_dim"):
        kw["truncate_dim"] = ctx.cfg["truncate_dim"]
    with torch.no_grad():
        q = np.asarray(ctx.model.encode_text([query], **kw), dtype=np.float32)
    faiss.normalize_L2(q)
    return q


def semantic_search(ctx, query, top_k=100):
    _, ids = ctx.text_index.search(encode_query(ctx, query), top_k)
    return [int(p) for p in ids[0] if p != -1]


def photo_search(ctx, query, top_k=100):
    if ctx.photo_mean_index is None:
        return []
    _, ids = ctx.photo_mean_index.search(encode_query(ctx, query), top_k)
    return [int(p) for p in ids[0] if p != -1]


def fulltext_search(ctx, query, top_k=100):
    qt = ctx.tokenize(query)
    if not qt:
        return []
    scores = ctx.bm25.get_scores(qt)
    top = np.argsort(scores)[::-1][:top_k]
    return [int(ctx.pid_list[p]) for p in top if scores[p] > 0]


def weighted_rrf(rankings, weights, k=60):
    scores, prov = {}, {}
    for name, ids in rankings.items():
        w = weights.get(name, 1.0)
        for rank, pid in enumerate(ids):
            scores[pid] = scores.get(pid, 0.0) + w / (k + rank)
            prov.setdefault(pid, []).append(name)
    return [(pid, round(s, 6), prov[pid])
            for pid, s in sorted(scores.items(), key=lambda x: -x[1])]


def rank_for_query(ctx, query, mode="all", weights=None, k=100):
    """Ранжированный список place_id в заданной модальности.
    mode: text | photo | bm25 | text+photo | text+bm25 | all"""
    weights = weights or ctx.cfg["rrf_weights"]
    if mode == "text":
        return semantic_search(ctx, query, k)
    if mode == "photo":
        return photo_search(ctx, query, k)
    if mode == "bm25":
        return fulltext_search(ctx, query, k)
    rankings = {}
    if "text" in mode or mode == "all":
        rankings["semantic"] = semantic_search(ctx, query, k)
    if "photo" in mode or mode == "all":
        rankings["photo"] = photo_search(ctx, query, k)
    if "bm25" in mode or mode == "all":
        rankings["fulltext"] = fulltext_search(ctx, query, k)
    return [pid for pid, _, _ in weighted_rrf(rankings, weights)]


def generate_candidates(ctx, query, n_candidates=100, mode="all", weights=None, verbose=False):
    """Пул кандидатов с метаданными (вход реранкера)."""
    ok, reason = _safety_check(query)
    if not ok:
        if verbose:
            print(f"Заблокировано: {reason}")
        return []
    pids = rank_for_query(ctx, query, mode=mode, weights=weights, k=n_candidates)[:n_candidates]
    out = []
    for pid in pids:
        if pid not in ctx.meta_by_pid.index:
            continue
        r = ctx.meta_by_pid.loc[pid]
        out.append({"place_id": pid, "title": r.get("title", ""),
                    "categories": r.get("categories", ""), "address": r.get("address", ""),
                    "metro": r.get("metro", ""), "text_block": r.get("text_block", ""),
                    "url": r.get("url", "")})
    return out

