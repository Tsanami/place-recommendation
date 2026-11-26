"""
Ретривер (Этап 2) на Context — без глобалей ноутбука
=====================================================
Все функции принимают ctx (из artifacts.load_context).
Семантика + BM25 + фото (text→image) + взвешенный RRF.
"""
import numpy as np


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
    """Ранжированный список place_id в заданной модальности — НЕ БОЛЬШЕ k мест.
    mode: text | photo | bm25 | text+photo | text+bm25 | all
    В слитых режимах каждая ветка ищет на глубину k, затем взвешенный RRF и срез [:k]:
    объединение веток (до 3×k) наружу не уходит. Это и есть пул, который видит реранкер."""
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
    return [pid for pid, _, _ in weighted_rrf(rankings, weights)][:k]


def rank_with_branches(ctx, query, k=100):
    """Пул RRF и ранги веток на глубине k с одним кодированием запроса."""
    qv = encode_query(ctx, query)
    _, text_ids = ctx.text_index.search(qv, k)
    photo_ids = []
    if ctx.photo_mean_index is not None:
        _, ids = ctx.photo_mean_index.search(qv, k)
        photo_ids = [int(p) for p in ids[0] if p != -1]
    branches = {"semantic": [int(p) for p in text_ids[0] if p != -1],
                "photo": photo_ids, "fulltext": fulltext_search(ctx, query, k)}
    return fuse(branches, ctx.cfg["rrf_weights"], k=k)


def _full_ranking(index, qv):
    """Весь FAISS-индекс по убыванию косинуса (Flat на 7k векторов — миллисекунды).
    ids — place_id (IndexIDMap); -1 (пустые слоты) отбрасываем."""
    if index is None:
        return []
    _, ids = index.search(qv, index.ntotal)
    return [int(p) for p in ids[0] if p != -1]


def full_rankings(ctx, query):
    """Ветки поиска на ВСЮ глубину корпуса: {semantic, photo, fulltext: [pid…]}.
    Для гео-запросов («шаурма у покровки»): район выбирается ПОСЛЕ ранжирования, поэтому нужны
    полные списки. jina кодирует запрос ОДИН раз на семантику и фото (в rank_for_query — дважды).
    Обычному поиску полные списки не нужны: rank_for_query ищет только на глубину k (дешевле)."""
    import faiss
    faiss.omp_set_num_threads(1)         # ICV OpenMP — на вызывающий поток (см. encode_query)
    qv = encode_query(ctx, query)
    out = {"semantic": _full_ranking(ctx.text_index, qv),
           "photo": _full_ranking(ctx.photo_mean_index, qv)}
    qt = ctx.tokenize(query)
    if qt:
        scores = ctx.bm25.get_scores(qt)
        order = np.argsort(scores)[::-1]
        out["fulltext"] = [int(ctx.pid_list[p]) for p in order if scores[p] > 0]
    else:
        out["fulltext"] = []
    return out


def fuse(rankings, weights, k=100, allowed=None):
    """Взвешенный RRF по веткам из full_rankings: в каждой ветке остаются только места allowed
    (если задан), обрезка до k, дальше weighted_rrf и срез [:k] — как в rank_for_query.
    → (не больше k pid по убыванию RRF, ветки после фильтра и обрезки)."""
    if allowed is not None:
        allowed = allowed if isinstance(allowed, (set, frozenset, dict)) else set(allowed)
    branches = {}
    for name, ids in rankings.items():
        if not ids:
            continue
        kept = ids if allowed is None else [p for p in ids if p in allowed]
        branches[name] = kept[:k]
    return [pid for pid, _, _ in weighted_rrf(branches, weights)][:k], branches

