"""
Сравнение модальностей: текст / фото / вместе — ЧИСЛОМ
=======================================================
Меряет на уровне рангов, поэтому одинаково работает для одиночных
ретриверов и для RRF-слияния. Использует уже определённые в ноутбуке
функции: semantic_search, photo_search, fulltext_search, weighted_rrf.

Использование (после Этапа 1+2, есть retrievers и evalset):
    from eval_modalities import compare_modalities
    results = compare_modalities(evalset)
    # results совместим с results_utils: to_markdown / plot_comparison / log_experiment
"""
import numpy as np


def _dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))


def evaluate_rankings(ranked_lists, rel_pids, ks=(1, 5, 10)):
    """ranked_lists[i] — список place_id по убыванию релевантности для запроса i."""
    M = {f"recall@{k}": 0.0 for k in ks}
    M["mrr@10"] = 0.0
    M["ndcg@10"] = 0.0
    Q = len(rel_pids)
    for ranked, rel in zip(ranked_lists, rel_pids):
        rk = ranked.index(rel) if rel in ranked else 10**9
        for k in ks:
            if rk < k:
                M[f"recall@{k}"] += 1
        if rk < 10:
            M["mrr@10"] += 1.0 / (rk + 1)
            M["ndcg@10"] += _dcg([1 if j == rk else 0 for j in range(10)])
    return {m: round(v / Q, 4) for m, v in M.items()}


def rank_for_query(query, mode, weights=None, k=100):
    """
    Возвращает ранжированный список place_id для запроса в заданной модальности.
    Опирается на глобальные функции ноутбука: semantic_search / photo_search /
    fulltext_search / weighted_rrf.
    mode: 'text' | 'photo' | 'bm25' | 'text+photo' | 'text+bm25' | 'all'
    """
    weights = weights or {"semantic": 1.0, "fulltext": 1.0, "photo": 0.4}

    if mode == "text":
        return semantic_search(query, k)
    if mode == "photo":
        return photo_search(query, k)
    if mode == "bm25":
        return fulltext_search(query, k)

    # Слияния через RRF
    rankings = {}
    if "text" in mode or mode == "all":
        rankings["semantic"] = semantic_search(query, k)
    if "photo" in mode or mode == "all":
        rankings["photo"] = photo_search(query, k)
    if "bm25" in mode or mode == "all":
        rankings["fulltext"] = fulltext_search(query, k)
    merged = weighted_rrf(rankings, weights)
    return [pid for pid, _, _ in merged]


def compare_modalities(evalset,
                       modes=("text", "photo", "bm25", "text+photo", "text+bm25", "all"),
                       weights=None, k=100, ks=(1, 5, 10)):
    """
    Прогоняет eval-набор по каждой модальности, возвращает {mode: metrics}.
    Совместимо с results_utils (to_markdown / plot_comparison / log_experiment).
    """
    rel = [e["relevant_pid"] for e in evalset]
    results = {}
    for mode in modes:
        ranked_lists = [rank_for_query(e["query"], mode, weights, k) for e in evalset]
        results[mode] = evaluate_rankings(ranked_lists, rel, ks)
        print(f"  {mode:14} ndcg@10={results[mode]['ndcg@10']:.4f}  "
              f"recall@10={results[mode]['recall@10']:.4f}")
    return results


# ── Исправленный generate_candidates с корректными флагами веток ──
def make_generate_candidates(semantic_search, fulltext_search, photo_search,
                             weighted_rrf, META_BY_PID, photo_mean_index,
                             safety_check, log,
                             default_weights=None):
    """
    Фабрика: возвращает generate_candidates с ПРАВИЛЬНЫМИ параметрами-флагами
    (в твоём коде use_semantic/use_fulltext были не в сигнатуре → брались из глобалей).
    """
    default_weights = default_weights or {"semantic": 1.0, "fulltext": 1.0, "photo": 0.4}

    def generate_candidates(query, n_candidates=50,
                            use_semantic=True, use_fulltext=True, use_photo=True,
                            sem_k=100, ft_k=100, photo_k=100,
                            weights=None, verbose=True):
        ok, reason = safety_check(query)
        if not ok:
            if verbose: log.warning("Заблокировано: %s", reason)
            return []
        weights = weights or default_weights
        rankings = {}
        if use_semantic:
            rankings["semantic"] = semantic_search(query, sem_k)
        if use_fulltext:
            rankings["fulltext"] = fulltext_search(query, ft_k)
        if use_photo and photo_mean_index is not None:
            rankings["photo"] = photo_search(query, photo_k)

        merged = weighted_rrf(rankings, weights)[:n_candidates]
        if verbose:
            log.info("Ветки %s → top-%d", {k: len(v) for k, v in rankings.items()},
                     min(n_candidates, len(merged)))
        out = []
        for pid, score, prov in merged:
            if pid not in META_BY_PID.index: continue
            r = META_BY_PID.loc[pid]
            out.append({"place_id": pid, "rrf_score": score, "found_by": prov,
                        "title": r.get("title", ""), "categories": r.get("categories", ""),
                        "address": r.get("address", ""), "metro": r.get("metro", ""),
                        "text_block": r.get("text_block", ""), "url": r.get("url", "")})
        return out

    return generate_candidates