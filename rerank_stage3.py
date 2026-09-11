"""
Этап 3 — Чистовое ранжирование (кросс-энкодер)
================================================
Берёт пул кандидатов из Этапа 2 (mode="all", n≈100, recall@100≈0.80) и
переупорядочивает его кросс-энкодером, поднимая правильные ответы из
глубины пула в топ-10.

Реранкер: BAAI/bge-reranker-v2-m3 — мультиязычный, понимает русский,
грузится напрямую через transformers (без sentence-transformers → нет
конфликта версий).

Архитектура:
    retrieve (bi-encoder + BM25 + photo, RRF) → пул 100
                      ↓
    rerank (cross-encoder, query+doc вместе) → топ-10

Использование (после Этапов 1-2, есть rank_for_query, META_BY_PID, evalset):
    from rerank_stage3 import load_reranker, make_rerank_scorer, evaluate_rerank
    tok, model = load_reranker()
    scorer = make_rerank_scorer(tok, model)
    metrics = evaluate_rerank(evalset, retrieve_fn, doc_fn, scorer, pool_size=100)
"""
import os
import re
import sys
import logging
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # корень репо → src.textblock
from src.textblock import compact_text_block, load_extra_map     # схлопывание фич + Часы/Аспекты (общая с судьёй)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"
DOC_MAX_CHARS = 1500   # ~512 токенов; text_block front-loaded → важное не теряется


# ════════════════════════════════════════════════════════════════
# Загрузка реранкера (transformers, без sentence-transformers)
# ════════════════════════════════════════════════════════════════
def load_reranker(name=DEFAULT_RERANKER):
    """name или name@revision — для сравнения ревизий HF (v1 / v2-bm25gold / v2-glm / v2-qwen).
    Локальный путь тоже принимается (в нём '@' не бывает)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    rev = None
    if "@" in name:
        name, rev = name.split("@", 1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info("Загружаю реранкер %s%s на %s ...", name, f"@{rev}" if rev else "", device)
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    # SDPA-ядро внимания: то же качество (та же математика), быстрее на GPU (на T4 — memory-efficient
    # kernel). Фолбэк на eager для старого transformers / моделей без sdpa.
    try:
        model = AutoModelForSequenceClassification.from_pretrained(
            name, revision=rev, attn_implementation="sdpa").to(device).eval()
    except (ValueError, TypeError, ImportError):
        model = AutoModelForSequenceClassification.from_pretrained(name, revision=rev).to(device).eval()
    if device == "cuda":
        model = model.half()
    log.info("Реранкер загружен (attn=%s).", getattr(model.config, "_attn_implementation", "eager"))
    return tok, model


def make_rerank_scorer(tokenizer, model, batch=64, max_length=512, sigmoid=True):
    """
    Возвращает scorer(query, docs)->np.ndarray скоров релевантности.
    Кросс-энкодер: пары [query, doc] идут в модель ВМЕСТЕ (полное внимание).
    """
    import torch

    @torch.no_grad()
    def score(query, docs):
        if not docs:
            return np.zeros(0, dtype=np.float32)
        out = []
        device = next(model.parameters()).device
        for i in range(0, len(docs), batch):
            pairs = [[query, d] for d in docs[i:i+batch]]
            enc = tokenizer(pairs, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(device)
            logits = model(**enc).logits.view(-1).float()
            if sigmoid:
                logits = torch.sigmoid(logits)
            out.append(logits.cpu().numpy())
        return np.concatenate(out)
    return score


# ════════════════════════════════════════════════════════════════
# Документ для реранкера (компактное представление места)
# ════════════════════════════════════════════════════════════════
def make_doc_fn(meta_by_pid, max_chars=DOC_MAX_CHARS, extra_map=None):
    """doc_fn(pid)->str: компактный text_block (схлопнутые фичи) + Вариант-1 обогащение
    Часы/Аспекты из data/aspects_hours_map.csv (если есть). extra_map=None → авто-загрузка;
    {} → без обогащения. Карта общая с судьёй (gold_pool_to_tasks) → материал совпадает."""
    extra = extra_map if extra_map is not None else load_extra_map()
    if extra:
        log.info("doc_fn: обогащение Часы/Аспекты активно (%d мест в карте)", len(extra))

    def doc_fn(pid):
        if pid not in meta_by_pid.index:
            return ""
        tb = str(meta_by_pid.loc[pid].get("text_block", ""))
        return compact_text_block(tb, max_chars=max_chars, extra=extra.get(pid))  # фичи↓ + Часы/Аспекты
    return doc_fn


# ════════════════════════════════════════════════════════════════
# Переранжирование одного запроса
# ════════════════════════════════════════════════════════════════
def rerank_pool(query, pool_pids, doc_fn, scorer):
    """Возвращает pool_pids, переупорядоченные по скору реранкера (убывание)."""
    if not pool_pids:
        return []
    docs = [doc_fn(pid) for pid in pool_pids]
    scores = scorer(query, docs)
    order = np.argsort(-scores)
    return [pool_pids[i] for i in order]


# ════════════════════════════════════════════════════════════════
# Метрики до/после реранкинга
# ════════════════════════════════════════════════════════════════
def _dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))

def _metrics(ranked_lists, rel_pids, ks=(1, 5, 10)):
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


def evaluate_rerank(evalset, retrieve_fn, doc_fn, scorer,
                    pool_size=100, ks=(1, 5, 10), verbose=True):
    """
    retrieve_fn(query, k)->[pids]  — пул из Этапа 2 (например rank_for_query "all").
    Считает метрики ДО (порядок ретривера) и ПОСЛЕ (порядок реранкера).
    """
    from tqdm.auto import tqdm
    rel = [e["relevant_pid"] for e in evalset]
    before, after = [], []
    for e in tqdm(evalset, desc="Реранкинг"):
        pool = retrieve_fn(e["query"], pool_size)
        before.append(pool)
        after.append(rerank_pool(e["query"], pool, doc_fn, scorer))

    m_before = _metrics(before, rel, ks)
    m_after  = _metrics(after, rel, ks)

    if verbose:
        print(f"\n{'метрика':<12}{'до реранка':>14}{'после':>12}{'Δ':>10}")
        print("─" * 48)
        for k in m_after:
            d = m_after[k] - m_before[k]
            print(f"{k:<12}{m_before[k]:>14.4f}{m_after[k]:>12.4f}{d:>+10.4f}")
    return {"before": m_before, "after": m_after}


# ════════════════════════════════════════════════════════════════
# Продакшн-функция: запрос → топ-N после реранкинга
# ════════════════════════════════════════════════════════════════
def make_search_with_rerank(generate_candidates, doc_fn, scorer,
                            meta_by_pid, pool_size=100):
    """
    Полный online-поиск: кандидаты (all) → реранк → топ-N с метаданными.
    """
    def search(query, top_n=10):
        cands = generate_candidates(query, n_candidates=pool_size,
                                    use_semantic=True, use_fulltext=True,
                                    use_photo=True, verbose=False)
        if not cands:
            return []
        pids = [c["place_id"] for c in cands]
        docs = [doc_fn(p) for p in pids]
        scores = scorer(query, docs)
        order = np.argsort(-scores)
        out = []
        for i in order[:top_n]:
            c = cands[i]
            c["rerank_score"] = float(scores[i])
            out.append(c)
        return out
    return search