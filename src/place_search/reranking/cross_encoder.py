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

Использование:
    from place_search.reranking.cross_encoder import load_reranker, make_rerank_scorer, rerank_pool
    tok, model = load_reranker()
    scorer = make_rerank_scorer(tok, model)
    ranked = rerank_pool(query, pool_pids, lambda pid: ctx.cards.document(pid, "reranker"), scorer)
Метрики выдачи — src/place_search/ranking_metrics.py (pipelines/evaluation/gold/07_eval_gold.py).
"""
import re
import logging
import numpy as np

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DEFAULT_RERANKER = "BAAI/bge-reranker-v2-m3"


# ════════════════════════════════════════════════════════════════
# Загрузка реранкера (transformers, без sentence-transformers)
# ════════════════════════════════════════════════════════════════
def load_reranker(name=DEFAULT_RERANKER):
    """name или name@revision — для сравнения ревизий HF (v1 / v2-bm25gold / v2-glm / v2-qwen).
    Локальный путь тоже принимается (в нём '@' не бывает)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from place_search.core.revisions import pin
    alias, name = name, pin(name)                 # ветка → неизменяемый SHA (configs/models.yaml)
    if name != alias:
        log.info("Реранкер %s закреплён: %s", alias, name)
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