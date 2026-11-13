"""
Eval-harness для сравнения VLM/энкодеров на retrieval
======================================================
Отвечает на вопрос «какая модель/конфиг лучше» ЧИСЛОМ, а не на глаз.
Eval-набор строится автоматически из твоих данных — ручная разметка не нужна.

Метрики: Recall@k, MRR@10, nDCG@10.
Harness отделяет МЕТРИКУ от МОДЕЛИ: любой энкодер подключается через
функцию encode(texts/images) -> np.ndarray. Eval-набор — общая константа.

Два авто-источника «правды» (ground truth) из данных:
  1. review-as-query : отзыв описывает место → найдёт ли модель это место обратно
  2. category        : запрос намекает на категорию → доля топ-k нужной категории

Запуск (после Этапа 1, есть merged.csv с text_block):
    from eval_vlm import build_review_evalset, evaluate, encode_with_jina
    df = pd.read_csv("vectorized_output/merged.csv")
    evalset = build_review_evalset(df, n=300)
    corpus_emb = encode_with_jina(model, df["text_block"].tolist())
    q_emb      = encode_with_jina(model, [e["query"] for e in evalset])
    print(evaluate(corpus_emb, df["place_id"].tolist(), q_emb,
                   [e["relevant_pid"] for e in evalset]))
"""
import re
import json
import random
import numpy as np
import pandas as pd


# ════════════════════════════════════════════════════════════════
# 1. Построение eval-набора БЕЗ ручной разметки
# ════════════════════════════════════════════════════════════════
def build_review_evalset(df, n=300, min_len=60, max_len=300, seed=42):
    """
    review-as-query: берём отзыв места как запрос, правильный ответ — это место.
    Отсеиваем отзывы с названием места в тексте (утечка) и слишком короткие.
    Возвращает [{"query": текст_отзыва, "relevant_pid": place_id, "title": ...}]
    """
    rng = random.Random(seed)
    evalset = []
    for _, row in df.iterrows():
        title = str(row.get("title", "")).strip().lower()
        # достаём отзывы (из reviews_json или уже распарсенных reviews)
        reviews = []
        if "reviews_json" in row and pd.notna(row.get("reviews_json")):
            try: reviews = json.loads(row["reviews_json"])
            except Exception: reviews = []
        if not reviews:
            continue
        texts = [str(r.get("text", "")).strip() for r in reviews if r.get("text")]
        # фильтр: длина в диапазоне + без утечки названия
        cand = [t for t in texts
                if min_len <= len(t) <= max_len
                and (not title or title not in t.lower())]
        if not cand:
            continue
        q = rng.choice(cand)
        evalset.append({
            "query": q,
            "relevant_pid": int(row["place_id"]),
            "title": row.get("title", ""),
        })
    rng.shuffle(evalset)
    return evalset[:n]


def build_category_evalset(category_queries):
    """
    category-as-label: ручной маппинг «запрос → ожидаемая категория».
    Многие места релевантны (все нужной категории) — метрика category_hit@k.
    category_queries: {"смотровая с видом на город": "Смотровая площадка", ...}
    """
    return [{"query": q, "expected_category": c} for q, c in category_queries.items()]


# ════════════════════════════════════════════════════════════════
# 2. Метрики (single-relevant: review-as-query)
# ════════════════════════════════════════════════════════════════
def _dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))

def evaluate(corpus_emb, pid_order, query_emb, relevant_pids, ks=(1, 5, 10)):
    """
    Каждый запрос имеет ровно один правильный place_id (review-as-query).
    Возвращает Recall@k, MRR@10, nDCG@10.
    """
    corpus_emb = np.asarray(corpus_emb, dtype=np.float32)
    query_emb  = np.asarray(query_emb,  dtype=np.float32)
    cn = corpus_emb / (np.linalg.norm(corpus_emb, axis=1, keepdims=True) + 1e-9)
    qn = query_emb  / (np.linalg.norm(query_emb,  axis=1, keepdims=True) + 1e-9)
    sims = qn @ cn.T
    ranked = np.argsort(-sims, axis=1)
    pid_order = np.asarray(pid_order)

    M = {f"recall@{k}": 0.0 for k in ks}
    M["mrr@10"] = 0.0
    M["ndcg@10"] = 0.0
    Q = len(relevant_pids)
    for i, rel in enumerate(relevant_pids):
        ranked_pids = pid_order[ranked[i]]
        pos = np.where(ranked_pids == rel)[0]
        rank = int(pos[0]) if len(pos) else 10**9
        for k in ks:
            if rank < k:
                M[f"recall@{k}"] += 1
        if rank < 10:
            M["mrr@10"] += 1.0 / (rank + 1)
            M["ndcg@10"] += _dcg([1 if j == rank else 0 for j in range(10)])
    return {m: round(v / Q, 4) for m, v in M.items()}


def evaluate_category(corpus_emb, df, query_emb, evalset, k=10):
    """
    Многорелевантная метрика: доля топ-k нужной категории + recall (есть ли хоть одно).
    """
    corpus_emb = np.asarray(corpus_emb, dtype=np.float32)
    cn = corpus_emb / (np.linalg.norm(corpus_emb, axis=1, keepdims=True) + 1e-9)
    qn = np.asarray(query_emb, dtype=np.float32)
    qn = qn / (np.linalg.norm(qn, axis=1, keepdims=True) + 1e-9)
    sims = qn @ cn.T
    cats = df["categories"].fillna("").str.split("; ").str[0].values
    precision, recall = 0.0, 0.0
    for i, e in enumerate(evalset):
        top = np.argsort(-sims[i])[:k]
        hits = [cats[j] == e["expected_category"] for j in top]
        precision += sum(hits) / k
        recall += 1 if any(hits) else 0
    n = len(evalset)
    return {f"category_precision@{k}": round(precision/n, 4),
            f"category_recall@{k}":    round(recall/n, 4)}


# ════════════════════════════════════════════════════════════════
# 3. Энкодеры (по одному на VLM) — модель-специфичная часть
# ════════════════════════════════════════════════════════════════
def encode_with_jina(model, texts, batch=8, max_length=2048):
    """jina-clip-v2 (текст)."""
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            b = [t if str(t).strip() else " " for t in texts[i:i+batch]]
            out.append(np.asarray(model.encode_text(b, max_length=max_length), dtype=np.float32))
    return np.vstack(out)

# Шаблоны для других моделей (раскомментировать и подставить):
#
def encode_with_e5(model, texts, batch=16):
    # multilingual-e5: тексты-документы с префиксом "passage: ", запросы "query: "
    from sentence_transformers import SentenceTransformer  # model = SentenceTransformer("intfloat/multilingual-e5-large")
    return model.encode(texts, batch_size=batch, normalize_embeddings=True)

def encode_with_bge_m3(model, texts, batch=16):
    # BAAI/bge-m3 — сильный мультиязычный текстовый энкодер
    return model.encode(texts, batch_size=batch, normalize_embeddings=True)
#
# def encode_with_siglip(model, processor, texts, batch=16):
#     # SigLIP: ВНИМАНИЕ — лимит текста ~64 токена, длинные блоки обрежутся
#     ...


# ════════════════════════════════════════════════════════════════
# 4. Сравнение нескольких конфигов на одном eval-наборе
# ════════════════════════════════════════════════════════════════
def compare_models(df, evalset, encoders: dict, ks=(1, 5, 10)):
    """
    encoders: {"имя_конфига": callable(texts)->np.ndarray}
    Печатает таблицу метрик. Eval-набор — общая константа для всех.
    """
    pid_order = df["place_id"].tolist()
    corpus_texts = df["text_block"].fillna("").tolist()
    queries = [e["query"] for e in evalset]
    rel = [e["relevant_pid"] for e in evalset]

    results = {}
    for name, enc in encoders.items():
        print(f"\n→ Кодирую конфиг «{name}»...")
        corpus_emb = enc(corpus_texts)
        query_emb  = enc(queries)
        results[name] = evaluate(corpus_emb, pid_order, query_emb, rel, ks)

    # Таблица
    metrics = list(next(iter(results.values())).keys())
    print(f"\n{'Конфиг':<28}" + "".join(f"{m:>12}" for m in metrics))
    print("─" * (28 + 12*len(metrics)))
    for name, m in results.items():
        print(f"{name:<28}" + "".join(f"{m[k]:>12.4f}" for k in metrics))
    return results


# ── Самопроверка метрик ──────────────────────────────────────────
if __name__ == "__main__":
    print("Самопроверка метрик на синтетике:")
    corpus = np.eye(4, dtype=np.float32)
    pids = [100, 101, 102, 103]
    np.random.seed(0)
    queries = np.vstack([corpus[2] + 0.1*np.random.randn(4),
                         corpus[0] + 0.1*np.random.randn(4)]).astype(np.float32)
    res = evaluate(corpus, pids, queries, [102, 100])
    print("  ", res)
    assert res["recall@1"] == 1.0 and res["mrr@10"] == 1.0, "метрики сломаны!"
    print("  ✅ Метрики работают корректно")