#!/usr/bin/env python3
"""
Шаг 7 — оценка на размеченном gold-наборе.
Два входа:
  • CSV (--gold): бинарная метка relevant=1/0 → Recall@k/hit@k/MRR/nDCG@10 (бинарный).
  • LLM-судья (--gold-judge + --gold-queries): оценки 0-3 из judge-кэша 08_llm_judge →
    GRADED nDCG@10 (2^g-1). Путь под LLM-only gold (без ручной разметки, по решению рук-ля).
Гоняет пайплайн (ретривер + опц. реранкер), считает метрики на выдаче каждой системы.

ВАЖНО — каким документом кормим кросс-энкодер (`--doc`):
  • prod (дефолт) — ровно то, что видит БОЕВОЙ путь (app_demo → rerank_stage3.make_doc_fn):
    схлопнутые «Особенности» + подмешанные Часы/Аспекты. Числа предсказывают поведение демки.
  • raw — сырой text_block[:doc_max_chars] (src.retrieval.doc_text). Это формат, на котором арки
    ОБУЧАЛИСЬ (01_build_train_data), поэтому режим нужен для воспроизведения старых таблиц.
Документы расходятся у ~90% мест пула (Часы/Аспекты сдвигают окно, у части мест возвращаются
отзывы) → таблицы, снятые в разных режимах, между собой НЕ сравнимы. Режим пишется в --out.

Запуск:
    # бинарный CSV
    python scripts/07_eval_gold.py --gold gold_pool_labeled.csv --reranker ./bge-reranker-ft
    # graded LLM-метки (06→08→07 без ручных шагов)
    python scripts/07_eval_gold.py --gold-judge judge_gold.jsonl --gold-queries gold_queries.jsonl \
        --reranker Tsanami/bge-reranker-msk-ft
    # то же, но пул из файла — без jina/FAISS/BM25 (для кластера)
    python scripts/07_eval_gold.py --gold-judge ... --gold-queries ... \
        --pool-file gold_pool_full100.jsonl --reranker Tsanami/bge-reranker-msk-ft@v3-glm
"""
import sys, json, math, argparse, logging
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from src.artifacts import load_context
from src import retrieval as R


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def dcg_graded(grades):
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(grades))


def _dcg_lin(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def eval_all(ranked_lists, grade_maps, rel_thr=2, ks=(1, 5, 10), big_k=100):
    """Единая таблица метрик по gold-меткам 0-3.

    graded (по оценкам 0-3, gain 2^g-1) — вторичное: судья надёжен на границе {0,1}|{2,3},
      но шумит внутри 2↔3 (калибровка κ≈0.30) → graded nDCG не подтверждён.
    бинарное (relevant = g≥rel_thr, дефолт 2 = надёжная граница судьи) — основное:
      recall@k, success/hit@k, precision@k, mrr@10, map@10, БИНАРНЫЙ nDCG@k, recall@big_k (потолок).
    Усреднение: graded — по всем Q с оценками; бинарное — по Qr (запросы с ≥1 релевантным).
    Возвращает (metrics dict, Q, Qr, coverage_top10)."""
    a = defaultdict(float)
    Q = Qr = 0
    cov_num = cov_den = 0
    for ranked, gm in zip(ranked_lists, grade_maps):
        if not gm:
            continue
        Q += 1
        # --- graded nDCG@{5,10} ---
        for k in (5, 10):
            gains = [gm.get(p, 0) for p in ranked[:k]]
            idcg = dcg_graded(sorted(gm.values(), reverse=True)[:k])
            a[f"ndcg_graded@{k}"] += dcg_graded(gains) / idcg if idcg > 0 else 0.0
        top10 = ranked[:10]
        cov_num += sum(1 for p in top10 if p in gm); cov_den += len(top10)

        # --- бинарное (relevant = g≥rel_thr) ---
        rel = {p for p, g in gm.items() if g >= rel_thr}
        Rn = len(rel)
        if Rn == 0:
            continue
        Qr += 1
        first = next((i for i, p in enumerate(ranked) if p in rel), None)
        if first is not None and first < 10:
            a["mrr@10"] += 1.0 / (first + 1)
        for k in ks:
            found = sum(1 for p in ranked[:k] if p in rel)
            a[f"recall@{k}"] += found / Rn
            a[f"success@{k}"] += 1.0 if found > 0 else 0.0
        a[f"recall@{big_k}"] += sum(1 for p in ranked[:big_k] if p in rel) / Rn
        for k in (5, 10):
            a[f"precision@{k}"] += sum(1 for p in ranked[:k] if p in rel) / k
            gains = [1 if p in rel else 0 for p in ranked[:k]]
            idcg = _dcg_lin([1] * min(Rn, k))
            a[f"ndcg_bin@{k}"] += _dcg_lin(gains) / idcg if idcg > 0 else 0.0
        ap, hits = 0.0, 0                                   # MAP@10 (усечённый AP)
        for i, p in enumerate(ranked[:10]):
            if p in rel:
                hits += 1
                ap += hits / (i + 1)
        a["map@10"] += ap / min(Rn, 10)

    graded_keys = {f"ndcg_graded@{k}" for k in (5, 10)}
    metrics = {}
    for m, v in a.items():
        denom = Q if m in graded_keys else Qr
        metrics[m] = round(v / denom, 4) if denom else 0.0
    coverage = round(cov_num / cov_den, 3) if cov_den else 0.0
    return metrics, Q, Qr, coverage


def eval_graded(ranked_lists, grade_maps, k=10):
    """graded nDCG@k по LLM-меткам 0-3. grade_maps[i] = {pid: grade} для запроса i.
    Возвращает (ndcg, покрытие) — доля мест из топ-k, у которых ЕСТЬ оценка судьи."""
    tot_ndcg, covered, seen, Q = 0.0, 0, 0, 0
    for ranked, gm in zip(ranked_lists, grade_maps):
        if not gm:
            continue
        Q += 1
        top = ranked[:k]
        gains = [gm.get(p, 0) for p in top]
        ideal = sorted(gm.values(), reverse=True)[:k]
        idcg = dcg_graded(ideal)
        tot_ndcg += dcg_graded(gains) / idcg if idcg > 0 else 0.0
        covered += sum(1 for p in top if p in gm)
        seen += len(top)
    return (round(tot_ndcg / Q, 4) if Q else 0.0,
            round(covered / seen, 3) if seen else 0.0, Q)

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
    """name или name@revision — для сравнения ревизий HF (v1 / v2-bm25gold / v2-glm / v2-qwen)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    rev = None
    if "@" in name:
        name, rev = name.split("@", 1)
    tok = AutoTokenizer.from_pretrained(name, revision=rev)
    model = AutoModelForSequenceClassification.from_pretrained(name, revision=rev).to(device).eval()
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


def make_eval_doc_fn(ctx, mode):
    """Документ места для кросс-энкодера.

    prod — та же функция, что в боевом пути (rerank_stage3.make_doc_fn): схлопнутые «Особенности»
           + Часы/Аспекты из data/aspects_hours_map.csv. Eval предсказывает поведение демки/прода.
    raw  — сырой text_block[:doc_max_chars] (R.doc_text): формат, на котором арки ОБУЧАЛИСЬ.
    """
    max_chars = ctx.cfg.get("doc_max_chars", 1500)
    if mode == "prod":
        from rerank_stage3 import make_doc_fn
        fn = make_doc_fn(ctx.meta_by_pid, max_chars=max_chars)
        _assert_prod_differs(ctx, fn, max_chars)
        return fn
    return lambda pid: R.doc_text(ctx, pid)


def _assert_prod_differs(ctx, fn, max_chars, n=200):
    """prod-документ ОБЯЗАН отличаться от сырого — иначе режим бессмысленен.

    НАСТУПАЛИ: на кластере --doc prod дал таблицу, совпавшую с raw до последнего знака.
    Причина: `compact_text_block` при ненайденных секциях (нет переводов строк / другой формат
    text_block) и пустой карте Часы/Аспекты молча возвращает tb[:max_chars] = РОВНО сырой
    документ. Прогон выглядит успешным, числа правдоподобны, а меряется не то. Проверяем явно."""
    idx = list(ctx.meta_by_pid.index)[:n]
    same = sum(1 for pid in idx
               if str(ctx.meta_by_pid.loc[pid].get("text_block", ""))[:max_chars] == fn(pid))
    if idx and same == len(idx):
        sys.exit(
            f"[FATAL] --doc prod НЕ отличается от raw ни на одном из {len(idx)} мест — "
            f"прод-режим выродился в сырой документ.\n"
            f"        Проверь: (1) data/aspects_hours_map.csv доступен из текущего каталога "
            f"(CWD={Path.cwd()});\n"
            f"        (2) text_block в {getattr(ctx, 'meta_path', 'places_metadata.csv')} содержит "
            f"переводы строк и метки секций («Особенности:», «Отзывы:»).\n"
            f"        Иначе compact_text_block вырождается в tb[:N] и таблица совпадёт с raw.")
    log.info("prod-документ отличается от сырого у %d/%d мест — режим применён",
             len(idx) - same, len(idx))


def load_eval_ctx(args):
    """Контекст для eval. С --pool-file ретривер НЕ нужен (пул заморожен и лежит файлом) →
    грузим только метаданные: на кластере это снимает jina+FAISS+BM25, 669 МБ артефактов
    и конфликт версий transformers (jina требует 4.44)."""
    if not args.pool_file:
        return load_context(args.config)
    import torch
    cfg = {}
    try:
        import yaml
        if Path(args.config).exists():
            cfg = yaml.safe_load(open(args.config, encoding="utf-8")) or {}
    except Exception as e:                       # без конфига работаем на дефолтах — не падаем
        log.warning("Конфиг не прочитан (%s) — дефолты pool_size=100, doc_max_chars=1500", e)
    cfg.setdefault("pool_size", 100)
    cfg.setdefault("doc_max_chars", 1500)
    meta = pd.read_csv(args.meta).set_index("place_id")
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
              else "cpu")
    log.info("Лёгкий контекст (--pool-file): %d мест из %s, device=%s — ретривер не грузится",
             len(meta), args.meta, device)
    return SimpleNamespace(meta_by_pid=meta, cfg=cfg, device=device)


def load_pool_file(path):
    """gold_pool_full100.jsonl → {qid: [pid, ...]} в порядке строк файла.

    Для абляции порядок НЕ важен: реранкер скорит весь пул и пересортирует его целиком,
    поэтому на метрики арок влияет только СОСТАВ пула (он совпадает с тем, что судил судья)."""
    per, seen = defaultdict(list), set()
    for r in read_jsonl(path):
        key = (r["qid"], int(r["pid"]))
        if key in seen:
            continue
        seen.add(key)
        per[r["qid"]].append(int(r["pid"]))
    sizes = {len(v) for v in per.values()}
    log.info("Пул из файла %s: %d запросов, размеры пулов %s", path, len(per), sorted(sizes))
    return per


def run_graded(args):
    """LLM-only путь: graded nDCG@10 по оценкам судьи 0-3 из judge-кэша."""
    if not args.gold_queries:
        sys.exit("--gold-judge требует --gold-queries (qid→query)")
    qid2query = {r["qid"]: r["query"] for r in read_jsonl(args.gold_queries)}
    grade_by_qid = defaultdict(dict)
    for r in read_jsonl(args.gold_judge):
        grade_by_qid[str(r["q"])][int(r["pid"])] = int(r["g"])
    qids = [q for q in qid2query if grade_by_qid.get(q)]
    log.info("Gold (LLM 0-3): %d запросов с оценками", len(qids))

    ctx = load_eval_ctx(args)
    pool_size = ctx.cfg["pool_size"]
    pool_by_qid = load_pool_file(args.pool_file) if args.pool_file else None
    doc_fn = make_eval_doc_fn(ctx, args.doc)
    log.info("Документ для реранкера: %s", "prod (compact + Часы/Аспекты, как в демке)"
             if args.doc == "prod" else "raw (сырой text_block — формат обучения арок)")
    reranker = None
    if args.reranker:
        log.info("Реранкер: %s", args.reranker)
        reranker = load_reranker(args.reranker, ctx.device)

    ranked_lists, grade_maps, missed = [], [], 0
    for qid in qids:
        query = qid2query[qid]
        if pool_by_qid is not None:
            pool = pool_by_qid.get(qid, [])[:pool_size]
            if not pool:
                missed += 1
                continue                     # нет пула для запроса → пропускаем ОБА списка (не рассинхроним)
        else:
            # [:pool_size] ОБЯЗАТЕЛЕН: rank_for_query(all) возвращает union ~3×k, а прод
            # (generate_candidates) реранкует ровно n_candidates=pool_size. Без среза eval
            # реранкует ~300 (не прод-верно) и полный-пул на pool_size не даёт 100% покрытия.
            pool = R.rank_for_query(ctx, query, "all", k=pool_size)[:pool_size]
        if reranker:
            tok, model = reranker
            docs = [doc_fn(p) for p in pool]
            scores = rerank(tok, model, query, docs, ctx.device)
            pool = [pool[i] for i in np.argsort(-scores)]
        ranked_lists.append(pool)
        grade_maps.append(grade_by_qid[qid])
    if missed:
        log.warning("%d запросов без пула в %s — пропущены", missed, args.pool_file)

    m, Q, Qr, coverage = eval_all(ranked_lists, grade_maps, rel_thr=args.rel_threshold)
    tag = f"с реранкером {args.reranker}" if args.reranker else "только ретривер"
    thr = args.rel_threshold
    print(f"\n=== Gold (LLM 0-3): {tag} ===")
    print(f"  документ: {args.doc}"
          f"{' (как в проде/демке)' if args.doc == 'prod' else ' (формат обучения арок)'}"
          f" | пул: {'файл ' + args.pool_file if args.pool_file else 'ретривер'}")
    print(f"  запросов {Q} (с ≥1 релевантным g≥{thr}: {Qr}) | покрытие топ-10 {coverage:.1%}")
    print(f"\n  ОСНОВНЫЕ (бинарно, relevant = g≥{thr} — надёжная граница судьи):")
    print(f"    recall@1/5/10   {m.get('recall@1',0):.4f} / {m.get('recall@5',0):.4f} / {m.get('recall@10',0):.4f}")
    print(f"    success@1/5/10  {m.get('success@1',0):.4f} / {m.get('success@5',0):.4f} / {m.get('success@10',0):.4f}")
    print(f"    precision@5/10  {m.get('precision@5',0):.4f} / {m.get('precision@10',0):.4f}")
    print(f"    mrr@10 / map@10 {m.get('mrr@10',0):.4f} / {m.get('map@10',0):.4f}")
    print(f"    nDCG_bin@5/10   {m.get('ndcg_bin@5',0):.4f} / {m.get('ndcg_bin@10',0):.4f}")
    print(f"    recall@100      {m.get('recall@100',0):.4f}   (потолок ретривера)")
    print(f"\n  ВТОРИЧНОЕ (graded, судья шумит на 2↔3 — НЕ подтверждено):")
    print(f"    nDCG_graded@5/10 {m.get('ndcg_graded@5',0):.4f} / {m.get('ndcg_graded@10',0):.4f}")
    if coverage < 0.9:
        print("\n  [!] покрытие <90%: часть топа реранкера НЕ в gold-пуле (нет оценки → 0).")
        print("      Включи реранкер в пул (06) и досуди (08), иначе метрики занижены.")
    json.dump({"reranker": args.reranker, "rel_threshold": thr,
               # doc/pool_source — иначе через месяц не отличить, в каком режиме снята таблица
               "doc": args.doc, "pool_source": args.pool_file or "retriever",
               "metrics": m, "coverage_top10": coverage, "n_queries": Q, "n_queries_rel": Qr},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Сохранено: %s", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--gold", default=None, help="размеченный CSV (relevant=1/0) — бинарный путь")
    ap.add_argument("--gold-judge", default=None,
                    help="judge-кэш {q=qid,pid,g} от 08_llm_judge — graded путь (LLM-only)")
    ap.add_argument("--gold-queries", default=None, help="gold_queries.jsonl (qid→query) для graded пути")
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--rel-threshold", type=int, default=2,
                    help="порог бинарной релевантности g≥N (дефолт 2 = надёжная граница судьи "
                         "{0,1}|{2,3}; 1 — мягче, 3 — только сильные позитивы)")
    ap.add_argument("--doc", choices=["prod", "raw"], default="prod",
                    help="документ для кросс-энкодера: prod = как в демке/проде (compact_text_block "
                         "+ Часы/Аспекты, дефолт); raw = сырой text_block (формат обучения арок, "
                         "для воспроизведения старых таблиц). Режимы НЕ сравнимы между собой")
    ap.add_argument("--pool-file", default=None,
                    help="замороженный пул {qid,pid} (gold_pool_full100.jsonl) вместо ретрива — "
                         "не требует jina/FAISS/BM25 (кластер). Только для --gold-judge")
    ap.add_argument("--meta", default="vectorized_output/places_metadata.csv",
                    help="метаданные (text_block) — нужны при --pool-file, когда ретривер не грузится")
    ap.add_argument("--out", default="gold_result.json")
    args = ap.parse_args()

    if args.gold_judge:
        return run_graded(args)
    if args.pool_file:
        sys.exit("--pool-file поддержан только для --gold-judge (CSV-путь ключуется текстом запроса, "
                 "а пул — по qid)")
    if not args.gold:
        sys.exit("Укажи --gold (CSV, бинарный) ИЛИ --gold-judge + --gold-queries (LLM-метки, graded)")

    df = pd.read_csv(args.gold)
    df["relevant"] = pd.to_numeric(df["relevant"], errors="coerce").fillna(0).astype(int)
    gold = df[df["relevant"] == 1].groupby("query")["place_id"].apply(set).to_dict()
    queries = sorted(gold.keys())
    log.info("Gold: %d запросов, релевантных пометок: %d", len(queries), int(df["relevant"].sum()))

    ctx = load_context(args.config)
    pool_size = ctx.cfg["pool_size"]
    doc_fn = make_eval_doc_fn(ctx, args.doc)

    reranker = None
    if args.reranker:
        log.info("Реранкер: %s", args.reranker)
        reranker = load_reranker(args.reranker, ctx.device)

    ranked_lists, rel_sets = [], []
    for q in queries:
        pool = R.rank_for_query(ctx, q, "all", k=pool_size)[:pool_size]   # прод-верно: реранкер видит ровно pool_size
        if reranker:
            tok, model = reranker
            docs = [doc_fn(p) for p in pool]
            scores = rerank(tok, model, q, docs, ctx.device)
            pool = [pool[i] for i in np.argsort(-scores)]
        ranked_lists.append(pool)
        rel_sets.append(gold[q])

    m = eval_multi(ranked_lists, rel_sets)
    tag = f"с реранкером {args.reranker}" if args.reranker else "только ретривер"
    print(f"\n=== Gold-набор: {tag} (документ: {args.doc}) ===")
    for k, v in m.items():
        print(f"  {k:<12} {v:.4f}")
    json.dump({"reranker": args.reranker, "doc": args.doc, "metrics": m,
               "n_queries": len(queries)},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
