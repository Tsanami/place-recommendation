#!/usr/bin/env python3
"""
Шаг 7 — оценка на gold-наборе по оценкам судьи 0-3 (LLM-only gold, по решению рук-ля).
Вход: judge-кэш {q=qid, pid, g} (--gold-judge) + gold_queries.jsonl (--gold-queries).
Гоняет пайплайн (ретривер + опц. реранкер) и считает метрики выдачи модулем src/place_search/ranking_metrics
(те же формулы, что в демке и офлайн-фронте). В --out — средние и метрики каждого запроса
(per_query: для парного теста арок на одних и тех же запросах).
CSV-путь с ручными бинарными метками (--gold) удалён 2026-10: размеченных CSV в проекте нет.

ВАЖНО — каким документом кормим кросс-энкодер (`--doc`, документы — src/place_search/documents/place_cards):
  • reranker (дефолт; до 2026-09-28 назывался prod) — ровно то, что видит БОЕВОЙ путь (демка):
    схлопнутые «Особенности» + подмешанные Часы/Аспекты. Числа предсказывают поведение демки.
  • raw — сырой text_block[:1500]. Это формат, на котором арки v1–v3 ОБУЧАЛИСЬ
    (01_build_train_data), поэтому режим нужен для воспроизведения старых таблиц.
Документы расходятся у ~90% мест пула (Часы/Аспекты сдвигают окно, у части мест возвращаются
отзывы) → таблицы, снятые в разных режимах, между собой НЕ сравнимы. Режим пишется в --out.

Запуск:
    # оценки судьи (06 → судья → 07 без ручных шагов)
    python pipelines/evaluation/gold/07_eval_gold.py --gold-judge judge_gold.jsonl --gold-queries gold_queries.jsonl \
        --reranker Tsanami/bge-reranker-msk-ft
    # то же, но пул из файла — без jina/FAISS/BM25 (для кластера)
    python pipelines/evaluation/gold/07_eval_gold.py --gold-judge ... --gold-queries ... \
        --pool-file gold_pool_full100.jsonl --reranker Tsanami/bge-reranker-msk-ft@v3-glm
"""
import sys, json, argparse, logging, hashlib
from pathlib import Path
from collections import defaultdict
from types import SimpleNamespace

import numpy as np
import pandas as pd
from place_search.artifacts import load_context
from place_search.retrieval import hybrid as R
from place_search.documents.place_cards import PlaceCards, load_extra_map, DEFAULT_EXTRA_MAP
from place_search.ranking_metrics import query_metrics, mean_over_queries   # формулы метрик выдачи
from place_search.core.paths import REPO_ROOT, repo_path, resolve


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


TABLE_KS = (1, 5, 10, 100)      # глубины таблицы; 100 = весь пул (recall@100 — потолок ретривера)


def _table_row(get):
    """Ключи таблицы абляции (как в прежних result.json); get(k, метрика) → значение на глубине k."""
    row = {"ndcg_graded@5": get(5, "ndcg_graded"), "ndcg_graded@10": get(10, "ndcg_graded"),
           "mrr@10": get(10, "mrr")}
    for k in (1, 5, 10):
        row[f"recall@{k}"] = get(k, "recall")
        row[f"success@{k}"] = get(k, "success")
    row["recall@100"] = get(100, "recall")
    for k in (5, 10):
        row[f"precision@{k}"] = get(k, "prec")
        row[f"ndcg_bin@{k}"] = get(k, "ndcg_bin")
    row["map@10"] = get(10, "map")
    return row


def gold_table(qids, ranked_lists, grade_maps, rel_thr=2):
    """Таблица метрик по оценкам 0-3 поверх place_search.ranking_metrics (формулы — там, одни на 07/демку/фронт).

    бинарное (relevant = g≥rel_thr, дефолт 2 = надёжная граница судьи) — основное, усреднено по
      запросам с ≥1 релевантным в пуле (Qr); graded nDCG — вторичное (судья шумит внутри 2↔3),
      усреднено по всем запросам с оценками (Q).
    Возвращает (метрики, Q, Qr, покрытие топ-10, метрики каждого запроса) — последнее для парных
    тестов «арка A vs арка B» на одних и тех же запросах (None = не определено: R = 0)."""
    per_k = {k: [query_metrics(r, g, k, rel_thr) for r, g in zip(ranked_lists, grade_maps)]
             for k in TABLE_KS}
    mean = {k: mean_over_queries(rows) for k, rows in per_k.items()}
    metrics = {key: (round(v, 4) if v is not None else 0.0)
               for key, v in _table_row(lambda k, name: mean[k][name]).items()}
    per_query = [{"qid": q, "total_rel": per_k[10][i]["total_rel"],
                  "metrics": _table_row(lambda k, name, i=i: per_k[k][i][name])}
                 for i, q in enumerate(qids) if per_k[10][i] is not None]
    cov = mean[10]["coverage"]
    return (metrics, mean[10]["queries"], mean[10]["queries_with_relevant"],
            round(cov, 3) if cov is not None else 0.0, per_query)


logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_reranker(name, device):
    """name или name@revision — для сравнения ревизий HF (v1 / v2-bm25gold / v2-glm / v2-qwen)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from place_search.core.revisions import pin
    name = pin(name)                              # ветка → неизменяемый SHA (configs/models.yaml)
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


def make_eval_doc_fn(ctx, kind):
    """Документ места для кросс-энкодера (src/place_search/documents/place_cards; термины — CONTEXT.md).
    reranker — как в демке/проде (схлопнутые «Особенности» + Часы/Аспекты): числа предсказывают демку.
    raw      — сырой text_block[:1500]: формат, на котором арки v1–v3 ОБУЧАЛИСЬ.
    Гейт «обогащённый документ не выродился в сырой» — внутри модуля (падает при первом документе)."""
    return lambda pid: ctx.cards.document(pid, kind)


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
        if resolve(args.config).exists():
            cfg = yaml.safe_load(open(resolve(args.config), encoding="utf-8")) or {}
    except Exception as e:                       # без конфига работаем на дефолтах — не падаем
        log.warning("Конфиг не прочитан (%s) — дефолт pool_size=100", e)
    cfg.setdefault("pool_size", 100)
    meta = pd.read_csv(args.meta).set_index("place_id")
    extra_path = str(repo_path(cfg.get("place_extra_map", DEFAULT_EXTRA_MAP)))   # от корня репо, не от CWD
    cards = PlaceCards(meta, load_extra_map(extra_path), extra_source=extra_path)
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
              else "cpu")
    log.info("Лёгкий контекст (--pool-file): %d мест из %s, device=%s — ретривер не грузится",
             len(meta), args.meta, device)
    return SimpleNamespace(meta_by_pid=meta, cfg=cfg, device=device, cards=cards)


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


def file_info(path):
    """{path, md5} входного файла — чтобы по результату было видно, на чём он посчитан."""
    if not path:
        return None
    p = Path(path)
    return {"path": str(path), "md5": hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None}


def run_graded(args):
    """LLM-only путь: graded nDCG@10 по оценкам судьи 0-3 из judge-кэша."""
    if Path(args.out).exists() and not args.force:
        sys.exit(f"{args.out} уже есть — результат не перезаписываем (новый прогон = новый файл/эксперимент); "
                 f"--force, если осознанно")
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
    log.info("Документ для реранкера: %s", "reranker (compact + Часы/Аспекты, как в демке)"
             if args.doc == "reranker" else "raw (сырой text_block — формат обучения арок)")
    reranker = None
    if args.reranker:
        log.info("Реранкер: %s", args.reranker)
        reranker = load_reranker(args.reranker, ctx.device)

    ranked_lists, grade_maps, used_qids, missed = [], [], [], 0
    for qid in qids:
        query = qid2query[qid]
        if pool_by_qid is not None:
            pool = pool_by_qid.get(qid, [])[:pool_size]
            if not pool:
                missed += 1
                continue                     # нет пула для запроса → пропускаем ОБА списка (не рассинхроним)
        else:
            # pool_size мест — тот же пул, что переупорядочивает реранкер демки (= full-pool gold)
            pool = R.rank_for_query(ctx, query, "all", k=pool_size)
        if reranker:
            tok, model = reranker
            docs = [doc_fn(p) for p in pool]
            scores = rerank(tok, model, query, docs, ctx.device)
            pool = [pool[i] for i in np.argsort(-scores)]
        ranked_lists.append(pool)
        grade_maps.append(grade_by_qid[qid])
        used_qids.append(qid)
    if missed:
        log.warning("%d запросов без пула в %s — пропущены", missed, args.pool_file)

    m, Q, Qr, coverage, per_query = gold_table(used_qids, ranked_lists, grade_maps, rel_thr=args.rel_threshold)
    tag = f"с реранкером {args.reranker}" if args.reranker else "только ретривер"
    thr = args.rel_threshold
    print(f"\n=== Gold (LLM 0-3): {tag} ===")
    print(f"  документ: {args.doc}"
          f"{' (как в проде/демке)' if args.doc == 'reranker' else ' (формат обучения арок)'}"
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
               "metrics": m, "coverage_top10": coverage, "n_queries": Q, "n_queries_rel": Qr,
               "per_query": per_query,           # для парного теста арок по запросам
               # на чём посчитано: оценки судьи (раньше нигде не записывались), запросы, пул, документы
               "inputs": {"gold_judge": file_info(args.gold_judge), "gold_queries": file_info(args.gold_queries),
                          "pool_file": file_info(args.pool_file), "meta": file_info(args.meta if args.pool_file else None),
                          "extra_map": file_info(getattr(ctx.cards, "_extra_source", None))}},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Сохранено: %s", args.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--gold-judge", required=True,
                    help="judge-кэш {q=qid,pid,g} (08 / judge_local_kaggle / judge_glm_zai)")
    ap.add_argument("--gold-queries", required=True, help="gold_queries.jsonl (qid→query)")
    ap.add_argument("--reranker", default=None)
    ap.add_argument("--rel-threshold", type=int, default=2,
                    help="порог бинарной релевантности g≥N (дефолт 2 = надёжная граница судьи "
                         "{0,1}|{2,3}; 1 — мягче, 3 — только сильные позитивы)")
    ap.add_argument("--doc", choices=["reranker", "raw"], default="reranker",
                    help="документ для кросс-энкодера (src/place_search/documents/place_cards): reranker = как в демке/проде "
                         "(+ Часы/Аспекты, дефолт; раньше звался prod); raw = сырой text_block (формат "
                         "обучения арок, для воспроизведения старых таблиц). Режимы НЕ сравнимы между собой")
    ap.add_argument("--pool-file", default=None,
                    help="замороженный пул {qid,pid} (gold_pool_full100.jsonl) вместо ретрива — "
                         "не требует jina/FAISS/BM25 (кластер)")
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"),
                    help="метаданные (text_block) — нужны при --pool-file, когда ретривер не грузится")
    ap.add_argument("--out", default="gold_result.json")
    ap.add_argument("--force", action="store_true", help="перезаписать существующий --out")
    args = ap.parse_args()

    return run_graded(args)


if __name__ == "__main__":
    main()
