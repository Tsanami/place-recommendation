#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Прогон стресс-набора через путь демки (place_search.service.cascade_data) — ТОЛЬКО на CUDA (кластер)
========================================================================================
Что видит пользователь демки, то и меряем: ретривер (jina + BM25 + фото, RRF) → пул 100 →
реранкер v3-glm (документ reranker) → дедуп сетевых дублей по названию. why/judge выключены.

Варианты:
  --variant off — как сейчас: запрос целиком (geo=False). Для ВСЕХ запросов набора.
  --variant on  — с разбором «что + где» (geo=True). Запросы, где место не распознано, НЕ гоняются
                  (выдача та же, что off) — пишется запись {same_as_off: true, parsed: null}.

Выход (JSONL, по строке на запрос, дозапись + resume по qid):
  {qid, cluster, variant, query, rerank_query, parsed{where,kind,span,cue,what}|null, geo{...}|null,
   reranked:[{pid, score, dist_geo_km?, geo_mult?}] — ВСЯ переранжированная глубина (≤100),
   top:[{pid, title, categories, rating, reviews_count, address}] — первые 20 для чтения глазами,
   retriever:[pid…] (≤100), timing_ms}

На маке НЕ запускать: jina на MPS валит процесс на длинных сериях (exit 133) — гейт по device.
Запуск — из pipelines/evaluation/stress/stress_a100.sbatch (или вручную из корня репо на CUDA-узле):
  python pipelines/evaluation/stress/stress_run.py --variant off
  python pipelines/evaluation/stress/stress_run.py --variant on
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from place_search.core.paths import REPO_ROOT as ROOT
from place_search.core.paths import REPO_ROOT

DEFAULT_QUERIES = str(REPO_ROOT / "data/gold/stress/stress_queries.jsonl")
DEFAULT_OUT_DIR = "stress_runs"   # относительно CWD; sbatch передаёт --out в папку прогона
DEFAULT_RERANKER = "v3-glm"          # дефолтная арка демки (первая в place_search.service.RERANKERS_UI)
POOL = 100                           # прод-глубина пула
TOPN = 100                           # сохраняем всю переранжированную глубину (нужна для «пост-фильтра»)
TOP_DETAIL = 20                      # карточек с названием/категориями — для чтения глазами


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def compact(d, n_detail=TOP_DETAIL):
    """Ответ cascade_data → компактная запись (без фото/саммари: файл возвращается на мак)."""
    rr = []
    for it in d.get("reranked", []):
        x = {"pid": int(it["pid"]), "score": it.get("score")}
        for k in ("dist_geo_km", "geo_mult"):
            if it.get(k) is not None:
                x[k] = it[k]
        rr.append(x)
    top = [{k: it.get(k) for k in ("pid", "title", "categories", "rating", "reviews_count", "address")}
           for it in d.get("reranked", [])[:n_detail]]
    geo = d.get("geo")
    if geo:
        geo = {k: v for k, v in geo.items() if k != "points"}
    return {"rerank_query": d.get("rerank_query", d.get("query")), "geo": geo,
            "reranked": rr, "top": top,
            "retriever": [int(it["pid"]) for it in d.get("retriever", [])],
            "timing_ms": d.get("timing_ms", {})}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--variant", choices=["off", "on"], required=True)
    ap.add_argument("--queries", default=DEFAULT_QUERIES)
    ap.add_argument("--out", default=None, help=f"по умолчанию {DEFAULT_OUT_DIR}/run_<variant>.jsonl")
    ap.add_argument("--reranker", default=DEFAULT_RERANKER)
    ap.add_argument("--limit", type=int, default=0, help="только первые N запросов (пробный режим)")
    ap.add_argument("--qids", default="", help="только эти qid через запятую (пробный режим: s000,s052,s067)")
    ap.add_argument("--allow-non-cuda", action="store_true",
                    help="разрешить не-CUDA (НЕ на маке: jina на MPS падает на сериях)")
    args = ap.parse_args()

    out = args.out or f"{DEFAULT_OUT_DIR}/run_{args.variant}.jsonl"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    queries = read_jsonl(args.queries)
    if args.qids:
        want = {x.strip() for x in args.qids.split(",") if x.strip()}
        queries = [q for q in queries if q["qid"] in want]
    if args.limit:
        queries = queries[:args.limit]
    done = {r["qid"] for r in read_jsonl(out)}
    todo = [q for q in queries if q["qid"] not in done]
    print(f"[stress_run] {args.variant}: запросов {len(queries)}, уже есть {len(done)}, осталось {len(todo)} → {out}",
          flush=True)
    if not todo:
        return

    import place_search.service as svc
    svc.boot()
    dev = str(getattr(svc.resources.CTX, "device", "?"))
    if dev != "cuda" and not args.allow_non_cuda:
        sys.exit(f"[stress_run] device={dev}: прогон только на CUDA (кластер). На маке jina на MPS "
                 f"валит процесс на длинных сериях (exit 133). Флаг --allow-non-cuda — на свой риск.")
    geo = svc.geo_status()
    if args.variant == "on" and not geo["available"]:
        sys.exit(f"[stress_run] справочник мест не загружен ({geo['reason']}) — вариант on бессмыслен")
    if args.reranker not in svc.RERANKERS_UI:
        sys.exit(f"[stress_run] нет арки {args.reranker}; есть {list(svc.RERANKERS_UI)}")

    t_all = time.perf_counter()
    with open(out, "a", encoding="utf-8") as f:
        for i, q in enumerate(todo, 1):
            rec = {"qid": q["qid"], "cluster": q["cluster"], "variant": args.variant, "query": q["query"]}
            parsed = None
            if args.variant == "on":
                gi = svc.geo_intent(q["query"])
                parsed = gi.to_dict() if gi is not None else None
                rec["parsed"] = parsed
                if parsed is None:                    # место не распознано → выдача = off
                    rec["same_as_off"] = True
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                    continue
            t = time.perf_counter()
            d = svc.cascade_data(q["query"], args.reranker, POOL, TOPN, why=False, judge=False,
                                 geo=(args.variant == "on"))
            if "error" in d:
                rec["error"] = d["error"]
            else:
                rec.update(compact(d))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} | последний {time.perf_counter() - t:.1f} с | "
                      f"всего {time.perf_counter() - t_all:.0f} с", flush=True)
    print(f"[stress_run] готово: {out}", flush=True)


if __name__ == "__main__":
    main()
