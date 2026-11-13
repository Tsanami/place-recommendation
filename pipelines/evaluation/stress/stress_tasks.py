#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Задачи судье по стресс-набору: только НЕДОСТАЮЩИЕ пары «запрос — место»
=======================================================================
Пары: топ-K выдачи и топ-K ретривера (вариант off), топ-K выдачи с гео (вариант on) и, для
гео-кластера, топ-K «пост-фильтра» (выдача off, оставлены места в радиусе места из запроса —
что дал бы фильтр «рядом» без разбора). Пара уже оценена — не судим повторно:
  * gold-кэш Llama (q=qid, весь пул 100 gold-запросов) — «близнецы» gold судятся ТЕКСТОМ gold;
  * уже сделанный стресс-кэш (q=текст), если есть — resume.
Плюс DRIFT уже оценённых gold-пар (по умолчанию 100, seed): их оценка в новом прогоне против
оценки в gold-кэше = насколько судья воспроизводим в другом составе чанков.

Документ — документ для судьи (src/place_search/documents/place_cards, 2000 симв.; нужен data/reference/aspects_hours_map.csv в CWD).
Выход:
  --out-tasks    {qid, query, pid, brief} — вход pipelines/evaluation/judge/judge_local_kaggle.py
  --out-queries  {qid, query}, уникально по тексту (assert) — для ремапа в sbatch (не обязателен)
  <out-tasks>.meta.json — происхождение и счётчики

Без моделей, секунды: python pipelines/evaluation/stress/stress_tasks.py
"""
import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from place_search.core.paths import REPO_ROOT as ROOT
from place_search.core.paths import REPO_ROOT

DEPTH = 10            # судим топ-10 (метрики стресс-отчёта — @10)
DRIFT_PAIRS = 100     # повторно судимых gold-пар для замера воспроизводимости
SEED = 42


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(s):
    return " ".join(str(s).lower().replace("ё", "е").split())


def haversine_km(a, b):
    la1, lo1 = map(math.radians, a)
    la2, lo2 = map(math.radians, b)
    x = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(x))


def load_geo(path):
    import pandas as pd
    df = pd.read_csv(path, usecols=["place_id", "lat", "lng"])
    return {int(p): (float(a), float(b)) for p, a, b in df.itertuples(index=False)}


def postfilter(run_off_rec, where, geo, depth=DEPTH):
    """Выдача off, в которой оставлены места в near_km от места запроса: так сработал бы
    фильтр радиуса без разбора (пул тот же — 100 мест со всей Москвы)."""
    pts, near = where["points"], where["near_km"]
    out = []
    for it in run_off_rec.get("reranked", []):
        ll = geo.get(int(it["pid"]))
        if ll and min(haversine_km(ll, p) for p in pts) <= near:
            out.append(int(it["pid"]))
            if len(out) >= depth:
                break
    return out


def pairs_for_record(q, runs, geo, depth=DEPTH):
    """{pid} к оценке для одного запроса набора: выдача/ретривер off, выдача on, пост-фильтр (гео)."""
    pids = set()
    off = runs.get(("off", q["qid"]))
    if off and "error" not in off:
        pids |= {int(it["pid"]) for it in off.get("reranked", [])[:depth]}
        pids |= {int(p) for p in off.get("retriever", [])[:depth]}
        where = (q.get("checks") or {}).get("where")
        if where:
            pids |= set(postfilter(off, where, geo, depth))
    on = runs.get(("on", q["qid"]))
    if on and not on.get("same_as_off") and "error" not in on:
        pids |= {int(it["pid"]) for it in on.get("reranked", [])[:depth]}
    return pids


def known_grades(gold_cache, gold_queries, stress_cache):
    """{(норм. текст, pid): g} из gold-кэша (q=qid → текст) и уже сделанного стресс-кэша (q=текст)."""
    qid2text = {r["qid"]: r["query"] for r in read_jsonl(gold_queries)}
    known, gold_pairs = {}, []
    for r in read_jsonl(gold_cache):
        text = qid2text.get(r["q"], r["q"])
        known[(norm(text), int(r["pid"]))] = int(r["g"])
        gold_pairs.append((r["q"], text, int(r["pid"])))
    for r in read_jsonl(stress_cache):
        known.setdefault((norm(r["q"]), int(r["pid"])), int(r["g"]))
    return known, gold_pairs, qid2text


def build_tasks(queries, runs, geo, known, gold_pairs, qid2text, depth=DEPTH,
                drift=DRIFT_PAIRS, seed=SEED, done_bytext=frozenset()):
    """→ (tasks [{qid, query, pid}], queries_out [{qid, query}], stats). brief добавляет main."""
    text2gold = {norm(t): qid for qid, t in qid2text.items()}
    judge_qid, need = {}, defaultdict(set)
    for q in queries:
        jt = q.get("judge_query") or q["query"]
        key = norm(jt)
        judge_qid.setdefault(key, (text2gold.get(key) or q["qid"], jt))
        for pid in pairs_for_record(q, runs, geo, depth):
            if (key, pid) not in known:
                need[key].add(pid)
    tasks = [{"qid": judge_qid[k][0], "query": judge_qid[k][1], "pid": pid}
             for k in sorted(need) for pid in sorted(need[k])]
    # drift: уже оценённые gold-пары запросов, которые есть в наборе (контроль/оригиналы близнецов)
    used_gold = {qid for qid, _ in judge_qid.values() if qid in qid2text}
    cand = sorted({(qid, t, pid) for qid, t, pid in gold_pairs if qid in used_gold
                   and (norm(t), pid) not in done_bytext})
    rnd = random.Random(seed)
    drift_pairs = rnd.sample(cand, min(drift, len(cand))) if drift else []
    tasks += [{"qid": qid, "query": t, "pid": pid, "drift": True} for qid, t, pid in drift_pairs]
    qout, seen_text = [], {}
    for t in tasks:
        k = norm(t["query"])
        if k not in seen_text:
            seen_text[k] = t["qid"]
            qout.append({"qid": t["qid"], "query": t["query"]})
        assert seen_text[k] == t["qid"], f"один текст — два qid: {t['query']!r}"
    assert len({r["qid"] for r in qout}) == len(qout), "один qid — два текста"
    stats = {"pairs_new": sum(len(v) for v in need.values()), "pairs_drift": len(drift_pairs),
             "texts": len(qout), "queries": len(queries)}
    return tasks, qout, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(REPO_ROOT / "data/gold/stress/stress_queries.jsonl"))
    ap.add_argument("--runs", nargs="+", default=[str(REPO_ROOT / "artifacts/evaluation/runs/EXP-026/run_off.jsonl"),
                                                 str(REPO_ROOT / "artifacts/evaluation/runs/EXP-026/run_on.jsonl")])
    ap.add_argument("--gold-cache", default=str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl"))
    ap.add_argument("--gold-queries", default=str(REPO_ROOT / "data/gold/gold_set/gold_queries.jsonl"))
    ap.add_argument("--stress-cache", default=str(REPO_ROOT / "artifacts/evaluation/judge/stress/labels/llama-3.3-70b-awq_cot.bytext.jsonl"),
                    help="уже сделанные оценки стресс-набора (q=текст) — не судим повторно")
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"))
    ap.add_argument("--geo", default=str(REPO_ROOT / "data/reference/geo_map.csv"))
    ap.add_argument("--depth", type=int, default=DEPTH)
    ap.add_argument("--drift", type=int, default=DRIFT_PAIRS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-tasks", required=True, help="выход в папку нового прогона (архив EXP-026 не перезаписываем)")
    ap.add_argument("--out-queries", required=True)
    args = ap.parse_args()

    queries = read_jsonl(args.queries)
    runs = {}
    for path in args.runs:
        for r in read_jsonl(path):
            runs[(r["variant"], r["qid"])] = r
    if not any(v == "off" for v, _ in runs):
        sys.exit("[stress_tasks] нет прогона off — сначала pipelines/evaluation/stress/stress_run.py --variant off")
    gold_n = len(read_jsonl(args.gold_cache))
    if not gold_n:
        sys.exit(f"[stress_tasks] нет gold-кэша {args.gold_cache}: близнецы и контроль судились бы заново")
    known, gold_pairs, qid2text = known_grades(args.gold_cache, args.gold_queries, args.stress_cache)
    if not qid2text:
        sys.exit(f"[stress_tasks] нет {args.gold_queries}: gold-кэш ключуется по qid — не сопоставить с текстом")
    done_bytext = {(norm(r["q"]), int(r["pid"])) for r in read_jsonl(args.stress_cache)}
    geo = load_geo(args.geo)
    tasks, qout, stats = build_tasks(queries, runs, geo, known, gold_pairs, qid2text, args.depth,
                                     args.drift, args.seed, done_bytext)

    from place_search.documents.place_cards import PlaceCards                    # документ для судьи — только отсюда
    cards = PlaceCards.from_csv(args.meta)
    Path(args.out_tasks).parent.mkdir(parents=True, exist_ok=True)
    empty = 0
    with open(args.out_tasks, "w", encoding="utf-8") as f:
        for t in tasks:
            t["brief"] = cards.document(t["pid"], "judge")
            empty += not t["brief"]
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with open(args.out_queries, "w", encoding="utf-8") as f:
        for r in qout:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = dict(stats, doc="judge", depth=args.depth, seed=args.seed, gold_cache=args.gold_cache,
                gold_cache_pairs=gold_n, empty_briefs=empty)
    Path(f"{args.out_tasks}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                                                  encoding="utf-8")
    print(f"[stress_tasks] новых пар {stats['pairs_new']} + drift {stats['pairs_drift']} "
          f"= {len(tasks)} задач, текстов {stats['texts']} → {args.out_tasks}")
    if empty:
        print(f"[stress_tasks] ВНИМАНИЕ: {empty} пустых документов (pid нет в метаданных?)")


if __name__ == "__main__":
    main()
