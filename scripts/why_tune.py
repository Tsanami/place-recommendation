# -*- coding: utf-8 -*-
"""
why_tune.py — подбор порога WHY_MIN_SCORE и глазная проверка «Почему подходит».
==============================================================================
Печатает для набора gold-запросов топ-K мест выдачи, все КАНДИДАТЫ-фрагменты со скорами
(косинус jina + бонус за леммы) и то, что при текущем пороге реально попадёт в поле `why`.
В конце — таблица «порог → доля мест с пустым why / сколько фрагментов на место» по СЕТКЕ
порогов: порог выбирается по ней, а не на глаз.

Запуск (из корня репо):
    python scripts/why_tune.py                       # 8 запросов × топ-5, полная таблица
    python scripts/why_tune.py --topk 3 --quiet      # только сводка по порогам
    python scripts/why_tune.py --queries "своя строка" "ещё одна"

NB: на MPS реранкер живёт на CPU и один запрос идёт десятки секунд — для подбора порога
реранкер не нужен, поэтому по умолчанию берём выдачу РЕТРИВЕРА (--rerank включит каскад).
"""
import os
import sys
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import src.service as svc
from src.service import items, judge_view, resources, why as W

# 8 запросов ДОСЛОВНО из gold: broad / narrow / сленг / опечатки — как просили в проверке
QUERIES = [
    "тихая спешелти кофейня поработать с ноутом",          # narrow, «рабочий» сценарий
    "парки для прогулки с собакой",                        # broad + удобство
    "где крутят самую годную шавуху",                      # сленг (corner)
    "вегитерианская еда без меса",                         # опечатки (corner)
    "ресторан для свидания с панорамным видом на ночной город",   # narrow, вид
    "бары с разливным пивом и настолками у метро",         # narrow, несколько удобств
    "музей современного искусства с бесплатным входом",    # narrow, культура
    "камерный бар с авторскими коктейлями без вывески",    # narrow, вайб
]
GRID = (0.34, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.55)   # сетка порогов для сводки


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", nargs="*", default=QUERIES)
    ap.add_argument("--topk", type=int, default=5, help="мест на запрос")
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--rerank", action="store_true", help="считать по выдаче реранкера (медленно на CPU/MPS)")
    ap.add_argument("--reranker", default="v3-glm")
    ap.add_argument("--quiet", action="store_true", help="без подробных таблиц по местам")
    ap.add_argument("--dump", default=None, help="сохранить скоры кандидатов в JSON (сводку можно "
                                                 "собрать по нескольким прогонам: --summary a.json b.json)")
    ap.add_argument("--summary", nargs="*", default=None, help="только сводка по сохранённым дампам")
    args = ap.parse_args()

    if args.summary:                      # оффлайн-сводка по дампам (без моделей)
        import json
        rows = []
        for f in args.summary:
            rows += json.load(open(f, encoding="utf-8"))
        return summarize(rows)

    svc.boot()
    from src import retrieval as R
    print(f"порог сейчас: WHY_MIN_SCORE={W.WHY_MIN_SCORE} | бонус за лемму {W.WHY_LEMMA_BONUS} "
          f"(макс {W.WHY_LEMMA_BONUS_MAX}) | кандидатов/место {W.WHY_CAND_PER_PLACE}\n")

    all_scored, lat = [], []
    for q in args.queries:
        if args.rerank:
            d = svc.cascade_data(q, args.reranker, args.pool, args.topk)
            pids = [it["pid"] for it in d["reranked"]]
        else:
            pids = R.rank_for_query(resources.CTX, q, mode="all", k=args.pool)[:args.topk]
        t = time.perf_counter()
        scored = W.scored(q, pids)
        lat.append((time.perf_counter() - t) * 1000)
        all_scored.append((q, pids, scored))

        if args.quiet:
            continue
        print("=" * 108)
        print(f"ЗАПРОС: «{q}»   (латентность why: {lat[-1]:.0f} мс на {len(pids)} мест)")
        for rank, pid in enumerate(pids, 1):
            r = items.meta(pid)
            title = str(r.get("title", "?")) if r is not None else "?"
            why, _ = W.select(scored.get(int(pid), []))
            print(f"\n  #{rank} {title}  (pid={pid})")
            for sc, cos, f in scored.get(int(pid), [])[:6]:
                mark = "→" if f["text"][:40] in " ".join(why)[:400] or any(
                    w.startswith(f["text"][:40]) for w in why) else " "
                print(f"     {mark} {sc:.3f} (cos {cos:.3f}) [{f['source']:7}] {f['text'][:78]}")
            print(f"     WHY = {why if why else '— пусто —'}")
        print()

    def _title(pid):
        r = items.meta(pid)
        return "" if r is None else str(r.get("title", ""))

    rows = [{"query": q, "pid": int(pid), "title": _title(pid),
             "g": (judge_view.grades_for(q) or {}).get(int(pid)),
             "cands": [{"score": round(sc, 4), "cos": round(cos, 4), "source": f["source"],
                        "text": f["text"]} for sc, cos, f in scored.get(int(pid), [])]}
            for q, pids, scored in all_scored for pid in pids]
    if args.dump:
        import json
        json.dump(rows, open(args.dump, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"дамп скоров: {args.dump} ({len(rows)} мест)")
    print(f"\nлатентность why: медиана {sorted(lat)[len(lat)//2]:.0f} мс, макс {max(lat):.0f} мс "
          f"(на {args.topk} мест, {resources.CTX.device})")
    summarize(rows)


def summarize(rows):
    """Сводка по сетке порогов + распределение скоров по источникам (работает и из дампа)."""
    def select(cands, thr):
        """Повторяет why.select на сырых скорах дампа (порог, кап тегов, дедуп не нужен)."""
        out, tags = [], 0
        for c in cands:
            if c["score"] < thr:
                break
            if c["source"] != "review":
                if tags >= W.WHY_MAX_TAG_FRAGMENTS:
                    continue
                tags += 1
            out.append(c)
            if len(out) >= W.WHY_MAX_FRAGMENTS:
                break
        return out

    rel = [r for r in rows if r.get("g") is not None and r["g"] >= 2]
    irr = [r for r in rows if r.get("g") is not None and r["g"] <= 1]
    print("=" * 108)
    print(f"ПОДБОР ПОРОГА ({len(rows)} мест; с оценкой судьи: релевантных g≥2 — {len(rel)}, "
          f"нерелевантных g≤1 — {len(irr)})\n")
    print("Порог выбираем по РАЗДЕЛЕНИЮ: у релевантных why должен быть, у нерелевантных — пусто\n")
    print(f"{'порог':>6} | {'why=[] всего':>12} | {'why=[] у g>=2':>13} | {'why=[] у g<=1':>13} | "
          f"{'фраг/место':>10} | {'только тег':>10}")
    print("-" * 82)
    for thr in GRID:
        empty = frags = only_tag = 0
        for r in rows:
            sel = select(r["cands"], thr)
            frags += len(sel)
            if not sel:
                empty += 1
            elif all(c["source"] != "review" for c in sel):
                only_tag += 1
        n = len(rows)
        e_rel = sum(1 for r in rel if not select(r["cands"], thr)) / len(rel) if rel else float("nan")
        e_irr = sum(1 for r in irr if not select(r["cands"], thr)) / len(irr) if irr else float("nan")
        print(f"{thr:>6.2f} | {empty/n:>11.0%} | {e_rel:>12.0%} | {e_irr:>12.0%} | "
              f"{frags/n:>10.2f} | {only_tag/n:>9.0%}")

    by_src = {}
    for r in rows:
        for c in r["cands"]:
            by_src.setdefault(c["source"], []).append(c["score"])
    print(f"\n{'источник':>9} | {'n':>5} | {'медиана':>8} | {'p75':>6} | {'макс':>6}")
    print("-" * 46)
    for src, v in sorted(by_src.items(), key=lambda kv: -len(kv[1])):
        v = sorted(v)
        print(f"{src:>9} | {len(v):>5} | {v[len(v)//2]:>8.3f} | {v[int(len(v)*0.75)]:>6.3f} | {v[-1]:>6.3f}")

    for name, grp in (("релевантные g>=2", rel), ("нерелевантные g<=1", irr)):
        top = sorted(r["cands"][0]["score"] for r in grp if r["cands"])
        if top:
            print(f"\nлучший фрагмент места, {name}: медиана {top[len(top)//2]:.3f}, "
                  f"p25 {top[int(len(top)*0.25)]:.3f}, p75 {top[int(len(top)*0.75)]:.3f}, n={len(top)}")

    picked = {}
    for r in rows:
        for c in select(r["cands"], W.WHY_MIN_SCORE):
            picked[c["source"]] = picked.get(c["source"], 0) + 1
    print(f"\nв why при текущем пороге {W.WHY_MIN_SCORE}: " +
          (", ".join(f"{k}={v}" for k, v in sorted(picked.items(), key=lambda kv: -kv[1])) or "пусто"))


if __name__ == "__main__":
    main()
