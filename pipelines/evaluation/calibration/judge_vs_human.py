#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_vs_human.py — согласие судьи (LLM) с ручным якорем на общих парах.
========================================================================
Ест ЛЮБОЙ judge-кэш (CoT bytext / не-CoT / GLM …) и ручную разметку, считает κ и пр.
Ключ судьи авто-детектится: q=ТЕКСТ (bytext) → ремап в qid через gold_queries.jsonl;
q=qid → как есть. Ручной якорь — {qid, pid, label|g}.

Можно передать НЕСКОЛЬКО кэшей: тогда все метрики считаются на пересечении
(человек ∩ кэш1 ∩ кэш2 …) → честное сравнение (напр. CoT vs не-CoT на ОДНИХ парах).

Метрики: exact(0-3), quadratic κ, Spearman ρ, binary agree @g≥thr, binary Cohen κ,
средний сдвиг (судья−человек), матрица 4×4 (строка=человек, столбец=судья).

Пример:
  python pipelines/evaluation/calibration/judge_vs_human.py \
      --judge judge_gold_qwen72b_cot_bytext.jsonl judge_cache_goldcrit_qwen72b.jsonl \
      --human data/gold/calibration/human_labels_rich.jsonl --queries data/gold/gold_set/gold_queries.jsonl
"""
import json, argparse, sys
from pathlib import Path
from collections import Counter

from pipelines.evaluation.calibration.judge_agreement import quad_kappa, exact_agree, binary_agree, confusion, K
from place_search.core.paths import REPO_ROOT


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b); n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va = sum((x - ma) ** 2 for x in ra) ** 0.5
    vb = sum((y - mb) ** 2 for y in rb) ** 0.5
    return cov / (va * vb) if va * vb else float("nan")


def cohen_bin(a, b, thr):
    A = [1 if x >= thr else 0 for x in a]; B = [1 if y >= thr else 0 for y in b]; n = len(a)
    po = sum(1 for x, y in zip(A, B) if x == y) / n
    p1, q1 = sum(A) / n, sum(B) / n
    pe = p1 * q1 + (1 - p1) * (1 - q1)
    return (po - pe) / (1 - pe) if pe != 1 else (1.0 if po == 1 else 0.0)


def load_judge(path, t2q, human_qids):
    """{(qid,pid): g}. q=ТЕКСТ → ремап в qid; q=qid → как есть."""
    d, textkey = {}, False
    for l in open(path, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        r = json.loads(l)
        q = r["q"]
        if q in t2q:
            qid = t2q[q]; textkey = True
        else:
            qid = q                      # уже qid (или неизвестный текст → пусть не сойдётся)
        d[(qid, int(r["pid"]))] = int(r["g"])
    return d, textkey


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", nargs="+", required=True, help="1+ judge-кэшей (bytext/qid)")
    ap.add_argument("--human", default=str(REPO_ROOT / "data/gold/calibration/human_labels_rich.jsonl"))
    ap.add_argument("--queries", default=str(REPO_ROOT / "data/gold/gold_set/gold_queries.jsonl"), help="для ремапа текст→qid")
    ap.add_argument("--rel-threshold", type=int, default=2)
    ap.add_argument("--no-confusion", action="store_true", help="не печатать матрицы")
    args = ap.parse_args()
    thr = args.rel_threshold

    t2q = {json.loads(l)["query"]: json.loads(l)["qid"]
           for l in open(args.queries, encoding="utf-8") if l.strip()}
    human = {}
    for l in open(args.human, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        r = json.loads(l)
        human[(r["qid"], int(r["pid"]))] = int(r.get("label", r.get("g")))
    hq = {q for q, _ in human}

    judges = []
    for p in args.judge:
        d, tk = load_judge(p, t2q, hq)
        cov = len(set(d) & set(human))
        judges.append((p.split("/")[-1], d))
        print(f"{p.split('/')[-1]:<44} строк {len(d)}  q={'ТЕКСТ→qid' if tk else 'qid'}  покрытие якоря: {cov}/{len(human)}")

    # общее множество: человек ∩ все кэши (честное сравнение на одних парах)
    common = set(human)
    for _, d in judges:
        common &= set(d)
    common = sorted(common)
    print(f"\nобщих пар (человек ∩ {'все ' + str(len(judges)) + ' кэша' if len(judges) > 1 else 'кэш'}): {len(common)}\n")
    if not common:
        raise SystemExit("нет общих пар — сравнивать нечего")

    hb = [human[k] for k in common]
    print(f"распределение человек: " + " ".join(f"{g}:{Counter(hb).get(g,0)}" for g in range(K)))
    for name, d in judges:
        a = [d[k] for k in common]
        print("─" * 62)
        print(f"СУДЬЯ {name}  vs  человек  ({len(common)} пар)")
        print(f"  распределение судья: " + " ".join(f"{g}:{Counter(a).get(g,0)}" for g in range(K)))
        print(f"  exact={exact_agree(a,hb):.3f}  quad-κ={quad_kappa(a,hb):.3f}  Spearman ρ={spearman(a,hb):.3f}")
        print(f"  binary agree@{thr}={binary_agree(a,hb,thr):.3f}  binary Cohen κ@{thr}={cohen_bin(a,hb,thr):.3f}")
        print(f"  сдвиг (судья−человек)={ (sum(a)-sum(hb))/len(a):+.3f}")
        if not args.no_confusion:
            O = confusion(hb, a)          # строка=человек, столбец=судья
            print("  матрица (строка=человек g, столбец=судья g):")
            print("          " + "".join(f"{j:>6}" for j in range(K)))
            for i in range(K):
                print(f"    h={i}: " + "".join(f"{O[i][j]:>6}" for j in range(K)))


if __name__ == "__main__":
    main()
