#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_agreement.py — согласие судьи между прогонами (шумовой пол + order-bias).
================================================================================
Ест bytext-кэши {q, pid, g} (ровно то, что пишет judge_local_kaggle.py; q=ТЕКСТ запроса).
Выравнивание пар по ключу (q, pid) → сравнимо между прогонами одного среза.

Два блока:
  1. САМО-СОГЛАСИЕ (--runs a.jsonl b.jsonl [c.jsonl ...]): N прогонов ОДНОГО среза при temp=0.
       • распределение оценок по прогонам (не сдвинулось ли);
       • % идеально-стабильных пар (все N равны) + разброс max−min по нестабильным;
       • попарно: exact-agreement, quadratic κ, binary(g≥thr) agreement;
       • Fleiss κ (graded 0-3 и binary) по всем N сразу;
       • сколько пар ПЕРЕСКАКИВАЮТ порог g≥thr между прогонами (это и есть шум, видный бинарным метрикам 07).
  2. ORDER-BIAS (--perm perm.jsonl): срез с переставленными парами vs ПЕРВЫЙ прогон (--runs[0]).
       • exact-agreement, quadratic κ, binary; средний сдвиг балла; матрица 4×4 (строка=база, столбец=perm).

Стдлиб-only (κ реализованы вручную) → гоняется на Mac после скачивания прогонов.
--out: те же числа в JSON + md5 входов (для metrics.json эксперимента).
Как читать: exact/κ высоко у пар 1 (шум мал) — хорошо; низко у order-bias — судья позиционно-смещён (плохо).
"""
import argparse
import hashlib
import json
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict

K = 4                                   # шкала 0..3
_QW = [[(i - j) ** 2 / (K - 1) ** 2 for j in range(K)] for i in range(K)]   # квадратичные веса


def load(path):
    """{(q, pid): g} из bytext-кэша {q,pid,g}. Дубли (q,pid) → последний побеждает."""
    d = {}
    for l in open(path, encoding="utf-8"):
        l = l.strip()
        if not l:
            continue
        r = json.loads(l)
        d[(r["q"], int(r["pid"]))] = int(r["g"])
    return d


def confusion(a, b):
    """4×4 O[i][j] = #(rater_a=i, rater_b=j) по спаренным спискам a,b (равной длины)."""
    O = [[0] * K for _ in range(K)]
    for x, y in zip(a, b):
        O[x][y] += 1
    return O


def quad_kappa(a, b):
    """Взвешенная (quadratic) каппа Коэна для двух рейтеров. Идеальное согласие → 1.0.
    Нет разброса у обоих (обе константы) → согласие тривиально → 1.0 (0/0 обрабатываем)."""
    n = len(a)
    if n == 0:
        return float("nan")
    O = confusion(a, b)
    row = [sum(O[i]) for i in range(K)]
    col = [sum(O[i][j] for i in range(K)) for j in range(K)]
    num = sum(_QW[i][j] * O[i][j] for i in range(K) for j in range(K))
    den = sum(_QW[i][j] * row[i] * col[j] / n for i in range(K) for j in range(K))
    if den == 0:                        # нет ожидаемого несогласия → κ не определена
        return 1.0 if num == 0 else 0.0
    return 1.0 - num / den


def fleiss_kappa(items):
    """Fleiss κ по items = [[g_rater1, g_rater2, ...], ...] (одинаковое число рейтеров R).
    Категории K. Возвращает κ (или nan при вырожденной разметке)."""
    N = len(items)
    if N == 0:
        return float("nan")
    R = len(items[0])
    if R < 2:
        return float("nan")
    # n_ij = сколько рейтеров поставили категорию j объекту i
    P = []
    col_tot = [0] * K
    for row in items:
        cnt = [0] * K
        for g in row:
            cnt[g] += 1
        for j in range(K):
            col_tot[j] += cnt[j]
        Pi = (sum(c * c for c in cnt) - R) / (R * (R - 1))
        P.append(Pi)
    P_bar = sum(P) / N
    pj = [col_tot[j] / (N * R) for j in range(K)]
    P_e = sum(p * p for p in pj)
    if 1 - P_e == 0:
        return 1.0 if P_bar == 1.0 else 0.0
    return (P_bar - P_e) / (1 - P_e)


def exact_agree(a, b):
    return sum(1 for x, y in zip(a, b) if x == y) / len(a) if a else float("nan")


def binary_agree(a, b, thr):
    return sum(1 for x, y in zip(a, b) if (x >= thr) == (y >= thr)) / len(a) if a else float("nan")


def file_info(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return {"path": path, "md5": h.hexdigest()}


def _r(x):
    """Число для JSON: 4 знака; nan → None (NaN — не JSON)."""
    return None if x != x else round(x, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="2+ bytext-кэша ОДНОГО среза (само-согласие). Первый — база для --perm.")
    ap.add_argument("--perm", default=None, help="bytext-кэш переставленного среза (order-bias vs runs[0])")
    ap.add_argument("--rel-threshold", type=int, default=2, help="порог бинарной релевантности g≥thr (как в 07)")
    ap.add_argument("--out", default=None,
                    help="JSON с теми же числами, что на экране, и md5 входов (для metrics.json эксперимента)")
    args = ap.parse_args()
    thr = args.rel_threshold

    runs = [load(p) for p in args.runs]
    names = [p.split("/")[-1] for p in args.runs]
    # общий набор пар (пересечение ключей всех прогонов)
    common = set(runs[0])
    for r in runs[1:]:
        common &= set(r)
    common = sorted(common)
    if not common:
        raise SystemExit("нет общих пар (q,pid) между прогонами — сравнивать нечего")
    print(f"прогонов: {len(runs)} | общих пар: {len(common)} "
          f"(из {[len(r) for r in runs]})\n")
    res = {"inputs": {"runs": [file_info(p) for p in args.runs],
                      "perm": file_info(args.perm) if args.perm else None},
           "rel_threshold": thr, "n_common": len(common), "n_per_run": [len(r) for r in runs],
           "distribution": [], "self_agreement": None, "order_bias": None}

    # ── распределение оценок по прогонам
    print("Распределение оценок (по общим парам):")
    for nm, r in zip(names, runs):
        c = Counter(r[k] for k in common)
        dist = " ".join(f"{g}:{c.get(g,0)}" for g in range(K))
        print(f"  {nm:<28} {dist}   релев(g≥{thr}): {sum(c.get(g,0) for g in range(thr,K))}/{len(common)}")
        res["distribution"].append({"run": nm, "counts": {str(g): c.get(g, 0) for g in range(K)}})
    print()

    # ── блок 1: САМО-СОГЛАСИЕ
    print("─" * 62)
    print("САМО-СОГЛАСИЕ (temp=0, один порядок)")
    print("─" * 62)
    per_pair = [[r[k] for r in runs] for k in common]           # [ [g_run1,g_run2,...], ...]
    stable = sum(1 for row in per_pair if len(set(row)) == 1)
    spreads = Counter(max(row) - min(row) for row in per_pair)
    print(f"идеально-стабильных пар (все {len(runs)} равны): {stable}/{len(common)} = {stable/len(common):.1%}")
    print(f"разброс max−min по парам: " + " ".join(f"{d}:{spreads.get(d,0)}" for d in sorted(spreads)))
    # порог-перескоки: пары, где бинарная релевантность g≥thr не одинакова во всех прогонах
    flip = sum(1 for row in per_pair if len(set(g >= thr for g in row)) > 1)
    print(f"перескок порога g≥{thr} (влияет на бинарные метрики 07): {flip}/{len(common)} = {flip/len(common):.1%}")
    sa = {"stable": stable, "stable_share": _r(stable / len(common)),
          "spread": {str(d): spreads[d] for d in sorted(spreads)},
          "threshold_flips": flip, "threshold_flip_share": _r(flip / len(common)),
          "pairwise": [], "fleiss_graded": None, "fleiss_binary": None}
    if len(runs) >= 2:
        print("\nпопарно (exact / quad-κ / binary@%d):" % thr)
        for i, j in combinations(range(len(runs)), 2):
            a = [runs[i][k] for k in common]
            b = [runs[j][k] for k in common]
            print(f"  {names[i]:<24} vs {names[j]:<24}  "
                  f"exact={exact_agree(a,b):.3f}  κ={quad_kappa(a,b):.3f}  bin={binary_agree(a,b,thr):.3f}")
            sa["pairwise"].append({"a": names[i], "b": names[j], "exact": _r(exact_agree(a, b)),
                                   "quad_kappa": _r(quad_kappa(a, b)), "binary": _r(binary_agree(a, b, thr))})
        fk = fleiss_kappa(per_pair)
        fk_bin = fleiss_kappa([[1 if g >= thr else 0 for g in row] for row in per_pair])
        print(f"\nFleiss κ по {len(runs)} прогонам: graded={fk:.3f}  binary@{thr}={fk_bin:.3f}")
        sa["fleiss_graded"], sa["fleiss_binary"] = _r(fk), _r(fk_bin)
    res["self_agreement"] = sa

    # ── блок 2: ORDER-BIAS
    if args.perm:
        pm = load(args.perm)
        base = runs[0]
        keys = sorted(set(base) & set(pm))
        if not keys:
            print("\n[order-bias] нет общих пар между runs[0] и --perm — пропуск")
        else:
            a = [base[k] for k in keys]
            b = [pm[k] for k in keys]
            print("\n" + "─" * 62)
            print(f"ORDER-BIAS: {names[0]} (порядок ранга)  vs  {args.perm.split('/')[-1]} (перестановка)")
            print("─" * 62)
            print(f"общих пар: {len(keys)}")
            print(f"exact={exact_agree(a,b):.3f}  quad-κ={quad_kappa(a,b):.3f}  binary@{thr}={binary_agree(a,b,thr):.3f}")
            shift = sum(y - x for x, y in zip(a, b)) / len(a)
            print(f"средний сдвиг балла (perm − база): {shift:+.3f}  (≈0 → систематического смещения нет)")
            O = confusion(a, b)
            print("матрица 4×4 (строка=база g, столбец=perm g):")
            print("        " + "".join(f"{j:>6}" for j in range(K)))
            for i in range(K):
                print(f"  g={i}: " + "".join(f"{O[i][j]:>6}" for j in range(K)))
            res["order_bias"] = {"base": names[0], "perm": args.perm.split("/")[-1], "n": len(keys),
                                 "exact": _r(exact_agree(a, b)), "quad_kappa": _r(quad_kappa(a, b)),
                                 "binary": _r(binary_agree(a, b, thr)), "mean_shift": _r(shift), "confusion": O}

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"\n→ {args.out}")


if __name__ == "__main__":
    main()
