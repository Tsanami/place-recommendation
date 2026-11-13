#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibrate_judge.py — сравнение двух судей по общим (query, pid) из их кэшей.

Зачем: прежде чем брать модель-судью поменьше (дешевле/быстрее), надо проверить её
согласие с эталоном (70b) на УЖЕ размеченных парах. Особенно для метода pos=3/neg=0:
опасен «впрыск ложных негативов» — эталон считает место релевантным (≥2), а кандидат
ставит 0 → место уедет в hard-негативы и отравит train.

Порог доверия (методология проекта): quadratic κ ≥ 0.6. Плюс смотреть на бимодальность
(разрушенную середину) и на долю ложных негативов/потерянных позитивов. Рядом печатаются
невзвешенная κ (любое расхождение = несогласие; заметно ниже quadratic — не путать при сравнении)
и бинарная κ при пороге релевантности g≥2. --out: те же числа в JSON + md5 входов.

Запуск:
    python pipelines/evaluation/calibration/calibrate_judge.py \
        --ref  judge_cache_train.jsonl \
        --cand judge_cache_train__qwen_qwen3_6_27b.jsonl
"""
import sys, json, argparse, hashlib
from pathlib import Path
from collections import Counter

import numpy as np

# quadratic-weighted каппа — из ядра судьи (тот же расчёт, что для gold-калибровки)
from pipelines.evaluation.judge import judge_core as _J

REL = 2      # порог релевантности g≥2 (как в 07): ложные негативы, бинарная κ


def load_cache(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        out[(r["q"], int(r["pid"]))] = int(r["g"])
    return out


def file_info(path):
    return {"path": str(path), "md5": hashlib.md5(Path(path).read_bytes()).hexdigest()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="judge_cache_train.jsonl", help="эталонный судья (70b)")
    ap.add_argument("--cand", required=True, help="кандидат (модель поменьше)")
    ap.add_argument("--out", default=None, help="JSON с теми же числами и md5 входов (иначе только на экран)")
    args = ap.parse_args()

    ref, cand = load_cache(args.ref), load_cache(args.cand)
    common = sorted(set(ref) & set(cand))
    if not common:
        sys.exit("Нет общих (query, pid) — прогони кандидата на тех же запросах, что и эталон.")

    a = np.array([ref[k] for k in common])    # эталон
    b = np.array([cand[k] for k in common])   # кандидат
    n = len(common)

    kappa = _J.cohen_kappa(a, b)
    kappa_lin = _J.cohen_kappa(a, b, weights="linear")
    kappa_nom = _J.cohen_kappa(a, b, weights=None)
    kappa_bin = _J.cohen_kappa((a >= REL).astype(int), (b >= REL).astype(int), weights=None)
    exact = float((a == b).mean())
    within1 = float((np.abs(a - b) <= 1).mean())
    n_q = len({q for q, _ in common})

    print(f"Пар для сравнения: {n} (запросов: {n_q})")
    print(f"quadratic κ:        {kappa:.3f}   {'✅ ≥0.6' if kappa >= 0.6 else '❌ <0.6 — не доверять'}")
    print(f"невзвешенная κ:     {kappa_nom:.3f}   (linear: {kappa_lin:.3f}; порог 0.6 — для quadratic)")
    print(f"бинарная κ (g≥{REL}):  {kappa_bin:.3f}")
    print(f"точное совпадение:  {exact:.1%}")
    print(f"в пределах ±1:      {within1:.1%}")

    print("\nРаспределение оценок 0-3:")
    dist, extreme = {}, {}
    for name, key, arr in [("эталон", "ref", a), ("кандидат", "cand", b)]:
        d = Counter(int(x) for x in arr)
        share = {g: f"{100*d.get(g,0)/n:.0f}%" for g in range(4)}
        bimodal = (d.get(0, 0) + d.get(3, 0)) / n
        print(f"  {name:9s}: {dict(sorted(d.items()))}  доли={share}  крайних(0+3)={bimodal:.0%}")
        dist[key] = {str(g): d.get(g, 0) for g in range(4)}
        extreme[key] = round(bimodal, 4)

    # Ключевое для метода pos=3/neg=0:
    rel = a >= REL                   # эталон считает релевантным
    false_neg = int(((b == 0) & rel).sum())
    print(f"\n⚠️ Ложные негативы (эталон≥2, кандидат=0): {false_neg}/{int(rel.sum())} "
          f"релевантных = {100*false_neg/max(int(rel.sum()),1):.1f}%  (травят train!)")
    pos = a == 3                     # эталон: сильный позитив
    lost_pos = int(((b != 3) & pos).sum())
    print(f"Потерянные позитивы (эталон=3, кандидат≠3): {lost_pos}/{int(pos.sum())} "
          f"= {100*lost_pos/max(int(pos.sum()),1):.1f}%")

    print("\nМатрица (эталон → кандидат):")
    print("            канд:0    1    2    3")
    for i in range(4):
        row = [int(((a == i) & (b == j)).sum()) for j in range(4)]
        print(f"  эталон:{i}  {row}")

    ok = bool(kappa >= 0.6 and false_neg / max(int(rel.sum()), 1) < 0.1)
    print("\nВердикт:", "МОЖНО брать кандидата" if ok
          else "НЕ брать (низкая κ или много ложных негативов) — оставить 70b / искать другую модель")

    if args.out:
        r4 = lambda x: round(float(x), 4)
        # числа — плоско (их сравнивает tools.experiments compare), распределения и матрица — вложенно
        res = {"n_pairs": n, "n_queries": n_q, "rel_threshold": REL,
               "kappa_quadratic": r4(kappa), "kappa_linear": r4(kappa_lin), "kappa_unweighted": r4(kappa_nom),
               "binary_kappa": r4(kappa_bin), "exact": r4(exact), "within1": r4(within1),
               "extreme_share_ref": extreme["ref"], "extreme_share_cand": extreme["cand"],
               "false_neg": false_neg, "false_neg_of_relevant": int(rel.sum()),
               "false_neg_share": r4(false_neg / max(int(rel.sum()), 1)),
               "lost_pos": lost_pos, "lost_pos_of": int(pos.sum()),
               "lost_pos_share": r4(lost_pos / max(int(pos.sum()), 1)),
               "verdict_ok": ok,
               "distribution": dist,
               "confusion_ref_x_cand": [[int(((a == i) & (b == j)).sum()) for j in range(4)] for i in range(4)],
               "inputs": {"ref": file_info(args.ref), "cand": file_info(args.cand)}}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"→ {args.out}")


if __name__ == "__main__":
    main()
