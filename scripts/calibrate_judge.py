#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calibrate_judge.py — сравнение двух судей по общим (query, pid) из их кэшей.

Зачем: прежде чем брать модель-судью поменьше (дешевле/быстрее), надо проверить её
согласие с эталоном (70b) на УЖЕ размеченных парах. Особенно для метода pos=3/neg=0:
опасен «впрыск ложных негативов» — эталон считает место релевантным (≥2), а кандидат
ставит 0 → место уедет в hard-негативы и отравит train.

Порог доверия (методология проекта): quadratic κ ≥ 0.6. Плюс смотреть на бимодальность
(разрушенную середину) и на долю ложных негативов/потерянных позитивов.

Запуск:
    python scripts/calibrate_judge.py \
        --ref  judge_cache_train.jsonl \
        --cand judge_cache_train__qwen_qwen3_6_27b.jsonl
"""
import sys, json, argparse
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

# quadratic-weighted каппа — берём из 08 (тот же расчёт, что для gold-калибровки)
import importlib.util
_spec = importlib.util.spec_from_file_location("judge08",
        Path(__file__).resolve().parents[1] / "scripts/08_llm_judge.py")
_J = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_J)


def load_cache(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        out[(r["q"], int(r["pid"]))] = int(r["g"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="judge_cache_train.jsonl", help="эталонный судья (70b)")
    ap.add_argument("--cand", required=True, help="кандидат (модель поменьше)")
    args = ap.parse_args()

    ref, cand = load_cache(args.ref), load_cache(args.cand)
    common = sorted(set(ref) & set(cand))
    if not common:
        sys.exit("Нет общих (query, pid) — прогони кандидата на тех же запросах, что и эталон.")

    a = np.array([ref[k] for k in common])    # эталон
    b = np.array([cand[k] for k in common])   # кандидат
    n = len(common)

    kappa = _J.cohen_kappa(a, b)
    exact = float((a == b).mean())
    within1 = float((np.abs(a - b) <= 1).mean())

    print(f"Пар для сравнения: {n} (запросов: {len({q for q, _ in common})})")
    print(f"quadratic κ:        {kappa:.3f}   {'✅ ≥0.6' if kappa >= 0.6 else '❌ <0.6 — не доверять'}")
    print(f"точное совпадение:  {exact:.1%}")
    print(f"в пределах ±1:      {within1:.1%}")

    print("\nРаспределение оценок 0-3:")
    for name, arr in [("эталон", a), ("кандидат", b)]:
        d = Counter(int(x) for x in arr)
        share = {g: f"{100*d.get(g,0)/n:.0f}%" for g in range(4)}
        bimodal = (d.get(0, 0) + d.get(3, 0)) / n
        print(f"  {name:9s}: {dict(sorted(d.items()))}  доли={share}  крайних(0+3)={bimodal:.0%}")

    # Ключевое для метода pos=3/neg=0:
    rel = a >= 2                     # эталон считает релевантным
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

    print("\nВердикт:", "МОЖНО брать кандидата" if (kappa >= 0.6 and false_neg / max(int(rel.sum()), 1) < 0.1)
          else "НЕ брать (низкая κ или много ложных негативов) — оставить 70b / искать другую модель")


if __name__ == "__main__":
    main()
