# -*- coding: utf-8 -*-
"""
make_ranking_metrics_vectors.py — тест-векторы для src/ranking_metrics и его JS-двойника.
=========================================================================================
Векторы — контракт между двумя реализациями одних формул: Python (07, бэкенд демки) и JS
(frontend-html/ranking_metrics.js, офлайн-режим). Ожидаемые значения считает Python-модуль;
pytest проверяет, что модуль их не поменял, а JS-двойник — что совпадает с ними.

Данные синтетические (seed) — реальные оценки судьи в git не лежат. Распределение оценок
как у gold full-pool: {0: 20%, 1: 16%, 2: 30%, 3: 34%}; плюс крайние случаи.
Менять формулы → перегенерировать векторы (и поправить JS-двойник):
    python tests/make_ranking_metrics_vectors.py
"""
import sys
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.ranking_metrics import query_metrics  # noqa: E402

OUT = ROOT / "tests" / "fixtures" / "ranking_metrics_vectors.json"
SEED = 42
GRADE_WEIGHTS = {0: 0.20, 1: 0.16, 2: 0.30, 3: 0.34}


def pool(rng, n=100, weights=GRADE_WEIGHTS):
    pids = rng.sample(range(1, 10000), n)
    grades = rng.choices(list(weights), weights=list(weights.values()), k=n)
    return pids, dict(zip(pids, grades))


def cases():
    rng = random.Random(SEED)
    out = []

    def add(name, ranked, grades, k, threshold=2):
        out.append({"name": name, "ranked": list(ranked), "grades": {str(p): g for p, g in grades.items()},
                    "k": k, "threshold": threshold})

    for s in range(6):
        pids, g = pool(rng)
        shuffled = pids[:]
        rng.shuffle(shuffled)
        ideal = sorted(pids, key=lambda p: -g[p])
        outside = rng.sample(range(10000, 20000), 4)
        mixed = shuffled[:]
        for i, p in zip((0, 2, 9, 30), outside):
            mixed.insert(i, p)
        for k in (1, 5, 10, 100):
            add(f"пул{s}: порядок пула, k={k}", pids, g, k)
            add(f"пул{s}: перемешка, k={k}", shuffled, g, k)
        add(f"пул{s}: идеальный, k=10", ideal, g, 10)
        add(f"пул{s}: места вне пула, k=10", mixed, g, 10)
        add(f"пул{s}: порог 1, k=10", shuffled, g, 10, threshold=1)
        add(f"пул{s}: порог 3, k=10", shuffled, g, 10, threshold=3)

    pids, _ = pool(rng)
    g_low = {p: rng.choice((0, 1)) for p in pids}
    add("R=0: в пуле нет релевантных", pids, g_low, 10)
    add("все оценки 0: идеал graded = 0", pids, {p: 0 for p in pids}, 10)
    one = dict.fromkeys(pids, 0)
    one[pids[37]] = 2
    add("R=1: единственное релевантное на 38-м месте, k=10", pids, one, 10)
    add("R=1: единственное релевантное на 38-м месте, k=100", pids, one, 100)
    add("выдача короче k", pids[:3], {p: 3 for p in pids}, 10)
    add("пустая выдача", [], {p: 2 for p in pids[:5]}, 10)
    add("k больше пула", pids[:20], {p: 2 + (i % 2) for i, p in enumerate(pids[:20])}, 100)
    return out


def main():
    data = []
    for c in cases():
        grades = {int(p): g for p, g in c["grades"].items()}
        c["expected"] = query_metrics(c["ranked"], grades, c["k"], c["threshold"])
        data.append(c)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # по случаю в строку: компактно и читаемо в diff
    head = json.dumps({"generated_by": "tests/make_ranking_metrics_vectors.py", "seed": SEED},
                      ensure_ascii=False)[:-1]
    body = ",\n".join(json.dumps(c, ensure_ascii=False) for c in data)
    OUT.write_text(f'{head}, "cases": [\n{body}\n]}}\n', encoding="utf-8")
    print(f"векторов: {len(data)} → {OUT.relative_to(ROOT)} ({OUT.stat().st_size // 1024} КБ)")


if __name__ == "__main__":
    main()
