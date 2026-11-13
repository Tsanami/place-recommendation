#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_stability_subset.py — срез judge_tasks_gold.jsonl для замера ШУМА судьи.
============================================================================
Зачем: перед пересудом всех 6700 пар проверить воспроизводимость судьи на дешёвом срезе.
Два теста (см. judge_stability_a100.sbatch + judge_agreement.py):
  • САМО-СОГЛАСИЕ: срез судится 3× при temperature=0 → сколько «дрожит» жадный декодинг
    (в идеале 0; остаток = чистый шум, гасимый агрегацией).
  • ORDER-BIAS: срез с ПЕРЕСТАВЛЕННЫМИ внутри запроса парами судится 1× → меняется ли балл
    от позиции карточки в чанке / состава чанка (систематическое смещение, не шум).

Как судья видит пары (важно для дизайна среза): группирует ПО ЗАПРОСУ, режет на чанки по
--chunk (=8 в CoT). Между запросами карточки в один промпт НЕ попадают. Значит:
  — перестановка имеет смысл ТОЛЬКО внутри запроса;
  — состав чанка меняется лишь если у запроса > chunk кандидатов.
Поэтому берём НЕМНОГО запросов × МНОГО кандидатов (дефолт 10×20 → чанки 8/8/4 на запрос).

Кандидаты — с ШАГОМ по глубине пула (не топ-N): топ пула релевантно-плотный (сплошь 2-3) →
согласие завышено; шаг по рангам 1..pool добавляет 0/1 (граница — там весь шум судьи).

Вход:  judge_tasks_gold.jsonl {qid, query, pid, brief}  (из gold_pool_to_tasks.py)
Выход: <base>.jsonl       — срез, порядок = ранг ретривера (как в проде/полном пересуде)
       <base>_perm.jsonl  — те же пары, порядок перемешан ВНУТРИ запроса (seed, воспроизводимо)

Пример:
  python pipelines/evaluation/calibration/make_stability_subset.py \
      --tasks judge_tasks_gold.jsonl --out-base judge_tasks_gold_200 \
      --n-queries 10 --per-query 20 --seed 42
"""
import json, argparse, random
from collections import OrderedDict


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def pick_indices(n, k):
    """k равномерных индексов из range(n) (включая края). k>=n → все n.
    Дедуп + добор на случай коллизий округления на маленьком n."""
    if k >= n:
        return list(range(n))
    idx = sorted({int(i * n / k) for i in range(k)})
    j = 0
    while len(idx) < k and j < n:          # коллизии округления → добираем ближайшими
        if j not in idx:
            idx.append(j)
        j += 1
    return sorted(idx)[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="judge_tasks_gold.jsonl {qid,query,pid,brief}")
    ap.add_argument("--out-base", default="judge_tasks_gold_200",
                    help="пишет <base>.jsonl (порядок ранга) и <base>_perm.jsonl (перестановка)")
    ap.add_argument("--n-queries", type=int, default=10, help="сколько запросов взять (равномерно)")
    ap.add_argument("--per-query", type=int, default=20,
                    help="кандидатов на запрос (шаг по глубине пула). n_queries*per_query ≈ размер среза")
    ap.add_argument("--seed", type=int, default=42, help="seed перестановки (воспроизводимость)")
    args = ap.parse_args()

    tasks = read_jsonl(args.tasks)
    # группировка по запросу с сохранением порядка файла (= ранг ретривера)
    by_q = OrderedDict()
    for t in tasks:
        by_q.setdefault(t["query"], []).append(t)
    queries = list(by_q.keys())
    print(f"вход: {len(tasks)} пар, {len(queries)} запросов")

    # равномерно выбираем n_queries запросов
    qsel = [queries[i] for i in pick_indices(len(queries), args.n_queries)]

    base_lines, perm_lines = [], []
    rng = random.Random(args.seed)
    total = 0
    print(f"срез: {len(qsel)} запросов × ~{args.per_query} кандидатов (шаг по глубине)")
    for q in qsel:
        items = by_q[q]
        cand = [items[i] for i in pick_indices(len(items), args.per_query)]  # шаг по рангу
        total += len(cand)
        base_lines.extend(cand)                       # порядок ранга (как в проде)
        shuf = cand[:]                                 # копия под перестановку
        rng.shuffle(shuf)                              # ВНУТРИ запроса → регруппирует чанки + двигает позицию
        perm_lines.extend(shuf)
        print(f"  q='{q[:48]}'  пул={len(items)}  взято={len(cand)}")

    def dump(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    base_path = f"{args.out_base}.jsonl"
    perm_path = f"{args.out_base}_perm.jsonl"
    dump(base_path, base_lines)
    dump(perm_path, perm_lines)

    # sanity: одинаковое множество (q,pid), различается только порядок
    kb = {(r["query"], int(r["pid"])) for r in base_lines}
    kp = {(r["query"], int(r["pid"])) for r in perm_lines}
    assert kb == kp, "BUG: множества пар base/perm разошлись"
    print(f"\nзаписано {total} пар:")
    print(f"  {base_path}       (порядок ранга)")
    print(f"  {perm_path}  (перестановка внутри запроса, seed={args.seed})")
    print(f"  множества пар идентичны ✓ (различие только в порядке → чистый order-bias тест)")


if __name__ == "__main__":
    main()
