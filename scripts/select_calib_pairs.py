#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
select_calib_pairs.py — отбор 200 пар (query, place) для калибровочного якоря gold-набора.

Два страта (дизайн зафиксирован в calibration_plan.md, НЕ менять):
  A — 120 пар, равновероятно из ВСЕХ судимых пар пула (headline-κ на рабочем распределении).
  B — 80 пар, равновероятно из подмножества с оценкой судьи g ∈ {1,2} (спорная середина),
      с ИСКЛЮЧЕНИЕМ пар, попавших в A → 200 попарно различных.

Отбор детерминирован (seed_A, seed_B в шапке) → повторный запуск даёт те же 200 пар.

На выход — ДВА файла (разделение обязательно, иначе разметчик увидит метку судьи → якорение):
  data/calib_200.jsonl      — видимое человеку: {qid, pid, query, card}
                              card усечён до того же, что видел LLM (neuro 400, 2 отзыва ×200).
  data/calib_200_key.jsonl  — скрытый ключ: {qid, pid, stratum, llm_label}. НЕ давать разметчику.

Офлайн: только чтение jsonl, без API/GPU/jina/FAISS.

Запуск:            python scripts/select_calib_pairs.py
Синтетик-тест:     python scripts/select_calib_pairs.py --self-test
"""
import sys, json, argparse, random
from pathlib import Path
from collections import Counter, defaultdict

# ---------------------- параметры (шапка, не разбрасывать) ----------------------
POOL     = "outputs_results/gold_pool_v3_new.jsonl"   # популяция пар (все судимы)
CACHE    = "judge_cache.jsonl"                        # оценки llama-70b {q=qid, pid, g}
QUERIES  = "gold_queries.jsonl"                       # {qid, query, strata}
OUT_VIS  = "data/calib_200.jsonl"                     # размечаемый (видимое человеку)
OUT_KEY  = "data/calib_200_key.jsonl"                 # скрытый ключ (страта + метка судьи)

N_A = 120                 # размер страта A
N_B = 80                  # размер страта B
SEED_A = 42               # свой seed на страт A
SEED_B = 43               # свой seed на страт B
BOUNDARY_GRADES = (1, 2)  # «спорная середина» для страта B

# усечение карточки до того, что реально видел LLM-судья (card_brief в 08_llm_judge.py)
GOLD_NEURO_CHARS  = 400
GOLD_REVIEW_CHARS = 200
GOLD_MAX_REVIEWS  = 2


def read_jsonl(path):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                sys.exit(f"Ошибка JSON в {path}, строка {i}: {e}")
    return out


def truncate_card_to_llm_view(card):
    """Усекает карточку до материала, который видел LLM-судья (08.card_brief):
    neurosummary → 400 симв, до 2 отзывов по 200 симв. Файл = что видит человек = что видел LLM."""
    cats = card.get("categories") or []
    if isinstance(cats, str):
        cats = [cats]
    ns = " ".join(str(card.get("neurosummary", "")).split())[:GOLD_NEURO_CHARS]
    revs = []
    for r in (card.get("reviews") or [])[:GOLD_MAX_REVIEWS]:
        revs.append(" ".join(str(r).split())[:GOLD_REVIEW_CHARS])
    return {"title": str(card.get("title", "")).strip(),
            "categories": list(cats), "neurosummary": ns, "reviews": revs}


def load_inputs(pool_path, cache_path, queries_path):
    """Возвращает (population, cache, qtext, qstrata).
    population — список dict {qid, pid, card} только по парам, у которых ЕСТЬ оценка судьи."""
    pool = read_jsonl(pool_path)
    cache = {}
    for r in read_jsonl(cache_path):
        cache[(str(r["q"]), int(r["pid"]))] = int(r["g"])
    qrows = read_jsonl(queries_path)
    qtext = {q["qid"]: q["query"] for q in qrows}
    qstrata = {q["qid"]: q.get("strata", "unknown") for q in qrows}

    population, no_judge, no_query = [], 0, 0
    for r in pool:
        key = (str(r["qid"]), int(r["pid"]))
        if key not in cache:
            no_judge += 1
            continue
        if r["qid"] not in qtext:
            no_query += 1
            continue
        population.append({"qid": r["qid"], "pid": int(r["pid"]), "card": r.get("card") or {}})
    return population, cache, qtext, qstrata, no_judge, no_query


def select(population, cache, n_a, n_b, seed_a, seed_b, boundary_grades):
    """Детерминированный отбор. Возвращает (A, B) — списки ключей (qid, pid).
    A: равновероятно n_a из всей population. B: равновероятно n_b из g∈boundary_grades минус A."""
    keys = sorted((p["qid"], p["pid"]) for p in population)   # канонический порядок до shuffle

    rng_a = random.Random(seed_a)
    ka = keys[:]
    rng_a.shuffle(ka)
    if len(ka) < n_a:
        sys.exit(f"[!] В популяции {len(ka)} пар < N_A={n_a}")
    A = ka[:n_a]
    A_set = set(A)

    boundary = sorted(k for k in keys if k not in A_set and cache[k] in boundary_grades)
    rng_b = random.Random(seed_b)
    rng_b.shuffle(boundary)
    if len(boundary) < n_b:
        sys.exit(f"[!] Boundary-подмножество (g∈{boundary_grades}) минус A = {len(boundary)} < N_B={n_b}")
    B = boundary[:n_b]
    return A, B


def build_records(A, B, pop_by_key, cache):
    """Собирает visible- и key-записи. stratum лежит ТОЛЬКО в key-файле."""
    vis, key = [], []
    for stratum, keys in (("A", A), ("B", B)):
        for k in keys:
            qid, pid = k
            vis.append({"qid": qid, "pid": pid, "card": pop_by_key[k]["card"]})
            key.append({"qid": qid, "pid": pid, "stratum": stratum, "llm_label": cache[k]})
    return vis, key


# ════════════════════════════════════════════════════════════════════
# Синтетик-тест отбора: воспроизводимость, размеры, непересечение, инвариант B
# ════════════════════════════════════════════════════════════════════
def self_test():
    print("=== SELF-TEST отбора ===")
    # фиктивная популяция: 300 пар по 30 запросам, оценки детерминированы
    pop, cache = [], {}
    for qi in range(30):
        qid = f"q{qi:03d}"
        for pi in range(10):
            pid = qi * 100 + pi
            g = (qi + pi) % 4               # равномерно раскидываем 0-3
            pop.append({"qid": qid, "pid": pid, "card": {"title": f"m{pid}"}})
            cache[(qid, pid)] = g
    pop_by_key = {(p["qid"], p["pid"]): p for p in pop}
    n_a, n_b = 40, 20

    A1, B1 = select(pop, cache, n_a, n_b, 42, 43, (1, 2))
    A2, B2 = select(pop, cache, n_a, n_b, 42, 43, (1, 2))
    assert A1 == A2 and B1 == B2, "отбор НЕ воспроизводим при том же seed"
    assert len(A1) == n_a and len(B1) == n_b, "неверные размеры страт"
    assert not (set(A1) & set(B1)), "A и B пересекаются"
    assert all(cache[k] in (1, 2) for k in B1), "в B попала пара с g∉{1,2}"
    # A — из всей популяции: должны встречаться и крайние оценки (0/3), не только 1/2
    ga = Counter(cache[k] for k in A1)
    assert (ga[0] + ga[3]) > 0, "страт A подозрительно без крайних оценок"
    # другой seed → другой набор A (с высокой вероятностью)
    A3, _ = select(pop, cache, n_a, n_b, 7, 43, (1, 2))
    assert A1 != A3, "смена seed_A не изменила выборку"
    print(f"  A: {len(A1)} пар, распределение оценок {dict(sorted(ga.items()))}")
    print(f"  B: {len(B1)} пар, все g∈{{1,2}} ✅; A∩B=∅ ✅; воспроизводимость ✅")
    print("=== SELF-TEST пройден ===")


def main():
    ap = argparse.ArgumentParser(description="Отбор 200 калибровочных пар (2 страта, blind)")
    ap.add_argument("--pool", default=POOL)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--out-vis", default=OUT_VIS)
    ap.add_argument("--out-key", default=OUT_KEY)
    ap.add_argument("--n-a", type=int, default=N_A)
    ap.add_argument("--n-b", type=int, default=N_B)
    ap.add_argument("--seed-a", type=int, default=SEED_A)
    ap.add_argument("--seed-b", type=int, default=SEED_B)
    ap.add_argument("--self-test", action="store_true", help="прогнать синтетик-тест и выйти")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    population, cache, qtext, qstrata, no_judge, no_query = load_inputs(
        args.pool, args.cache, args.queries)
    print(f"[i] Популяция: {len(population)} судимых пар "
          f"(пропущено без оценки судьи: {no_judge}, без запроса: {no_query})")
    dist = Counter(cache[(p["qid"], p["pid"])] for p in population)
    n = sum(dist.values())
    print(f"[i] Распределение оценок популяции: "
          f"{{{', '.join(f'{k}:{dist[k]/n:.0%}' for k in sorted(dist))}}}")

    A, B = select(population, cache, args.n_a, args.n_b,
                  args.seed_a, args.seed_b, BOUNDARY_GRADES)
    pop_by_key = {(p["qid"], p["pid"]): p for p in population}
    vis, key = build_records(A, B, pop_by_key, cache)

    # инварианты перед записью
    assert len(vis) == args.n_a + args.n_b, "неверное число записей"
    assert len({(r["qid"], r["pid"]) for r in vis}) == len(vis), "дубли пар"
    assert all(kr["llm_label"] in BOUNDARY_GRADES for kr in key if kr["stratum"] == "B"), \
        "в страте B метка вне {1,2}"
    assert not any("llm_label" in r or "stratum" in r for r in vis), \
        "УТЕЧКА: метка/страта попала в размечаемый файл"

    Path(args.out_vis).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_vis, "w", encoding="utf-8") as f:
        for r in vis:
            r_out = {"qid": r["qid"], "pid": r["pid"],
                     "query": qtext[r["qid"]],
                     "card": truncate_card_to_llm_view(r["card"])}
            f.write(json.dumps(r_out, ensure_ascii=False) + "\n")
    with open(args.out_key, "w", encoding="utf-8") as f:
        for kr in key:
            f.write(json.dumps(kr, ensure_ascii=False) + "\n")

    # сводка (страты запросов в выборке — для контроля покрытия broad/narrow/corner)
    strata_a = Counter(qstrata[q] for q, _ in A)
    strata_b = Counter(qstrata[q] for q, _ in B)
    print(f"[✓] Записано: {args.out_vis} ({len(vis)} видимых), {args.out_key} ({len(key)} ключей)")
    print(f"    Страт A: {len(A)} пар; страты запросов {dict(strata_a)}")
    print(f"    Страт B: {len(B)} пар; страты запросов {dict(strata_b)}")
    print(f"    llm_label в A: {dict(sorted(Counter(cache[k] for k in A).items()))}")
    print(f"    llm_label в B: {dict(sorted(Counter(cache[k] for k in B).items()))} (должно быть {{1,2}})")


if __name__ == "__main__":
    main()
