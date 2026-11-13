#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
calc_calib_kappa.py — согласие человек ↔ llama-70b на калибровочном якоре.

Джойн оценок человека (data/gold/calibration/human_labels.jsonl) с оценками судьи (judge_cache.jsonl)
по (qid, pid). Страта (A/B) берётся из скрытого ключа data/gold/calibration/calib_200_key.jsonl.

Считает (методология проекта — quadratic-weighted κ, порог доверия 0.6):
  1. quadratic-weighted κ: страт A (headline), страт B (вход в развилку), все 200,
     по стратам запросов (broad/narrow/corner).
  2. матрица спутывания 4×4 (человек × llama).
  3. доля ложных негативов: человек∈{2,3} & llama=0 (особенно человек=3 & llama=0 —
     шли бы в train-позитивы). Считается на страте A (в B по определению llama∈{1,2}).
  4. bootstrap 95% CI для κ — ресэмплинг ПО ЗАПРОСАМ (пары внутри запроса зависимы →
     эффективный n ближе к числу запросов; CI ожидаемо широкий, это честно).

Вывод: results/calib_kappa.json (все κ + CI + матрица + FN + seeds + git + дата) и отчёт в stdout.
Интерпретация — строго в рамках развилки из calibration_plan.md.

Офлайн: без API/GPU/jina/FAISS.

Запуск:            python pipelines/evaluation/calibration/calc_calib_kappa.py
Синтетик-тест:     python pipelines/evaluation/calibration/calc_calib_kappa.py --self-test
"""
import sys, json, argparse, subprocess, datetime, hashlib
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from place_search.core.paths import REPO_ROOT

# ---------------------- параметры (шапка) ----------------------
KEY_FILE   = str(REPO_ROOT / "data/gold/calibration/calib_200_key.jsonl")     # скрытый ключ {qid, pid, stratum, llm_label}
HUMAN_FILE = str(REPO_ROOT / "data/gold/calibration/human_labels.jsonl")      # оценки человека {qid, pid, label, ...}
CACHE      = str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-versatile-groq.jsonl")   # оценки llama-70b (Groq) {q=qid, pid, g}
QUERIES    = str(REPO_ROOT / "data/gold/gold_set/gold_queries.jsonl")   # {qid, query, strata} — для среза по стратам запросов

N_BOOT    = 2000        # итераций бутстрапа
BOOT_SEED = 42          # seed бутстрапа
KAPPA_THRESHOLD = 0.6   # порог доверия судье (методология проекта)


# ════════════════════════════════════════════════════════════════════
# quadratic-weighted κ — тот же расчёт, что 08_llm_judge.cohen_kappa
# (веса (i-j)²/9; max расстояние 3²=9). Локально, без импорта 08 — задача автономна.
# ════════════════════════════════════════════════════════════════════
def quad_kappa(a, b, cats=(0, 1, 2, 3)):
    a, b = np.asarray(a, dtype=int), np.asarray(b, dtype=int)
    n = len(a)
    if n == 0:
        return float("nan")
    k = len(cats)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / ((k - 1) ** 2) for j in cats] for i in cats])
    ra, cb = O.sum(1), O.sum(0)
    E = np.outer(ra, cb) / n
    num = (W * O).sum()
    den = (W * E).sum()
    return 1 - num / den if den > 0 else float("nan")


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


def bootstrap_ci_by_query(records, n_boot, seed):
    """records: list (qid, judge, human). Ресэмплинг ПО ЗАПРОСАМ с возвращением.
    Возвращает (lo, hi, использовано_итераций, доля_вырожденных)."""
    by_q = defaultdict(list)
    for qid, j, h in records:
        by_q[qid].append((j, h))
    qids = list(by_q)
    if len(qids) < 2:
        return float("nan"), float("nan"), 0, 1.0
    rng = np.random.default_rng(seed)
    ks, degen = [], 0
    for _ in range(n_boot):
        sample = rng.choice(len(qids), size=len(qids), replace=True)
        a, b = [], []
        for idx in sample:
            for j, h in by_q[qids[idx]]:
                a.append(j); b.append(h)
        k = quad_kappa(a, b)
        if np.isnan(k):
            degen += 1
        else:
            ks.append(k)
    if not ks:
        return float("nan"), float("nan"), 0, 1.0
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return float(lo), float(hi), len(ks), degen / n_boot


def confusion(judge, human):
    """4×4, строки — человек, столбцы — llama (как в ТЗ: человек × llama)."""
    M = [[0] * 4 for _ in range(4)]
    for j, h in zip(judge, human):
        M[h][j] += 1
    return M


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def git_dirty():
    """Есть ли незакоммиченные правки (тогда git_commit не описывает код полностью)."""
    try:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                             capture_output=True, text=True).stdout
        return bool(out.strip())
    except Exception:
        return None


def file_info(path):
    """{path (от корня репо, если внутри), md5} входного файла."""
    p = Path(path)
    try:
        rel = p.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        rel = str(path)
    return {"path": rel, "md5": hashlib.md5(p.read_bytes()).hexdigest() if p.exists() else None}


def binary_kappa(j, h, thr):
    """Плоская κ Коэна на бинаризации relevant = g≥thr (это решение и гоняет наш eval:
    recall/MAP/precision при rel-threshold). Возвращает (κ, точность). ВАЖНО: при
    перекошенном пуле κ занижается эффектом распространённости → смотреть и точность."""
    a = (np.asarray(j) >= thr).astype(int)
    b = (np.asarray(h) >= thr).astype(int)
    if len(a) == 0:
        return None, None
    po = float(np.mean(a == b))
    pa, pb = a.mean(), b.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
    return round(float(kappa), 4), round(po, 4)


def _corr(j, h):
    """Ранговые/линейная корреляции. Дополняют κ: корр≈κ → шум (не сдвиг);
    корр≫κ → систематический сдвиг при сохранённом порядке. NaN при вырождении."""
    out = {"pearson": None, "spearman": None, "kendall_tau_b": None}
    try:
        from scipy.stats import pearsonr, spearmanr, kendalltau
        a, b = np.array(j), np.array(h)
        if len(a) >= 3 and a.std() > 0 and b.std() > 0:
            out["pearson"] = round(float(pearsonr(a, b)[0]), 4)
            out["spearman"] = round(float(spearmanr(a, b)[0]), 4)
            out["kendall_tau_b"] = round(float(kendalltau(a, b)[0]), 4)
    except Exception:
        pass
    return out


def kappa_block(records, n_boot, seed, bin_thr=2):
    """records: list (qid, judge, human). Возвращает dict с κ (graded+бинарная), корреляциями, n, CI."""
    if not records:
        return {"n": 0, "kappa": None, "ci95": None, "n_queries": 0}
    j = [r[1] for r in records]
    h = [r[2] for r in records]
    lo, hi, used, degen = bootstrap_ci_by_query(records, n_boot, seed)
    bk, bacc = binary_kappa(j, h, bin_thr)
    return {"n": len(records),
            "n_queries": len({r[0] for r in records}),
            "kappa": round(float(quad_kappa(j, h)), 4),
            "binary_kappa": bk, "binary_acc": bacc, "binary_threshold": bin_thr,
            "exact_agree": round(float(np.mean(np.array(j) == np.array(h))), 4),
            "within1": round(float(np.mean(np.abs(np.array(j) - np.array(h)) <= 1)), 4),
            "mean_judge": round(float(np.mean(j)), 4), "mean_human": round(float(np.mean(h)), 4),
            "corr": _corr(j, h),
            "ci95": [round(lo, 4), round(hi, 4)],
            "boot_used": used, "boot_degenerate_frac": round(degen, 3)}


# ════════════════════════════════════════════════════════════════════
# Синтетик-тест: сверка с sklearn, вырожденные случаи бутстрапа
# ════════════════════════════════════════════════════════════════════
def self_test():
    print("=== SELF-TEST κ ===")
    from sklearn.metrics import cohen_kappa_score
    rng = np.random.default_rng(0)

    # 1) идентичные (с вариативностью) → κ=1
    a = rng.integers(0, 4, 200)
    assert abs(quad_kappa(a, a) - 1.0) < 1e-9, "идентичные должны давать κ=1"

    # 2) сверка с sklearn(weights='quadratic') на случайных парах
    for _ in range(5):
        x = rng.integers(0, 4, 300)
        y = rng.integers(0, 4, 300)
        ours = quad_kappa(x, y)
        ref = cohen_kappa_score(x, y, weights="quadratic", labels=[0, 1, 2, 3])
        assert abs(ours - ref) < 1e-9, f"расхождение с sklearn: {ours} vs {ref}"

    # 3) сдвиг на 1 уровень — тоже сверяем со sklearn (число нетривиальное, важно совпадение)
    base = rng.integers(0, 3, 300)
    shifted = base + 1
    assert abs(quad_kappa(base, shifted)
               - cohen_kappa_score(base, shifted, weights="quadratic", labels=[0, 1, 2, 3])) < 1e-9

    # 4) отличие от plain κ (иначе метрика была бы неверной для порядковой шкалы)
    x = np.array([0, 1, 2, 3, 2, 1, 0, 3, 2, 1] * 5)
    y = np.array([1, 2, 3, 3, 1, 0, 0, 2, 3, 2] * 5)
    plain = cohen_kappa_score(x, y, labels=[0, 1, 2, 3])
    assert abs(quad_kappa(x, y) - cohen_kappa_score(x, y, weights="quadratic",
               labels=[0, 1, 2, 3])) < 1e-9
    assert abs(quad_kappa(x, y) - plain) > 1e-3, "quadratic не должна совпадать с plain"

    # 5) bootstrap CI: идентичные с вариативностью по запросам → CI ≈ [1,1]
    recs = [(f"q{i%10}", int(v), int(v)) for i, v in enumerate(rng.integers(0, 4, 200))]
    lo, hi, used, degen = bootstrap_ci_by_query(recs, 500, 1)
    assert used > 0 and lo > 0.99 and hi <= 1.0 + 1e-9, f"CI идентичных не [~1,1]: [{lo},{hi}]"

    # 6) вырожденный: <2 запросов → nan-CI, не падение
    lo2, hi2, used2, _ = bootstrap_ci_by_query([("q0", 1, 1), ("q0", 2, 2)], 100, 1)
    assert np.isnan(lo2) and used2 == 0, "ожидался nan-CI при <2 запросах"

    print("  κ==sklearn(quadratic) на 5 случайных наборах ✅")
    print("  сдвиг-на-1 == sklearn ✅; quadratic ≠ plain ✅")
    print("  bootstrap: идентичные→[~1,1] ✅; <2 запросов→nan без падения ✅")
    print("=== SELF-TEST пройден ===")


def main():
    ap = argparse.ArgumentParser(description="Quadratic-weighted κ человек↔llama на якоре")
    ap.add_argument("--key", default=KEY_FILE)
    ap.add_argument("--human", default=HUMAN_FILE)
    ap.add_argument("--cache", default=CACHE)
    ap.add_argument("--queries", default=QUERIES)
    ap.add_argument("--out", required=True,
                    help="куда писать результат: папка эксперимента, напр. research/experiments/…/results/kappa.json"
                         " (умолчания нет — раньше все прогоны затирали один results/calib_kappa.json)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    ap.add_argument("--bin-threshold", type=int, default=2,
                    help="порог бинаризации для бинарной κ (relevant=g≥N; 2 = как в eval)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    key = {(r["qid"], int(r["pid"])): r for r in read_jsonl(args.key)}
    cache = {(str(r["q"]), int(r["pid"])): int(r["g"]) for r in read_jsonl(args.cache)}
    human = {(r["qid"], int(r["pid"])): int(r["label"]) for r in read_jsonl(args.human)}
    qstrata = {q["qid"]: q.get("strata", "unknown") for q in read_jsonl(args.queries)}

    done = [k for k in key if k in human]
    missing = len(key) - len(done)
    if not done:
        sys.exit("[!] Нет размеченных пар (human_labels пуст). Сначала прогони annotate_calib.py.")
    if missing:
        print(f"[i] Размечено {len(done)}/{len(key)} пар (не хватает {missing} — считаю по готовым)")

    # (qid, judge, human) с проверкой наличия оценки судьи
    def recs(keys):
        out = []
        for k in keys:
            if k not in cache:
                continue
            out.append((k[0], cache[k], human[k]))
        return out

    A_keys = [k for k in done if key[k]["stratum"] == "A"]
    B_keys = [k for k in done if key[k]["stratum"] == "B"]
    all_recs = recs(done)
    a_recs, b_recs = recs(A_keys), recs(B_keys)

    blocks = {
        "stratum_A_headline": kappa_block(a_recs, args.n_boot, args.boot_seed, args.bin_threshold),
        "stratum_B_boundary": kappa_block(b_recs, args.n_boot, args.boot_seed, args.bin_threshold),
        "all_200": kappa_block(all_recs, args.n_boot, args.boot_seed, args.bin_threshold),
    }
    # срез по стратам запросов
    by_qstrata = {}
    for qs in ("broad", "narrow", "corner"):
        rr = [r for r in all_recs if qstrata.get(r[0]) == qs]
        if rr:
            by_qstrata[qs] = kappa_block(rr, args.n_boot, args.boot_seed, args.bin_threshold)

    # матрица спутывания (все размеченные) — человек × llama
    j_all = [r[1] for r in all_recs]
    h_all = [r[2] for r in all_recs]
    M = confusion(j_all, h_all)

    # ложные негативы — на страте A (в B llama∈{1,2}, по определению FN невозможен)
    fn_pairs = [(r[1], r[2]) for r in a_recs]  # (judge, human)
    rel = [(j, h) for j, h in fn_pairs if h >= 2]
    false_neg = sum(1 for j, h in rel if j == 0)
    strong_fn = sum(1 for j, h in fn_pairs if h == 3 and j == 0)  # шли бы в train-позитивы

    result = {
        "date": datetime.date.today().isoformat(),
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "pool": "data/gold/gold_set/legacy_pools/gold_pool_v3_new.jsonl",   # популяция, из которой отобраны 200 пар
        # на чём посчитано (раньше было видно только по имени файла результата)
        "inputs": {k: file_info(v) for k, v in (("key", args.key), ("human", args.human),
                                                ("judge_cache", args.cache), ("queries", args.queries))},
        "seeds": {"boot": args.boot_seed},
        "n_boot": args.n_boot,
        "kappa_threshold": KAPPA_THRESHOLD,
        "kappa": blocks,
        "by_query_strata": by_qstrata,
        "confusion_human_x_llama": M,
        "false_negatives_stratumA": {
            "human_rel_ge2": len(rel),
            "llama0_of_them": false_neg,
            "frac": round(false_neg / max(len(rel), 1), 4),
            "strong_human3_llama0": strong_fn,
        },
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------------------- человекочитаемый отчёт ----------------------
    def fmt(bl):
        if not bl or bl.get("kappa") is None:
            return "нет данных"
        ci = bl["ci95"]; c = bl.get("corr", {})
        sp = c.get("spearman")
        corr = f" ρ={sp:.3f}" if sp is not None else ""
        bk = bl.get("binary_kappa")
        binp = (f" | bκ≥{bl['binary_threshold']}={bk:.3f}(acc{bl['binary_acc']:.0%})"
                if bk is not None else "")
        return (f"κ={bl['kappa']:.3f} CI[{ci[0]:.3f},{ci[1]:.3f}]{corr}{binp}  "
                f"n={bl['n']}(q{bl['n_queries']}); точн={bl['exact_agree']:.0%},±1={bl['within1']:.0%}")

    print("\n" + "=" * 72)
    print("КАЛИБРОВКА: человек ↔ llama-70b (quadratic-weighted κ)")
    print("=" * 72)
    print(f"  Страт A (headline)  : {fmt(blocks['stratum_A_headline'])}")
    print(f"  Страт B (boundary)  : {fmt(blocks['stratum_B_boundary'])}   ← вход в развилку")
    print(f"  Все 200             : {fmt(blocks['all_200'])}")
    if by_qstrata:
        print("  По стратам запросов :")
        for qs, bl in by_qstrata.items():
            print(f"    {qs:7s}: {fmt(bl)}")
    print("\n  Матрица (строки — человек, столбцы — llama):")
    print("           llama:0   1   2   3")
    for h in range(4):
        print(f"    чел:{h}   {[M[h][j] for j in range(4)]}")
    fnb = result["false_negatives_stratumA"]
    print(f"\n  Ложные негативы (страт A): человек≥2 & llama=0 = "
          f"{fnb['llama0_of_them']}/{fnb['human_rel_ge2']} = {fnb['frac']:.1%}"
          f"  (из них человек=3 & llama=0: {fnb['strong_human3_llama0']})")

    # развилка (строго по calibration_plan.md, вывод не за её пределы)
    bB = blocks["stratum_B_boundary"]
    print("\n  РАЗВИЛКА (по calibration_plan.md):")
    if bB.get("kappa") is None:
        print("    страт B не размечен — вывод отложен")
    else:
        lo, hi = bB["ci95"]
        if lo > KAPPA_THRESHOLD:
            print(f"    boundary-κ CI полностью > {KAPPA_THRESHOLD} → судья легитимен, таблица на llama-70b.")
        elif hi < KAPPA_THRESHOLD:
            print(f"    boundary-κ CI полностью < {KAPPA_THRESHOLD} → пересчитать порядок арок на "
                  f"human-подмножестве, приросты пометить неподтверждёнными.")
        else:
            print(f"    CI пересекает {KAPPA_THRESHOLD} (точка {bB['kappa']:.3f}) → неоднозначно, "
                  f"нужен больший якорь (это НЕ провал).")
    print(f"\n[✓] Результат: {args.out}")
    print("=" * 72)


if __name__ == "__main__":
    main()
