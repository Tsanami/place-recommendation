#!/usr/bin/env python3
"""
Шаг 9 — RRF-свип: поиск весов/глубины/константы, максимизирующих recall@100.
===========================================================================
Зачем: реранкер переупорядочивает пул, но НЕ поднимает его потолок. Конечный
nDCG ограничен recall@100 (доля запросов, где релевант вообще попал в пул).
Единственный рычаг на потолок — веса RRF, глубина ретрива на модальность и
константа RRF. Этот свип их перебирает на eval_llm.json.

Оптимизация: энкод запроса + FAISS + BM25 НЕ зависят от весов, поэтому
ранжировки каждой модальности считаются ОДИН раз на макс. глубину и кэшируются,
а перебор весов/глубины/константы — чистая python-склейка через тот же
weighted_rrf, что и в проде (результаты переносятся без расхождений).

GPU не обязателен (нужен только энкод ~160 запросов jina; на CPU медленнее,
но работает). Реранкер здесь НЕ участвует — меряем именно потолок пула.

Запуск:
    python scripts/09_rrf_sweep.py --config configs/pipeline.yaml --out rrf_sweep.json
"""
import sys, json, argparse, itertools, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.artifacts import load_context
from src import retrieval as R

# ─────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ СВИПА (всё здесь, не разбросано)
# ─────────────────────────────────────────────────────────────────────
K_MAX        = 300                       # макс. глубина ретрива на модальность (кэш)
RETRIEVAL_KS = [100, 200, 300]           # перебираемая глубина (срез кэша, ≤ K_MAX)
W_SEMANTIC   = [1.0]                      # фикс: важны только ОТНОШЕНИЯ весов
W_FULLTEXT   = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
W_PHOTO      = [0.0, 0.5, 1.0]           # 0.0 = проверить отключение фото-ветки
RRF_C        = [30, 60, 100]                       # константа RRF w/(c+rank); шире: [30, 60, 100]
RECALL_KS    = (10, 100, 150, 200)        # что печатать; 100 — целевой потолок
NDCG_K       = 10
TOP_PRINT    = 15                         # сколько лучших конфигов вывести

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────
# Метрики (single relevant_pid, как в 03_evaluate — тот же прокси)
# ─────────────────────────────────────────────────────────────────────
def _dcg(rels):
    return sum(r / np.log2(i + 2) for i, r in enumerate(rels))

def metrics(ranked_lists, rel, recall_ks=RECALL_KS, ndcg_k=NDCG_K):
    M = {f"recall@{k}": 0.0 for k in recall_ks}
    M[f"ndcg@{ndcg_k}"] = 0.0
    Q = len(rel)
    for ranked, r in zip(ranked_lists, rel):
        rk = ranked.index(r) if r in ranked else 10**9
        for k in recall_ks:
            if rk < k:
                M[f"recall@{k}"] += 1
        if rk < ndcg_k:
            M[f"ndcg@{ndcg_k}"] += _dcg([1 if j == rk else 0 for j in range(ndcg_k)])
    return {m: round(v / Q, 4) for m, v in M.items()}


# ─────────────────────────────────────────────────────────────────────
# Кэш ранжировок: энкод один раз, поиск в text+photo одним вектором + BM25
# ─────────────────────────────────────────────────────────────────────
def cache_rankings(ctx, queries, k_max):
    cache = []
    photo_total = 0
    for i, q in enumerate(queries):
        qv = R.encode_query(ctx, q)                     # один энкод на запрос
        _, sids = ctx.text_index.search(qv, k_max)
        sem = [int(p) for p in sids[0] if p != -1]
        if ctx.photo_mean_index is not None:            # тот же вектор (общее text↔image)
            _, pids = ctx.photo_mean_index.search(qv, k_max)
            pho = [int(p) for p in pids[0] if p != -1]
        else:
            pho = []
        photo_total += len(pho)
        qt = ctx.tokenize(q)                            # BM25 по лемматизированному запросу
        if qt:
            sc = ctx.bm25.get_scores(qt)
            top = np.argsort(sc)[::-1][:k_max]
            ft = [int(ctx.pid_list[p]) for p in top if sc[p] > 0]
        else:
            ft = []
        cache.append({"semantic": sem, "photo": pho, "fulltext": ft})
        if (i + 1) % 50 == 0:
            log.info("закэшировано %d/%d", i + 1, len(queries))
    return cache, photo_total


def fuse(cache, rk, weights, c):
    """Слить закэшированные ранжировки на глубине rk с весами weights и константой c."""
    out = []
    for row in cache:
        rankings = {n: row[n][:rk] for n in ("semantic", "photo", "fulltext")}
        fused = R.weighted_rrf(rankings, weights, k=c)          # тот же фьюжн, что в проде
        out.append([pid for pid, _, _ in fused])
    return out


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--out", default="rrf_sweep.json")
    args = ap.parse_args()

    ctx = load_context(args.config)
    eval_set = json.load(open(ctx.cfg["eval_path"], encoding="utf-8"))
    queries = [e["query"] for e in eval_set]
    rel = [e["relevant_pid"] for e in eval_set]
    log.info("Запросов в eval: %d", len(queries))

    # 1) кэш ранжировок (единственная дорогая часть)
    log.info("Кэширую ранжировки на глубину K_MAX=%d ...", K_MAX)
    cache, photo_total = cache_rankings(ctx, queries, K_MAX)
    photo_active = photo_total > 0
    if not photo_active:
        log.warning("Фото-ветка ПУСТА (нет photo-индекса) → вес photo не влияет; W_PHOTO схлопнут до [0.0]")
    w_photo_grid = W_PHOTO if photo_active else [0.0]

    # 2) базовая линия — текущие веса из конфига (для сравнения с найденным)
    base_w = ctx.cfg["rrf_weights"]
    base_k = ctx.cfg.get("pool_size", 100)
    base = metrics(fuse(cache, base_k, base_w, 60), rel)
    log.info("БАЗА (конфиг weights=%s, k=%d): %s", base_w, base_k, base)

    # 3) свип
    combos = list(itertools.product(RETRIEVAL_KS, W_SEMANTIC, W_FULLTEXT, w_photo_grid, RRF_C))
    log.info("Комбинаций к перебору: %d", len(combos))
    results = []
    for rk, ws, wf, wp, c in combos:
        weights = {"semantic": ws, "fulltext": wf, "photo": wp}
        m = metrics(fuse(cache, rk, weights, c), rel)
        results.append({"retrieval_k": rk, "w_sem": ws, "w_ft": wf, "w_photo": wp,
                        "rrf_c": c, **m})

    # сортировка: сначала recall@100 (потолок), затем ndcg@10 (порядок в топе)
    results.sort(key=lambda r: (r["recall@100"], r[f"ndcg@{NDCG_K}"]), reverse=True)

    # 4) вывод
    hdr = f"{'rk':>4} {'w_sem':>6} {'w_ft':>6} {'w_ph':>6} {'c':>4} | " \
          f"{'r@100':>7} {'r@150':>7} {'r@200':>7} {'r@10':>7} {'ndcg@10':>8}"
    print("\n" + hdr); print("─" * len(hdr))
    for r in results[:TOP_PRINT]:
        print(f"{r['retrieval_k']:>4} {r['w_sem']:>6.2f} {r['w_ft']:>6.2f} {r['w_photo']:>6.2f} "
              f"{r['rrf_c']:>4} | {r['recall@100']:>7.4f} {r['recall@150']:>7.4f} "
              f"{r['recall@200']:>7.4f} {r['recall@10']:>7.4f} {r[f'ndcg@{NDCG_K}']:>8.4f}")
    print("─" * len(hdr))
    print(f"{'БАЗА':>4} {base_w.get('semantic',1):>6.2f} {base_w.get('fulltext',1):>6.2f} "
          f"{base_w.get('photo',1):>6.2f} {'60':>4} | {base['recall@100']:>7.4f} "
          f"{base['recall@150']:>7.4f} {base['recall@200']:>7.4f} {base['recall@10']:>7.4f} "
          f"{base[f'ndcg@{NDCG_K}']:>8.4f}")

    best = results[0]
    dlt = best["recall@100"] - base["recall@100"]
    print(f"\nЛучший по recall@100: {best['recall@100']:.4f} "
          f"(база {base['recall@100']:.4f}, Δ {dlt:+.4f})")
    print(f"  weights = {{semantic:{best['w_sem']}, fulltext:{best['w_ft']}, "
          f"photo:{best['w_photo']}}}, retrieval_k={best['retrieval_k']}, rrf_c={best['rrf_c']}")

    json.dump({"base": {"weights": base_w, "pool_size": base_k, "metrics": base},
               "photo_active": photo_active,
               "grid": {"retrieval_k": RETRIEVAL_KS, "w_semantic": W_SEMANTIC,
                        "w_fulltext": W_FULLTEXT, "w_photo": w_photo_grid, "rrf_c": RRF_C},
               "results": results},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Сохранено: %s (%d конфигов)", args.out, len(results))


if __name__ == "__main__":
    main()