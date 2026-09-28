#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Шаг 6 — сбор пула кандидатов для разметки gold-набора (v2).

Изменения против v1:
  1. + РЕЖИМЫ С РЕРАНКЕРАМИ: пул глубиной pool_depth из all(RRF) переставляется
     frozen- и ft-реранкером, топ-N каждого добавляется в пул. Без этого gold
     слеп к местам, которые реранкеры поднимают с глубины (а сравнение
     frozen vs ft — главная цель gold).
  2. Полные карточки: neurosummary целиком + до 3 отзывов (не обрубок в 180 симв).
  3. Выход — jsonl под 10_gold_annotate.py (+ gold_queries.jsonl со стратами
     из секций queries.txt: до '___' broad, до '----' narrow, после — corner).
     Разметка в терминале, не в Excel: абсолютные оценки 0-3, блайнд-квота,
     pre-labels, resume.

Запуск:
    python scripts/06_build_gold_pool.py --queries queries.txt \
        --per-source 12 --rerank-top 10 --pool-depth 100

Дальше:
    python scripts/08_llm_judge.py ... (pre-labels на неблайндовых парах)
    python scripts/10_gold_annotate.py
"""
import re, sys, argparse, json, logging
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.artifacts import load_context
from src import retrieval as R

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ---------------------- параметры реранкеров ----------------------
RERANKERS = {
    # found_by-метка : путь/HF-id модели
    "rr_frozen": "BAAI/bge-reranker-v2-m3",
    "rr_ft":     "Tsanami/bge-reranker-msk-ft",   # тег v1
}
MAX_REVIEWS = 3          # отзывов в карточку
MAX_NEUROSUMMARY = 1200  # обрезка описания (полный текст, не 180 симв.)


def read_queries_with_strata(path):
    """queries.txt: секции broad → ('___') → narrow → ('----') → corner."""
    strata_order = ["broad", "narrow", "corner"]
    si, out = 0, []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        if set(line) <= {"_", "-"}:
            si = min(si + 1, len(strata_order) - 1)
            continue
        out.append({"qid": f"g{len(out):03d}", "query": line,
                    "strata": strata_order[si]})
    return out


# Метки секций внутри text_block (собран make_full_dataset.py, порядок фиксирован)
_TB_LABELS = ("Название", "Категории", "Рейтинг", "Описание", "Особенности", "Отзывы", "Метро", "Адрес")
_TB_RE = re.compile(r"^(" + "|".join(_TB_LABELS) + r"):[ \t]*", re.MULTILINE)


def parse_text_block(tb):
    """Разбирает text_block на секции {метка: текст}.
    В фактической схате нет отдельных колонок neurosummary/reviews — они
    лежат внутри text_block ('Описание: ...', 'Отзывы: r1 | r2 | ...')."""
    tb = str(tb or "")
    out, ms = {}, list(_TB_RE.finditer(tb))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(tb)
        out[m.group(1)] = tb[m.end():end].strip()
    return out


def build_card(meta_row):
    """Полная карточка места из метаданных.
    Фактическая схема places_metadata.csv: title, categories, totalScore,
    reviewsCount, address, metro, text_block (neurosummary и отзывы — внутри
    text_block). Фолбэки оставлены на случай смены схемы, но первым идёт
    реальное имя колонки."""
    def col(*names, default=""):
        for n in names:
            v = meta_row.get(n)
            if v is not None and str(v).strip() and str(v).lower() != "nan":
                return v
        return default

    sec = parse_text_block(col("text_block"))

    # neurosummary: отдельной колонки нет → секция 'Описание' (фолбэк — весь text_block)
    ns = str(col("neurosummary", "description") or sec.get("Описание") or col("text_block"))
    ns = " ".join(ns.split())[:MAX_NEUROSUMMARY]

    # reviews: отдельной колонки нет → секция 'Отзывы', отзывы разделены ' | '
    reviews = col("reviews", default=None)
    if isinstance(reviews, str):
        reviews = [r.strip() for r in reviews.replace("||", "\n").split("\n") if r.strip()]
    elif reviews is None:
        reviews = [r.strip() for r in sec.get("Отзывы", "").split(" | ") if r.strip()]
    reviews = [" ".join(str(r).split()) for r in list(reviews)[:MAX_REVIEWS]]

    # categories: колонка 'categories', строка через '; '
    cats = col("categories", default=[])
    if isinstance(cats, str):
        cats = [c.strip() for c in cats.split(";") if c.strip()]

    extra = []
    if col("address"):
        extra.append(f"Адрес: {col('address')}")
    if col("metro"):
        extra.append(f"Метро: {col('metro')}")
    rating = col("totalScore", "rating")               # реальная колонка рейтинга — totalScore
    n_rev = col("reviewsCount", "reviews_count", "n_reviews")
    if rating:
        try:
            extra.append(f"Рейтинг: {float(rating):.1f}" +
                         (f" ({n_rev} отзывов)" if n_rev else ""))
        except (TypeError, ValueError):
            pass

    return {
        "title": str(col("title")),
        "categories": list(cats),
        "neurosummary": ("  ".join(extra) + ("  " if extra else "") + ns).strip(),
        "reviews": reviews,
    }


def parse_rerankers(spec):
    """'tag=path[@revision],tag2=path2' → {tag: path}. Пусто → дефолтный RERANKERS."""
    if not spec:
        return dict(RERANKERS)
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        tag, _, path = item.partition("=")
        tag, path = tag.strip(), path.strip()
        if not tag or not path:
            log.warning("Пропускаю кривой элемент --rerankers: %r (нужно tag=path)", item)
            continue
        out[tag] = path
    return out


def load_rerankers(spec_map):
    """Загрузка реранкеров. Возвращает {метка: scorer(query, docs)->scores}.
    Интерфейс rerank_stage3: load_reranker(name[@rev]) -> (tok, model),
    затем make_rerank_scorer(tok, model) -> scorer."""
    from rerank_stage3 import load_reranker, make_rerank_scorer
    out = {}
    for tag, path in spec_map.items():
        tok, model = load_reranker(path)
        out[tag] = make_rerank_scorer(tok, model)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--queries", required=True, help="txt с запросами и секциями ___/----")
    ap.add_argument("--out-pool", default="gold_pool.jsonl")
    ap.add_argument("--out-queries", default="gold_queries.jsonl")
    ap.add_argument("--per-source", type=int, default=12,
                    help="топ-N из text/bm25/all. 0 = НЕ пулить ретриверы (дозаливка пула "
                         "новыми арками реранкера: их кандидаты уже покрыты старым judge-кэшем, "
                         "а ретривер-онли места в топ-10 реранкера попасть не могут)")
    ap.add_argument("--rerank-top", type=int, default=10, help="топ-N из каждого реранкера")
    ap.add_argument("--pool-depth", type=int, default=100,
                    help="глубина all-пула, подаваемого реранкерам (как в проде)")
    ap.add_argument("--rerankers", default=None,
                    help="'tag=path[@revision],...' — какие реранкеры пулить. Пусто = дефолт "
                         "(rr_frozen+rr_ft). Для честной абляции включать ВСЕ сравниваемые арки, "
                         "напр. rr_glm=Tsanami/bge-reranker-msk-ft@v2-glm")
    ap.add_argument("--max-per-query", type=int, default=0,
                    help="кап кандидатов на запрос. 0 = БЕЗ КАПА (правильный TREC-пулинг: судим "
                         "всё объединение). Кап ломает сравнение систем — прод-глубина задаётся "
                         "отсечкой @10 в метрике, а не усечением пула")
    ap.add_argument("--no-rerank", action="store_true",
                    help="собрать пул без реранкер-режимов (не рекомендуется)")
    ap.add_argument("--full-pool", action="store_true",
                    help="СИСТЕМО-НЕЗАВИСИМЫЙ пул: дампнуть ВЕСЬ rank_for_query(all, k=pool_depth) — "
                         "ровно то, что переупорядочивает любой реранкер. Разметить один раз → "
                         "покрытие 100%% для ЛЮБОЙ арки навсегда (ретривер заморожен). Игнорит "
                         "--per-source/--rerankers/--max-per-query.")
    args = ap.parse_args()

    queries = read_queries_with_strata(args.queries)
    log.info("Запросов: %d; по стратам: %s", len(queries),
             dict(Counter(q["strata"] for q in queries)))
    with open(args.out_queries, "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    ctx = load_context(args.config)
    retriever_sources = ["text", "bm25", "all"]

    rerankers, doc_fn, rerank_pool = {}, None, None
    if not args.no_rerank and not args.full_pool:          # full-pool не нужны реранкеры
        from rerank_stage3 import rerank_pool                # (query, pids, doc_fn, scorer) -> [pid]
        doc_fn = lambda pid: ctx.cards.document(pid, "reranker")   # как в проде (src/place_cards)
        spec = parse_rerankers(args.rerankers)
        log.info("Реранкеры для пулинга (%d): %s", len(spec), spec)
        rerankers = load_rerankers(spec)
    else:
        log.warning("Реранкер-режимы ОТКЛЮЧЕНЫ — gold будет слеп к их топам!")

    INF = 10 ** 9
    n_pairs, n_raw = 0, 0      # n_raw — сколько кандидатов выдали источники ДО дедупа
    with open(args.out_pool, "w", encoding="utf-8") as fout:
        for i, q in enumerate(queries, 1):
            # ── СИСТЕМО-НЕЗАВИСИМЫЙ ПУЛ: весь вход реранкера, один раз, покрывает все арки ──
            if args.full_pool:
                deep = R.rank_for_query(ctx, q["query"], mode="all", k=args.pool_depth)
                if args.max_per_query:          # кап по RRF-рангу (deep уже отсортирован) — контроль стоимости
                    deep = deep[:args.max_per_query]
                seen = set()
                for pid in deep:
                    if pid in seen or pid not in ctx.meta_by_pid.index:
                        continue
                    seen.add(pid)
                    fout.write(json.dumps({
                        "qid": q["qid"], "pid": int(pid), "found_by": "all",
                        "card": build_card(ctx.meta_by_pid.loc[pid]),
                    }, ensure_ascii=False) + "\n")
                    n_pairs += 1; n_raw += 1
                if i % 10 == 0:
                    log.info("  [full-pool] %d/%d запросов, пар: %d", i, len(queries), n_pairs)
                continue
            # pool — словарь по pid ⇒ объединение источников ДЕДУПЛИЦИРУЕТСЯ автоматически:
            # одно место, найденное несколькими системами, остаётся ОДНОЙ записью,
            # а метки источников копятся в set (found_by="all+text+rr_glm").
            pool = {}      # pid -> set(источники)
            rr_rank = {}   # pid -> лучший (мин.) ранг среди РЕРАНКЕР-режимов
            ret_rank = {}  # pid -> лучший ранг среди РЕТРИВЕР-режимов

            # ретривер-режимы (ранг запоминаем только для приоритизации при капе).
            # ВАЖНО: в mode='all' k — глубина НА КАЖДЫЙ источник, фьюжн даёт union ~3k →
            # обязательно резать [:per_source], иначе 'all' один даёт ~36 вместо 12.
            for src in (retriever_sources if args.per_source > 0 else []):
                ranked = R.rank_for_query(ctx, q["query"], mode=src, k=args.per_source)[:args.per_source]
                for rank, pid in enumerate(ranked):
                    pool.setdefault(pid, set()).add(src)
                    ret_rank[pid] = min(ret_rank.get(pid, INF), rank)
                    n_raw += 1

            # реранкер-режимы: глубокий all-пул → переранжировка → топ-N
            if rerankers:
                deep = R.rank_for_query(ctx, q["query"], mode="all", k=args.pool_depth)
                for tag, scorer in rerankers.items():
                    for rank, pid in enumerate(rerank_pool(q["query"], deep, doc_fn, scorer)[:args.rerank_top]):
                        pool.setdefault(pid, set()).add(tag)
                        rr_rank[pid] = min(rr_rank.get(pid, INF), rank)
                        n_raw += 1

            # Прод-каскад показывает небольшой топ РЕ-РАНКА → приоритет: сначала места,
            # поднятые реранкером (по их лучшему реранкер-рангу), затем ретривер-онли.
            # Кап под прод-глубину, чтобы gold размечался на том, что реально видит юзер.
            ordered = sorted(pool, key=lambda p: (rr_rank.get(p, INF), ret_rank.get(p, INF), p))
            if args.max_per_query:
                ordered = ordered[:args.max_per_query]

            for pid in ordered:
                if pid not in ctx.meta_by_pid.index:
                    continue
                rec = {
                    "qid": q["qid"],
                    "pid": int(pid),
                    "found_by": "+".join(sorted(pool[pid])),  # служебное, разметчику не показывается
                    "card": build_card(ctx.meta_by_pid.loc[pid]),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_pairs += 1
            if i % 10 == 0:
                log.info("  %d/%d запросов, пар накоплено: %d", i, len(queries), n_pairs)

    log.info("✅ Пул: %s (%d пар, ~%d на запрос, кап=%s); запросы: %s",
             args.out_pool, n_pairs, n_pairs // max(len(queries), 1),
             args.max_per_query or "нет", args.out_queries)
    log.info("Дедуп: источники выдали %d кандидатов → %d уникальных пар (%.0f%% были дублями "
             "между системами)", n_raw, n_pairs, 100 * (1 - n_pairs / max(n_raw, 1)))
    log.info("Дальше: 08_llm_judge.py (pre-labels) → 10_gold_annotate.py (разметка 0-3).")


if __name__ == "__main__":
    main()