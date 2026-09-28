#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gold_pool_to_tasks.py — gold-пул → задачи судьи {qid, query, pid, brief} для любого бэкенда-судьи.
===================================================================================================
Задача судьи = пара «запрос — место» + документ для судьи (CONTEXT.md). Документ строит ТОЛЬКО
выгрузчик (src/place_cards), бэкенды (08 Groq, judge_local_kaggle, judge_glm_zai) читают файл задач —
все судьи получают один и тот же текст, выбор LLM на него не влияет.

  --doc judge (дефолт) — обогащённый документ для судьи (2000 симв: «Особенности» схлопнуты +
                         Часы/Аспекты). На нём размечены gold full-pool и якорь калибровки.
  --doc thin           — исторический тонкий документ (описание + 2 отзыва): для воспроизведения
                         старых кэшей. Раньше читался из поля card пула — теперь строится по pid.

Вход:  gold-пул         {qid, pid[, card]}   (card не нужен)
       gold_queries     {qid, query}
       --meta           places_metadata.csv (+ data/aspects_hours_map.csv из CWD для judge)
Выход: judge_tasks_gold.jsonl {qid, query, pid, brief}

ВАЖНО про ключ кэша: judge_local_kaggle.py пишет кэш с q=<текст запроса>, а 07 читает gold
по qid → в поле `query` кладём ТЕКСТ (его судья видит в промпте), `qid` тащим рядом для
последующего ремапа текст→qid (шаг в judge_gold_qwen72b_a100.sbatch). Тексты уникальны.

Зависимости: pandas. Гоняется на login-узле/Mac, GPU не нужен.

Пример:
  python scripts/gold_pool_to_tasks.py \
      --pool gold_pool_full100.jsonl --queries outputs_results/gold_queries.jsonl \
      --out judge_tasks_gold.jsonl
"""
import json, argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # корень репо → src.textblock
from src.textblock import compact_text_block                    # общая с rerank_stage3.doc_fn (материал = у реранкера)
from src.place_cards import PlaceCards                          # документ для судьи строится только здесь

# DOC_MAX_CHARS дублирует rerank_stage3.DOC_MAX_CHARS (~512 токенов). Держать синхронным:
# судья ДОЛЖЕН видеть ровно то, что скорит реранкер (doc_fn = text_block[:DOC_MAX_CHARS]).
DOC_MAX_CHARS = 1500

# ─────────────────────────────────────────────────────────────────────
# card_brief — ПЕРЕНЕСЕНА ДОСЛОВНО из scripts/08_llm_judge.py (тонкий режим).
# ─────────────────────────────────────────────────────────────────────
GOLD_NEURO_CHARS = 400
GOLD_REVIEW_CHARS = 200
GOLD_MAX_REVIEWS = 2


def card_brief(card):
    parts = [str(card.get("title", "")).strip()]
    cats = card.get("categories") or []
    if isinstance(cats, list):
        cats = "; ".join(str(c) for c in cats)
    if cats:
        parts.append(str(cats))
    ns = " ".join(str(card.get("neurosummary", "")).split())[:GOLD_NEURO_CHARS]
    if ns:
        parts.append(ns)
    for r in (card.get("reviews") or [])[:GOLD_MAX_REVIEWS]:
        r = " ".join(str(r).split())[:GOLD_REVIEW_CHARS]
        if r:
            parts.append("отзыв: " + r)
    return " | ".join(p for p in parts if p)


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def build_textblock_map(meta_csv, max_chars):
    """pid → text_block[:max_chars]. РОВНО как rerank_stage3.doc_fn:
    meta.set_index('place_id'); str(text_block)[:max_chars] (без чистки пробелов)."""
    import pandas as pd
    from src.textblock import load_extra_map
    extra = load_extra_map()                    # та же карта Часы/Аспекты, что у rerank_stage3.doc_fn
    if extra:
        print(f"обогащение Часы/Аспекты: карта {len(extra)} мест")
    df = pd.read_csv(meta_csv).set_index("place_id")
    tb = df["text_block"]
    # compact_text_block(extra=...) == то, что применяет rerank_stage3.doc_fn → судья видит РОВНО вход реранкера
    return {int(pid): compact_text_block(str(v), max_chars=max_chars, extra=extra.get(int(pid)))
            for pid, v in tb.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="gold-пул {qid, pid}")
    ap.add_argument("--queries", required=True, help="gold_queries.jsonl {qid, query}")
    ap.add_argument("--doc", choices=["judge", "thin"], default="judge",
                    help="документ места для судьи (src/place_cards): judge — обогащённый (gold, якорь); "
                         "thin — исторический, для воспроизведения старых кэшей")
    ap.add_argument("--meta", default="vectorized_output/places_metadata.csv",
                    help="метаданные мест (text_block и колонки карточки)")
    ap.add_argument("--out", default="judge_tasks_gold.jsonl")
    args = ap.parse_args()

    qid2query = {r["qid"]: r["query"] for r in read_jsonl(args.queries)}
    pool = read_jsonl(args.pool)
    cards = PlaceCards.from_csv(args.meta)
    print(f"документ: {args.doc} | метаданные: {len(cards)} мест из {args.meta}")

    written, skipped_noquery, empty_brief, no_meta = 0, 0, 0, 0
    seen = set()
    with open(args.out, "w", encoding="utf-8") as f:
        for d in pool:
            qid, pid = d["qid"], int(d["pid"])
            if qid not in qid2query:
                skipped_noquery += 1
                continue
            if (qid, pid) in seen:
                continue
            seen.add((qid, pid))
            no_meta += pid not in cards
            brief = cards.document(pid, args.doc)
            if not brief:
                empty_brief += 1
            f.write(json.dumps({"qid": qid, "query": qid2query[qid],
                                "pid": pid, "brief": brief}, ensure_ascii=False) + "\n")
            written += 1

    print(f"записано {written} задач → {args.out}")
    print(f"  запросов: {len({d['qid'] for d in pool if d['qid'] in qid2query})}")
    if skipped_noquery:
        print(f"  ПРОПУЩЕНО {skipped_noquery} пар (qid нет в gold_queries)")
    if no_meta:
        print(f"  ВНИМАНИЕ: {no_meta} pid нет в метаданных — brief пустой")
    if empty_brief:
        print(f"  ВНИМАНИЕ: {empty_brief} пустых brief")


if __name__ == "__main__":
    main()
