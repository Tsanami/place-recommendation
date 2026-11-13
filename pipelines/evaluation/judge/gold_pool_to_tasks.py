#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gold_pool_to_tasks.py — gold-пул → задачи судьи {qid, query, pid, brief} для любого бэкенда-судьи.
===================================================================================================
Задача судьи = пара «запрос — место» + документ для судьи (CONTEXT.md). Документ строит ТОЛЬКО
выгрузчик (src/place_search/documents/place_cards), бэкенды (08 Groq, judge_local_kaggle, judge_glm_zai) читают файл задач —
все судьи получают один и тот же текст, выбор LLM на него не влияет.

  --doc judge (дефолт) — обогащённый документ для судьи (2000 симв: «Особенности» схлопнуты +
                         Часы/Аспекты). На нём размечены gold full-pool и якорь калибровки.
  --doc thin           — исторический тонкий документ (описание + 2 отзыва): для воспроизведения
                         старых кэшей. Раньше читался из поля card пула — теперь строится по pid.

Вход:  gold-пул         {qid, pid[, card]}   (card не нужен)
       gold_queries     {qid, query}
       --meta           places_metadata.csv (+ data/reference/aspects_hours_map.csv из CWD для judge)
Выход: judge_tasks_gold.jsonl {qid, query, pid, brief}

ВАЖНО про ключ кэша: judge_local_kaggle.py пишет кэш с q=<текст запроса>, а 07 читает gold
по qid → в поле `query` кладём ТЕКСТ (его судья видит в промпте), `qid` тащим рядом для
последующего ремапа текст→qid (шаг в judge_gold_qwen72b_a100.sbatch). Тексты уникальны.

Зависимости: pandas. Гоняется на login-узле/Mac, GPU не нужен.

Пример:
  python pipelines/evaluation/judge/gold_pool_to_tasks.py \
      --pool gold_pool_full100.jsonl --queries data/gold/gold_set/gold_queries.jsonl \
      --out judge_tasks_gold.jsonl
"""
import json, argparse, sys
from pathlib import Path

from place_search.documents.place_cards import PlaceCards                          # документ для судьи строится только здесь
from place_search.core.paths import REPO_ROOT


def read_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="gold-пул {qid, pid}")
    ap.add_argument("--queries", required=True, help="gold_queries.jsonl {qid, query}")
    ap.add_argument("--doc", choices=["judge", "thin"], default="judge",
                    help="документ места для судьи (src/place_search/documents/place_cards): judge — обогащённый (gold, якорь); "
                         "thin — исторический, для воспроизведения старых кэшей")
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"),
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

    with open(f"{args.out}.meta.json", "w", encoding="utf-8") as f:   # происхождение задач
        json.dump({"doc": args.doc}, f, ensure_ascii=False)
    print(f"записано {written} задач → {args.out} (документ {args.doc})")
    print(f"  запросов: {len({d['qid'] for d in pool if d['qid'] in qid2query})}")
    if skipped_noquery:
        print(f"  ПРОПУЩЕНО {skipped_noquery} пар (qid нет в gold_queries)")
    if no_meta:
        print(f"  ВНИМАНИЕ: {no_meta} pid нет в метаданных — brief пустой")
    if empty_brief:
        print(f"  ВНИМАНИЕ: {empty_brief} пустых brief")


if __name__ == "__main__":
    main()
