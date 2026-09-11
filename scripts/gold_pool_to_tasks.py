#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gold_pool_to_tasks.py — конвертер gold-пула → tasks-формат для judge_local_kaggle.py.
=====================================================================================
Зачем: судья `08_llm_judge.py` (Groq) ест gold-пул напрямую (qid/pid/card), а локальный
vLLM-судья `judge_local_kaggle.py` (A100/T4) ест ПЛОСКИЙ формат {query, pid, brief}.

Два режима сборки `brief`:

  1) ОБОГАЩЁННЫЙ (--meta, ПО УМОЛЧАНИЮ рекомендуется): brief = text_block[:DOC_MAX_CHARS]
     — РОВНО то, что скорит реранкер (rerank_stage3.make_doc_fn / doc_fn). Судья видит
     тот же материал, что и модель (title/cats/рейтинг/адрес/метро/Описание/Особенности/
     Отзывы, front-loaded). Особенности (features) есть у ~83% мест и решают amenity-запросы
     («кофе с собой», «wi-fi», «детская комната») — card_brief их ТЕРЯЕТ.

  2) ТОНКИЙ (без --meta): brief = card_brief(card из пула) — как в 08/train (title | cats |
     neuro[:400] | 2 отзыва[:200]). Оставлен для воспроизводимости старого кэша.

Вход:  gold-пул         {qid, pid, card{...}}
       gold_queries     {qid, query}
       [--meta] places_metadata.csv (place_id, text_block, ...) — для обогащённого режима
Выход: judge_tasks_gold.jsonl {qid, query, pid, brief}

ВАЖНО про ключ кэша: judge_local_kaggle.py пишет кэш с q=<текст запроса>, а 07 читает gold
по qid → в поле `query` кладём ТЕКСТ (его судья видит в промпте), `qid` тащим рядом для
последующего ремапа текст→qid (шаг в judge_gold_qwen72b_a100.sbatch). Тексты уникальны.

Зависимости: stdlib + (для --meta) pandas. Гоняется на login-узле/Mac, GPU не нужен.

Примеры:
  # обогащённый (рекоменд.) — brief = text_block[:1500], как видит реранкер:
  python scripts/gold_pool_to_tasks.py \
      --pool outputs_results/gold_pool_full_goldcrit.jsonl \
      --queries outputs_results/gold_queries.jsonl \
      --meta vectorized_output/places_metadata.csv \
      --out judge_tasks_gold.jsonl

  # тонкий (старое поведение):
  python scripts/gold_pool_to_tasks.py --pool ... --queries ... --out judge_tasks_gold_thin.jsonl
"""
import json, argparse, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # корень репо → src.textblock
from src.textblock import compact_text_block                    # общая с rerank_stage3.doc_fn (материал = у реранкера)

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
    ap.add_argument("--pool", required=True, help="gold-пул {qid, pid, card}")
    ap.add_argument("--queries", required=True, help="gold_queries.jsonl {qid, query}")
    ap.add_argument("--meta", default=None,
                    help="places_metadata.csv → ОБОГАЩЁННЫЙ brief=text_block[:N] (как реранкер). "
                         "Без него — тонкий card_brief.")
    ap.add_argument("--doc-max-chars", type=int, default=DOC_MAX_CHARS,
                    help="усечка text_block (синхрон с rerank_stage3.DOC_MAX_CHARS=1500)")
    ap.add_argument("--out", default="judge_tasks_gold.jsonl")
    args = ap.parse_args()

    qid2query = {r["qid"]: r["query"] for r in read_jsonl(args.queries)}
    pool = read_jsonl(args.pool)

    tb_map = None
    if args.meta:
        tb_map = build_textblock_map(args.meta, args.doc_max_chars)
        print(f"режим: ОБОГАЩЁННЫЙ (text_block[:{args.doc_max_chars}]), метадата: "
              f"{len(tb_map)} мест из {args.meta}")
    else:
        print("режим: ТОНКИЙ (card_brief из пула)")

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
            if tb_map is not None:
                brief = tb_map.get(pid, "")
                if not brief:                       # нет в метадате → фолбэк на card_brief
                    brief = card_brief(d.get("card") or {})
                    no_meta += 1
            else:
                brief = card_brief(d.get("card") or {})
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
        print(f"  фолбэк на card_brief (pid нет в метадате): {no_meta}")
    if empty_brief:
        print(f"  ВНИМАНИЕ: {empty_brief} пустых brief")


if __name__ == "__main__":
    main()
