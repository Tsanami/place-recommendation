# -*- coding: utf-8 -*-
"""
dump_fixtures.py — предпосчитать ПОЛНЫЕ ответы /search для примеров фронта.
==========================================================================
Зачем: итерации по UI без бэкенда. Фронт в офлайн-режиме берёт готовый ответ из
fixtures.json и рисует ВСЁ как обычно (карточки, чипы судьи, метрики, CE-скоры,
фильтры, сортировка, пагинация) — открыл страницу и сразу видишь правки, без Colab
и без 3-5 минут прогрева.

Запросы берутся из COLLECTIONS в frontend-html/index.html (один источник правды —
меняешь примеры на фронте, перегенерируешь фикстуры).

Что кладём в файл: ответ cascade_data() БЕЗ фильтров и с сортировкой по релевантности —
фильтры/сортировку/пагинацию фронт применяет сам поверх этих данных. Список `retriever`
выбрасываем (UI его не рисует), но `judge.metrics.retriever` оставляем — по нему
считается «вклад реранкера» в панели метрик.

  python scripts/dump_fixtures.py                          # арка по умолчанию, топ-30
  python scripts/dump_fixtures.py --reranker v3-glm --topn 30
  python scripts/dump_fixtures.py --limit 3                # быстрый прогон на 3 запросах
"""
import os
import re
import sys
import json
import time
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app_demo

FRONT = "frontend-html/index.html"
OUT = "frontend-html/fixtures.json"
GOLD_QUERIES = "outputs_results/gold_queries.jsonl"   # сверка «примеры ДОСЛОВНО из gold»

# дефолты = то, чем реально собраны текущие фикстуры (арка демки, прод-глубина пула, 3 страницы по 10)
DEF_RERANKER = "v3-glm"
DEF_POOL = 100
DEF_TOPN = 30


def queries_from_frontend(path=FRONT):
    """Примеры из COLLECTIONS фронта (дословно — иначе оценки судьи не приклеятся)."""
    html = open(path, encoding="utf-8").read()
    block = re.search(r"const COLLECTIONS = \[(.*?)\n    \];", html, re.S).group(1)
    return [q for b in re.findall(r"q:\s*\[(.*?)\]", block, re.S)
            for q in re.findall(r'"([^"]+)"', b)]


def check_gold(queries, path=GOLD_QUERIES):
    """Сверка с gold: ключ оценок судьи — ТОЧНЫЙ текст запроса, поэтому «почти такой же»
    пример молча теряет и чипы судьи, и панель метрик. Возвращает список НЕнайденных."""
    if not os.path.exists(path):
        print(f"  [!] {path} нет рядом — сверку с gold пропускаю (на Colab положить оба файла)")
        return []
    gold = {" ".join(json.loads(l)["query"].lower().split())
            for l in open(path, encoding="utf-8") if l.strip()}
    missing = [q for q in queries if " ".join(q.lower().split()) not in gold]
    print(f"  сверка с gold: {len(queries) - len(missing)}/{len(queries)} примеров дословно из gold"
          + (f" | НЕ из gold: {missing}" if missing else ""))
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reranker", default=DEF_RERANKER, help="метка из RERANKERS_UI")
    ap.add_argument("--pool", type=int, default=DEF_POOL, help="глубина пула (меньше = быстрее)")
    ap.add_argument("--topn", type=int, default=DEF_TOPN, help="мест на запрос (фронт листает по 10)")
    ap.add_argument("--limit", type=int, default=0, help="взять только первые N запросов (отладка)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    qs = queries_from_frontend()
    if args.limit:
        qs = qs[:args.limit]
    print(f"запросов: {len(qs)} | арка: {args.reranker} | пул {args.pool} | топ {args.topn}")
    check_gold(qs)

    app_demo.boot()
    out, t0 = {}, time.time()
    for i, q in enumerate(qs, 1):
        t = time.time()
        d = app_demo.cascade_data(q, args.reranker, args.pool, args.topn, judge=True)
        if "error" in d:
            print(f"  [{i}/{len(qs)}] ПРОПУСК «{q}»: {d['error']}")
            continue
        d.pop("retriever", None)          # UI рисует только reranked; метрики ретривера остаются в judge
        out[q] = d
        j = d.get("judge") or {}
        print(f"  [{i}/{len(qs)}] {time.time()-t:5.1f}с  «{q[:44]}»"
              f"  судья={'да' if j.get('matched') else 'нет'}  мест={len(d['reranked'])}")
        # пишем инкрементально: обрыв не теряет всё. Шапка — контракт офлайн-режима:
        # фронт показывает в dev-сайдбаре, ЧЕМ и КОГДА собраны данные (арка/пул/глубина метрик/дата).
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"generated": time.strftime("%Y-%m-%d %H:%M"),
                       "reranker": args.reranker,
                       "pool_size": args.pool,
                       "top_n": args.topn,
                       "metrics_k": app_demo.METRICS_K,
                       "judge": app_demo.judge_status(),   # источник оценок судьи (или причина, почему их нет)
                       "n_queries": len(out),
                       "queries": out}, f, ensure_ascii=False)

    mb = os.path.getsize(args.out) / 1e6 if os.path.exists(args.out) else 0
    print(f"\nготово: {len(out)} запросов за {(time.time()-t0)/60:.1f} мин → {args.out} ({mb:.1f} МБ)")


if __name__ == "__main__":
    main()
