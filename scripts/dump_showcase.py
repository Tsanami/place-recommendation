# -*- coding: utf-8 -*-
"""
dump_showcase.py — предпосчитать примеры выдачи для онбординга (frontend/showcase.json).

Гонять ТАМ, где модели загружены (Colab-бэкенд, после app_demo.boot). Кладёт showcase.json
в оба фронта. Онбординг показывает эти примеры СТАТИЧНО — даже до подключения бэкенда.

Запросы намеренно смешанные: хорошие (broad/narrow) + «плохие» (опечатки/сленг) — честно
показать, где качество проседает (пункт со встречи «понять куда улучшаться»).

  python scripts/dump_showcase.py                 # v2-glm, топ-3 на запрос
  python scripts/dump_showcase.py --reranker frozen --topk 4
"""
import os
import sys
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app_demo

SHOWCASE = [
    ("уютная кофейня поработать с ноутбуком", "good", "широкий запрос — уверенно находит"),
    ("настоящая неаполитанская пицца из дровяной печи", "good", "узкий запрос — ловит по деталям"),
    ("ресторан с панарамным видам на центр", "bad", "опечатки — качество проседает"),
    ("матча на альтернативном молоке серф", "bad", "сленг — модель путается"),
]
FIELDS = ("title", "rating", "reviews_count", "photo", "categories", "address", "metro", "url")
OUT_PATHS = ["frontend-html/showcase.json", "frontend-react/public/showcase.json"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reranker", default="v2-glm", help="метка из RERANKERS_UI")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()

    app_demo.boot()
    app_demo.get_reranker(app_demo.RERANKERS_UI[args.reranker])

    out = []
    for q, label, note in SHOWCASE:
        d = app_demo.cascade_data(q, args.reranker, app_demo.DEFAULT_POOL, args.topk)
        if "error" in d:
            print("пропуск (error):", q, d["error"]); continue
        out.append({"query": q, "label": label, "note": note,
                    "results": [{k: r.get(k) for k in FIELDS} for r in d["reranked"][:args.topk]]})

    for p in OUT_PATHS:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print("→", p, f"({len(out)} запросов)")


if __name__ == "__main__":
    main()
