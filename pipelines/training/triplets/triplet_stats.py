#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""triplet_stats.py — откуда взялись негативы train-триплетов: «из разметки судьи» или «добор».

Читает *_debug.jsonl (одна строка = один триплет; пишут 01_build_train_data.py, build_triplets.py,
01b_neg_bm25_gold.py) и считает по каждому файлу:
  • v2 (поле негатива random_filled): негатив добран СЛУЧАЙНЫМ местом корпуса — off-distribution, баг v2;
  • v3 (поле негатива deep_filled): негатив добран низкоранговым кандидатом ретривера того же запроса;
  • BM25+Gold (поля строки n_bm25 / n_gold): негативы из BM25 и позитивы других запросов.
Доли добора — и по негативам, и по триплетам (триплет, где добран хотя бы один негатив).
В --out файлы идут под короткими метками «<папка>-<имя без train_ и _debug>» (v2-llm03_glm, v2-bm25gold):
по ним metrics.json эксперимента ссылается на результат (путь:files.<метка>).

Запуск (из корня репо):
    python pipelines/training/triplets/triplet_stats.py \
        --debug artifacts/training/reranker/v2/train_llm03_qwen72b_debug.jsonl \
                artifacts/training/reranker/v3/train_llm03_qwen72b_debug.jsonl \
        --out stats.json
"""
import argparse
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

FILL_FIELDS = ("random_filled", "deep_filled")      # v2 / v3: поле негатива «добран, а не из разметки»


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stats_for(rows):
    """Статистика одного debug-файла (список строк). Формат определяется по полям."""
    if not rows:
        raise ValueError("пустой файл")
    if "n_bm25" in rows[0]:                                    # BM25+Gold (01b)
        n_bm25 = sum(r["n_bm25"] for r in rows)
        n_gold = sum(r["n_gold"] for r in rows)
        n_neg = sum(r["n_neg"] for r in rows)
        return {"kind": "bm25gold", "n_triplets": len(rows), "n_neg": n_neg, "n_bm25": n_bm25, "n_gold": n_gold,
                "share_bm25": round(n_bm25 / n_neg, 4), "share_gold": round(n_gold / n_neg, 4),
                "neg_per_triplet": dict(sorted(Counter(r["n_neg"] for r in rows).items()))}
    negs = [n for r in rows for n in r["neg"]]
    field = next((f for f in FILL_FIELDS if any(f in n for n in negs)), None)
    if field is None:
        raise ValueError(f"у негативов нет поля добора ({' / '.join(FILL_FIELDS)})")
    filled = [n for n in negs if n.get(field)]
    judged = [n for n in negs if not n.get(field)]
    t_filled = sum(1 for r in rows if any(n.get(field) for n in r["neg"]))
    t_all_filled = sum(1 for r in rows if r["neg"] and all(n.get(field) for n in r["neg"]))
    return {
        "kind": "v2_random_fill" if field == "random_filled" else "v3_deep_fill",
        "fill_field": field,
        "n_triplets": len(rows),
        "n_neg": len(negs),
        "neg_from_judge": len(judged),
        "neg_filled": len(filled),
        "share_neg_from_judge": round(len(judged) / len(negs), 4),
        "share_neg_filled": round(len(filled) / len(negs), 4),
        "triplets_with_fill": t_filled,
        "share_triplets_with_fill": round(t_filled / len(rows), 4),
        "triplets_fully_filled": t_all_filled,
        "judge_neg_grades": {str(g): c for g, c in sorted(Counter(n["grade"] for n in judged).items(),
                                                          key=lambda x: (x[0] is None, x[0]))},
        "judge_neg_rank_median": statistics.median(n["rank"] for n in judged) if judged else None,
        "pos_per_triplet": dict(sorted(Counter(len(r["pos"]) for r in rows).items())),
        "neg_per_triplet": dict(sorted(Counter(len(r["neg"]) for r in rows).items())),
    }


def label_for(path):
    """artifacts/training/reranker/v2/train_llm03_glm_debug.jsonl → v2-llm03_glm (без точек: ключ в путь:ключ)."""
    p = Path(path)
    stem = p.name.split(".")[0]
    stem = stem[len("train_"):] if stem.startswith("train_") else stem
    stem = stem[:-len("_debug")] if stem.endswith("_debug") else stem
    return f"{p.parent.name}-{stem}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--debug", nargs="+", required=True, help="*_debug.jsonl триплетов (v2, v3, bm25gold)")
    ap.add_argument("--out", help="JSON с результатом (иначе только на экран)")
    a = ap.parse_args(argv)
    res = {"files": {}}
    for p in a.debug:
        rows = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        try:
            s = stats_for(rows)
        except ValueError as e:
            sys.exit(f"{p}: {e}")
        s["input"] = {"path": p, "md5": md5_file(p), "bytes": Path(p).stat().st_size}
        label = label_for(p)
        if label in res["files"]:
            sys.exit(f"две метки {label}: {res['files'][label]['input']['path']} и {p}")
        res["files"][label] = s
        if s["kind"] == "bm25gold":
            print(f"{label} ({p})\n  триплетов {s['n_triplets']}, негативов {s['n_neg']}: BM25 {s['share_bm25']:.1%}, "
                  f"позитивы других запросов {s['share_gold']:.1%}")
        else:
            print(f"{label} ({p})\n  триплетов {s['n_triplets']}, негативов {s['n_neg']}: из разметки судьи "
                  f"{s['share_neg_from_judge']:.1%}, добор ({s['fill_field']}) {s['share_neg_filled']:.1%}\n"
                  f"  триплетов с добором {s['triplets_with_fill']} = {s['share_triplets_with_fill']:.1%}; "
                  f"оценки негативов судьи {s['judge_neg_grades']}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"→ {a.out}")


if __name__ == "__main__":
    main()
