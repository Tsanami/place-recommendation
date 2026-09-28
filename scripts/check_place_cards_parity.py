#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
check_place_cards_parity.py — сверка src/place_cards со СТАРЫМИ функциями документа (одноразовый).
===================================================================================================
Переезд на модуль карточки места обязан быть побайтным (иначе judge-кэши и таблицы абляции
перестают соответствовать коду). Сверяем на ВСЁМ корпусе:

  index    ↔ meta.text_block.fillna("")                      (05_reindex, BM25 в artifacts)
  raw      ↔ src.retrieval.doc_text                          (01, 01b, 03, 07 --doc raw)
  reranker ↔ rerank_stage3.make_doc_fn                        (демка, 06, 07 --doc prod, inspect)
  judge    ↔ gold_pool_to_tasks.build_textblock_map(…, 2000)  (задачи gold и якоря калибровки)
  thin     ↔ 08.card_brief(06.build_card(row))               (01 --export-tasks, train-метки v2/v3)
  секции   ↔ 06.parse_text_block и app_demo._tb_sections

плюс на РЕАЛЬНЫХ файлах (--tasks путь:документ): brief в задачах, по которым судили, == документ,
и (--pool) thin по pid == card_brief(card из пула) — можно ли перестать писать card (Q12).
--write-snapshot пишет фикстуру для tests/ (документы по старым функциям для ~30 мест).
Удаляется вместе со старыми функциями (шаг 3 переезда).

Запуск (из корня репо):
    python scripts/check_place_cards_parity.py \
        --tasks judge_files/judge_tasks_gold.jsonl:judge judge_files/judge_tasks_calib200.jsonl:judge \
                judge_files/judge_tasks.jsonl:thin \
        --pool gold_pool_full100.jsonl --write-snapshot tests/fixtures/place_cards_snapshot.json
"""
import sys, json, random, argparse, importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.place_cards import PlaceCards, KINDS, load_extra_map, DEFAULT_EXTRA_MAP

SNAPSHOT_N = 30
SNAPSHOT_SEED = 42
ROW_COLS = ("place_id", "title", "categories", "totalScore", "reviewsCount", "address", "metro", "text_block")


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def old_documents(meta_csv, extra_path):
    """{kind: {pid: str}} — старыми функциями, ровно как их вызывают потребители."""
    import rerank_stage3 as RR
    from src import retrieval as R
    GT = _load("scripts/gold_pool_to_tasks.py", "gpt")
    P6 = _load("scripts/06_build_gold_pool.py", "p06")
    J = _load("scripts/08_llm_judge.py", "j08")
    meta = pd.read_csv(meta_csv)
    by_pid = meta.set_index("place_id")
    ctx = SimpleNamespace(meta_by_pid=by_pid, cfg={"doc_max_chars": 1500})
    reranker_fn = RR.make_doc_fn(by_pid, extra_map=load_extra_map(extra_path))
    judge_map = GT.build_textblock_map(meta_csv, 2000)
    pids = meta["place_id"].astype(int).tolist()
    return pids, {
        "index": dict(zip(pids, meta["text_block"].fillna("").tolist())),
        "raw": {p: R.doc_text(ctx, p) for p in pids},
        "reranker": {p: reranker_fn(p) for p in pids},
        "judge": {p: judge_map[p] for p in pids},
        "thin": {p: J.card_brief(P6.build_card(by_pid.loc[p])) for p in pids},
    }, P6, J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="vectorized_output/places_metadata.csv")
    ap.add_argument("--extra-map", default=DEFAULT_EXTRA_MAP)
    ap.add_argument("--tasks", nargs="*", default=[], help="файл_задач:документ — brief == документ")
    ap.add_argument("--pool", default=None, help="gold-пул с полем card — thin(pid) == card_brief(card)")
    ap.add_argument("--write-snapshot", default=None, help="путь фикстуры для tests/")
    args = ap.parse_args()

    cards = PlaceCards.from_csv(args.meta, args.extra_map)
    pids, old, P6, J = old_documents(args.meta, args.extra_map)
    failed = False

    print(f"мест: {len(pids)} (в модуле {len(cards)})")
    for kind in KINDS:
        bad = [p for p in pids if cards.document(p, kind) != old[kind][p]]
        failed |= bool(bad)
        print(f"  {kind:<9} совпало {len(pids) - len(bad)}/{len(pids)}" + (f"  ✗ напр. pid {bad[:5]}" if bad else ""))

    app_tb = _load("app_demo.py", "app_demo_parity")._tb_sections
    bad = [p for p in pids
           if not (cards.card(p).sections == P6.parse_text_block(cards.card(p).text_block)
                   == app_tb(cards.card(p).text_block))]
    failed |= bool(bad)
    print(f"  секции    совпало {len(pids) - len(bad)}/{len(pids)} (06.parse_text_block, app_demo._tb_sections)")

    for spec in args.tasks:
        path, _, kind = spec.rpartition(":")
        n = bad = 0
        memo = {}
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            pid = int(r["pid"])
            if pid not in memo:
                memo[pid] = cards.document(pid, kind)
            n += 1
            bad += memo[pid] != r["brief"]
        failed |= bool(bad)
        print(f"  задачи {path} ({kind}): совпало {n - bad}/{n}")

    if args.pool:
        n = bad = 0
        for ln in open(args.pool, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            n += 1
            bad += cards.document(int(r["pid"]), "thin") != J.card_brief(r.get("card") or {})
        failed |= bool(bad)
        print(f"  пул {args.pool}: thin(pid) == card_brief(card) у {n - bad}/{n}")

    if args.write_snapshot:
        write_snapshot(args, pids, old, cards)

    print("ИТОГ:", "РАСХОЖДЕНИЯ ✗" if failed else "побайтно совпадает ✓")
    sys.exit(1 if failed else 0)


def write_snapshot(args, pids, old, cards):
    """~50 мест с разным составом: с картой Часы/Аспекты и без, без «Описания», с раздутыми
    «Особенностями». Документы — по СТАРЫМ функциям: тест закрепляет прежнее поведение."""
    rng = random.Random(SNAPSHOT_SEED)
    extra = load_extra_map(args.extra_map)
    no_extra = [p for p in pids if p not in extra]
    no_desc = [p for p in pids if "Описание" not in cards.card(p).sections]
    fat_feat = [p for p in pids if len(cards.card(p).sections.get("Особенности", "")) > 1000]
    picked = []
    for group, k in ((no_extra, 6), (no_desc, 4), (fat_feat, 4), (pids, SNAPSHOT_N)):
        for p in rng.sample(group, min(k, len(group))):
            if p not in picked and len(picked) < SNAPSHOT_N:
                picked.append(p)
    meta = pd.read_csv(args.meta).set_index("place_id")
    places = []
    for p in sorted(picked):
        row = {c: meta.loc[p].get(c) for c in ROW_COLS if c != "place_id"}
        row = {k: (None if v is None or v != v else (v.item() if hasattr(v, "item") else v))
               for k, v in row.items()}
        places.append({"place_id": p, "row": row, "extra": extra.get(p),
                       "documents": {k: old[k][p] for k in KINDS if k != "index"}})   # index == row.text_block
    out = Path(args.write_snapshot)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"places": places}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"снапшот: {len(places)} мест → {out} ({out.stat().st_size // 1024} КБ)")


if __name__ == "__main__":
    main()
