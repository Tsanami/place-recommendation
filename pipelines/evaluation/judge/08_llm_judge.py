#!/usr/bin/env python3
"""
Шаг 8 — LLM-судья через Groq: оценки 0-3 для задач судьи + калибровка по человеку. GPU НЕ нужен.
==========================================================================
Бэкенд судьи: читает задачи {qid, query, pid, brief} (gold_pool_to_tasks.py; документ места выбирает
ТОЛЬКО выгрузчик — src/place_search/documents/place_cards) и пишет кэш {q=qid, pid, g}. Формат кэша общий с
judge_local_kaggle.py (vLLM) и judge_glm_zai.py → 07 --gold-judge и build_triplets едят любой.
Дизайн:
  • Кэш по (qid, pid) → одна оценка на пару, resume после обрыва/рейт-лимита.
  • Батч мест в одном промпте (--chunk); при 413 (запрос > TPM-лимита) чанк дробится.
  • temperature=0 — воспроизводимость.
  • --gold: согласованность кэша с человеком (quadratic κ). Без калибровки абсолютам не доверять.
Плумбинг (groq_call, build_judge_prompt, parse_grades, load_cache) переиспользует 01_build_train_data.
Режим eval_llm (судить топ реранкеров на eval_llm.json) удалён 2026-09-28 — его вытеснил 07 --gold-judge.

Запуск (нужен GROQ_API_KEY в окружении / .env):
    python pipelines/evaluation/judge/gold_pool_to_tasks.py --pool gold_pool.jsonl --queries gold_queries.jsonl --out tasks.jsonl
    python pipelines/evaluation/judge/08_llm_judge.py --tasks tasks.jsonl --cache judge_gold.jsonl
    # + --limit N для 2-3 запросов, --dry-run чтобы собрать промпты без вызова Groq
Калибровка кэша по человеку:
    python pipelines/evaluation/judge/08_llm_judge.py --cache judge_gold.jsonl --gold gold_grades.json
"""
import os, sys, json, time, argparse, logging
from pathlib import Path

import numpy as np
from pipelines.evaluation.judge.judge_core import (   # общая логика судьи (импортируемый модуль)
    load_env, build_judge_prompt, parse_grades, groq_call, load_cache, append_cache, cohen_kappa,
    RequestTooLargeError, JUDGE_MODEL, TEMPERATURE, judge_settings, judge_meta_start, judge_meta_finish)
from place_search.core.paths import REPO_ROOT

# ─────────────────────────────────────────────────────────────────────
# Параметры CLI по умолчанию
# ─────────────────────────────────────────────────────────────────────
CACHE_PATH   = "judge_cache.jsonl"   # (query, pid, grade) — resume
REQ_PAUSE    = 2.2          # пауза между вызовами (щадим рейт-лимит)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
# Калибровка кэша по человеку (квадратичная κ — judge_core.cohen_kappa)
# ═════════════════════════════════════════════════════════════════════
def calibrate(judge_map, gold):
    """gold: [{query, pid, grade}]. Сверяем с judge_map[(query,pid)]."""
    pj, ph = [], []
    for r in gold:
        try:
            pid = int(r["pid"])
        except (ValueError, TypeError):
            pid = r["pid"]
        key = (r["query"], pid)
        if key in judge_map:
            pj.append(int(judge_map[key])); ph.append(int(r["grade"]))
    if not pj:
        log.warning("Нет пересечений judge↔gold — сначала прогони judge на gold-запросах")
        return {}
    pj, ph = np.array(pj), np.array(ph)
    exact = float((pj == ph).mean())
    within1 = float((np.abs(pj - ph) <= 1).mean())
    kappa = cohen_kappa(ph, pj)
    spearman = float(np.corrcoef(np.argsort(np.argsort(ph)),
                                 np.argsort(np.argsort(pj)))[0, 1]) if len(pj) > 1 else float("nan")
    res = {"pairs": len(pj), "exact_agreement": round(exact, 3),
           "within_1": round(within1, 3), "quadratic_kappa": round(kappa, 3),
           "spearman": round(spearman, 3)}
    log.info("Калибровка: %s", res)
    if kappa < 0.4:
        log.warning("κ<0.4 — судья слабо согласован с человеком. Чинить промпт, числам не доверять.")
    return res


# ═════════════════════════════════════════════════════════════════════
# Gold-режим: судить пары пула (06_build_gold_pool.py), кэш с qid = g0NN
# ═════════════════════════════════════════════════════════════════════
def _read_jsonl(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out

def run_gold_mode(args, api_key):
    """Судит задачи судьи {qid, query, pid, brief} (gold_pool_to_tasks.py).
    Кэш пишется в формате {"q": qid, "pid", "g"} — qid здесь g0NN (а НЕ '3278#0'
    из eval_llm), чтобы 07/10_gold_annotate.py подхватили оценки по своим qid.
    Документ места (brief) берётся из задачи как есть — его выбрал выгрузчик."""
    queries, pool, seen = {}, {}, set()
    for r in _read_jsonl(args.tasks):
        qid, pid = r["qid"], int(r["pid"])
        if (qid, pid) in seen:
            continue
        seen.add((qid, pid))
        queries[qid] = r["query"]
        pool.setdefault(qid, []).append((pid, r["brief"]))

    # единый рубрик train==eval: gold_criteria.md в промпт (если файл есть)
    criteria = None
    if args.criteria and not os.path.exists(args.criteria):
        sys.exit(f"нет файла критериев {args.criteria} — без него судья молча взял бы дефолтную шкалу "
                 f"(--criteria '' — дефолтная шкала осознанно)")
    if args.criteria:
        criteria = open(args.criteria, encoding="utf-8").read()
        log.info("Шкала: %s (единый рубрик)", args.criteria)
    else:
        log.warning("Дефолтная шкала (--criteria ''). Кэш с другой шкалой дописывать нельзя — проверит .meta.json")

    cache = load_cache(args.cache)
    meta_path = None if args.dry_run else judge_meta_start(
        args.cache, judge_settings(JUDGE_MODEL, criteria, args.cot, TEMPERATURE, args.chunk, args.max_tokens,
                                   args.tasks), args.tasks, sum(len(v) for v in pool.values()))
    qids = [q for q in queries if q in pool]
    if args.limit:
        qids = qids[:args.limit]
    total_pairs = sum(len(pool[q]) for q in qids)
    # сколько запросов УЖЕ полностью в кэше (resume) — чтобы прогресс был по общему числу
    done_cached = sum(1 for q in qids if all((q, pid) in cache for pid, _ in pool[q]))
    log.info("Gold-режим: %d запросов, %d пар; кэш=%s%s | уже готово из кэша: %d/%d",
             len(qids), total_pairs, args.cache, " [DRY-RUN]" if args.dry_run else "",
             done_cached, len(qids))

    judged = 0
    for qid in qids:
        query = queries[qid]
        need = [(pid, brief) for pid, brief in pool[qid] if (qid, pid) not in cache]
        if not need:
            continue
        # Чанкуем: при 30+ кандидатах один промпт вылезает за TPM-лимит (у 70b 12K/мин) → 413.
        # work — стек; при 413 чанк дробится пополам и возвращается в стек.
        work = [need[i:i + args.chunk] for i in range(0, len(need), args.chunk)]
        if args.dry_run:
            p0 = build_judge_prompt(query, [b for _, b in work[0]], criteria=criteria, cot=args.cot)
            log.info("[dry-run] %s «%s» — новых пар: %d → %d промптов, первый: %d симв",
                     qid, query, len(need), len(work), len(p0))
            if judged == 0:
                print("\n----- ПРИМЕР ПРОМПТА СУДЬИ (dry-run, не отправлен) -----")
                print(p0[:1400])
                print("----- конец примера -----\n")
            judged += 1
            continue

        while work:
            chunk = work.pop(0)
            briefs = [brief for _, brief in chunk]
            prompt = build_judge_prompt(query, briefs, criteria=criteria, cot=args.cot)
            try:
                text = groq_call(prompt, api_key,
                                 max_tokens=(args.max_tokens or 3000) if args.cot else args.max_tokens)
            except RequestTooLargeError:
                if len(chunk) == 1:                    # одна карточка > лимита — маловероятно
                    log.warning("Карточка pid=%s > TPM-лимита → 0", chunk[0][0])
                    new = {chunk[0][0]: 0}
                else:
                    mid = len(chunk) // 2              # дробим и повторяем меньшими
                    work[:0] = [chunk[:mid], chunk[mid:]]
                    log.warning("413 (TPM): дроблю чанк %d → %d+%d", len(chunk), mid, len(chunk) - mid)
                    continue
            else:
                idx_g = parse_grades(text, len(chunk))
                new = {pid: idx_g.get(i, 0) for i, (pid, _) in enumerate(chunk)}  # не оценил → 0
                time.sleep(REQ_PAUSE)
            for pid, g in new.items():
                cache[(qid, pid)] = g
            append_cache(args.cache, qid, new)
        judged += 1
        if judged % 5 == 0:
            log.info("  gold: %d/%d запросов (новых за прогон: %d, из кэша: %d)",
                     done_cached + judged, len(qids), judged, done_cached)

    if meta_path:
        judge_meta_finish(meta_path, judged)
    log.info("✅ Gold-режим: всего готово %d/%d запросов (новых за прогон: %d)%s, кэш → %s",
             done_cached + judged, len(qids), judged,
             " (dry-run, кэш не тронут)" if args.dry_run else "", args.cache)


# ═════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=None,
                    help="задачи судьи {qid,query,pid,brief} (gold_pool_to_tasks.py) — судить")
    ap.add_argument("--cache", default=CACHE_PATH)
    ap.add_argument("--gold", default=None,
                    help="gold_grades.json [{query,pid,grade}] — калибровка кэша по человеку")
    ap.add_argument("--criteria", default=str(REPO_ROOT / "configs/evaluation/gold_criteria.md"),
                    help="файл шкалы 0-3 (единый рубрик train==eval); нет файла → дефолтная шкала")
    ap.add_argument("--chunk", type=int, default=15,
                    help="мест в одном промпте судьи (30+ не влезает в TPM-лимит Groq → 413)")
    ap.add_argument("--limit", type=int, default=None, help="ограничить число запросов (для смоук-теста)")
    ap.add_argument("--dry-run", action="store_true", help="собрать промпты, НЕ звать Groq")
    ap.add_argument("--cot", action="store_true",
                    help="CoT-режим: судья возвращает {idx:{parsing,reasoning,score}} (разбор ДО балла), "
                         "парсер берёт score. Синхронно с judge_local_kaggle.py --cot. Для CoT снизь --chunk (~6-8).")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="лимит выходных токенов (max_completion_tokens). Для --cot ставь 2000-3000, иначе JSON обрежется.")
    args = ap.parse_args()
    if not args.tasks and not args.gold:
        ap.error("нужен --tasks (судить) и/или --gold (калибровка кэша)")

    load_env()                                   # подхватить .env (GROQ_API_KEY и пр.)
    if args.tasks:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key and not args.dry_run:
            sys.exit("GROQ_API_KEY не задан (или добавь --dry-run)")
        run_gold_mode(args, api_key)
    if args.gold:
        calibrate(load_cache(args.cache), json.load(open(args.gold, encoding="utf-8")))


if __name__ == "__main__":
    main()