#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Шаг 1 (v2) — сбор train-данных реранкера через hard-negative mining + LLM-разметку 0-3.
================================================================================
Метод (по заданию руководителя, зафиксировано здесь):

  • jina в прод FROZEN (её дообучение не двигало end-to-end) ⇒ прод-ретривер НЕ учился
    на запросах train_data_clean.jsonl. Значит эти запросы СВОБОДНЫ для реранкера —
    требование «данные, отличные от энкодера» выполняется автоматически, новые запросы
    генерить не нужно. Утечку в eval убираем явным фильтром пересечений по тексту с
    eval_llm.json и gold (data/gold/gold_set/gold_queries.txt).

  • Hard-негатив = место, которое РЕТРИВЕР поднял высоко (считает похожим), но СУДЬЯ
    оценил в 0 (нерелевантно). Именно «высокий ранг + оценка 0» — трудный пример.
    Просто «нули» без учёта ранга — лёгкие негативы, толку мало.

  • Полюса шкалы: pos = оценка 3, neg = оценка 0. Середину (1-2) в триплеты НЕ брать
    (источник ложных негативов). Единая инструкция релевантности train==eval:
    судья тот же (70b), критерии те же — gold_criteria.md.

Алгоритм на запрос:
  cand = rank_for_query(mode=all, k=RETRIEVE_K), помним РАНГ каждого →
  судья 0-3 по каждому (кэш+resume) →
  pos = топ-MAX_POS мест с оценкой 3 (по рангу),
  neg = candgen с оценкой ≤ NEG_GRADE_MAX (0-1), по рангу ↑, дедуп по названию, топ-N_NEG.
  Если neg < N_NEG → добор НИЗКОРАНГОВЫМИ candgen-нулями (хвост ретривера rank>RETRIEVE_K,
  из rank_for_query k=DEEP_NEG_K) — on-distribution, НЕ рандом корпуса (иначе сдвиг
  распределения на инференсе). Если pos пуст ИЛИ даже так neg<N_NEG → запрос дропаем.

Выход:
  train_llm03.jsonl        — FlagEmbedding: {"query","pos":[текст],"neg":[текст]} (тексты — как в проде)
  train_llm03_debug.jsonl  — то же + pid/rank/grade и флаги (для проверки, в обучение НЕ идёт)
  judge_cache_train.jsonl  — кэш оценок судьи (q=текст запроса), resume + пуш наружу

Запуск (нужен GROQ_API_KEY):
    python pipelines/training/triplets/01_build_train_data.py --config configs/pipeline.yaml
    python pipelines/training/triplets/01_build_train_data.py --limit 10          # смоук на 10 запросах
    python pipelines/training/triplets/01_build_train_data.py --mock-judge --limit 5   # оффлайн-проверка логики без Groq
"""
import os, sys, json, time, random, argparse, logging
from pathlib import Path
from collections import Counter

from place_search.artifacts import load_context
from place_search.retrieval import hybrid as R
from pipelines.evaluation.judge import judge_core as J      # groq_call, parse_grades, load_cache...
from pipelines.training.triplets.triplets_core import (   # отбор pos/neg и антиутечка (общий модуль)
    RETRIEVE_MODE, N_NEG, MAX_POS, POS_GRADE, NEG_GRADE_MAX, DEEP_NEG_K, TRIPLET_DOC, SEED,
    norm, read_gold_queries, assemble)
from place_search.core.paths import REPO_ROOT

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ (в начале файла); отбор pos/neg (N_NEG, NEG_GRADE_MAX, DEEP_NEG_K…) — в triplets_core
# ─────────────────────────────────────────────────────────────────────
RETRIEVE_K    = 30            # кандидатов на запрос из ретривера (судимый топ)
# Документы места (place_search.documents.place_cards, термины — CONTEXT.md). train = eval = прод:
JUDGE_DOC     = "judge"         # что видит судья (Groq и --export-tasks) — как у gold; thin = метки v2/v3
JUDGE_MODEL   = "llama-3.3-70b-versatile"   # НЕ 8b (κ с 70b всего 0.36, шкала бимодальна)
JUDGE_BATCH   = 15            # мест в одном вызове судьи (30 в один промпт — риск пропусков)
JUDGE_MAX_TOKENS = 2048       # max_completion_tokens (страховка от обрыва JSON-вывода)
REQ_PAUSE     = 2.2          # пауза между вызовами Groq (щадим рейт-лимит)
CRITERIA_FILE = str(REPO_ROOT / "configs/evaluation/gold_criteria.md")           # единая инструкция релевантности train==eval


def load_train_queries(train_path, eval_path, gold_path):
    """Уникальные запросы из train_data_clean.jsonl минус пересечения с eval и gold (по тексту)."""
    raw = []
    for line in open(train_path, encoding="utf-8"):
        line = line.strip()
        if line:
            raw.append(json.loads(line)["query"])
    uniq = list(dict.fromkeys(raw))                     # уникальные, порядок сохранён

    eval_q = {norm(e["query"]) for e in json.load(open(eval_path, encoding="utf-8"))}
    gold_q = {norm(q) for q in read_gold_queries(gold_path)}
    banned = eval_q | gold_q

    kept = [q for q in uniq if norm(q) not in banned]
    dropped = len(uniq) - len(kept)
    log.info("train-запросы: всего уникальных %d | выкинуто по пересечению с eval/gold: %d | осталось %d",
             len(uniq), dropped, len(kept))
    return kept


# ─────────────────────────────────────────────────────────────────────
# Оценка кандидатов судьёй (кэш + resume). q = текст запроса.
# ─────────────────────────────────────────────────────────────────────
def judge_candidates(q, cand, ctx, criteria, api_key, cache, cache_path,
                     model, reasoning_effort=None, mock=False, rank=None, judge_doc=JUDGE_DOC):
    """Возвращает {pid: grade 0-3} для всех cand. Новые оценки кэширует.
    model — id модели-судьи; reasoning_effort — для reasoning-моделей (qwen: 'none');
    judge_doc — какой документ места видит судья (src/place_search/documents/place_cards)."""
    need = [pid for pid in cand if (q, pid) not in cache]
    # work — стек чанков; при 413 (запрос > TPM-лимита) чанк дробится пополам и возвращается в стек
    work = [need[i:i + JUDGE_BATCH] for i in range(0, len(need), JUDGE_BATCH)]
    while work:
        chunk = work.pop(0)
        if mock:
            grades = {pid: _mock_grade(rank[pid]) for pid in chunk}
        else:
            briefs = [ctx.cards.document(pid, judge_doc) for pid in chunk]
            try:
                text = J.groq_call(J.build_judge_prompt(q, briefs, criteria=criteria), api_key,
                                   model=model, reasoning_effort=reasoning_effort,
                                   max_tokens=JUDGE_MAX_TOKENS)
            except J.RequestTooLargeError:
                if len(chunk) == 1:                      # одна карточка не влезла (маловероятно) → 0
                    log.warning("Карточка pid=%s > TPM-лимита → 0", chunk[0])
                    grades = {chunk[0]: 0}
                else:
                    mid = len(chunk) // 2                 # дробим и повторяем меньшими
                    work[:0] = [chunk[:mid], chunk[mid:]]
                    log.warning("413 (TPM): дроблю чанк %d → %d+%d", len(chunk), mid, len(chunk) - mid)
                    continue
            else:
                idx_g = J.parse_grades(text, len(chunk))
                grades = {pid: idx_g.get(j, 0) for j, pid in enumerate(chunk)}   # не оценил → 0
                time.sleep(REQ_PAUSE)
        for pid, g in grades.items():
            cache[(q, pid)] = g
        J.append_cache(cache_path, q, grades)
    return {pid: cache[(q, pid)] for pid in cand}


def _mock_grade(rk):
    """Оффлайн-заглушка (тест логики без Groq): по рангу (1-based) — верх релевантнее хвоста.
    rk=1 → 3 (pos), 2-4 → 2, 5-7 → 1, ≥8 → 0 (нули для hard-негативов)."""
    if rk == 1:
        return 3
    if rk <= 4:
        return 2
    if rk <= 7:
        return 1
    return 0


# ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Сбор train-данных реранкера (LLM-0-3 hard-негативы)")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--train-src", default=str(REPO_ROOT / "artifacts/training/reranker/v1/train_data_clean.jsonl"))
    ap.add_argument("--gold-queries", default=str(REPO_ROOT / "data/gold/gold_set/gold_queries.txt"))
    ap.add_argument("--out", default="train_llm03.jsonl")
    ap.add_argument("--out-debug", default="train_llm03_debug.jsonl")
    ap.add_argument("--judge-model", default=JUDGE_MODEL,
                    help="id модели-судьи на Groq (по умолчанию 70b; см. ловушку про 8b)")
    ap.add_argument("--reasoning-effort", default="auto",
                    help="'auto' (none для qwen-reasoning, иначе не шлём), либо явно none/default")
    ap.add_argument("--cache", default=None,
                    help="кэш оценок; по умолчанию отдельный файл на модель (не мешать оценки разных судей)")
    ap.add_argument("--limit", type=int, default=None, help="ограничить число запросов (смоук)")
    ap.add_argument("--mock-judge", action="store_true",
                    help="оффлайн: псевдо-оценки по рангу без Groq (только для теста логики)")
    ap.add_argument("--export-tasks", default=None,
                    help="выгрузить задачи {query,pid,rank,brief} для внешнего судьи (Kaggle vLLM) и выйти")
    ap.add_argument("--judge-doc", choices=["judge", "thin"], default=JUDGE_DOC,
                    help="документ места для судьи (Groq и --export-tasks): judge — обогащённый, как у gold "
                         "(дефолт); thin — как train-метки v2/v3")
    ap.add_argument("--doc", choices=["reranker", "raw"], default=TRIPLET_DOC,
                    help="документ места в триплетах: reranker — как в проде (дефолт); raw — как у арок v1–v3")
    ap.add_argument("--debug-print", type=int, default=0,
                    help="распечатать пары (ранг, оценка) для первых N запросов")
    args = ap.parse_args()

    J.load_env()                                 # подхватить .env (GROQ_API_KEY и пр.)
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key and not args.mock_judge and not args.export_tasks:
        sys.exit("GROQ_API_KEY не задан (нужен для судьи; или --mock-judge / --export-tasks)")

    criteria = Path(CRITERIA_FILE).read_text(encoding="utf-8") if Path(CRITERIA_FILE).exists() else None
    if criteria is None:
        log.warning("Нет %s — судья пойдёт с дефолтной шкалой (train≠eval критерии!)", CRITERIA_FILE)

    # Кэш — отдельный на каждую модель И документ судьи (оценки по разным документам НЕ смешивать;
    # у thin имя без суффикса — как у кэшей, собранных до 2026-09-28)
    import re as _re
    doc_suffix = "" if args.judge_doc == "thin" else f"__{args.judge_doc}"
    cache_path = args.cache or (f"judge_cache_train__{_re.sub(r'[^0-9a-zA-Z]+', '_', args.judge_model)}"
                                f"{doc_suffix}.jsonl")
    # reasoning-модели (qwen) без 'none' сыплют длинный CoT → обрыв JSON → все нули
    if args.reasoning_effort == "auto":
        reasoning_effort = "none" if "qwen" in args.judge_model.lower() else None
    else:
        reasoning_effort = args.reasoning_effort
    log.info("Судья: %s | reasoning_effort=%s | кэш: %s", args.judge_model, reasoning_effort, cache_path)

    ctx = load_context(args.config)
    queries = load_train_queries(args.train_src, ctx.cfg["eval_path"], args.gold_queries)
    if args.limit:
        queries = queries[:args.limit]
        log.info("Ограничение: первые %d запросов", len(queries))

    # ── выгрузка задач для внешнего судьи (Kaggle vLLM): ретрив + brief, без вызовов LLM ──
    if args.export_tasks:
        n = 0
        with open(args.export_tasks, "w", encoding="utf-8") as f:
            for q in queries:
                cand = R.rank_for_query(ctx, q, mode=RETRIEVE_MODE, k=RETRIEVE_K)
                for rk, pid in enumerate(cand, 1):
                    brief = ctx.cards.document(pid, args.judge_doc)
                    f.write(json.dumps({"query": q, "pid": int(pid), "rank": rk, "brief": brief},
                                       ensure_ascii=False) + "\n")
                    n += 1
        with open(f"{args.export_tasks}.meta.json", "w", encoding="utf-8") as f:   # происхождение → build_triplets
            json.dump({"doc": args.judge_doc}, f, ensure_ascii=False)
        log.info("✅ Задачи для судьи: %s (%d запросов, %d пар, документ %s). Дальше — judge_local_kaggle.py.",
                 args.export_tasks, len(queries), n, args.judge_doc)
        return

    cache = J.load_cache(cache_path)
    rng = random.Random(SEED)

    stats = Counter()
    train_recs, debug_recs = [], []
    for qi, q in enumerate(queries, 1):
        cand = R.rank_for_query(ctx, q, mode=RETRIEVE_MODE, k=RETRIEVE_K)   # судимый топ: ровно RETRIEVE_K
        if not cand:
            stats["empty_pool"] += 1
            continue
        rank = {pid: i + 1 for i, pid in enumerate(cand)}   # 1-based ранг (для читаемости)
        grades = judge_candidates(q, cand, ctx, criteria, api_key, cache, cache_path,
                                  model=args.judge_model, reasoning_effort=reasoning_effort,
                                  mock=args.mock_judge, rank=rank, judge_doc=args.judge_doc)

        if qi <= args.debug_print:
            pairs = sorted(((rank[p], grades[p], p) for p in cand))
            log.info("Q «%s» пары (ранг, оценка, pid):", q)
            for rk, g, p in pairs:
                log.info("   ранг=%2d  оценка=%d  pid=%d", rk, g, p)

        # ленивый источник добора: хвост candgen (ранги RETRIEVE_K+1…DEEP_NEG_K), on-distribution.
        # assemble вызовет его ТОЛЬКО при нехватке hard-негативов → ретрив не тратится зря.
        cand_set = set(cand)
        deep_src = lambda q=q, cand_set=cand_set: [
            p for p in R.rank_for_query(ctx, q, mode=RETRIEVE_MODE, k=DEEP_NEG_K) if p not in cand_set]

        rec_train, rec_debug = assemble(q, cand, rank, grades, ctx, rng, deep_src, doc=args.doc)
        if rec_train is None:
            # либо нет позитива, либо не набрали N_NEG on-distribution негативов
            stats["skipped_no_pos_or_neg"] += 1
            continue
        train_recs.append(rec_train)
        debug_recs.append(rec_debug)
        stats["written"] += 1
        stats["neg_hard"] += rec_debug["n_hard"]      # негативы из разметки судьи (g≤1)
        stats["neg_deep"] += rec_debug["n_deep"]      # добор низкоранговых нулей (БЕЗ оценки судьи)
        stats["deep_filled_recs"] += int(rec_debug["n_deep"] > 0)
        if qi % 25 == 0:
            log.info("  %d/%d запросов | примеров: %d", qi, len(queries), stats["written"])

    # запись в конце (кэш судьи уже сохранён инкрементально → resume)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in train_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(args.out_debug, "w", encoding="utf-8") as f:
        for r in debug_recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(f"{args.out}.meta.json", "w", encoding="utf-8") as f:   # едет в ревизию HF (train sbatch)
        json.dump({"doc": args.doc, "judge_doc": args.judge_doc, "judge_model": args.judge_model},
                  f, ensure_ascii=False)

    log.info("─" * 60)
    log.info("Примеров записано: %d → %s (документ %s, судья видел %s)",
             stats["written"], args.out, args.doc, args.judge_doc)
    log.info("Пропущено (нет pos ИЛИ < %d on-distribution негативов): %d",
             N_NEG, stats["skipped_no_pos_or_neg"])
    log.info("Пустой пул ретривера: %d", stats["empty_pool"])
    if stats["written"]:
        tot_neg = stats["neg_hard"] + stats["neg_deep"]
        log.info("Записей с добором низкоранговых нулей: %d/%d (%.1f%%)",
                 stats["deep_filled_recs"], stats["written"],
                 100 * stats["deep_filled_recs"] / stats["written"])
        log.info("Негативов всего: %d | из разметки судьи (g≤%d): %d (%.1f%%) | "
                 "добором низкоранговых candgen-нулей БЕЗ оценки судьи: %d (%.1f%%)",
                 tot_neg, NEG_GRADE_MAX,
                 stats["neg_hard"], 100 * stats["neg_hard"] / max(tot_neg, 1),
                 stats["neg_deep"], 100 * stats["neg_deep"] / max(tot_neg, 1))
    log.info("Debug: %s | кэш судьи: %s (пушить наружу!)", args.out_debug, cache_path)


if __name__ == "__main__":
    main()
