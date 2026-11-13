# -*- coding: utf-8 -*-
"""Сборка обучающих триплетов реранкера: параметры отбора pos/neg, антиутечка запросов, assemble().

Вынесено из 01_build_train_data.py, чтобы 01b_neg_bm25_gold и build_triplets брали ту же логику
обычным импортом (раньше — загрузкой 01 по пути файла). 01_build_train_data.py — CLI-обёртка.
Документы места — place_search.documents.place_cards (термины — CONTEXT.md)."""
import logging
from pathlib import Path

from pipelines.training.triplets.sanitize_train_data import get_title   # дедуп негативов по названию

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ отбора pos/neg (train = eval = прод)
# ─────────────────────────────────────────────────────────────────────
RETRIEVE_MODE = "all"         # режим ретрива (как в проде)
N_NEG         = 7             # негативов на запрос (train_group_size=8 → 1 pos + 7 neg)
MAX_POS       = 1             # сколько позитивов брать (топ по рангу); None = все с оценкой 3
POS_GRADE     = 3             # оценка судьи для позитива
NEG_GRADE_MAX = 1             # негатив = оценка судьи ≤ этого (0-1). g=2 — размытая зона судьи
                              # (калибровка: κ надёжна на границе {0,1}|{2,3}, плывёт внутри 2↔3),
                              # брать 2 в негативы = риск ложного негатива.
DEEP_NEG_K    = 100           # глубина candgen для добора НИЗКОРАНГОВЫХ нулей (хвост ретривера,
                              # rank>RETRIEVE_K): on-distribution замена корпусному рандому.
                              # ≤ прод retrieval_k → те же пары, что реранкер видит на инференсе.
TRIPLET_DOC   = "reranker"      # текст pos/neg в триплетах — как в проде; raw = формат арок v1–v3
SEED          = 42


# ─────────────────────────────────────────────────────────────────────
# Антиутечка: нормализация и фильтр пересечений с eval/gold
# ─────────────────────────────────────────────────────────────────────
def norm(q):
    return " ".join(str(q).lower().split())

def read_gold_queries(path):
    out = []
    if not Path(path).exists():
        log.warning("gold-запросы не найдены: %s", path)
        return out
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or set(line) <= {"_", "-"}:   # пустые и разделители секций
            continue
        out.append(line)
    return out


# ─────────────────────────────────────────────────────────────────────
# Сборка триплета из оценок
# ─────────────────────────────────────────────────────────────────────
def assemble(q, cand, rank, grades, ctx, rng, deep_neg_source=None, doc=TRIPLET_DOC):
    """Собирает триплет ТОЛЬКО из candgen этой query (on-distribution, требование руководителя:
    негативы = пары с той же query, item из реального кандгена, иначе сдвиг распределения на инференсе).

    pos      = оценка POS_GRADE (топ MAX_POS по рангу ретривера);
    neg hard = candgen с оценкой ≤ NEG_GRADE_MAX (0-1), по рангу ретривера ↑ (высокий ранг = труднее);
    добор    = НИЗКОРАНГОВЫЕ candgen-нули (хвост ретривера rank>RETRIEVE_K, оценки судьи нет →
               считаем 0 по низкому рангу). НЕ рандом корпуса, НЕ cross-query.
    Если даже так < N_NEG негативов — дропаем запрос (return None), чтобы не тащить off-distribution.

    deep_neg_source: callable()->[pid] ИЛИ список pid хвоста candgen (без судимого cand).
                     ЛЕНИВЫЙ: вызывается ТОЛЬКО если hard-негативов < N_NEG → когда их хватает,
                     ретрив не запускается (оптимизация). None → добора нет (шим без ретривера).
    doc: документ места для текстов pos/neg (src/place_search/documents/place_cards). Ключ дедупа сетевых дублей — ВСЕГДА
         по сырому документу, чтобы смена doc не меняла отбор негативов.
    Возвращает (record_train, record_debug) или (None, None)."""
    pos_pids = sorted((p for p in cand if grades.get(p) == POS_GRADE), key=lambda p: rank[p])
    if MAX_POS:
        pos_pids = pos_pids[:MAX_POS]
    if not pos_pids:
        return None, None
    pos_set = set(pos_pids)

    neg_pids, seen_titles = [], set()
    # названия позитивов — в стоп-лист (сетевые дубли: один текст, разные pid → позитив в негативы)
    for p in pos_pids:
        raw = ctx.cards.document(p, "raw")
        seen_titles.add(get_title(raw) or raw[:60].lower())

    def _try_add(pid):
        if pid in pos_set or pid in neg_pids:
            return False
        raw = ctx.cards.document(pid, "raw")
        if not raw:
            return False
        key = get_title(raw) or raw[:60].lower()
        if key in seen_titles:
            return False
        seen_titles.add(key)
        neg_pids.append(pid)
        return True

    # hard: candgen с оценкой ≤ NEG_GRADE_MAX, по рангу ретривера ↑
    hard = sorted((p for p in cand if p not in pos_set
                   and grades.get(p) is not None and 0 <= grades.get(p) <= NEG_GRADE_MAX),
                  key=lambda p: rank[p])
    n_hard = 0
    for pid in hard:
        if len(neg_pids) >= N_NEG:
            break
        if _try_add(pid):
            n_hard += 1

    # добор: низкоранговые candgen-нули (хвост ретривера) — on-distribution, не рандом корпуса.
    # Источник ЛЕНИВЫЙ: если hard уже набрал N_NEG, deep_neg_source НЕ вызывается → ретрив не идёт.
    n_deep, deep_list = 0, []
    if len(neg_pids) < N_NEG and deep_neg_source is not None:
        deep_list = deep_neg_source() if callable(deep_neg_source) else list(deep_neg_source)
        for pid in deep_list:
            if len(neg_pids) >= N_NEG:
                break
            if _try_add(pid):
                n_deep += 1

    if len(neg_pids) < N_NEG:
        return None, None   # не набрали on-distribution негативов → дроп (не рандомим корпусом)

    deep_set = set(deep_list)
    pos_txt = [ctx.cards.document(p, doc) for p in pos_pids]
    neg_txt = [ctx.cards.document(p, doc) for p in neg_pids]
    rec_train = {"query": q, "pos": pos_txt, "neg": neg_txt}
    rec_debug = {
        "query": q,
        "pos": [{"pid": int(p), "rank": rank[p], "grade": grades.get(p)} for p in pos_pids],
        "neg": [{"pid": int(p), "rank": rank.get(p, -1),
                 "grade": grades.get(p),                        # None → нуль по низкому рангу (добор)
                 "deep_filled": p in deep_set and grades.get(p) is None}
                for p in neg_pids],
        "n_hard": n_hard, "n_deep": n_deep,
    }
    return rec_train, rec_debug
