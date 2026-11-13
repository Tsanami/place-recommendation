# -*- coding: utf-8 -*-
"""Оценки судьи в демке («метрика в моменте»): кэш gold full-pool, ремап qid → текст запроса,
причины, почему оценок нет, и метрики выдачи (формулы — src/place_search/ranking_metrics)."""
import json
import logging
import os

from place_search.core.paths import REPO_ROOT

log = logging.getLogger(__name__)

# ── оценки судьи для режима «метрика в моменте» (только gold-запросы, 67 шт.) ──
# Первый существующий кэш побеждает. Формат {q, pid, g}; q = ТЕКСТ запроса (bytext)
# ИЛИ qid (финальный кэш) — оба понимаем. Llama выше Qwen: судья ближе к человеку (κ 0.69 vs 0.47).
JUDGE_CACHES = [
    str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl"),   # Llama-3.3-70B CoT, q=qid (основная)
    str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.bytext.jsonl"),
    str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/qwen2.5-72b-awq_cot.bytext.jsonl"),    # Qwen72B CoT full-pool (запасной)
]
GOLD_QUERIES = str(REPO_ROOT / "data/gold/gold_set/gold_queries.jsonl")       # qid↔текст (для кэшей с q=qid)

# ── метрики судьи: ФИКСИРОВАННАЯ глубина ──
# Метрики считаем всегда @METRICS_K, независимо от того, сколько карточек показано
# (было @N показанных: при top_n=30 «prec@30» несравним ни с 07_eval_gold, ни между экранами).
# 10 = как в pipelines/evaluation/gold/07_eval_gold.py (ks=(1,5,10), map@10, mrr@10, ndcg@10).
METRICS_K = 10

_JUDGE = None            # норм. текст запроса -> {pid: g} (лениво из JUDGE_CACHES)
_JUDGE_SRC = None        # имя файла-источника (показываем в UI — чтобы знать, чей судья)
_JUDGE_STATUS = "not_loaded"   # ok | no_cache | no_query_map | error — почему режим недоступен


def norm_query(q):
    return " ".join(str(q).lower().split())


def _looks_like_qid(k):
    """'g000' — это qid из кэша, а не текст запроса (значит ремап qid→текст не сработал)."""
    return len(k) > 1 and k[0] == "g" and k[1:].isdigit()


def _load_judge():
    """Оценки судьи gold full-pool → {норм. текст запроса: {pid: g}}.

    Мягко: нет кэша / нет карты qid→текст → режим недоступен, ПРИЧИНА в _JUDGE_STATUS
    (её отдаём в /health и на фронт — иначе сбой выглядит как «запрос не из gold»).
    НЕУДАЧУ НЕ КЭШИРУЕМ (_JUDGE остаётся None): файл, положенный уже после старта бэкенда,
    подхватится на следующем запросе без рестарта процесса."""
    global _JUDGE, _JUDGE_SRC, _JUDGE_STATUS
    if _JUDGE:                                   # успешная загрузка кэшируется, пустая — нет
        return _JUDGE
    try:
        qid2text = {}
        if os.path.exists(GOLD_QUERIES):
            for ln in open(GOLD_QUERIES, encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    qid2text[r["qid"]] = r["query"]
        path = next((p for p in JUDGE_CACHES if os.path.exists(p)), None)
        if path is None:
            _JUDGE_STATUS = "no_cache"
            log.warning("Оценки судьи ВЫКЛЮЧЕНЫ: не найден ни один кэш. Искал %s | CWD=%s",
                        JUDGE_CACHES, os.getcwd())
            return {}
        m = {}
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            text = qid2text.get(r["q"], r["q"])          # q=qid → текст; иначе уже текст
            m.setdefault(norm_query(text), {})[int(r["pid"])] = int(r["g"])
        # Ловушка (наступали на Colab): кэш ключуется по qid (g000…), а GOLD_QUERIES рядом нет →
        # ключами карты остаются qid, запрос пользователя не сопоставляется НИКОГДА,
        # и внешне это неотличимо от «запрос не из gold-набора». Ловим явно.
        if m and all(_looks_like_qid(k) for k in m):
            _JUDGE_STATUS = "no_query_map"
            log.warning("Оценки судьи ВЫКЛЮЧЕНЫ: кэш %s ключуется по qid, а %s не найден "
                        "(CWD=%s) — qid→текст не сопоставить", path, GOLD_QUERIES, os.getcwd())
            return {}
        _JUDGE, _JUDGE_SRC, _JUDGE_STATUS = m, os.path.basename(path), "ok"
        log.info("Оценки судьи: %d запросов, источник %s", len(_JUDGE), path)
    except Exception as e:
        _JUDGE_STATUS = "error"
        log.warning("Оценки судьи не загружены: %s", e)
        return {}
    return _JUDGE


def judge_status():
    """Статус режима оценок для /health и UI: доступен ли, почему нет, сколько запросов покрыто."""
    m = _load_judge()
    return {"available": bool(m), "reason": _JUDGE_STATUS,
            "source": _JUDGE_SRC, "n_queries": len(m)}


def grades_for(query):
    """{pid: оценка 0-3} для дословного gold-запроса или None (не gold / оценок нет)."""
    return _load_judge().get(norm_query(query))


def _judge_metrics(items, pool_grades, shown):
    """Метрики «в моменте» по выдаче — place_search.ranking_metrics (те же формулы, что у 07 и у JS-двойника
    фронта), ФИКСИРОВАННАЯ глубина METRICS_K, а не «сколько показано». items уже обрезаны до METRICS_K.
    Значения не округлены — округляет фронт; R = 0 → бинарные метрики null («—»)."""
    from place_search.ranking_metrics import query_metrics
    if not items:
        return None
    m = query_metrics([it["pid"] for it in items], pool_grades, k=METRICS_K)
    if m is not None:
        m["shown"] = shown                       # карточек В ВЫДАЧЕ (метрики всё равно @METRICS_K)
    return m


def block(query, retriever, reranked, metrics_q, metrics_r, hidden):
    """Блок judge ответа /search. Запрос из gold → оценки на карточках (judge_g) и метрики
    ретривера и выдачи @METRICS_K; иначе — причина, почему оценок нет.
    metrics_q / metrics_r — шортлисты для метрик (их может быть больше показанных: при top_n < 10
    шортлист расширен до METRICS_K); hidden — скрытые фильтром (видно, если спрятали g=3)."""
    grades = grades_for(query)
    if grades is None:
        # причина важнее факта: «кэша нет» и «запрос не из gold» лечатся по-разному
        return {"matched": False, "source": _JUDGE_SRC,
                "reason": "not_gold" if _JUDGE_STATUS == "ok" else _JUDGE_STATUS}
    # оценку вешаем и на ПОКАЗАННЫЕ карточки (их может быть больше METRICS_K), и на те,
    # по которым считаются метрики, и на скрытые фильтром
    for it in retriever + reranked + metrics_q + metrics_r + hidden:
        it["judge_g"] = grades.get(it["pid"])
    return {"matched": True, "source": _JUDGE_SRC, "reason": "ok", "k": METRICS_K,
            "metrics": {
                "retriever": _judge_metrics(metrics_q, grades, shown=len(retriever)),
                "reranked": _judge_metrics(metrics_r, grades, shown=len(reranked))},
            # оценки всего пула: по ним офлайн-фронт пересчитывает метрики после
            # фильтров/сортировки теми же формулами (apps/web/ranking_metrics.js)
            "pool_grades": {str(p): g for p, g in grades.items()}}
