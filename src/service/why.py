# -*- coding: utf-8 -*-
"""«Почему подходит»: 0-2 КОРОТКИХ куска ИЗ ДАННЫХ МЕСТА под запрос (дословно, без генерации) —
положительные аспекты, предложения отзывов, фичи из «Особенностей».

Скоринг = косинус jina(запрос, фрагмент) + бонус за пересечение лемм (pymorphy3 через ctx.tokenize).
Ничего не прошло порог → why=[] (пусто лучше, чем нерелевантно — фронт просто не рисует блок).
Всё работает НА ЛЕТУ из карточки места (ctx.cards: отзывы, особенности, аспекты) — переиндексации нет.
Отбор зависит только от запроса и места, поэтому why_data (POST /why) даёт те же фрагменты,
что cascade_data(why=True). scored/select — ещё и для подбора порога (scripts/why_tune.py)."""
import logging
import re

import numpy as np

from . import resources
from .text import NEG_RE, clean_text, cut_fragment

log = logging.getLogger(__name__)

WHY_MIN_SCORE = 0.46          # порог итогового скора; подобран scripts/why_tune.py (см. таблицу в отчёте)
WHY_LEMMA_BONUS = 0.02        # прибавка за КАЖДУЮ общую лемму запроса и фрагмента
WHY_LEMMA_BONUS_MAX = 3       # ...но не более чем за N лемм (иначе длинный фрагмент выигрывает формально)
WHY_MAX_FRAGMENTS = 2         # сколько фрагментов показываем на карточке
WHY_MAX_TAG_FRAGMENTS = 1     # из них не больше одного «тега» (аспект/фича): у коротких строк косинус
                              # систематически выше, чем у предложений, — иначе они вытесняют отзывы
WHY_MAX_CHARS = 90            # длина фрагмента в выдаче (режем по границе слова, добавляем «…»)
WHY_CAND_PER_PLACE = 10       # кандидатов на место → кодируем; латентность ≈ 27 мс/фрагмент на MPS
WHY_MIN_FRAG_CHARS = 20       # предложение короче — не информативно («Очень вкусно.»). 20, а не 25:
                              # «Очень вкусная шаурма!» = 21 символ, и это лучший возможный фрагмент
WHY_MAX_FRAG_CHARS = 220      # длиннее — это абзац, а не фрагмент
WHY_SENT_POOL = 60            # сколько предложений отзывов держать в кандидатах места (до отбора)
WHY_ENC_MAX_LEN = 64          # max_length кодировщика для фрагментов (хватает на 220 символов)
WHY_ENC_BATCH = 32            # батч jina. На MPS каждый forward материализует LoRA-эмбеддинги (~1 ГБ,
                              # ~0.8 с) → батч крупнее = заметно быстрее, но 64 ловит OOM; при OOM
                              # _encode_fragments сам откатывается на половинный батч
WHY_ENC_CHUNK = 64            # сколько текстов кодировать за один вызов encode_text НА MPS; между
                              # вызовами чистим кэш — иначе временные LoRA-тензоры копятся в OOM.
                              # На cuda/cpu ограничение не нужно: вся выдача уходит ОДНИМ вызовом
WHY_EMB_CACHE_MAX = 20000     # кэш эмбеддингов {текст фрагмента: вектор}, FIFO (повторные запросы — бесплатно)
WHY_FRAG_CACHE_MAX = 20000    # кэш разобранных кандидатов {pid: [...]} — text_block статичен
WHY_DEDUP_JACCARD = 0.6       # пересечение лемм выше → считаем фрагменты дублями
WHY_ASPECT_MAX = 2            # аспектов в кандидаты (их мало и они короткие — не занимаем ими слоты)
WHY_FEATURE_MAX = 2           # фич в кандидаты; остальные слоты — предложениям отзывов (там сигнал)
WHY_ASPECT_MIN_POS = 5        # аспект «положительный», если ≥5 плюсов ...
WHY_ASPECT_POS_RATIO = 3.0    # ... и плюсов ≥3× больше минусов (иначе аспект спорный — не показываем)
WHY_MAX_PIDS = 30             # мест в одном запросе /why: фронт шлёт страницу (10), больше — обрезаем

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
# русский грустный смайл «(((» / «все желтое(» — негатив без единого «негативного» слова.
# Ловим НЕПАРНУЮ открывающую скобку (у парной «(текст)» пара есть).
_SAD_SMILE_RE = re.compile(r"\((?=[^)]*$)")
# фича-отрицание: «доставка еды: нет по умолчанию», «вход на коляске: недоступно»
_FEAT_NEG_RE = re.compile(r":\s*(нет|недоступн|отсутств|не предоставл|запрещ|не специализ)", re.I)
# фичи-пустышки (ничего не объясняют в выдаче)
_FEAT_SKIP_RE = re.compile(r"^(кухня|способ оплаты|цены|акции|тип оплаты)\s*:\s*$", re.I)

_WHY_FRAGS = {}          # pid -> [{text, source, ...}] — статичные кандидаты места (разбор text_block)
_WHY_EMB = {}            # текст фрагмента -> np.ndarray(1024) нормированный (FIFO, WHY_EMB_CACHE_MAX)
_LEMMA_CACHE = {}        # текст -> frozenset лемм (ctx.tokenize дорогой на длинных строках)


def _lemmas(text):
    """Леммы строки через ctx.tokenize (pymorphy3 + выброс стоп-слов) с кэшем."""
    key = text[:200]
    v = _LEMMA_CACHE.get(key)
    if v is None:
        v = frozenset(resources.CTX.tokenize(text)) if resources.CTX is not None else frozenset()
        if len(_LEMMA_CACHE) < 50000:
            _LEMMA_CACHE[key] = v
    return v


def _positive_aspects(card):
    """Аспекты места с ПОЛОЖИТЕЛЬНОЙ тональностью → [(имя, плюсы, минусы)], по убыванию плюсов.
    Источник — агрегат по всем отзывам (card.aspects). Негативные не берём НИКОГДА:
    «почему подходит» из «Персонал (+3/−40)» — ложь, даже если косинус высокий."""
    out = []
    for name, pos, neg in card.aspects:
        if not name or pos < WHY_ASPECT_MIN_POS:
            continue
        if pos < WHY_ASPECT_POS_RATIO * max(neg, 1):
            continue                                  # спорный аспект (минусов заметно) — пропускаем
        out.append((name, pos, neg))
    out.sort(key=lambda t: -t[1])
    return out


def _feature_items(features):
    """Особенности места → список фич-строк (дословно), без отрицаний и пустышек.
    Дедуп по префиксу до ':' — иначе тег-суп Яндекса («тип заведения: X» ×30) съедает все слоты."""
    out, seen = [], set()
    for it in features:
        if len(it) < 4 or _FEAT_SKIP_RE.match(it) or _FEAT_NEG_RE.search(it):
            continue
        key = it.split(":", 1)[0].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _review_sentences(reviews):
    """Отзывы места → [(текст, № отзыва, № предложения в отзыве)] дословно. Внутри отзыва
    режем по .!?… Отбрасываем слишком короткие/длинные и явно негативные.
    Номера нужны для round-robin отбора кандидатов (см. _pick_candidates)."""
    out = []
    for ri, rev in enumerate(reviews):
        si = 0
        for s in _SENT_SPLIT_RE.split(rev):
            s = " ".join(s.split()).strip(" -—·")
            if not (WHY_MIN_FRAG_CHARS <= len(s) <= WHY_MAX_FRAG_CHARS):
                continue
            if not re.search(r"[а-яё]", s, re.I) or NEG_RE.search(s) or _SAD_SMILE_RE.search(s):
                continue
            out.append((s, ri, si))
            si += 1
    return out


def _place_fragments(pid):
    """Все кандидаты-фрагменты места (статичны → кэшируем): положительные аспекты, фичи,
    предложения отзывов. Ничего не генерируем — только куски исходных данных."""
    pid = int(pid)
    cached = _WHY_FRAGS.get(pid)
    if cached is not None:
        return cached
    card = resources.CTX.cards.card(pid)
    if card is None:
        return []
    frs = [{"text": n, "source": "aspect", "pos": p, "neg": ng}
           for n, p, ng in _positive_aspects(card)[:WHY_ASPECT_MAX]]
    frs += [{"text": f, "source": "feature"} for f in _feature_items(card.features)[:WHY_FEATURE_MAX]]
    frs += [{"text": t, "source": "review", "ri": ri, "si": si}
            for t, ri, si in _review_sentences(card.reviews)[:WHY_SENT_POOL]]
    if len(_WHY_FRAGS) < WHY_FRAG_CACHE_MAX:
        _WHY_FRAGS[pid] = frs
    return frs


def _pick_candidates(frs, q_lem):
    """До WHY_CAND_PER_PLACE кандидатов на место (ограничитель латентности: кодируем только их).

    Порядок: (1) пересечение лемм с запросом — дешёвый признак «про то же»;
    (2) при равенстве — ROUND-ROBIN по отзывам (первые предложения ВСЕХ отзывов, потом вторые…).
    Round-robin важен: у места до 10 отзывов по 5-15 предложений, а слотов 6 — если брать подряд,
    все они уйдут в первый отзыв, и тематическое попадание из остальных мы просто не закодируем
    (наступали: «Очень вкусная шаурма!» лежала в 1-м отзыве, а слоты съели его же соседние фразы).
    Аспекты/фичи проходят всегда — их мало (≤2+2) и они короткие."""
    head = [f for f in frs if f["source"] != "review"]
    sents = [f for f in frs if f["source"] == "review"]
    slots = max(WHY_CAND_PER_PLACE - len(head), 0)
    ranked = sorted(sents, key=lambda f: (-len(q_lem & _lemmas(f["text"])),
                                          f.get("si", 0), f.get("ri", 0)))[:slots]
    return (head + ranked)[:WHY_CAND_PER_PLACE]


def _encode_fragments(texts):
    """Эмбеддинги фрагментов ОДНИМ вызовом (нормированы, как encode_query) + FIFO-кэш по тексту.
    Кэш важен: text_block статичен, поэтому повторный запрос по тем же местам — бесплатный.
    На MPS накладные ~0.8 с НА БАТЧ (jina-clip материализует LoRA-эмбеддинги) → чем меньше
    батчей, тем быстрее; при OOM откатываемся на половинный батч, а не падаем."""
    new = [t for t in dict.fromkeys(texts) if t not in _WHY_EMB]
    if not new:
        return _WHY_EMB
    import torch
    chunk = WHY_ENC_CHUNK if str(getattr(resources.CTX, "device", "")) == "mps" else len(new)
    for i in range(0, len(new), chunk):
        part = new[i:i + chunk]
        batch = WHY_ENC_BATCH
        while True:
            try:
                with torch.no_grad():
                    vecs = resources.CTX.model.encode_text(part, max_length=WHY_ENC_MAX_LEN,
                                                           batch_size=batch,
                                                           show_progress_bar=False)  # normalize_embeddings=True
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or batch <= 4:
                    raise
                batch //= 2
                log.warning("why: OOM кодировщика → батч %d", batch)
                _mps_gc()
        for t, v in zip(part, np.asarray(vecs, dtype=np.float32)):
            if len(_WHY_EMB) >= WHY_EMB_CACHE_MAX:
                _WHY_EMB.pop(next(iter(_WHY_EMB)))              # FIFO: dict хранит порядок вставки
            _WHY_EMB[t] = v
        _mps_gc()
    return _WHY_EMB


def _mps_gc():
    """Освободить кэш MPS: jina-clip материализует LoRA-веса (~1 ГБ) на каждый forward,
    на серии запросов это копится и валит процесс в OOM. На cuda/cpu — no-op."""
    if str(getattr(resources.CTX, "device", "")) == "mps":
        import gc
        import torch
        gc.collect()
        torch.mps.empty_cache()


def scored(query, pids, q_vec=None):
    """{pid: [(score, cos, фрагмент), ...]} — все кандидаты со скорами, по убыванию.
    score = косинус jina(запрос, фрагмент) + WHY_LEMMA_BONUS × (общие леммы, не больше MAX).
    Кодирование — ОДНИМ батчем на всю выдачу (иначе на MPS ~0.9 с накладных на каждый вызов)."""
    q_lem = _lemmas(query)
    cands = {int(p): _pick_candidates(_place_fragments(p), q_lem) for p in pids}
    texts = [f["text"] for v in cands.values() for f in v]
    if not texts:
        return {}
    if q_vec is None:
        # запрос кодируем ТЕМ ЖЕ батчем, что и фрагменты: отдельный encode_query стоит ещё ~0.8 с
        # на MPS (та же LoRA-материализация). max_length только усекает → вектор тот же, что в FAISS.
        emb = _encode_fragments([query] + texts)
        qv = emb[query]
    else:
        emb = _encode_fragments(texts)
        qv = np.asarray(q_vec).reshape(-1)
    out = {}
    for pid, frs in cands.items():
        scored = []
        for f in frs:
            v = emb.get(f["text"])
            if v is None:
                continue
            cos = float(np.dot(qv, v))
            hits = min(len(q_lem & _lemmas(f["text"])), WHY_LEMMA_BONUS_MAX)
            scored.append((cos + WHY_LEMMA_BONUS * hits, cos, f))
        scored.sort(key=lambda t: -t[0])
        out[pid] = scored
    return out


def select(scored, min_score=None, max_frags=None):
    """Порог → кап «тегов» → дедуп близких → обрезка. Возвращает (why, why_meta).
    Ничего не прошло порог → ([], []) — фронт просто не рисует блок (пусто лучше, чем мимо)."""
    min_score = WHY_MIN_SCORE if min_score is None else min_score
    max_frags = max_frags or WHY_MAX_FRAGMENTS
    why, meta, taken, tags = [], [], [], 0
    for sc, cos, f in scored:
        if sc < min_score:
            break                                    # список отсортирован — дальше только хуже
        is_tag = f["source"] != "review"
        if is_tag and tags >= WHY_MAX_TAG_FRAGMENTS:
            continue
        lem = _lemmas(f["text"])
        if any(lem and prev and len(lem & prev) / len(lem | prev) >= WHY_DEDUP_JACCARD
               for prev in taken):
            continue                                 # почти тот же текст (сетевые отзывы-близнецы)
        txt = cut_fragment(clean_text(f["text"]), WHY_MAX_CHARS)   # без эмодзи/«)))» (кодировали сырой)
        if not txt:
            continue                                 # фрагмент был из одних эмодзи — бюджет не тратим
        taken.append(lem)
        tags += int(is_tag)
        why.append(txt)
        meta.append({"text": txt, "source": f["source"], "score": round(sc, 3)})
        if len(why) >= max_frags:
            break
    return why, meta


def attach(query, items, q_vec=None):
    """Проставляет items[i]['why'] (0-2 строки) и ['why_meta'] (источник+скор — для dev-сайдбара)."""
    if not items:
        return
    by_pid = scored(query, [it["pid"] for it in items], q_vec=q_vec)
    for it in items:
        why, meta = select(by_pid.get(int(it["pid"]), []))
        it["why"] = why
        it["why_meta"] = meta


def attach_safe(query, items):
    """attach под resources.ENC_LOCK и без падения поиска: сбой кодировщика (на MPS ловили OOM) →
    why=[] у всех карточек. Возвращает затраченные миллисекунды (timing_ms.why)."""
    import time
    t = time.perf_counter()
    with resources.ENC_LOCK:
        try:
            attach(query, items)
        except Exception as e:
            log.warning("why отключён для этого запроса: %s: %s", type(e).__name__, e)
            for it in items:
                it["why"], it["why_meta"] = [], []
    return round((time.perf_counter() - t) * 1000)


def why_data(query, pids):
    """«Почему подходит» отдельной порцией (POST /why): фронт рисует выдачу без why и догружает
    блоки по странице. Отбор зависит только от запроса и места (не от арки и не от соседей
    по выдаче), поэтому фрагменты те же, что дал бы cascade_data(why=True).
    → {query, items:[{pid, why, why_meta}] в порядке pids без дублей, timing_ms:{why}}."""
    resources.boot()
    query = (query or "").strip()
    if not query:
        return {"error": "empty_query"}
    items = [{"pid": p} for p in dict.fromkeys(int(p) for p in pids)][:WHY_MAX_PIDS]
    ms = attach_safe(query, items)
    return {"query": query, "items": items, "timing_ms": {"why": ms}}
