# -*- coding: utf-8 -*-
"""Саммари карточки в выдаче: описание места (neurosummary) или, если его нет, чистый отзыв."""
from . import resources
from .text import NEG_RE, clean_text, cut_fragment

SUMMARY_MAX_CHARS = 300       # сколько символов саммари отдаём фронту (режем по границе предложения/слова)
SUMMARY_MIN_REVIEW_CHARS = 60 # отзыв короче — не саммари
SUMMARY_REVIEW_SCAN = 5       # сколько первых отзывов рассматривать как кандидатов в саммари
SUMMARY_MIN_NEURO_CHARS = 20  # «Описание» короче — считаем пустым и уходим в отзыв
SUMMARY_CACHE_MAX = 20000     # кэш {pid: саммари} — text_block статичен (тот же кап, что у кэша «почему»)


def _cut_summary(text, max_chars=None):
    """Режем саммари по границе ПРЕДЛОЖЕНИЯ, если она рядом, иначе по слову."""
    max_chars = max_chars or SUMMARY_MAX_CHARS
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    end = max(head.rfind("."), head.rfind("!"), head.rfind("?"), head.rfind("…"))
    if end > max_chars * 0.6:
        return head[:end + 1].strip()
    return cut_fragment(text, max_chars)


_SUMMARY_CACHE = {}      # pid -> (summary, kind); text_block статичен → считаем один раз


def card_summary(pid):
    """(summary, kind): neurosummary (секция «Описание») → kind='neuro';
    иначе лучший отзыв → kind='review'; нет ни того, ни другого → ('', None).
    Чистятся ОБА варианта: в этом датасете neurosummary местами сам является сырым отзывом
    с эмодзи (Apify кладёт в поле что нашёл) — иначе «!!!» и «🔥» доезжают до карточки."""
    pid = int(pid)
    if pid in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[pid]
    card = resources.CTX.cards.card(pid)
    if card is None:
        return "", None
    neuro = clean_text(card.description)
    if len(neuro) >= SUMMARY_MIN_NEURO_CHARS:
        out = (_cut_summary(neuro), "neuro")
    else:
        best = _best_review(card.reviews)
        out = (_cut_summary(best), "review") if best else ("", None)
    if len(_SUMMARY_CACHE) < SUMMARY_CACHE_MAX:
        _SUMMARY_CACHE[pid] = out
    return out


def _best_review(reviews):
    """Лучший отзыв из первых SUMMARY_REVIEW_SCAN (порядок Яндекса ≈ по полезности):
    первый достаточно длинный и без явного негатива; иначе самый длинный из просмотренных."""
    revs = reviews[:SUMMARY_REVIEW_SCAN]
    cleaned = [clean_text(r) for r in revs]
    for c in cleaned:
        if len(c) >= SUMMARY_MIN_REVIEW_CHARS and not NEG_RE.search(c):
            return c
    return max(cleaned, key=len) if cleaned else ""
