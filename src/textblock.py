# -*- coding: utf-8 -*-
"""
textblock.py — компактизация text_block перед показом кросс-энкодеру/судье.
============================================================================
Проблема данных: секция «Особенности» (features) часто раздута тег-супом Яндекса —
префикс повторяется десятки раз («виды квестов: X» ×30), плюс near-дубли
(«способ оплаты: оплата картой» и «Оплата картой»). Фичи идут ДО «Отзывы», поэтому
при усечении text_block[:N] отзывы (где реальный сигнал релевантности) ВЫПАДАЮТ из окна.
Бьёт и по реранкеру (doc_fn режет ~512 токенов), и по судье (brief 1500 симв).

Решение (БЕЗ переиндексации — применяется на лету, не в FAISS/BM25):
схлопнуть «Особенности» — сгруппировать по префиксу до ':' («X: a; X: b» → «X: a, b»),
дедупнуть значения, ограничить число значений на группу и общую длину секции.
Остальные секции — байт-в-байт (только фичи меняются → у мест без фич doc не меняется).

ОДНА функция для реранкера (rerank_stage3.make_doc_fn) и судьи (gold_pool_to_tasks --meta):
материал, который скорит модель, и материал, который видит судья, остаются идентичны.
"""
import os
import csv
import re

# Метки секций (те же, что в 06_build_gold_pool.parse_text_block; порядок из make_full_dataset).
_TB_LABELS = ("Название", "Категории", "Рейтинг", "Описание", "Особенности", "Отзывы", "Метро", "Адрес")
_TB_RE = re.compile(r"(?m)^(" + "|".join(_TB_LABELS) + r"):[ \t]*")

# Вариант 1 обогащения (БЕЗ переиндексации): секции Часы/Аспекты подмешиваются в doc реранкера
# и карточку судьи НА ЛЕТУ из карты pid→{hours,aspects}. FAISS/BM25 не трогаются → пул тот же.
DEFAULT_EXTRA_MAP = "data/aspects_hours_map.csv"
_extra_cache = {}


def load_extra_map(path=DEFAULT_EXTRA_MAP):
    """{pid: {"hours": str, "aspects": str}} из data/aspects_hours_map.csv (stdlib csv, без pandas).
    Кэш по пути. Нет файла → {} (обогащение просто не применяется, doc = как был)."""
    if path in _extra_cache:
        return _extra_cache[path]
    m = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    pid = int(row["place_id"])
                except (ValueError, KeyError, TypeError):
                    continue
                m[pid] = {"hours": (row.get("hours") or "").strip(),
                          "aspects": (row.get("aspects") or "").strip()}
    _extra_cache[path] = m
    return m


def _parse_sections(tb):
    """text_block → [(label, body), ...] в порядке появления (метки из _TB_LABELS)."""
    ms = list(_TB_RE.finditer(tb))
    secs = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(tb)
        secs.append((m.group(1), tb[m.end():end].strip()))
    return secs


def compact_features(feat, max_per_group=8, max_chars=500):
    """«X: a; X: b; X: c; solo» → «X: a, b, c; solo». Дедуп значений (регистронезависимо),
    кап значений на группу (хвост → «…») и общей длины. Порядок первого появления сохранён."""
    if not feat:
        return ""
    items = [s.strip() for s in str(feat).split(";") if s.strip()]
    slots, index, seen_solo = [], {}, set()
    for it in items:
        # «префикс: значение» — если после ':' есть непустой текст; иначе трактуем как solo
        if ":" in it and it.split(":", 1)[1].strip():
            pre, _, val = it.partition(":")
            pre, val = pre.strip(), val.strip()
            key = pre.lower()
            if key not in index:
                slot = {"label": pre, "vals": [], "seen": set()}
                index[key] = slot
                slots.append(slot)
            slot = index[key]
            if val.lower() not in slot["seen"]:
                slot["seen"].add(val.lower())
                slot["vals"].append(val)
        else:
            solo = it.rstrip(":").strip()
            if solo and solo.lower() not in seen_solo:
                seen_solo.add(solo.lower())
                slots.append({"label": solo, "vals": None})
    parts = []
    for s in slots:
        if s["vals"] is None:                      # solo-фича без значения
            parts.append(s["label"])
        elif s["vals"]:
            vals = s["vals"][:max_per_group]
            more = "…" if len(s["vals"]) > max_per_group else ""
            parts.append(f"{s['label']}: {', '.join(vals)}{more}")
    out = "; ".join(parts)
    if len(out) > max_chars:
        out = out[:max_chars].rstrip(" ;,") + "…"
    return out


def compact_text_block(tb, max_chars=1500, max_per_group=8, max_feat_chars=500, extra=None):
    """Схлопывает «Особенности» и (Вариант 1) подмешивает секции Часы/Аспекты из extra
    ({"hours","aspects"}), затем режет до max_chars. Так отзывы не выпадают, а судья/реранкер
    видят агрегированный сигнал (часы, аспекты с тональностью).

    Без extra — старый путь: только «Особенности» в месте (прочие секции байт-в-байт).
    С extra — распарсить секции, вставить Часы (после Рейтинг) и Аспекты (после Описание),
    схлопнуть Особенности, пересобрать. Без секций → tb[:max_chars]."""
    tb = str(tb or "")
    hours = (extra or {}).get("hours") or ""
    aspects = (extra or {}).get("aspects") or ""

    if not hours and not aspects:
        ms = list(_TB_RE.finditer(tb))
        for i, m in enumerate(ms):
            if m.group(1) != "Особенности":
                continue
            start = m.end()
            end = ms[i + 1].start() if i + 1 < len(ms) else len(tb)
            body_raw = tb[start:end]
            trail = body_raw[len(body_raw.rstrip()):]      # хвостовые \n/пробелы до след. секции — сохраняем
            compacted = compact_features(body_raw.strip(), max_per_group=max_per_group, max_chars=max_feat_chars)
            tb = tb[:start] + compacted + trail + tb[end:]
            break
        return tb[:max_chars]

    # enrich-путь
    secs = _parse_sections(tb)
    if not secs:
        return tb[:max_chars]
    has_desc = any(lbl == "Описание" for lbl, _ in secs)
    out = []
    for label, body in secs:
        if label == "Особенности":
            body = compact_features(body, max_per_group=max_per_group, max_chars=max_feat_chars)
        if body:
            out.append(f"{label}: {body}")
        if label == "Рейтинг":
            if hours:
                out.append(f"Часы: {hours}")
            if aspects and not has_desc:                   # нет Описания → аспекты после Рейтинг
                out.append(f"Аспекты: {aspects}")
        if label == "Описание" and aspects:
            out.append(f"Аспекты: {aspects}")
    return "\n".join(out)[:max_chars]
