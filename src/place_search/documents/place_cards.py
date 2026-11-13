# -*- coding: utf-8 -*-
"""
place_cards.py — карточка места и её документы (единственный владелец формата text_block).
==========================================================================================
Место хранится одной строкой text_block (см. docs/adr/0001). Модуль один раз разбирает её в
КАРТОЧКУ МЕСТА (секции, отзывы, особенности, аспекты, часы) и отдаёт ДОКУМЕНТ по имени
потребителя (термины — CONTEXT.md):

    reranker — что кросс-энкодер скорит в проде: «Особенности» схлопнуты + Часы/Аспекты, 1500 симв.
    judge    — что видят LLM-судья и человек-разметчик: то же обогащение, 2000 симв (оракул богаче).
    index    — полный text_block: по нему строятся FAISS (jina) и BM25.
    raw      — сырой text_block[:1500]: формат обучения арок v1–v3.
    thin     — исторический: описание + 2 отзыва; по нему ставились train-метки v2/v3.

Инварианты:
  • под одним именем — всегда один и тот же текст: бюджеты — часть определения документа,
    переопределений нет (другой бюджет = новый документ с новым именем);
  • документы побайтно совпадают с тем, на чём получены judge-кэши и таблицы абляции;
  • обогащённый документ (reranker/judge) НЕ может тихо выродиться в сырой: при первом обращении
    проверяется карта Часы/Аспекты и то, что документ отличается от сырого (иначе RuntimeError).

Использование:
    from place_search.documents.place_cards import PlaceCards
    cards = PlaceCards.from_csv("artifacts/indexes/jina-clip-v2/places_metadata.csv")   # или ctx.cards
    cards.document(pid, "reranker")      # str; "" для неизвестного pid
    cards.card(pid).reviews              # PlaceCard; None для неизвестного pid

Сборка датасета пишет строку через format_text_block (pipelines/data/enrichment/make_full_dataset.py) — формат
объявлен здесь один раз, тест «собрать → разобрать» закрепляет его.
"""
import os
import csv
import re
import logging
from dataclasses import dataclass, field
from typing import NamedTuple, Optional

from place_search.core.paths import REPO_ROOT, repo_path

log = logging.getLogger(__name__)

# ─────────────────────────── формат text_block ───────────────────────────
# Порядок секций = порядок в строке (от важного к второстепенному: хвост режется первым).
LABELS = ("Название", "Категории", "Рейтинг", "Описание", "Особенности", "Отзывы", "Метро", "Адрес")
REVIEW_SEP = " | "            # отзывы внутри секции «Отзывы»
FEATURE_SEP = ";"             # особенности внутри секции «Особенности»
_SECTION_RE = re.compile(r"(?m)^(" + "|".join(LABELS) + r"):[ \t]*")
# аспект из карты: «Кофе (+586/−34)» (минус — U+2212, дефис тоже допускаем)
_ASPECT_RE = re.compile(r"([^;()]+?)\s*\(\+(\d+)\s*/\s*[−-](\d+)\)")

# ─────────────────────────── документы ───────────────────────────
KINDS = ("reranker", "judge", "index", "raw", "thin")
_ENRICHED = ("reranker", "judge")     # требуют карту Часы/Аспекты → проходят гейт вырождения
RERANKER_CHARS = 1500         # ~512 токенов = обученный потолок кросс-энкодера (max_length скорера)
JUDGE_CHARS = 2000            # судья/человек — оракул, видит больше реранкера (осознанно)
RAW_CHARS = 1500
FEATURE_GROUP_MAX = 8         # значений на группу в схлопнутых «Особенностях» (хвост → «…»)
FEATURE_CHARS_MAX = 500       # длина схлопнутой секции «Особенности»
# thin — исторический документ (бывшие 06.build_card + 08.card_brief), параметры заморожены
THIN_CARD_REVIEWS = 3
THIN_CARD_NEURO_CHARS = 1200
THIN_NEURO_CHARS = 400
THIN_REVIEW_CHARS = 200
THIN_REVIEWS = 2

DEFAULT_EXTRA_MAP = str(REPO_ROOT / "data" / "reference" / "aspects_hours_map.csv")   # Часы/Аспекты: pipelines/data/enrichment/build_aspects_hours_map.py
GATE_SAMPLE = 200             # мест в проверке «обогащённый документ ≠ сырой»


# ════════════════════════════════════════════════════════════════
# Формат: сборка и разбор строки
# ════════════════════════════════════════════════════════════════
def format_text_block(fields):
    """{метка: тело} → text_block. Тело None (или пустой список отзывов) → секция пропускается;
    пустая строка → секция остаётся («Название: »). «Отзывы» — список строк, склеиваются REVIEW_SEP.
    Порядок секций — LABELS, независимо от порядка ключей."""
    parts = []
    for label in LABELS:
        body = fields.get(label)
        if body is None:
            continue
        if isinstance(body, (list, tuple)):
            if not body:
                continue
            body = REVIEW_SEP.join(body)
        parts.append(f"{label}: {body}")
    return "\n".join(parts).strip()


def parse_text_block(tb):
    """text_block → [(метка, тело), ...] в порядке появления. Тела обрезаны по краям.
    Нет ни одной метки в начале строки → []."""
    tb = str(tb or "")
    ms = list(_SECTION_RE.finditer(tb))
    secs = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(tb)
        secs.append((m.group(1), tb[m.end():end].strip()))
    return secs


def load_extra_map(path=DEFAULT_EXTRA_MAP):
    """{pid: {"hours": str, "aspects": str}} из data/reference/aspects_hours_map.csv (stdlib csv).
    Нет файла → {} (гейт вырождения поймает это при первом обогащённом документе)."""
    m = {}
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    pid = int(row["place_id"])
                except (ValueError, KeyError, TypeError):
                    continue
                m[pid] = {"hours": (row.get("hours") or "").strip(),
                          "aspects": (row.get("aspects") or "").strip()}
    return m


# ════════════════════════════════════════════════════════════════
# Карточка места
# ════════════════════════════════════════════════════════════════
class Aspect(NamedTuple):
    """Аспект из агрегата по всем отзывам: сколько раз хвалили (pos) и ругали (neg)."""
    name: str
    pos: int
    neg: int


@dataclass(frozen=True)
class PlaceCard:
    pid: int
    text_block: str
    sections: dict                       # {метка: тело}; метка дважды → побеждает последняя
    hours: str = ""                      # из карты Часы/Аспекты
    aspects_text: str = ""               # сырая строка аспектов из карты («Кофе (+586/−34); …»)
    row: dict = field(default=None, repr=False, compare=False)   # строка метаданных (для thin)

    @property
    def description(self):
        return self.sections.get("Описание", "")

    @property
    def features(self):
        """Особенности по одной, пробелы схлопнуты, пустые выброшены (дословно, без фильтрации)."""
        body = self.sections.get("Особенности", "")
        return [" ".join(s.split()) for s in body.split(FEATURE_SEP) if s.strip()]

    @property
    def reviews(self):
        """Отзывы по одному, дословно (как в строке), пустые выброшены."""
        body = self.sections.get("Отзывы", "")
        return [r for r in body.split(REVIEW_SEP) if r.strip()] if body else []

    @property
    def aspects(self):
        """[Aspect] в порядке карты. Тональность НЕ фильтруется — это решает потребитель."""
        return [Aspect(n.strip(" ;"), int(p), int(ng)) for n, p, ng in _ASPECT_RE.findall(self.aspects_text)]


# ════════════════════════════════════════════════════════════════
# Коллекция карточек и документы
# ════════════════════════════════════════════════════════════════
class PlaceCards:
    """Все карточки корпуса. Разбор — сразу при создании (весь корпус ~0.5 с), дальше неизменны."""

    def __init__(self, meta, extra=None, extra_source=None):
        """meta: DataFrame метаданных (колонка или индекс place_id, колонка text_block).
        extra: {pid: {"hours","aspects"}} — карта Часы/Аспекты (load_extra_map).
        extra_source: откуда карта (для сообщения гейта)."""
        if "place_id" not in meta.columns:
            meta = meta.reset_index()
        self._extra = extra or {}
        self._extra_source = extra_source
        self._gate_passed = False
        self._cards = {}
        for row in meta.to_dict("records"):
            pid = int(row["place_id"])
            tb = row.get("text_block", "")
            tb = "" if tb is None or tb != tb else str(tb)      # NaN → ""
            ex = self._extra.get(pid) or {}
            self._cards[pid] = PlaceCard(pid=pid, text_block=tb, sections=dict(parse_text_block(tb)),
                                         hours=ex.get("hours", ""), aspects_text=ex.get("aspects", ""),
                                         row=row)
        self._order = list(self._cards)

    @classmethod
    def from_csv(cls, meta_csv, extra_map=DEFAULT_EXTRA_MAP):
        import pandas as pd
        return cls(pd.read_csv(meta_csv), load_extra_map(extra_map), extra_source=extra_map)

    @classmethod
    def from_config(cls, cfg):
        """cfg — dict pipeline.yaml: artifacts_dir/places_metadata.csv + place_extra_map."""
        from pathlib import Path
        return cls.from_csv(repo_path(cfg["artifacts_dir"]) / "places_metadata.csv",
                            str(repo_path(cfg.get("place_extra_map", DEFAULT_EXTRA_MAP))))

    def __contains__(self, pid):
        return int(pid) in self._cards

    def __len__(self):
        return len(self._cards)

    def card(self, pid) -> Optional[PlaceCard]:
        return self._cards.get(int(pid))

    def document(self, pid, kind) -> str:
        """Документ места для потребителя kind (см. KINDS). Неизвестный pid → ""."""
        if kind not in KINDS:
            raise ValueError(f"неизвестный документ {kind!r}; есть: {', '.join(KINDS)}")
        if kind in _ENRICHED and not self._gate_passed:
            self._check_enrichment()
        c = self._cards.get(int(pid))
        return "" if c is None else self._render(c, kind)

    # ── реализация ──
    def _render(self, c, kind):
        if kind == "index":
            return c.text_block
        if kind == "raw":
            return c.text_block[:RAW_CHARS]
        if kind == "reranker":
            return _compact(c.text_block, RERANKER_CHARS, self._extra.get(c.pid))
        if kind == "judge":
            return _compact(c.text_block, JUDGE_CHARS, self._extra.get(c.pid))
        return _thin_brief(_thin_card(c.row, c.sections))

    def _check_enrichment(self):
        """Гейт вырождения. НАСТУПАЛИ: на кластере лежал старый код / не было карты — «прод»-документ
        молча совпал с сырым до байта, таблица 07 выглядела правдоподобно, а мерилось не то."""
        where = f"{self._extra_source or 'карта не передана'} (CWD={os.getcwd()})"
        if not self._extra:
            raise RuntimeError(
                f"[place_cards] карта Часы/Аспекты пуста или не найдена: {where}. "
                f"Без неё документы reranker/judge — не те, на которых получены кэши и таблицы. "
                f"Карта едет с репо (git pull, запуск из корня репо); пересобрать — pipelines/data/enrichment/build_aspects_hours_map.py.")
        sample = [self._cards[p] for p in self._order[:GATE_SAMPLE]]
        differ = sum(1 for c in sample if self._render(c, "reranker") != self._render(c, "raw"))
        if sample and differ == 0:
            raise RuntimeError(
                f"[place_cards] документ для реранкера совпал с сырым на всех {len(sample)} местах — "
                f"обогащение не применилось. Проверь, что text_block содержит переводы строк и метки "
                f"секций («Особенности:», «Отзывы:»), и карту {where}.")
        log.info("place_cards: документ для реранкера отличается от сырого у %d/%d мест — обогащение применено",
                 differ, len(sample))
        self._gate_passed = True


# ════════════════════════════════════════════════════════════════
# Обогащённые документы (бывший src/textblock.compact_text_block — побайтно)
# ════════════════════════════════════════════════════════════════
def _compact_features(feat, max_per_group=FEATURE_GROUP_MAX, max_chars=FEATURE_CHARS_MAX):
    """«X: a; X: b; X: c; solo» → «X: a, b, c; solo». Дедуп значений (регистронезависимо),
    кап значений на группу (хвост → «…») и общей длины. Порядок первого появления сохранён.
    Зачем: тег-суп Яндекса («виды квестов: X» ×30) идёт ДО «Отзывы» и вытеснял их из окна."""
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


def _compact(tb, max_chars, extra=None):
    """Схлопывает «Особенности» и подмешивает Часы (после «Рейтинг») и Аспекты (после «Описание»,
    а без него — после «Рейтинг»), затем режет до max_chars.
    Без Часов/Аспектов у места — только «Особенности» в строке, прочее байт-в-байт."""
    tb = str(tb or "")
    hours = (extra or {}).get("hours") or ""
    aspects = (extra or {}).get("aspects") or ""

    if not hours and not aspects:
        ms = list(_SECTION_RE.finditer(tb))
        for i, m in enumerate(ms):
            if m.group(1) != "Особенности":
                continue
            start = m.end()
            end = ms[i + 1].start() if i + 1 < len(ms) else len(tb)
            body_raw = tb[start:end]
            trail = body_raw[len(body_raw.rstrip()):]      # хвостовые \n/пробелы до след. секции — сохраняем
            tb = tb[:start] + _compact_features(body_raw.strip()) + trail + tb[end:]
            break
        return tb[:max_chars]

    secs = parse_text_block(tb)
    if not secs:
        return tb[:max_chars]
    has_desc = any(lbl == "Описание" for lbl, _ in secs)
    out = []
    for label, body in secs:
        if label == "Особенности":
            body = _compact_features(body)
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


# ════════════════════════════════════════════════════════════════
# Тонкий документ (бывшие 06.build_card + 08.card_brief — побайтно, заморожен)
# ════════════════════════════════════════════════════════════════
def _thin_card(meta_row, sec):
    """Тонкая карточка из строки метаданных и секций: название, категории, описание с
    адресом/метро/рейтингом впереди, до THIN_CARD_REVIEWS отзывов."""
    def col(*names, default=""):
        for n in names:
            v = meta_row.get(n)
            if v is not None and str(v).strip() and str(v).lower() != "nan":
                return v
        return default

    # описание: отдельной колонки нет → секция «Описание» (фолбэк — весь text_block)
    ns = str(col("neurosummary", "description") or sec.get("Описание") or col("text_block"))
    ns = " ".join(ns.split())[:THIN_CARD_NEURO_CHARS]

    reviews = col("reviews", default=None)
    if isinstance(reviews, str):
        reviews = [r.strip() for r in reviews.replace("||", "\n").split("\n") if r.strip()]
    elif reviews is None:
        reviews = [r.strip() for r in sec.get("Отзывы", "").split(REVIEW_SEP) if r.strip()]
    reviews = [" ".join(str(r).split()) for r in list(reviews)[:THIN_CARD_REVIEWS]]

    cats = col("categories", default=[])
    if isinstance(cats, str):
        cats = [c.strip() for c in cats.split(";") if c.strip()]

    extra = []
    if col("address"):
        extra.append(f"Адрес: {col('address')}")
    if col("metro"):
        extra.append(f"Метро: {col('metro')}")
    rating = col("totalScore", "rating")
    n_rev = col("reviewsCount", "reviews_count", "n_reviews")
    if rating:
        try:
            extra.append(f"Рейтинг: {float(rating):.1f}" +
                         (f" ({n_rev} отзывов)" if n_rev else ""))
        except (TypeError, ValueError):
            pass

    return {
        "title": str(col("title")),
        "categories": list(cats),
        "neurosummary": ("  ".join(extra) + ("  " if extra else "") + ns).strip(),
        "reviews": reviews,
    }


def _thin_brief(card):
    """title | категории | описание[:400] | отзыв: …[:200] ×2."""
    parts = [str(card.get("title", "")).strip()]
    cats = card.get("categories") or []
    if isinstance(cats, list):
        cats = "; ".join(str(c) for c in cats)
    if cats:
        parts.append(str(cats))
    ns = " ".join(str(card.get("neurosummary", "")).split())[:THIN_NEURO_CHARS]
    if ns:
        parts.append(ns)
    for r in (card.get("reviews") or [])[:THIN_REVIEWS]:
        r = " ".join(str(r).split())[:THIN_REVIEW_CHARS]
        if r:
            parts.append("отзыв: " + r)
    return " | ".join(p for p in parts if p)
