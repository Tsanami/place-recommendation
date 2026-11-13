# -*- coding: utf-8 -*-
"""Тесты модуля карточки места — только через его интерфейс (PlaceCards, format/parse_text_block)."""
import json
from pathlib import Path

import pandas as pd
import pytest

from place_search.documents.place_cards import (PlaceCards, Aspect, KINDS, format_text_block, parse_text_block,
                             RERANKER_CHARS, JUDGE_CHARS, RAW_CHARS)

SNAPSHOT = Path(__file__).parents[1] / "fixtures" / "place_cards_snapshot.json"

FIELDS = {
    "Название": "Кофейня Зерно",
    "Категории": "Кафе; кофейня",
    "Рейтинг": "4.8 (120 отзывов)",
    "Описание": "Уютная кофейня у парка, можно поработать с ноутбуком.",
    "Особенности": "; ".join([f"виды кофе: сорт {i}" for i in range(30)] + ["Wi-Fi", "wi-fi", "кофе с собой"]),
    "Отзывы": ["Отличный капучино.", "Тихо, есть розетки у окна.", "Дороговато, но вкусно."],
    "Метро": "Парк культуры",
    "Адрес": "Москва, ул. Тимура Фрунзе, 11",
}
EXTRA = {"hours": "ежедневно, 08:00–22:00", "aspects": "Кофе (+586/−34); Персонал (+3/-40)"}


def make_cards(places, extra=None):
    """places: [(pid, text_block)] → PlaceCards с минимальными метаданными."""
    meta = pd.DataFrame([{"place_id": pid, "title": f"место {pid}", "text_block": tb} for pid, tb in places])
    return PlaceCards(meta, extra, extra_source="тест")


# ─────────────────────────── формат ───────────────────────────
def test_format_then_parse_round_trip():
    tb = format_text_block(FIELDS)
    parsed = dict(parse_text_block(tb))
    assert list(parsed) == list(FIELDS)                       # порядок секций = LABELS
    assert parsed["Отзывы"] == " | ".join(FIELDS["Отзывы"])
    assert all(parsed[k] == v for k, v in FIELDS.items() if k != "Отзывы")


def test_format_skips_none_and_empty_reviews_keeps_empty_string():
    tb = format_text_block({"Адрес": "Москва", "Название": "", "Описание": None, "Отзывы": []})
    assert tb == "Название: \nАдрес: Москва".strip()


def test_parse_without_labels_is_empty():
    assert parse_text_block("просто текст без секций") == []


# ─────────────────────────── карточка ───────────────────────────
def test_card_exposes_structure():
    cards = make_cards([(1, format_text_block(FIELDS))], {1: EXTRA})
    c = cards.card(1)
    assert c.description == FIELDS["Описание"]
    assert c.reviews == FIELDS["Отзывы"]
    assert "кофе с собой" in c.features and len(c.features) == 33
    assert c.hours == EXTRA["hours"]
    assert c.aspects == [Aspect("Кофе", 586, 34), Aspect("Персонал", 3, 40)]


def test_unknown_pid():
    cards = make_cards([(1, format_text_block(FIELDS))], {1: EXTRA})
    assert cards.card(999) is None and 999 not in cards
    assert all(cards.document(999, k) == "" for k in KINDS)
    with pytest.raises(ValueError):
        cards.document(1, "prod")


# ─────────────────────────── документы ───────────────────────────
def test_documents_shape():
    long_review = "Очень длинный отзыв. " * 200
    tb = format_text_block({**FIELDS, "Отзывы": FIELDS["Отзывы"] + [long_review]})
    cards = make_cards([(1, tb)], {1: EXTRA})
    assert cards.document(1, "index") == tb
    assert cards.document(1, "raw") == tb[:RAW_CHARS]
    rr, judge = cards.document(1, "reranker"), cards.document(1, "judge")
    assert len(rr) == RERANKER_CHARS and len(judge) == JUDGE_CHARS and judge.startswith(rr)
    lines = rr.split("\n")
    assert lines[3] == f"Часы: {EXTRA['hours']}"               # сразу после «Рейтинг»
    assert lines[5] == f"Аспекты: {EXTRA['aspects']}"          # сразу после «Описание»
    assert "виды кофе: сорт 0, сорт 1" in rr and "сорт 8" not in rr and "…" in rr   # тег-суп схлопнут
    assert "wi-fi" not in rr.lower().replace("wi-fi", "", 1)   # дубль «Wi-Fi»/«wi-fi» схлопнут
    assert "Отличный капучино." in rr                          # отзывы вернулись в окно


def test_thin_document():
    cards = make_cards([(1, format_text_block(FIELDS))], {1: EXTRA})
    thin = cards.document(1, "thin")
    assert thin.startswith("место 1 | Уютная кофейня")
    assert thin.count("отзыв: ") == 2


# ─────────────────────────── гейт вырождения ───────────────────────────
def test_gate_requires_extra_map_only_for_enriched():
    cards = make_cards([(1, format_text_block(FIELDS))], extra={})
    assert cards.document(1, "raw") and cards.document(1, "thin") and cards.document(1, "index")
    with pytest.raises(RuntimeError, match="карта Часы/Аспекты"):
        cards.document(1, "reranker")


def test_gate_catches_silent_degeneration():
    # строка без переводов строк: секции не разбираются → обогащённый документ == сырой
    flat = "Название: X Описание: Y Особенности: a: 1; a: 1 Отзывы: z"
    cards = make_cards([(1, flat)], extra={2: EXTRA})
    with pytest.raises(RuntimeError, match="совпал с сырым"):
        cards.document(1, "judge")


# ─────────────────────────── снапшот реальных мест ───────────────────────────
def test_snapshot_real_places_byte_identical():
    """Документы 30 реальных мест == документам СТАРЫХ функций (до переезда на модуль)."""
    places = json.loads(SNAPSHOT.read_text(encoding="utf-8"))["places"]
    meta = pd.DataFrame([{"place_id": p["place_id"], **p["row"]} for p in places])
    extra = {p["place_id"]: p["extra"] for p in places if p["extra"]}
    cards = PlaceCards(meta, extra, extra_source="снапшот")
    for p in places:
        pid = p["place_id"]
        assert cards.document(pid, "index") == p["row"]["text_block"]
        for kind, expected in p["documents"].items():
            assert cards.document(pid, kind) == expected, f"pid {pid}: документ {kind}"
