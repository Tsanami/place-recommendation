"""
Разбор «что + где» (src/place_search/retrieval/geo_intent.py) на настоящем справочнике (копия data/reference/gazetteer.json в tests/fixtures — данные под DVC, тесты без dvc pull).

Примеры — СВОИ, не из стресс-набора data/gold/stress/stress_queries.jsonl (он заморожен как тестовый набор:
правила не подгоняются под него). Каждое правило R1–R5 из docstring модуля закреплено здесь.
"""
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymorphy3")

from place_search.retrieval.geo_intent import (choose_area, geo_order, haversine_km, load_gazetteer, min_dist_km,  # noqa: E402
                            parse_geo, proximity, rmax_km)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def gaz():
    return load_gazetteer(str(ROOT / "tests" / "fixtures" / "gazetteer.json"))


@pytest.mark.parametrize("query, where, kind, what", [
    # улица-топоним без предлога и с ним (R4: Geox во всех разборах)
    ("шаверма возле покровки", "Покровка", "street", "шаверма"),
    ("шаурма покровка", "Покровка", "street", "шаурма"),
    ("бар на маросейке недорого", "Маросейка", "street", "бар недорого"),
    # многословная станция, двухсловный предлог
    ("шаурма недалеко от чистых прудов", "Чистые пруды", "metro", "шаурма"),
    # прилагательное-станция с предлогом (R3) и маркер «м.» без предлога
    ("кафе у метро курская", "Курская", "metro", "кафе"),
    ("суши м. таганская", "Таганская", "metro", "суши"),
    ("кофе и десерты у курской", "Курская", "metro", "кофе и десерты"),
    # ориентир с «в» (R2: ориентирам «в» можно, станциям нельзя)
    ("кофе в парке горького", "Парк Горького", "landmark", "кофе"),
    ("бар в сокольниках", "Сокольники", "landmark", "бар"),
    # сленг: «патрики» только во мн. ч., можно без предлога
    ("пицца на патриках", "Патриаршие пруды", "landmark", "пицца"),
    ("кофейня патрики", "Патриаршие пруды", "landmark", "кофейня"),
    # тип улицы после названия входит во фрагмент
    ("ужин на никольской улице", "Никольская", "street", "ужин"),
    ("бар на ленинском проспекте", "Ленинский проспект", "street", "бар"),
    # одно название у далёких мест: «у …» → станция, «… улице» → улица
    ("завтрак у октябрьской", "Октябрьская", "metro", "завтрак"),
    # район «центр» — только «в»
    ("поесть в центре", "центр", "area", "поесть"),
    ("ресторан у курского вокзала", "Курский вокзал", "landmark", "ресторан"),
    ("кафе в районе тверской", "Тверская", "metro", "кафе"),
    ("кафе на улице льва толстого", "Льва Толстого", "street", "кафе"),
    ("кинотеатр рядом с красной площадью", "Красная площадь", "landmark", "кинотеатр"),
])
def test_parse_positive(gaz, query, where, kind, what):
    g = parse_geo(query, gaz)
    assert g is not None, query
    assert (g.where, g.kind, g.what) == (where, kind, what)
    assert g.points and g.r0_km > 0


def test_same_name_far_places_pick_by_cue(gaz):
    """«Октябрьская» станция и улица в 6 км: тип улицы в запросе выбирает улицу."""
    st = parse_geo("завтрак у октябрьской", gaz)
    ul = parse_geo("кафе на октябрьской улице", gaz)
    assert st.kind == "metro" and ul.kind == "street"
    assert st.loc_id != ul.loc_id


@pytest.mark.parametrize("query", [
    "спортивный бар",                    # R3: прилагательное без предлога
    "римская пицца",
    "театральное кафе",
    "третьяковская галерея",
    "пушкинский музей",
    "кафе в аэропорту",                  # R2: станциям нет голого «в»; «аэропорт» — только с «метро»
    "кафе в торговом центре",            # R1: «торговом» между предлогом и «центре»
    "ресторан с видом на центр",         # R5
    "ресторан с видом на кремль",
    "бар патрик",                        # «патрики» — только мн. ч.
    "суп солянка",                       # не топоним без предлога
    "кафе у чистых туалетов",            # R3: прилагательное при своём существительном
    "музей с оплатой по пушкинской карте",
    "кафе на тихой улице",               # улица-прилагательное, частое как описание
    "кофе на летней веранде",
    "бар в москве",                      # «Москва» — не место внутри Москвы
    "в бар с друзьями",
    # из просмотра срабатываний на train: число и падеж слов названия
    "чистый пруд для купания",           # «Чистые пруды» — только мн. ч.
    "памятник льву толстому",            # «ул. Льва Толстого»: дательный — про человека
    "памятник князю дмитрию донскому",
    "место памятника защитникам москвы",
])
def test_parse_negative(gaz, query):
    assert parse_geo(query, gaz) is None, query


def test_gold_queries_do_not_trigger(gaz):
    """Ни один из 67 gold-запросов не содержит места — разбор не должен срабатывать
    (иначе меняется выдача, на которой построены все таблицы проекта)."""
    lines = (ROOT / "tests" / "fixtures" / "gold_queries.txt").read_text(encoding="utf-8").splitlines()
    queries = [l.strip() for l in lines if l.strip() and not set(l.strip()) <= set("_-")]
    assert len(queries) == 67
    fired = {q: parse_geo(q, gaz) for q in queries}
    assert {q: g.where for q, g in fired.items() if g} == {}


def test_what_keeps_rest_of_query(gaz):
    g = parse_geo("ресторан с верандой рядом с красной площадью", gaz)
    assert g.where == "Красная площадь" and g.what == "ресторан с верандой"
    assert g.span == "рядом с красной площадью"


def test_empty_and_noise(gaz):
    assert parse_geo("", gaz) is None
    assert parse_geo("   ", gaz) is None
    assert parse_geo("кофе", gaz) is None


# ── геометрия и порядок ──
def test_haversine_known_distance():
    # Чистые пруды → Курская (по координатам hh.ru): ~1.48 км
    d = haversine_km(55.76499, 37.638293, 55.758564, 37.659039)
    assert 1.4 < d < 1.6


def test_min_dist_vectorized_matches_scalar():
    pts = [(55.76499, 37.638293), (55.758564, 37.659039)]
    lats, lngs = [55.7600, 55.7700], [37.6400, 37.6100]
    got = min_dist_km(lats, lngs, pts)
    want = [min(haversine_km(a, b, p[0], p[1]) for p in pts) for a, b in zip(lats, lngs)]
    assert np.allclose(got, want, atol=1e-6)


def test_proximity_shape():
    m = proximity([0.0, 1.0, 2.0, 3.0], r0=1.0)
    assert m[0] == 1.0 and m[1] == 1.0
    assert m[2] == pytest.approx(np.exp(-1.0)) and m[3] == pytest.approx(np.exp(-2.0))
    assert rmax_km(1.0) == 3.0 and rmax_km(2.0) == 4.0     # min(3·r0, r0 + 2)


def test_geo_order_relevant_far_beats_irrelevant_near():
    # 0: подходит и рядом; 1: явно подходит, но 2 км; 2: не подходит, под боком
    order, mult = geo_order([0.95, 0.95, 0.02], [0.2, 2.0, 0.1], r0=1.0)
    assert order == [0, 1, 2]
    # одинаковый скор → ближе выше
    order, _ = geo_order([0.9, 0.9], [0.8, 0.3], r0=1.0)
    assert order == [1, 0]


def test_choose_area_expands_when_sparse():
    dist = {p: 0.1 * p for p in range(10)}                 # 10 мест в 0..0.9 км
    dist.update({100 + p: 2.0 + 0.1 * p for p in range(40)})  # ещё 40 — в 2..6 км
    r0, rmax, steps, inside = choose_area(dist, r0=0.5, min_places=30, min_plausible=0)
    assert steps >= 1 and len(inside) >= 30 and rmax == rmax_km(r0)
    # хватает и мест, и правдоподобных → без расширения
    dense = {p: 0.01 * p for p in range(50)}
    r0, rmax, steps, inside = choose_area(dense, r0=1.0, plausible=list(range(10)), min_places=30)
    assert steps == 0 and r0 == 1.0
