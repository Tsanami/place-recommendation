# -*- coding: utf-8 -*-
"""Драфт-фильтр выдачи (src/place_search/service/filters.py): правила прохода по пулу — без моделей."""
from place_search.service import filters


def card(pid, cats="Кафе; кофейня", rating=4.7, lat=55.75, lng=37.64):
    return {"pid": pid, "categories": cats, "rating": rating, "lat": lat, "lng": lng}


def test_apply_scans_whole_pool_fills_limit_and_keeps_unknown():
    f = filters.normalize({"category": "кофейня", "min_rating": "4.5"})
    cands = [(card(1), 1),
             (card(2, cats="Бар"), 2),                  # не та категория → скрыто
             (card(3, rating=None), 4),                 # рейтинга нет → НЕ скрываем, помечаем
             (card(4), 5),                              # прошло, но сверх лимита — только счёт
             (card(5, rating=3.9), 7)]                  # ниже порога → скрыто, хоть и после лимита
    shown, hidden, stats = filters.apply(cands, f, limit=2)
    assert [(it["pid"], it["rank"]) for it in shown] == [(1, 1), (3, 2)]
    assert shown[1]["filter_unknown"] == ["рейтинг неизвестен"]
    assert [(it["pid"], it["rank"]) for it in hidden] == [(2, 2), (5, 7)]   # rank — место в реранке
    assert hidden[0]["filter_reasons"] == ["не «кофейня»"]
    assert hidden[1]["filter_reasons"] == ["рейтинг 3.9 < 4.5"]
    assert stats == {"scanned": 5, "passed": 3, "shown": 2, "hidden": 2, "kept_unknown": 1}


def test_radius_needs_user_coords_and_missing_geo_is_unknown():
    assert filters.normalize({"max_dist_km": 2}) is None                    # радиус без координат — не фильтр
    assert filters.normalize({"min_rating": "abc", "category": "  "}) is None
    f = filters.normalize({"max_dist_km": "1", "user_lat": 55.75, "user_lng": 37.64})
    shown, hidden, _ = filters.apply([(card(1, lat=None, lng=None), 1), (card(2, lat=55.85), 2)], f, limit=5)
    assert shown[0]["filter_unknown"] == ["гео неизвестно"]
    assert hidden[0]["pid"] == 2 and hidden[0]["filter_reasons"][0].endswith("км > 1.0 км")
