# -*- coding: utf-8 -*-
"""Однократная загрузка всего, что нужно сервису: контекст поиска (jina + FAISS + BM25 + карточки мест),
карты фото и координат, справочник мест для «что + где». Плюс замок jina (один проход за раз).

Состояние живёт здесь — другие модули читают его как resources.CTX (не `from … import CTX`:
до boot() там None). Пути — относительно CWD: запускать из корня репо."""
import logging
import os
import threading

import numpy as np

log = logging.getLogger(__name__)

CONFIG = "configs/pipeline.yaml"

# ── Запросы «что + где» («шаурма у покровки») — src/geo_intent.py ──
# Место из запроса распознаётся по справочнику; поиск и реранкер получают «что», выдача — места
# района (R_max от якорей места), порядок = скор реранкера × множитель близости. Параметры радиуса
# и затухания — в src/geo_intent.py (одни на демку, тесты и отчёт по стресс-набору).
GAZETTEER = "data/gazetteer.json"    # data/build_gazetteer.py; едет с репо (исключение в .gitignore)

PHOTOS_CSV = "data/photo_map.csv"        # компактная карта pid → 5 фото (~3МБ, едет с репо;
                                         # собрана из places_full_v4.csv, который 132МБ и в git не идёт)
GEO_CSV = "data/geo_map.csv"             # компактная карта pid → (lat,lng), ~0.2МБ, для расстояния
CTX = None
_PHOTOS = None           # pid -> список URL фото (ленивая загрузка в boot)
_GEO = None              # pid -> (lat, lng)
_GEO_ARR = None          # (pids, lats, lngs) — массивы из _GEO для векторного расстояния до якорей
_GAZ = None              # справочник мест (src.geo_intent.Gazetteer) для разбора «что + где»
_GAZ_STATUS = "not_loaded"   # ok | missing | error: … — в /health (иначе гео молча выключено)
ENC_LOCK = threading.Lock()   # jina — один проход за раз: ретрив идёт в потоке /search/stream, а
                              # «почему подходит» — отдельными /why из threadpool; параллельные forward'ы
                              # на MPS копят LoRA-тензоры до OOM / exit 133. Заодно бережёт кэш эмбеддингов


def boot():
    """Однократная загрузка контекста (jina+FAISS+BM25+карточки мест). Идемпотентно.
    Само-восстановление после hot-reload: importlib.reload обнуляет модульные глобали
    (_PHOTOS, _GEO), а модели дороги — CTX/реранкеры восстанавливают вручную, остальное чиним тут."""
    global CTX
    if CTX is not None:
        if getattr(CTX, "cards", None) is None:  # CTX создан кодом ДО src/place_cards (reload через обновление)
            from src.place_cards import PlaceCards
            CTX.cards = PlaceCards.from_config(CTX.cfg)
        _load_photos()                           # idempotent: перезагрузит карту, если reload её обнулил
        _load_geo()
        _load_gaz()
        return
    from src.artifacts import load_context
    log.info("Гружу контекст (jina + FAISS + BM25)...")
    CTX = load_context(CONFIG)
    dev = getattr(CTX, "device", "?")
    log.info("Контекст готов: %d мест | device=%s.", len(CTX.meta_by_pid), dev)
    if str(dev) != "cuda":
        log.warning("device=%s (не cuda!) — запросы будут медленными, риск 504 на share-ссылке. "
                    "На Colab: Runtime → Change runtime type → GPU.", dev)
    _load_photos()
    _load_geo()
    _load_gaz()


def photos(pid):
    """URL фото места (до 5); нет карты или фото — []."""
    return (_PHOTOS or {}).get(int(pid), [])


def coords(pid):
    """(lat, lng) места или None."""
    return (_GEO or {}).get(int(pid))


def _load_gaz():
    """Справочник мест для «что + где». Мягко, но ГРОМКО: нет файла → гео-разбор выключен,
    причина в /health (урок карты Часы/Аспекты: файл не ехал с репо, и всё молча считалось без него)."""
    global _GAZ, _GAZ_STATUS
    if _GAZ is not None:
        return
    if not os.path.exists(GAZETTEER):
        _GAZ_STATUS = "missing"
        log.warning("ГЕО-РАЗБОР ВЫКЛЮЧЕН: нет %s (CWD=%s) — «шаурма у покровки» ищется как раньше, "
                    "без района. Собрать: python data/build_gazetteer.py", GAZETTEER, os.getcwd())
        return
    try:
        from src.geo_intent import load_gazetteer
        _GAZ = load_gazetteer(os.path.abspath(GAZETTEER))
        _GAZ_STATUS = "ok"
        log.info("Справочник мест: %d локаций, %d названий (%s)",
                 len(_GAZ.locations), sum(len(v) for v in _GAZ.index.values()), GAZETTEER)
    except Exception as e:
        _GAZ_STATUS = f"error: {type(e).__name__}: {e}"
        log.warning("ГЕО-РАЗБОР ВЫКЛЮЧЕН: справочник %s не загрузился: %s", GAZETTEER, e)


def geo_intent(query):
    """Разбор «что + где» → GeoIntent | None. Справочник не загружен или разбор упал → None
    (поиск идёт как раньше, причина — в /health), поиск не роняем."""
    if _GAZ is None:
        return None
    try:
        from src.geo_intent import parse_geo
        return parse_geo(query, _GAZ)
    except Exception as e:
        log.warning("гео-разбор упал на «%s»: %s: %s — ищу без района", query, type(e).__name__, e)
        return None


def geo_status():
    """Для /health: работает ли разбор «что + где» и почему нет."""
    return {"available": _GAZ is not None, "reason": _GAZ_STATUS,
            "locations": len(_GAZ.locations) if _GAZ is not None else 0}


def geo_dists(points):
    """{pid: км до ближайшего якоря места из запроса} для всех мест с координатами."""
    global _GEO_ARR
    from src.geo_intent import min_dist_km
    if _GEO_ARR is None or len(_GEO_ARR[0]) != len(_GEO or {}):
        items = sorted((_GEO or {}).items())
        _GEO_ARR = (np.array([p for p, _ in items], dtype=np.int64),
                    np.array([ll[0] for _, ll in items], dtype=np.float64),
                    np.array([ll[1] for _, ll in items], dtype=np.float64))
    pids, lats, lngs = _GEO_ARR
    if not len(pids):
        return {}
    d = min_dist_km(lats, lngs, points)
    return {int(p): float(x) for p, x in zip(pids, d)}


def _load_photos():
    """pid → список URL фото (photo_1..5_url) из PHOTOS_CSV (get-altay грузятся в <img> без
    Referer; get-vh = видео, пропускаем). Мягко: нет файла → карточки без картинок."""
    global _PHOTOS
    if _PHOTOS is not None:
        return
    _PHOTOS = {}
    try:
        import re as _re
        import pandas as pd
        want = _re.compile(r"^(place_id|photo_[1-5]_url)$")
        df = pd.read_csv(PHOTOS_CSV, usecols=lambda c: bool(want.match(c)))
        cols = sorted(c for c in df.columns if c != "place_id")
        for row in df[["place_id"] + cols].itertuples(index=False):
            pid, urls = row[0], []
            for u in row[1:]:
                u = str(u)
                if u.startswith("http") and "get-vh" not in u:
                    urls.append(u)
            if urls:
                _PHOTOS[int(pid)] = urls
        log.info("Фото-карта: %d мест (до 5 фото) из %s", len(_PHOTOS), PHOTOS_CSV)
    except Exception as e:
        log.warning("Фото не загружены (%s): %s — карточки без картинок", PHOTOS_CSV, e)


def _load_geo():
    """pid → (lat, lng) из GEO_CSV — для расстояния до пользователя. Мягко: нет файла → без гео."""
    global _GEO
    if _GEO is not None:
        return
    _GEO = {}
    try:
        import pandas as pd
        df = pd.read_csv(GEO_CSV, usecols=["place_id", "lat", "lng"])
        for pid, lat, lng in df.itertuples(index=False):
            try:
                lat, lng = float(lat), float(lng)
            except (ValueError, TypeError):
                continue
            if lat == lat and lng == lng:            # не NaN
                _GEO[int(pid)] = (round(lat, 6), round(lng, 6))
        log.info("Гео-карта: %d мест из %s", len(_GEO), GEO_CSV)
    except Exception as e:
        log.warning("Гео не загружено (%s): %s — карточки без расстояния", GEO_CSV, e)
