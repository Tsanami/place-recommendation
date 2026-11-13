# -*- coding: utf-8 -*-
"""Фейковый мир сервиса поиска — без моделей и без данных корпуса.

24 места у Покровки и в ~10 км от неё: сетевые дубли, места без описания / рейтинга / координат,
отзывы с эмодзи, смайлами и негативом, особенности с отрицаниями, аспекты разной тональности.
Модели — детерминированные заглушки: кодировщик — мешок «лемм» (вектор слова из sha256), реранкер —
пересечение слов запроса и места плюс хеш-дрожь; ветки поиска зависят от запроса так же грубо.
Кэш судьи и gold_queries — временные файлы. Справочник мест — настоящий (копия data/reference/gazetteer.json в tests/fixtures).

install() — ЕДИНСТВЕННОЕ место, которое знает, в каких модулях живёт состояние сервиса.
Сценарии (run_scenarios) ходят только через интерфейс: cascade_data, why_data, статусы, API."""
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EMPTY_MARK = "пустота"          # ветки поиска ничего не находят → empty_pool
FAIL_MARK = "сломай"            # кодировщик падает → «почему подходит» пустое, поиск живой
OOM_MARK = "огромн"             # кодировщик ловит OOM на батче > 8 → откат на половинный батч
NAN_PID = 13                    # реранкер отдаёт NaN → в ответе score 0.0, а не 500
DIM = 256

# where: "near" — у Покровки (≤ ~0.4 км), "far" — в ~10 км к северу, None — координат нет
PLACES = [
    dict(pid=0, title="Кофемания", cats="Кафе; кофейня", score=4.6, nrev=1200, metro="Китай-город; Курская",
         where="near", photos=2, desc="Сеть кофеен с завтраками весь день, десертами и спешелти-кофе.",
         reviews=["Очень вкусный кофе и тихая атмосфера, удобно поработать с ноутбуком, а ещё быстрый wi-fi "
                  "и много розеток у окна для работы.",                       # длиннее WHY_MAX_CHARS → обрезка
                  "Wi-Fi быстрый, розетки у каждого столика. Персонал вежливый!",
                  "Дорого и невкусно, больше не приду."],
         feats=["Wi-Fi: есть", "доставка еды: нет", "кухня:", "тип заведения: кофейня", "тип заведения: кафе"],
         aspects=[("Кофе", 30, 2), ("Персонал", 3, 40), ("Атмосфера", 12, 6), ("Десерты", 8, 1)]),
    dict(pid=1, title="Кофемания", cats="Кафе; кофейня", score=4.4, nrev=800, metro="Чистые пруды",
         where="near", photos=1, desc="Сеть кофеен с завтраками весь день, десертами и спешелти-кофе.",
         reviews=["Тихая кофейня, можно спокойно поработать пару часов с ноутбуком.",
                  "Капучино отличный, а вот сырники суховаты.",
                  "Тихая кофейня: можно спокойно поработать пару часов с ноутбуком!"],   # почти дубль → дедуп
         feats=["Wi-Fi: есть", "тип заведения: кофейня"], aspects=[("Кофе", 22, 3)]),
    dict(pid=2, title="Кофемания", cats="Кафе; кофейня", score=4.3, nrev=500, metro="Белорусская",
         where="far", photos=0, desc="Сеть кофеен с завтраками весь день, десертами и спешелти-кофе.",
         reviews=["Большой зал, много людей, шумно для работы."], feats=["Wi-Fi: есть"], aspects=[]),
    dict(pid=3, title="Даблби", cats="Кофейня", score=4.8, nrev=300, metro="Китай-город", where="near", photos=3,
         desc="", reviews=["Лучший фильтр-кофе в районе 🔥🔥 и тихая музыка)))",
                           "Маленькое помещение, но уютно и всегда свежая обжарка.",
                           "Очень вкусно."],
         feats=["Wi-Fi: есть", "вход с животными: разрешён"], aspects=[("Кофе", 15, 0)]),
    dict(pid=4, title="Шаурма №1", cats="Быстрое питание; шаурма", score=4.2, nrev=150, metro="Курская",
         where="near", photos=1, desc="Шаурма на углях, домашние соусы и большие порции.",
         reviews=["Самая вкусная шаурма у Покровки, большие порции и быстро готовят.",
                  "Шаурма огонь, но очередь в обед бывает длинная(",
                  "Грязно, персонал хамит."],
         feats=["доставка еды: есть", "оплата картой: есть"], aspects=[("Шаурма", 40, 4), ("Чистота", 2, 9)]),
    dict(pid=5, title="Шаурмичная у метро", cats="Шаурма", score=None, nrev=None, metro="Курская",
         where="near", photos=0, desc="Шаурма.",
         reviews=["Шаурма сочная, лаваш хрустящий, соус чесночный — то что нужно после работы.", "Норм."],
         feats=[], aspects=[]),
    dict(pid=6, title="Бар Ромашка", cats="Бар; паб", score=4.5, nrev=600, metro="Китай-город",
         where="near", photos=2, desc="Бар с живой музыкой по выходным и авторскими коктейлями.",
         reviews=["Живая музыка по пятницам, коктейли авторские и недорогие.",
                  "Тихий бар в будни, можно поговорить без крика."],
         feats=["живая музыка: есть", "кальян: нет", "тип заведения: бар"], aspects=[("Коктейли", 25, 1)]),
    dict(pid=7, title="Кальянная Дым", cats="Кальян-бар; бар", score=4.1, nrev=90, metro="Курская",
         where="near", photos=1, desc="Кальянная с настольными играми и приставкой.",
         reviews=["Кальяны крепкие, музыка громкая, есть настольные игры.", "Минус — душно в зале."],
         feats=["кальян: есть", "настольные игры: есть"], aspects=[("Кальян", 18, 2)]),
    dict(pid=8, title="Музей Москвы", cats="Музей", score=4.7, nrev=5000, metro="Парк культуры",
         where="far", photos=3,
         desc=("Городской музей об истории Москвы: постоянная экспозиция от древних поселений до современного "
               "мегаполиса, временные выставки, лектории и детские программы. В фондах — археология, живопись, "
               "фотографии, предметы быта. По выходным проходят экскурсии и мастер-классы для семей с детьми, "
               "а в летнем дворе работает кафе."),
         reviews=["Интересные выставки и большой двор, удобно с детьми.",
                  "Экскурсия про историю города очень понравилась!!!"],
         feats=["детская комната: есть", "пандус: есть"], aspects=[("Экспозиция", 50, 3)]),
    dict(pid=9, title="Грузинский дворик", cats="Ресторан; грузинская кухня", score=4.9, nrev=2000,
         metro="Чистые пруды", where="near", photos=2,
         desc="Грузинский ресторан с хинкали, хачапури и летней верандой.",
         reviews=["Хинкали сочные, хачапури по-аджарски огромный, веранда во дворе.",
                  "Шумно вечером, но кухня отличная 👍",
                  "Не советую бронировать на большую компанию — тесно."],
         feats=["летняя веранда: есть", "живая музыка: нет"], aspects=[("Хинкали", 60, 2), ("Обслуживание", 20, 15)]),
    dict(pid=10, title="Безымянное место", cats="", score="nan", nrev=0, metro="", where=None, photos=0,
         desc="", reviews=[], feats=[], aspects=[]),
    dict(pid=11, title="Пекарня Хлеб", cats="Пекарня; кафе", score=4.3, nrev=40, metro="Бауманская",
         where=None, photos=1, desc="Пекарня с круассанами и кофе навынос.",
         reviews=["Круассаны свежие с утра, кофе неплохой, можно взять с собой."],
         feats=["кофе с собой: есть"], aspects=[]),
    dict(pid=12, title="Антикафе Циферблат", cats="Антикафе", score=4.6, nrev=700, metro="Китай-город",
         where="near", photos=1, desc="Антикафе с поминутной оплатой, настолками и тихой зоной для работы.",
         reviews=["Тихая зона для работы, быстрый wi-fi и бесконечный чай.",
                  "Настолки на любой вкус, приходили большой компанией."],
         feats=["настольные игры: есть", "Wi-Fi: есть"], aspects=[("Атмосфера", 30, 1)]),
    dict(pid=13, title="Ресторан Панорама", cats="Ресторан", score=4.8, nrev=900, metro="Маяковская",
         where="far", photos=2, desc="Ресторан на крыше с панорамным видом на ночной город.",
         reviews=["Панорамный вид на ночной город, идеально для свидания.", "Дорого, но вид того стоит."],
         feats=["панорамный вид: есть", "живая музыка: есть"], aspects=[("Вид", 70, 1)]),
    dict(pid=14, title="Шаурма Восток", cats="Шаурма; быстрое питание", score=3.9, nrev=70, metro="Савёловская",
         where="far", photos=0, desc="Восточная кухня и шаурма на вынос.",
         reviews=["Шаурма большая и недорогая, но далеко от центра."],
         feats=["доставка еды: есть"], aspects=[("Шаурма", 9, 1)]),
    dict(pid=15, title="Тихий двор", cats="Кафе", score=4.0, nrev=25, metro="Курская", where="near", photos=0,
         desc="Кафе во дворе с летней верандой.", reviews=["Тихо.", "Уютно, но мало мест."],
         feats=["летняя веранда: есть"], aspects=[]),
]
_FILLER = [   # pid, название, категории, рейтинг, отзывов, где, описание, отзыв
    (16, "Кафе Встреча", "Кафе", 4.1, 60, "near", "Кафе с бизнес-ланчами и кофе.",
     "Бизнес-ланч сытный и недорогой, кофе нормальный."),
    (17, "Бар Подвал", "Бар", 4.4, 300, "near", "Бар с крафтовым пивом и настолками.",
     "Крафтовое пиво и настолки, шумно в пятницу."),
    (18, "Кофейня Зерно", "Кофейня", 4.7, 120, "far", "Кофейня с обжаркой и тихой музыкой.",
     "Тихая музыка, вкусный кофе, можно поработать с ноутбуком."),
    (19, "Шаурма 24", "Шаурма; быстрое питание", 4.0, 45, "far", "Шаурма круглосуточно.",
     "Шаурма ночью выручает, но соуса мало."),
    (20, "Ресторан Сад", "Ресторан; европейская кухня", 4.5, 410, "near", "Ресторан с садом и завтраками.",
     "Завтраки до обеда и красивый сад."),
    (21, "Музей игрушки", "Музей", 4.6, 230, "far", "Музей игрушек для детей и взрослых.",
     "Детям понравилось, много интерактива."),
    (22, "Кафе без адреса", "Кафе; кофейня", 4.2, 15, None, "Кофейня у дома.", "Кофе с собой и тихо."),
    (23, "Бар на углу", "Бар; паб", 3.8, 33, "near", "Паб со спортивными трансляциями.",
     "Трансляции футбола, громко, пиво холодное."),
]
PLACES += [dict(pid=p, title=t, cats=c, score=s, nrev=n, metro="Курская", where=w, photos=0, desc=d,
                reviews=[r], feats=[], aspects=[]) for p, t, c, s, n, w, d, r in _FILLER]
BY_PID = {p["pid"]: p for p in PLACES}
PIDS = [p["pid"] for p in PLACES]

# оценки судьи (кэш ключуется по qid, как у Llama-кэша; ремап qid→текст — через gold_queries)
GOLD = {"g000": "тихая кофейня с wi-fi поработать с ноутбуком", "g001": "шаурма у покровки"}
GRADES = {
    "g000": {0: 3, 1: 3, 2: 2, 3: 3, 4: 0, 5: 0, 6: 1, 7: 0, 8: 0, 9: 0, 11: 2, 12: 2, 13: 0, 14: 0, 15: 1,
             16: 1, 17: 1, 18: 3, 19: 0, 20: 1, 21: 0, 22: 2, 23: 0},             # у 10 оценки нет
    "g001": {0: 0, 1: 0, 3: 0, 4: 3, 5: 3, 6: 0, 7: 1, 9: 0, 12: 0, 14: 2, 15: 0, 16: 1, 17: 0, 19: 2, 20: 0},
}


# ───────────────────────────── заглушки моделей ─────────────────────────────
_WORD_RE = re.compile(r"[a-zа-яё0-9]+(?:-[a-zа-яё0-9]+)*", re.I)
_STOP = {"без", "для", "что", "где", "как", "это", "или", "очень", "все", "так", "при", "над", "под", "его",
         "она", "они", "можно", "есть"}


def tokenize(text):
    """«Леммы» без pymorphy3: слова в нижнем регистре, первые 5 букв (кофейня/кофейни → кофей)."""
    return [w[:5] for w in _WORD_RE.findall(str(text).lower()) if len(w) >= 3 and w not in _STOP]


def _unit(seed):
    """Единичный вектор DIM из sha256 (по 32 байта на кусок) — одинаковый на любой машине, без RNG."""
    raw = b"".join(hashlib.sha256(f"{seed}#{i}".encode("utf-8")).digest() for i in range(DIM // 32))
    v = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 127.5
    return v / np.linalg.norm(v)


def embed(text):
    """Мешок «лемм» + немного шума самого текста: общие слова с запросом → высокий косинус."""
    v = 0.2 * _unit("text:" + text)
    for t in tokenize(text):
        v = v + _unit("tok:" + t)
    return (v / np.linalg.norm(v)).astype(np.float32)


class FakeModel:
    """encode_text как у jina: нормированные векторы, батчи. Маркеры в тексте включают сбои;
    calls — (сколько текстов, батч) на каждый успешный вызов."""

    def __init__(self):
        self.calls = []

    def encode_text(self, texts, max_length=None, batch_size=32, show_progress_bar=False, **kw):
        if any(FAIL_MARK in t for t in texts):
            raise RuntimeError("encoder boom (фейк)")
        if batch_size > 8 and any(OOM_MARK in t for t in texts):
            raise RuntimeError("MPS backend out of memory (фейк)")
        self.calls.append((len(texts), batch_size))
        return np.stack([embed(t) for t in texts])


def _text(p):
    return " ".join([p["title"], p["cats"], p["desc"]] + p["reviews"] + p["feats"])


def _overlap(query, text):
    return len(set(tokenize(query)) & set(tokenize(text)))


def _jitter(*parts):
    return int(hashlib.md5("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:8], 16)


def scorer(query, docs):
    """Реранкер: пересечение слов запроса и места + хеш-дрожь; у NAN_PID — NaN (проверка _safe)."""
    out = []
    for d in docs:
        pid = int(d.split(":")[1])
        if pid == NAN_PID:
            out.append(float("nan"))
            continue
        out.append(0.15 * _overlap(query, _text(BY_PID[pid])) + 0.1 * (_jitter("rr", query, pid) / 0xFFFFFFFF))
    return np.asarray(out, dtype=np.float32)


def full_branches(query):
    """Ветки поиска на всю глубину: семантика — по описанию, полнотекст — только места с общими
    словами (как BM25 со скором > 0), фото — хеш-порядок двух третей корпуса."""
    if EMPTY_MARK in query:
        return {"semantic": [], "fulltext": [], "photo": []}
    head = {p["pid"]: " ".join([p["title"], p["cats"], p["desc"]]) for p in PLACES}
    body = {p["pid"]: " ".join([p["title"]] + p["reviews"] + p["feats"]) for p in PLACES}
    sem = sorted(PIDS, key=lambda p: (-_overlap(query, head[p]), _jitter("s", query, p)))
    ft = sorted((p for p in PIDS if _overlap(query, body[p]) > 0),
                key=lambda p: (-_overlap(query, body[p]), _jitter("f", query, p)))
    ph = sorted(PIDS, key=lambda p: _jitter("p", query, p))[: len(PIDS) * 2 // 3]
    return {"semantic": sem, "fulltext": ft, "photo": ph}


# ───────────────────────────── данные мира ─────────────────────────────
def anchor(gaz):
    """Первая точка «Покровки» из справочника — центр «near»-мест."""
    loc = next(l for l in gaz.locations.values() if l["name"] == "Покровка")
    return tuple(loc["points"][0])


def geo_map(gaz, variant="all"):
    """pid → (lat, lng). Без справочника (gaz=None) координат нет — для тестов, где гео не нужно."""
    if gaz is None:
        return {}
    lat0, lng0 = anchor(gaz)
    out, k = {}, 0
    for p in PLACES:
        i = p["pid"]
        if p["where"] == "near" and variant == "all":
            out[i] = (round(lat0 + 0.0008 * (i % 4), 6), round(lng0 + 0.0011 * ((i // 4) % 4), 6))
        elif p["where"] == "far":
            out[i] = (round(lat0 + 0.09 + 0.001 * k, 6), round(lng0, 6))
            k += 1
    return out


def photos():
    return {p["pid"]: [f"https://img.example/p{p['pid']}_{j}.jpg" for j in range(1, p["photos"] + 1)]
            for p in PLACES if p["photos"]}


def make_ctx():
    import pandas as pd
    meta = pd.DataFrame([{"place_id": p["pid"], "title": p["title"], "categories": p["cats"],
                          "totalScore": float(p["score"]) if p["score"] is not None else None,
                          "reviewsCount": p["nrev"], "metro": p["metro"],
                          "address": f"Москва, улица {p['pid']}", "url": f"https://yandex.ru/maps/org/{p['pid']}"}
                         for p in PLACES]).set_index("place_id")
    cards = {p["pid"]: SimpleNamespace(description=p["desc"], reviews=list(p["reviews"]),
                                       features=list(p["feats"]), aspects=list(p["aspects"])) for p in PLACES}
    return SimpleNamespace(
        cfg={"rrf_weights": {"semantic": 1.0, "fulltext": 1.0, "photo": 0.4}},
        tokenize=tokenize, meta_by_pid=meta, model=FakeModel(), device="cpu",
        cards=SimpleNamespace(card=lambda pid: cards.get(int(pid)),
                              document=lambda pid, kind: f"doc:{int(pid)}:{kind}"),
    )


def write_judge_files(tmp):
    tmp = Path(tmp)
    gold, cache = tmp / "gold_queries.jsonl", tmp / "judge_cache.jsonl"
    gold.write_text("".join(json.dumps({"qid": q, "query": t}, ensure_ascii=False) + "\n"
                            for q, t in GOLD.items()), encoding="utf-8")
    cache.write_text("".join(json.dumps({"q": q, "pid": p, "g": g}) + "\n"
                             for q, gr in GRADES.items() for p, g in gr.items()), encoding="utf-8")
    return SimpleNamespace(gold=gold, cache=cache, missing=tmp / "нет_такого_файла.jsonl")


def load_gaz():
    from place_search.retrieval.geo_intent import load_gazetteer
    return load_gazetteer(str(ROOT / "tests" / "fixtures" / "gazetteer.json"))


# ───────────────────────────── подключение к коду ─────────────────────────────
class World:
    """Подмена состояния сервиса. Знает раскладку модулей — больше её не знает никто."""

    def __init__(self, mp, tmp, gaz):
        import place_search.service as svc
        from place_search.retrieval import hybrid as R
        from place_search.service import filters, judge_view, rerankers, resources, summary, why
        self.mp, self.svc, self.gaz = mp, svc, gaz
        self.res, self.why, self.summary, self.filters, self.judge = resources, why, summary, filters, judge_view
        self.files = write_judge_files(tmp)
        self.ctx = make_ctx()
        mp.setattr(resources, "boot", lambda: None)
        mp.setattr(resources, "CTX", self.ctx)
        mp.setattr(resources, "_PHOTOS", photos())
        mp.setattr(resources, "_GAZ", gaz)
        mp.setattr(resources, "_GAZ_STATUS", "ok" if gaz is not None else "missing")
        mp.setattr(rerankers, "_CACHE", {hf: (None, None, scorer) for hf in rerankers.RERANKERS_UI.values()})
        for name in ("semantic", "fulltext", "photo"):
            mp.setattr(R, f"{name}_search",
                       lambda ctx, query, top_k=100, _n=name: full_branches(query)[_n][:top_k])
        mp.setattr(R, "full_rankings", lambda ctx, query: full_branches(query))
        self.reset()

    def reset(self, judge="ok", geo="all"):
        """Перед каждым сценарием: кэши разбора, эмбеддингов, саммари и категорий — с нуля
        (иначе ответ зависел бы от порядка сценариев), судья и координаты — нужный вариант."""
        mp = self.mp
        for name in ("_WHY_FRAGS", "_WHY_EMB", "_LEMMA_CACHE"):
            mp.setattr(self.why, name, {})
        mp.setattr(self.summary, "_SUMMARY_CACHE", {})
        mp.setattr(self.filters, "_CATEGORIES", None)
        f, jv = self.files, self.judge
        mp.setattr(jv, "JUDGE_CACHES", [str(f.missing if judge == "no_cache" else f.cache)])
        mp.setattr(jv, "GOLD_QUERIES", str(f.missing if judge == "no_query_map" else f.gold))
        mp.setattr(jv, "_JUDGE", None)
        mp.setattr(jv, "_JUDGE_SRC", None)
        mp.setattr(jv, "_JUDGE_STATUS", "not_loaded")
        mp.setattr(self.res, "_GEO", geo_map(self.gaz, geo))
        mp.setattr(self.res, "_GEO_ARR", None)


def install(mp, tmp, gaz):
    """→ (интерфейс сервиса, мир). Интерфейс — то, чем пользуются бэкенд и скрипты."""
    w = World(mp, tmp, gaz)
    return w.svc, w


# ───────────────────────────── сценарии ─────────────────────────────
def _plain(x):
    """Как увидит клиент API: JSON без NaN, без таймингов (они плавают)."""
    def strip(v):
        if isinstance(v, dict):
            return {k: strip(u) for k, u in v.items() if k != "timing_ms"}
        if isinstance(v, list):
            return [strip(u) for u in v]
        return v
    return strip(json.loads(json.dumps(x, ensure_ascii=False, allow_nan=False)))


def run_scenarios(svc, world, client):
    lat0, lng0 = anchor(world.gaz)
    L = list(svc.RERANKERS_UI)
    out = {}

    def cascade(name, query, label=None, pool=14, top=6, judge_files="ok", coords="all", **kw):
        world.reset(judge=judge_files, geo=coords)
        out[name] = svc.cascade_data(query, label or L[0], pool, top, **kw)

    near_user = {"max_dist_km": 0.3, "user_lat": lat0, "user_lng": lng0}
    q0, qgeo = GOLD["g000"], GOLD["g001"]

    # обычный путь: дедуп, источники, сортировки, «почему подходит»
    cascade("base", q0)
    cascade("no_dedup", q0, dedup=False)
    cascade("with_sources", q0, with_sources=True)
    cascade("sort_rating", q0, sort_by="rating")
    cascade("sort_reviews", q0, sort_by="reviews")
    cascade("why_off", q0, why=False)
    cascade("why_rich", "тихая кофейня wi-fi розетки фильтр-кофе поработать с ноутбуком", top=8)
    cascade("other_reranker", "бар с живой музыкой", label=L[-1])
    cascade("pool_small", q0, pool=6, top=8)
    # фильтры: прошедшие добирают выдачу из глубины, скрытые — с причинами, «молчит ≠ опровергнуто»
    cascade("filter_category", q0, filters={"category": "кофейня"})
    cascade("filter_rating", q0, filters={"min_rating": 4.5})
    cascade("filter_radius", q0, filters=near_user)
    cascade("filter_combo_unknowns", "бар", filters={"category": "бар", "min_rating": "4", "max_dist_km": "0.5",
                                                     "user_lat": lat0, "user_lng": lng0})
    cascade("filter_invalid", q0, filters={"min_rating": "abc", "max_dist_km": 3})
    cascade("filter_sort", q0, filters={"category": "кафе"}, sort_by="rating")
    # оценки судьи: метрики всегда @METRICS_K (top 5 → шортлист расширяется), причины, когда оценок нет
    cascade("judge_gold", q0, top=5, judge=True)
    cascade("judge_gold_filtered", q0, judge=True, filters={"category": "кофейня"})
    cascade("judge_not_gold", "бар с живой музыкой", judge=True)
    cascade("judge_no_cache", q0, judge_files="no_cache", judge=True)
    cascade("judge_no_query_map", q0, judge_files="no_query_map", judge=True)
    # «что + где»
    cascade("geo_area", qgeo, pool=12, geo=True)
    cascade("geo_off", qgeo, pool=12, geo=False)
    cascade("geo_with_sources", qgeo, pool=12, geo=True, with_sources=True)
    cascade("geo_empty_area", qgeo, pool=12, geo=True, coords="far_only")
    cascade("geo_user_radius_ignored", qgeo, pool=12, geo=True,
            filters={"max_dist_km": 1, "user_lat": 55.55, "user_lng": 37.55})
    cascade("geo_what_empty", "у покровки", pool=12, geo=True)
    cascade("geo_judge", qgeo, pool=12, geo=True, judge=True)
    # ошибки и сбои
    cascade("err_empty_query", "   ")
    cascade("err_unknown_reranker", q0, label="нет-такой-арки")
    cascade("err_empty_pool", f"{EMPTY_MARK} кофейня")
    cascade("why_oom_fallback", "огромный тихий бар")
    cascade("why_encoder_failure", "сломай кодировщик кофейня")
    # этапы для лоадера (/search/stream)
    for name, query, kw in (("stages_base", q0, {}), ("stages_geo", qgeo, {"geo": True}),
                            ("stages_why_off", q0, {"why": False})):
        world.reset()
        ev = []
        svc.cascade_data(query, L[0], 16, 8, on_stage=lambda n, info: ev.append([n, dict(info)]), **kw)
        out[name] = ev
    # «почему подходит» порцией (/why)
    world.reset()
    out["why_data_dedup_cap"] = svc.why_data(" тихая кофейня ", [5, 3, 5, "7"] + list(range(100, 140)))
    world.reset()
    out["why_data_page"] = svc.why_data(q0, [0, 3, 12, 18, 10])
    world.reset()
    out["why_data_empty"] = svc.why_data("  ", [1])
    world.reset()
    out["why_data_encoder_failure"] = svc.why_data("сломай кодировщик", [0, 1])
    # статусы и справочники
    for variant in ("ok", "no_cache", "no_query_map"):
        world.reset(judge=variant)
        out[f"judge_status_{variant}"] = svc.judge_status()
    world.reset()
    out["geo_status"] = svc.geo_status()
    out["top_categories_5"] = svc.top_categories(5)
    world.reset()
    out["top_categories_40"] = svc.top_categories(40)
    # API поверх сервиса (без lifespan: модели не грузятся)
    world.reset()
    out["api_health"] = client.get("/health").json()
    out["api_rerankers"] = client.get("/rerankers").json()
    world.reset()
    out["api_categories"] = client.get("/categories", params={"n": 5}).json()
    world.reset()
    out["api_search_geo"] = client.post("/search", json={"query": qgeo, "pool_size": 12, "top_n": 6}).json()
    world.reset()
    out["api_search_flags_default"] = client.post("/search", json={"query": q0, "pool_size": 12, "top_n": 6}).json()
    world.reset()
    out["api_why"] = client.post("/why", json={"query": q0, "pids": [0, 3, 4]}).json()
    return _plain(out)


def snapshot(mp, tmp):
    """Весь снимок: подключить мир, прогнать сценарии (API — через TestClient без lifespan)."""
    from fastapi.testclient import TestClient
    from apps.api import main as api
    svc, world = install(mp, tmp, load_gaz())
    return run_scenarios(svc, world, TestClient(api.app))
