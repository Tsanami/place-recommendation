"""
Гео-намерение в запросе: «что + где»
====================================
«шаурма у покровки» → ЧТО = «шаурма», ГДЕ = Покровка (якоря-координаты + радиус «рядом»).
Без разбора запрос уходил в поиск целиком: у BM25 редкое «покровка» весит больше «шаурма»
(idf 4.91 против 3.52), и в топ шли места на Покровке без шаурмы.

Чистый модуль: без моделей и Context. Справочник мест — data/reference/gazetteer.json
(pipelines/data/enrichment/build_gazetteer.py). Названия из справочника лемматизируются ЗДЕСЬ, при загрузке, тем же
pymorphy, что разбирает запрос, — сборка и разбор не разойдутся.

Сравнение слов — по МНОЖЕСТВАМ нормальных форм (все разборы pymorphy, ё→е): первый разбор
ненадёжен («парке»→«парка», «сокольники»→«сокольник», но «сокольниках»→«сокольники»).

Правила против ложных срабатываний (каждое закреплено тестом в tests/unit/test_geo_intent.py):
  R1  маркер места стоит вплотную к названию; между ними — только «метро/м/ст/станция»,
      тип улицы или «район» («в торговом центре» — не «в центре»);
  R2  у каждого типа места свои предлоги: станция — без голого «в» («кафе в аэропорту»),
      ориентир/район — с «в» («в Сокольниках»), «центр» — только «в»;
  R3  название-прилагательное («курская», «спортивная») — только с предлогом, в согласовании
      с названием и без согласованного существительного следом («римская пицца»,
      «по пушкинской карте», «у чистых туалетов» не срабатывают);
  R4  без предлога — только многословные названия (кроме начинающихся с родового слова:
      «площадь …», «парк …»), топонимы (pymorphy Geox во всех разборах: «покровка», «арбат»)
      и ручные исключения («патрики»);
  R5  не после «вид(ом) на» («с видом на центр», «вид на Кремль»).
Флаги названий из справочника: need_marker — только с «м./метро/станция» («аэропорт»);
strict_cue — только с явным предлогом («сити», «центр»: встречаются в названиях мест);
number=plur — только мн. ч. («патрики», чтобы «бар Патрик» не срабатывал).

Порядок выдачи по месту (используется в src/place_search/service/cascade.py): район = места в пределах
R_max = min(3·r0, r0 + 2 км) от ближайшего якоря; множитель близости 1 до r0 и затухает
с масштабом τ = min(r0, 1 км) дальше. Мало кандидатов — r0 удваивается, не больше двух раз.
"""
import json
import math
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from place_search.core.paths import REPO_ROOT

DEFAULT_GAZETTEER = REPO_ROOT / "data" / "reference" / "gazetteer.json"

# ── параметры района (см. docstring) ──
RMAX_FACTOR = 3.0            # R_max = min(RMAX_FACTOR·r0, r0 + RMAX_EXTRA_KM)
RMAX_EXTRA_KM = 2.0
TAU_MAX_KM = 1.0             # масштаб затухания множителя близости: τ = min(r0, TAU_MAX_KM)
MIN_AREA_PLACES = 30         # в районе меньше мест — расширяем
MIN_AREA_PLAUSIBLE = 5       # …или меньше N мест из глобального топа по «что»
MAX_DOUBLINGS = 2            # r0 удваивается не больше двух раз
MULT_FLOOR = 1e-6            # отсечка множителя/скора снизу перед логарифмом

_TOKEN = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

MARKERS = {"м", "метро", "ст", "станция"}                       # «м. Таганская», «у метро Курская»
STREET_WORDS = {"улица", "ул", "проспект", "просп", "переулок", "пер", "бульвар", "бул",
                "набережная", "наб", "площадь", "пл", "шоссе", "ш", "проезд", "тупик", "туп", "аллея"}
INFIX = MARKERS | STREET_WORDS | {"район"}                        # между предлогом и названием (R1)
PLACE_NOUNS = STREET_WORDS | MARKERS | {"вокзал", "пруд", "парк", "сад", "район"}

NEAR = {"у", "возле", "около", "близ", "вблизи", "напротив"}
TWO_WORD = {("рядом", "с"): "рядом с", ("рядом", "со"): "рядом с", ("недалеко", "от"): "недалеко от",
            ("неподалеку", "от"): "неподалеку от", ("поблизости", "от"): "поблизости от",
            ("вблизи", "от"): "вблизи от"}
NEAR2 = set(TWO_WORD.values())
CUES_BY_KIND = {                                                 # R2
    "metro": NEAR | NEAR2 | {"на", "в районе"},
    "street": NEAR | NEAR2 | {"на", "в районе"},
    "landmark": NEAR | NEAR2 | {"на", "в", "в районе"},
    "area": NEAR | NEAR2 | {"на", "в", "в районе"},
}
STRICT_CUES = NEAR | NEAR2 | {"в", "в районе"}                   # strict_cue: без «на» и без голого маркера
GENERIC_FIRST = {"парк", "площадь", "проспект", "бульвар", "улица", "переулок", "набережная", "шоссе",
                 "проезд", "тупик", "аллея", "библиотека", "деловой", "ботанический", "выставочный",
                 "спортивный", "университет", "технопарк", "стадион", "театральный", "музей", "сад"}
KIND_PRIORITY = ("metro", "landmark", "area", "street")          # выбор типа при равенстве
DANGLING = {"и", "а", "в", "во", "на", "у", "с", "со", "от", "к", "по", "около", "возле", "рядом",
            "недалеко", "неподалеку", "район", "районе", "метро", "м", "ст"}


# ════════════════════════════════════════════════════════════════
# Морфология (pymorphy3, как у BM25 в src/place_search/artifacts.py)
# ════════════════════════════════════════════════════════════════
@lru_cache(maxsize=1)
def _morph():
    import pymorphy3
    return pymorphy3.MorphAnalyzer()


def _e(s):
    return s.lower().replace("ё", "е")


@lru_cache(maxsize=65536)
def _parses(tok):
    return tuple(_morph().parse(tok))


@lru_cache(maxsize=65536)
def _forms(tok):
    """Нормальные формы по ВСЕМ разборам (+ сам токен — для слов вне словаря)."""
    return frozenset({_e(p.normal_form) for p in _parses(tok)} | {_e(tok)})


def _is_adjf(tok):
    ps = _parses(tok)
    return bool(ps) and "ADJF" in ps[0].tag


def _geox_all(tok):
    ps = _parses(tok)
    return bool(ps) and all("Geox" in p.tag for p in ps) and not any("ADJF" in p.tag for p in ps)


def _adj_signature(tok):
    """(род, число) прилагательного-названия в начальной форме: «курская» → (femn, sing)."""
    for p in _parses(tok):
        if "ADJF" in p.tag:
            return p.tag.gender, p.tag.number
    return None, None


def _agrees_with_alias(tok, sig):
    gender, number = sig
    for p in _parses(tok):
        if "ADJF" not in p.tag or p.tag.number != number:
            continue
        if number == "sing" and gender and p.tag.gender != gender:
            continue
        return True
    return False


def _followed_by_agreeing_noun(adj_tok, next_tok):
    """«римской пиццерии», «пушкинской карте», «чистых туалетов» — прилагательное при своём сущ."""
    if next_tok is None:
        return False
    if _forms(next_tok) & PLACE_NOUNS:
        return False
    for a in _parses(adj_tok):
        if "ADJF" not in a.tag:
            continue
        for n in _parses(next_tok):
            if "NOUN" not in n.tag:
                continue
            if a.tag.number != n.tag.number or a.tag.case != n.tag.case:
                continue
            if a.tag.number == "sing" and a.tag.gender and n.tag.gender and a.tag.gender != n.tag.gender:
                continue
            return True
    return False


def _number_ok(tok, alias_forms, number):
    return any(p.tag.number == number and _e(p.normal_form) in alias_forms for p in _parses(tok))


_GEN_CASES = {"gent", "gen1", "gen2", "accs"}


def _gen_only(tok):
    cases = {p.tag.case for p in _parses(tok) if p.tag.case}
    return bool(cases) and cases <= _GEN_CASES


def _has_person_parse(tok):
    return any(("Name" in p.tag) or ("Surn" in p.tag) or ("Patr" in p.tag) for p in _parses(tok))


def _token_matches(tok, tok_forms, e, k):
    """Слово запроса tok совпадает с k-м словом названия e: общая нормальная форма, то же число
    (если у слова названия оно однозначно задано), род./вин. падеж для «родительных» слов."""
    if not (tok_forms & e["forms"][k]):
        return False
    alias_forms, numbers, gen_only = e["forms"][k], e["numbers"][k], e["gen_only"][k]
    ok_parses = [p for p in _parses(tok) if _e(p.normal_form) in alias_forms] or None
    if ok_parses is None:                    # совпало по самому токену (слово вне словаря)
        return True
    if numbers and not any((p.tag.number in numbers) or p.tag.number is None for p in ok_parses):
        return False
    if gen_only and not any(p.tag.case in _GEN_CASES for p in ok_parses):
        return False
    return True


# ════════════════════════════════════════════════════════════════
# Геометрия
# ════════════════════════════════════════════════════════════════
def haversine_km(lat1, lon1, lat2, lon2):
    """Расстояние по сфере, км. Общая для сервиса (фильтр радиуса, dist_center_km) и разбора."""
    p = math.pi / 180.0
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def min_dist_km(lats, lngs, points):
    """Векторно: расстояние каждого места (lats, lngs) до ближайшего якоря, км."""
    lats = np.asarray(lats, dtype=np.float64)[:, None]
    lngs = np.asarray(lngs, dtype=np.float64)[:, None]
    P = np.asarray(points, dtype=np.float64)
    p = np.pi / 180.0
    a = (np.sin((P[None, :, 0] - lats) * p / 2) ** 2
         + np.cos(lats * p) * np.cos(P[None, :, 0] * p) * np.sin((P[None, :, 1] - lngs) * p / 2) ** 2)
    return (2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))).min(axis=1)


def rmax_km(r0):
    return min(RMAX_FACTOR * r0, r0 + RMAX_EXTRA_KM)


def proximity(dist_km, r0):
    """Множитель близости: 1 до r0, дальше exp(-(d - r0)/τ), τ = min(r0, 1 км)."""
    tau = min(r0, TAU_MAX_KM)
    d = np.asarray(dist_km, dtype=np.float64)
    return np.where(d <= r0, 1.0, np.exp(-(d - r0) / tau))


def choose_area(dist_by_pid, r0, plausible=None,
                min_places=MIN_AREA_PLACES, min_plausible=MIN_AREA_PLAUSIBLE, max_doublings=MAX_DOUBLINGS):
    """Район вокруг места. dist_by_pid: {pid: км до ближайшего якоря}; plausible: глобальный топ
    по «что» (без гео). Мало мест или мало правдоподобных — r0 удваивается (не больше max_doublings).
    → (r0, R_max, расширений, {pid: км} внутри R_max)."""
    plaus = list(plausible or [])
    inside = {}
    for step in range(max_doublings + 1):
        r = r0 * (2 ** step)
        rm = rmax_km(r)
        inside = {p: d for p, d in dist_by_pid.items() if d <= rm}
        n_pl = sum(1 for p in plaus if p in inside) if plaus else min_plausible
        if len(inside) >= min_places and n_pl >= min_plausible:
            return r, rm, step, inside
    return r, rm, max_doublings, inside


def geo_order(scores, dists, r0, *, raw_scores=False):
    """Порядок выдачи по месту: лог(скор реранкера) + лог(множитель близости), стабильно;
    при равенстве — ближе выше. → (порядок индексов, множители)."""
    s = np.asarray(scores, dtype=np.float64)
    mult = proximity(dists, r0)
    # CatBoost выдаёт знаковый скор. Добавляем поправку близости на исходной шкале.
    relevance = s if raw_scores else np.log(np.clip(s, MULT_FLOOR, None))
    final = relevance + np.log(np.clip(mult, MULT_FLOOR, None))
    order = sorted(range(len(s)), key=lambda i: (-final[i], float(dists[i])))
    return order, mult


# ════════════════════════════════════════════════════════════════
# Справочник и разбор
# ════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class GeoIntent:
    what: str                 # запрос без гео-фрагмента — его ищет поиск и видит реранкер
    where: str                # каноническое имя места («Покровка»)
    kind: str                 # metro | street | landmark | area
    span: str                 # вырезанный фрагмент запроса («у покровки»)
    points: tuple             # якоря ((lat, lng), …)
    r0_km: float              # радиус «рядом» для этого типа места
    loc_id: int
    cue: str                  # предлог-маркер («у», «рядом с», «» — без предлога)

    def to_dict(self):
        return {"what": self.what, "where": self.where, "kind": self.kind, "span": self.span,
                "r0_km": self.r0_km, "loc_id": self.loc_id, "cue": self.cue}


class Gazetteer:
    """Индекс названий: форма первого слова → [(alias, формы слов)]."""

    def __init__(self, data):
        self.locations = {l["id"]: l for l in data["locations"]}
        self.index = {}
        for a in data["aliases"]:
            if a.get("merge_only"):          # «тихая улица»: нужна, чтобы склеить улицу со станцией,
                continue                     # но в запросе это описание, а не место
            toks = _TOKEN.findall(_e(a["text"]))
            if not toks:
                continue
            forms = [_forms(t) for t in toks]
            single_adj = len(toks) == 1 and _is_adjf(toks[0])
            entry = {
                "text": a["text"], "toks": toks, "forms": forms, "locs": a["locs"],
                "bare_ok": bool(a.get("bare_ok")), "number": a.get("number"),
                "strict": bool(a.get("strict_cue")), "need_marker": bool(a.get("need_marker")),
                "adj_sig": _adj_signature(toks[0]) if single_adj else None,
                "geox": len(toks) == 1 and _geox_all(toks[0]),
                "generic_first": bool(forms[0] & GENERIC_FIRST),
                # число слова названия: «чистые пруды» — мн. ч., «чистый пруд» — не оно
                "numbers": [{p.tag.number for p in _parses(t) if p.tag.number} for t in toks],
                # слово названия только в род./вин. падеже («Льва Толстого», «Защитников Москвы»):
                # «памятник Льву Толстому» — про человека, а не про улицу
                "gen_only": [_gen_only(t) for t in toks],
                # в названии есть имя/фамилия — без предлога не срабатывает («князю Дмитрию Донскому»)
                "person": len(toks) > 1 and any(_has_person_parse(t) for t in toks),
                "street_inside": any(f & STREET_WORDS for f in forms),
            }
            for f in forms[0]:
                self.index.setdefault(f, []).append(entry)

    @classmethod
    def load(cls, path=DEFAULT_GAZETTEER):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


@lru_cache(maxsize=4)
def load_gazetteer(path=str(DEFAULT_GAZETTEER)):
    return Gazetteer.load(path)


R5_BLOCK = "R5"


def _find_cue(toks, forms, i):
    """Предлог-маркер перед названием (R1). → (позиция начала, предлог, есть_маркер_метро,
    есть_тип_улицы) или None. Между предлогом и названием — только INFIX."""
    j, infix = i - 1, set()
    while j >= 0 and (forms[j] & INFIX):
        infix |= forms[j] & INFIX
        j -= 1
    has_marker = bool(infix & MARKERS)
    has_street = bool(infix & STREET_WORDS)
    if j >= 1 and (toks[j - 1], toks[j]) in TWO_WORD:
        return j - 1, TWO_WORD[(toks[j - 1], toks[j])], has_marker, has_street
    if j >= 0:
        t = toks[j]
        if t in NEAR:
            return j, t, has_marker, has_street
        if t in ("на", "в", "во"):
            prep = "в" if t == "во" else t
            if prep == "в" and "район" in infix:
                prep = "в районе"
            if prep == "на" and j >= 1 and "вид" in forms[j - 1]:
                return R5_BLOCK                              # R5: «с видом на центр» — не место
            return j, prep, has_marker, has_street
    if has_marker:                                           # «суши м. таганская» — маркер сам предлог
        return j + 1, "", True, has_street
    return None


def _pick_kind(loc, cue, has_marker, has_street):
    kinds = loc["kinds"]
    allowed_cues = None
    if loc.get("cues"):
        allowed_cues = set(loc["cues"]) | ({"в районе"} if "в" in loc["cues"] else set())
    ok = []
    for k in kinds:
        cues = CUES_BY_KIND[k] if allowed_cues is None else allowed_cues
        if cue == "":
            if has_marker:                                   # голый «м./метро» — только станция
                if k == "metro":
                    ok.append(k)
            elif allowed_cues is None:                       # без предлога (R4 уже пропустил)
                ok.append(k)
            continue
        if cue in cues:
            ok.append(k)
    if not ok:
        return None
    if has_marker and "metro" in ok:
        return "metro"
    if has_street and "street" in ok:
        return "street"
    if cue in ("в", "в районе"):
        for k in ("area", "landmark"):
            if k in ok:
                return k
    for k in KIND_PRIORITY:
        if k in ok:
            return k
    return ok[0]


def _clean_what(query, start, end):
    left, right = query[:start], query[end:]
    what = re.sub(r"\s+", " ", f"{left} {right}").strip(" ,.;:-—")
    toks = what.split(" ")
    while toks and _e(toks[-1]).strip(",.") in DANGLING:     # «кофе и» → «кофе»
        toks.pop()
    while toks and _e(toks[0]).strip(",.") in {"и", "а", ","}:
        toks.pop(0)
    return " ".join(toks).strip(" ,.;:-—")


def parse_geo(query, gaz=None):
    """Разбор «что + где». → GeoIntent или None (места в запросе нет / правила не пропустили)."""
    if not query or not query.strip():
        return None
    gaz = gaz or load_gazetteer()
    spans = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(query)]
    toks = [_e(t) for t, _, _ in spans]
    forms = [_forms(t) for t in toks]
    cands = []
    for i in range(len(toks)):
        seen = set()
        for f in forms[i]:
            for e in gaz.index.get(f, ()):
                if id(e) in seen:
                    continue
                seen.add(id(e))
                n = len(e["toks"])
                if i + n <= len(toks) and all(_token_matches(toks[i + k], forms[i + k], e, k)
                                              for k in range(n)):
                    cands.append((i, i + n, e))
    # самое длинное совпадение раньше, при равенстве — левее
    for i, j, e in sorted(cands, key=lambda c: (-(c[1] - c[0]), c[0])):
        if e["number"] and not _number_ok(toks[i], e["forms"][0], e["number"]):
            continue
        cue = _find_cue(toks, forms, i)
        if cue == R5_BLOCK:
            continue
        nxt = toks[j] if j < len(toks) else None
        has_street_after = nxt is not None and bool(forms[j] & STREET_WORDS)
        if e["adj_sig"] is not None:                                   # R3
            if cue is None or not _agrees_with_alias(toks[i], e["adj_sig"]):
                continue
            if not has_street_after and _followed_by_agreeing_noun(toks[i], nxt):
                continue
        if cue is None:                                                # R4
            bare = e["bare_ok"] or e["geox"] or (
                len(e["toks"]) > 1 and not e["generic_first"] and not e["person"])
            if not bare or e["strict"] or e["need_marker"]:
                continue
            start_tok, prep, has_marker, has_street = i, "", False, has_street_after
        else:
            start_tok, prep, has_marker, has_street = cue
            has_street = has_street or has_street_after
            if e["need_marker"] and not has_marker:
                continue
            if e["strict"] and (prep not in STRICT_CUES):
                continue
        end_tok = j + 1 if has_street_after else j
        best = None
        for lid in e["locs"]:
            loc = gaz.locations[lid]
            # тип улицы внутри самого названия («ленинский проспект») — признак улицы, если это
            # не ориентир («Красная площадь» — ориентир, а не адрес)
            street_sig = has_street or (e["street_inside"] and "landmark" not in loc["kinds"])
            kind = _pick_kind(loc, prep, has_marker, street_sig)
            if kind is None:
                continue
            # среди одноимённых далёких мест: тип по предлогу/маркеру, потом общий приоритет типов
            strong = (street_sig and kind == "street") or (has_marker and kind == "metro")
            rank = (0 if strong else 1, KIND_PRIORITY.index(kind))
            if best is None or rank < best[0]:
                best = (rank, loc, kind)
        if best is None:
            continue
        _, loc, kind = best
        c0, c1 = spans[start_tok][1], spans[end_tok - 1][2]
        return GeoIntent(
            what=_clean_what(query, c0, c1), where=loc["name"], kind=kind,
            span=query[c0:c1], points=tuple(tuple(p) for p in loc["points"]),
            r0_km=float(loc["kinds"][kind]), loc_id=int(loc["id"]), cue=prep)
    return None
