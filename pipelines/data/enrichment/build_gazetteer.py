"""
Справочник мест Москвы для разбора запросов «что + где» (гео-намерение)
======================================================================
Собирает data/reference/gazetteer.json из трёх источников:
  1. станции метро, МЦК и БКЛ — снапшот api.hh.ru/metro/1 (data/raw/external/metro_hh.json). МЦД не берём:
     это пригородные платформы, и у hh.ru есть ошибки координат («Курская» МЦД-4 — в 2 км от вокзала);
  2. улицы — адреса мест корпуса (places_metadata.csv + data/reference/geo_map.csv): якоря улицы =
     координаты мест на ней (не больше STREET_ANCHORS_MAX, детерминированно по place_id);
  3. ручной список ориентиров, районов, вокзалов и сленга (MANUAL ниже).

Модель данных:
  locations[i] = {id, name, kinds{kind: r0_km}, points[[lat,lng]], cues?}
    kind: metro | street | landmark | area; r0_km — радиус «рядом» для этого типа места.
  aliases[j]   = {text, locs[ids], bare_ok?, number?, strict_cue?, need_marker?}
    text — как пишут в запросе (нижний регистр, ё→е); лемматизация — при загрузке в
    src/place_search/retrieval/geo_intent.py тем же pymorphy, что разбирает запрос (сборка и разбор не разойдутся).
    locs > 1 — одно название у далёких мест («Октябрьская» станция и улица в 7 км): выбор по
    предлогу при разборе. Записи с общим названием и якорями ближе MERGE_KM сливаются в одну локацию.

Проверки (печать, без падения): сверка станций hh.ru с полем metro корпуса; самопроверка
ориентиров по упоминаниям в текстах мест; конфликты одноимённых записей.

Запуск (без моделей, секунды): venv/bin/python pipelines/data/enrichment/build_gazetteer.py [--refresh-metro]
"""
import argparse
import json
import math
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

from place_search.core.paths import REPO_ROOT as ROOT
METRO_JSON = ROOT / "data" / "raw" / "external" / "metro_hh.json"
METRO_URL = "https://api.hh.ru/metro/1"
META = ROOT / "artifacts" / "indexes" / "jina-clip-v2" / "places_metadata.csv"
GEO_MAP = ROOT / "data" / "reference" / "geo_map.csv"
OUT = ROOT / "data" / "reference" / "gazetteer.json"

MERGE_KM = 1.5                 # одноимённые записи сливаются, если ближайшие якоря ближе
STREET_ANCHORS_MAX = 50        # якорей на улицу (длинная улица = цепочка точек)
MOSCOW_CENTER = (55.7558, 37.6173)
STREET_MAX_FROM_CENTER_KM = 35  # улицы только московские: Мытищи/Реутов со своими «ул. Ленина» — мимо
TITLE_CLASH_MIN = 3            # имя ориентира в названиях ≥ N мест → только с явным предлогом
COMMON_ADJ_DF = 100            # улица-прилагательное в текстах > N мест (из 7192) — обычное описание

# тип улицы в адресе Яндекса → канонический
STREET_TYPES = {
    "ул.": "улица", "улица": "улица", "просп.": "проспект", "проспект": "проспект",
    "пер.": "переулок", "переулок": "переулок", "бул.": "бульвар", "бульвар": "бульвар",
    "наб.": "набережная", "набережная": "набережная", "пл.": "площадь", "площадь": "площадь",
    "ш.": "шоссе", "шоссе": "шоссе", "пр.": "проезд", "проезд": "проезд",
    "туп.": "тупик", "тупик": "тупик", "аллея": "аллея",
}
_TYPES_RX = "|".join(re.escape(t) for t in sorted(STREET_TYPES, key=len, reverse=True))
_STREET_PREFIX = re.compile(rf"^({_TYPES_RX})\s+(.+)$")
_STREET_SUFFIX = re.compile(rf"^(.+?)\s+({_TYPES_RX})$")

# станции, чьё название — обычное слово/категория: только с «м.»/«метро»/«станция»
# («кафе в аэропорту», «у университета», «бизнес-ланч в деловом центре» — не про метро)
NEED_MARKER_STATIONS = ["Аэропорт", "Университет", "Технопарк", "Деловой центр", "Международная",
                        "Выставочная", "Локомотив", "Ботанический сад", "Спартак", "Динамо"]

# ── ручной список ──
#   points: координаты | "metro:<станция>" | "street:<имя улицы как в адресе>" | "title:<название места>"
#   aliases: строка или (строка, {флаги}); флаги: bare_ok (можно без предлога), number="plur"
#   (только мн. ч.: «патрики», чтобы «бар Патрик» не срабатывал)
MANUAL = [
    {"name": "Патриаршие пруды", "kind": "landmark", "points": [[55.7637, 37.5927]],
     "aliases": ["патриаршие пруды", "патриаршие", ("патрики", {"bare_ok": True, "number": "plur"})]},
    {"name": "Чистые пруды", "kind": "landmark",
     "points": ["metro:Чистые пруды", [55.7621, 37.6435]],
     "aliases": ["чистые пруды", "чистые"]},
    {"name": "Красная площадь", "kind": "landmark", "points": [[55.7539, 37.6208]],
     "aliases": ["красная площадь"]},
    {"name": "Кремль", "kind": "landmark", "points": [[55.7520, 37.6175]], "aliases": ["кремль"]},
    {"name": "Парк Горького", "kind": "landmark", "points": [[55.7298, 37.6011]],
     "aliases": ["парк горького", "цпкио", "парк культуры имени горького"]},
    {"name": "Москва-Сити", "kind": "landmark", "points": [[55.7495, 37.5374]],
     "aliases": ["москва-сити", "москва сити", "сити"]},
    {"name": "Зарядье", "kind": "landmark", "points": ["title:Зарядье"], "aliases": ["зарядье"]},
    {"name": "ГУМ", "kind": "landmark", "points": ["title:ГУМ"], "aliases": ["гум"]},
    {"name": "ЦУМ", "kind": "landmark", "points": [[55.7607, 37.6196]], "aliases": ["цум"]},
    {"name": "Сокольники", "kind": "landmark",
     "points": ["title:Ледовый дворец Сокольники", [55.7979, 37.6697]],
     "aliases": ["сокольники", "парк сокольники"]},
    {"name": "Старый Арбат", "kind": "street", "points": ["street:Арбат"], "aliases": ["старый арбат"]},
    {"name": "Третьяковка", "kind": "landmark", "points": ["title:Третьяковская галерея"],
     "aliases": ["третьяковка"]},
    {"name": "Маяковская", "kind": "metro", "points": ["metro:Маяковская"], "aliases": ["маяковка"]},
    {"name": "Библиотека имени Ленина", "kind": "metro", "points": ["metro:Библиотека им.Ленина"],
     "aliases": ["библиотека ленина", "библиотека им ленина", "ленинка"]},
    # вокзалы → их станции
    {"name": "Курский вокзал", "kind": "landmark", "points": ["metro:Курская"], "aliases": ["курский вокзал"]},
    {"name": "Киевский вокзал", "kind": "landmark", "points": ["metro:Киевская"], "aliases": ["киевский вокзал"]},
    {"name": "Белорусский вокзал", "kind": "landmark", "points": ["metro:Белорусская"],
     "aliases": ["белорусский вокзал"]},
    {"name": "Павелецкий вокзал", "kind": "landmark", "points": ["metro:Павелецкая"],
     "aliases": ["павелецкий вокзал"]},
    {"name": "Савёловский вокзал", "kind": "landmark", "points": ["metro:Савёловская"],
     "aliases": ["савеловский вокзал"]},
    {"name": "Рижский вокзал", "kind": "landmark", "points": ["metro:Рижская"], "aliases": ["рижский вокзал"]},
    {"name": "Три вокзала", "kind": "landmark", "points": ["metro:Комсомольская"],
     "aliases": ["три вокзала", "площадь трех вокзалов", "ленинградский вокзал",
                 "ярославский вокзал", "казанский вокзал"]},
    # районы: несколько якорей-станций, свой радиус
    {"name": "Хамовники", "kind": "area", "r0_km": 1.0,
     "points": ["metro:Фрунзенская", "metro:Спортивная", "metro:Парк культуры", "metro:Кропоткинская"],
     "aliases": ["хамовники"]},
    {"name": "Замоскворечье", "kind": "area", "r0_km": 0.8,
     "points": ["metro:Новокузнецкая", "metro:Третьяковская", "metro:Добрынинская",
                "metro:Павелецкая", "metro:Полянка"],
     "aliases": ["замоскворечье"]},
    {"name": "Якиманка", "kind": "area", "r0_km": 0.8,
     "points": ["metro:Полянка", "metro:Октябрьская"], "aliases": ["якиманка"]},
    {"name": "центр", "kind": "area", "r0_km": 2.0, "cues": ["в"], "points": [[55.7520, 37.6175]],
     "aliases": ["центр", "центр москвы", "центр города"]},
]

# самопроверка ориентиров: регэксп упоминания в тексте места (без секций Метро/Адрес)
LANDMARK_MENTIONS = {
    "Патриаршие пруды": r"патриарш|патрики|патриках",
    "Красная площадь": r"красн[а-я]+ площад",
    "Парк Горького": r"парк[а-я]* горького",
    "Москва-Сити": r"москва[ -]сити",
    "Сокольники": r"сокольник",
    "Зарядье": r"зарядь[еяю]",          # не «зарядка»/«зарядить»
}


def norm(s):
    return re.sub(r"\s+", " ", str(s).lower().replace("ё", "е")).strip()


def haversine_km(a, b):
    la1, lo1 = map(math.radians, a)
    la2, lo2 = map(math.radians, b)
    x = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(x))


def min_dist(pa, pb):
    return min(haversine_km(a, b) for a in pa for b in pb)


# ════════════════════════════════════════════════════════════════
# Источники
# ════════════════════════════════════════════════════════════════
def load_metro(refresh=False):
    if refresh or not METRO_JSON.exists():
        print(f"[gaz] скачиваю {METRO_URL}")
        with urllib.request.urlopen(METRO_URL, timeout=30) as r:
            METRO_JSON.write_bytes(r.read())
    d = json.loads(METRO_JSON.read_text(encoding="utf-8"))
    st = defaultdict(list)                  # имя станции → точки (у пересадочных — по линиям)
    for line in d["lines"]:
        if line["name"].strip().startswith("МЦД"):
            continue
        for s in line["stations"]:
            p = [round(float(s["lat"]), 6), round(float(s["lng"]), 6)]
            if p not in st[s["name"]]:
                st[s["name"]].append(p)
    return st


def parse_street(address):
    """Улица из адреса Яндекса: «ул. Покровка, 4» / «Никольская ул., 10» → («Покровка», «улица»).
    None — адрес без улицы (парк, сквер), с цифрами в названии («1-й пр. …») или не московский."""
    if not isinstance(address, str) or "Москва" not in address:
        return None
    for comp in (c.strip() for c in address.split(",")):
        m = _STREET_PREFIX.match(comp)
        if m:
            t, name = m.group(1), m.group(2)
        else:
            m = _STREET_SUFFIX.match(comp)
            if not m:
                continue
            name, t = m.group(1), m.group(2)
        if re.search(r"\d", name):
            return None
        return name.strip(), STREET_TYPES[t]
    return None


def load_streets():
    meta = pd.read_csv(META, usecols=["place_id", "address"]).merge(pd.read_csv(GEO_MAP), on="place_id")
    streets = defaultdict(list)             # (имя, тип) → [(pid, lat, lng)]
    for r in meta.sort_values("place_id").itertuples(index=False):
        st = parse_street(r.address)
        if st is None or haversine_km(MOSCOW_CENTER, (r.lat, r.lng)) > STREET_MAX_FROM_CENTER_KM:
            continue
        streets[st].append((int(r.place_id), round(float(r.lat), 6), round(float(r.lng), 6)))
    out = {}
    for (name, t), rows in streets.items():
        step = max(1, math.ceil(len(rows) / STREET_ANCHORS_MAX))
        out[(name, t)] = {"points": [[la, lo] for _, la, lo in rows[::step]][:STREET_ANCHORS_MAX],
                          "n_places": len(rows)}
    return out, meta


# ════════════════════════════════════════════════════════════════
# Сборка записей → слияние → локации и названия
# ════════════════════════════════════════════════════════════════
def resolve_points(spec, metro, streets_by_name, titles):
    pts = []
    for p in spec:
        if isinstance(p, list):
            pts.append([float(p[0]), float(p[1])])
        elif p.startswith("metro:"):
            name = p[6:]
            hit = [v for k, v in metro.items() if norm(k) == norm(name)]
            if not hit:
                sys.exit(f"[gaz] нет станции «{name}» в {METRO_JSON.name}")
            pts += hit[0]
        elif p.startswith("street:"):
            name = p[7:]
            if name not in streets_by_name:
                sys.exit(f"[gaz] нет улицы «{name}» в адресах корпуса")
            pts += streets_by_name[name]
        elif p.startswith("title:"):
            t = p[6:]
            hit = titles[titles.title == t]
            if hit.empty:
                sys.exit(f"[gaz] нет места с названием «{t}»")
            r = hit.iloc[0]
            pts.append([round(float(r.lat), 6), round(float(r.lng), 6)])
        else:
            raise ValueError(p)
    return pts


def common_adjectives(streets, body_texts):
    """Однословные названия-прилагательные улиц, которые в текстах мест — обычное описание
    («новая», «летняя», «грузинская», «скандинавский»: >COMMON_ADJ_DF документов). Такая улица
    по одному прилагательному не ищется: «на тихой улице» — описание, а не адрес."""
    import pymorphy3
    morph = pymorphy3.MorphAnalyzer()
    cands = {}
    for (name, _t) in streets:
        toks = re.findall(r"[а-яёa-z0-9]+", norm(name))
        if len(toks) == 1:
            ps = morph.parse(toks[0])
            if ps and "ADJF" in ps[0].tag:
                cands[toks[0]] = norm(ps[0].normal_form)
    if not cands:
        return set()
    lemmas = set(cands.values())
    df = defaultdict(int)
    cache = {}
    for text in body_texts:
        seen = set()
        for tok in set(re.findall(r"[а-яё]+", norm(text))):
            if tok not in cache:
                cache[tok] = {norm(p.normal_form) for p in morph.parse(tok)} & lemmas
            seen |= cache[tok]
        for lem in seen:
            df[lem] += 1
    common = {tok for tok, lem in cands.items() if df[lem] > COMMON_ADJ_DF}
    print(f"[gaz] улиц-прилагательных: {len(cands)}, из них частых в текстах (>{COMMON_ADJ_DF} док.) "
          f"{len(common)} → без однословного синонима: {sorted(common)[:20]}…")
    return common


def raw_entries(metro, streets, titles, common_adj=frozenset()):
    """Сырые записи: {name, kind, r0?, points, cues?, aliases[(text, flags)]}."""
    entries = []
    need_marker = {norm(n) for n in NEED_MARKER_STATIONS}
    for name, pts in sorted(metro.items()):
        flags = {"need_marker": True} if norm(name) in need_marker else {}
        entries.append({"name": name, "kind": "metro", "points": pts, "aliases": [(norm(name), flags)]})
    for (name, t), s in sorted(streets.items()):
        # «ленинский» + «ленинский проспект» + «проспект ленинский»: формы с типом склеивают улицу
        # с одноимённой станцией («Ленинский проспект», «Цветной бульвар», «Проспект Мира»)
        al = [(norm(f"{name} {t}"), {"merge_only": True}), (norm(f"{t} {name}"), {"merge_only": True})]
        if norm(name) not in common_adj:
            al.insert(0, (norm(name), {}))
        entries.append({"name": f"{name} ({t})", "kind": "street", "points": s["points"],
                        "n_places": s["n_places"], "aliases": al})
    streets_by_name = defaultdict(list)
    for (name, _t), s in streets.items():
        streets_by_name[name] += s["points"]
    for m in MANUAL:
        al = []
        for a in m["aliases"]:
            text, flags = (a, {}) if isinstance(a, str) else (a[0], dict(a[1]))
            al.append((norm(text), flags))
        e = {"name": m["name"], "kind": m["kind"], "aliases": al,
             "points": resolve_points(m["points"], metro, streets_by_name, titles)}
        if "r0_km" in m:
            e["r0_km"] = m["r0_km"]
        if "cues" in m:
            e["cues"] = m["cues"]
        entries.append(e)
    return entries


def merge(entries):
    """Union-find: записи с общим названием и якорями ближе MERGE_KM — одна локация."""
    parent = list(range(len(entries)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    by_alias = defaultdict(list)          # ключ слияния: название из запроса ИЛИ имя записи
    for i, e in enumerate(entries):
        keys = {text for text, _ in e["aliases"]} | {norm(e["name"].split(" (")[0])}
        for text in keys:
            by_alias[text].append(i)
    conflicts = []
    for text, idx in by_alias.items():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                i, j = idx[a], idx[b]
                d = min_dist(entries[i]["points"], entries[j]["points"])
                if d <= MERGE_KM:
                    parent[find(i)] = find(j)
                else:
                    conflicts.append((text, entries[i]["name"], entries[j]["name"], round(d, 1)))
    groups = defaultdict(list)
    for i in range(len(entries)):
        groups[find(i)].append(i)
    return groups, by_alias, conflicts


def build_locations(entries, groups):
    """Локация: имя — самой «значимой» записи (ориентир/район > метро > улица), kinds{kind: r0}."""
    prio = {"landmark": 0, "area": 0, "metro": 1, "street": 2}
    r0_default = {"metro": 1.0, "landmark": 1.0, "street": 0.5, "area": 1.5}
    locs, loc_of_entry = [], {}
    for _, members in sorted(groups.items(), key=lambda kv: min(kv[1])):
        ms = sorted(members, key=lambda i: (prio[entries[i]["kind"]], i))
        head = entries[ms[0]]
        kinds, points, cues = {}, [], None
        for i in ms:
            e = entries[i]
            r0 = e.get("r0_km", r0_default[e["kind"]])
            kinds[e["kind"]] = max(kinds.get(e["kind"], 0), r0)
            for p in e["points"]:
                if p not in points:
                    points.append(p)
            if e.get("cues"):
                cues = sorted(set(cues or []) | set(e["cues"]))
        loc = {"id": len(locs), "name": head["name"].split(" (")[0], "kinds": kinds, "points": points}
        if cues:
            loc["cues"] = cues
        for i in ms:
            loc_of_entry[i] = loc["id"]
        locs.append(loc)
    return locs, loc_of_entry


def build_aliases(entries, loc_of_entry, titles):
    manual_aliases = {norm(a if isinstance(a, str) else a[0]) for m in MANUAL for a in m["aliases"]}
    title_words = [norm(t) for t in titles.title.dropna()]
    al = {}
    for i, e in enumerate(entries):
        for text, flags in e["aliases"]:
            rec = al.setdefault(text, {"text": text, "locs": []})
            lid = loc_of_entry[i]
            if lid not in rec["locs"]:
                rec["locs"].append(lid)
            for k, v in flags.items():
                if k == "merge_only":
                    continue
                rec[k] = v
            if not flags.get("merge_only"):
                rec["live"] = True
    for rec in al.values():                    # синоним только из форм «тип + имя» → только слияние
        if not rec.pop("live", False):
            rec["merge_only"] = True
    # имя ручного ориентира встречается в названиях мест («Сити» — в 11) → только с явным предлогом
    for text in manual_aliases:
        rx = re.compile(rf"(^|[^а-яa-z0-9]){re.escape(text)}([^а-яa-z0-9]|$)")
        n = sum(1 for t in title_words if rx.search(t))
        if n >= TITLE_CLASH_MIN:
            al[text]["strict_cue"] = True
            print(f"[gaz] «{text}»: в названиях {n} мест → только с явным предлогом")
    return sorted((r for r in al.values() if not r.get("merge_only")), key=lambda r: r["text"])


# ════════════════════════════════════════════════════════════════
# Проверки (печать)
# ════════════════════════════════════════════════════════════════
def check_metro_vs_corpus(metro, meta_full):
    """Расстояние место→станция по координатам hh.ru против указанного Яндексом в поле metro."""
    rx = re.compile(r"^(.*?)\s*\(([\d,]+)\s*(м|км)\)$")
    metro = {norm(k): v for k, v in metro.items()}          # «Охотный Ряд» ≡ «Охотный ряд», ё ≡ е
    ratios, unknown = [], defaultdict(int)
    for r in meta_full.itertuples(index=False):
        if not isinstance(r.metro, str):
            continue
        for part in r.metro.split(";"):
            m = rx.match(part.strip())
            if not m:
                continue
            name, val, unit = m.group(1), float(m.group(2).replace(",", ".")), m.group(3)
            listed = val / 1000 if unit == "м" else val
            if norm(name) not in metro:
                unknown[name] += 1
                continue
            d = min(haversine_km((r.lat, r.lng), p) for p in metro[norm(name)])
            if listed >= 0.3:
                ratios.append(d / listed)
    ratios.sort()
    med = ratios[len(ratios) // 2] if ratios else float("nan")
    bad = sum(1 for x in ratios if x > 2 or x < 0.3)
    print(f"[gaz] станции vs поле metro: {len(ratios)} пар, медиана d_hh/d_яндекс={med:.2f}, "
          f"выбросов (×>2 или <0.3) {bad} ({bad / max(1, len(ratios)):.1%})")
    if unknown:
        top = sorted(unknown.items(), key=lambda kv: -kv[1])[:15]
        print(f"[gaz] названий станций из корпуса нет в hh.ru: {len(unknown)} (МЦД и т.п.): {top}")


def check_landmarks(locs, meta_full):
    body = meta_full.text_block.fillna("").map(lambda t: re.split(r"\nМетро:|\nАдрес:", t)[0])
    by_name = {l["name"]: l for l in locs}
    for name, rx in LANDMARK_MENTIONS.items():
        loc = by_name.get(name)
        if loc is None:
            print(f"[gaz] самопроверка: нет локации «{name}»")
            continue
        hit = meta_full[body.str.contains(rx, case=False, regex=True)]
        if hit.empty:
            continue
        d = sorted(min(haversine_km((r.lat, r.lng), p) for p in loc["points"]) for r in hit.itertuples())
        med = d[len(d) // 2]
        near = sum(1 for x in d if x <= 1.5) / len(d)
        flag = "  ← ПРОВЕРИТЬ координаты" if med > 3 else ""
        print(f"[gaz] самопроверка «{name}»: упоминаний {len(d)}, медиана {med:.2f} км, "
              f"в 1.5 км {near:.0%}{flag}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-metro", action="store_true", help="перекачать снапшот hh.ru")
    ap.add_argument("--out", default=str(OUT), help="куда писать справочник (по умолчанию — data/reference)")
    args = ap.parse_args()

    metro = load_metro(args.refresh_metro)
    streets, _ = load_streets()
    meta_full = pd.read_csv(META, usecols=["place_id", "title", "metro", "text_block"]).merge(
        pd.read_csv(GEO_MAP), on="place_id")
    titles = meta_full[["title", "lat", "lng"]]

    body = meta_full.text_block.fillna("").map(lambda t: re.split(r"\nМетро:|\nАдрес:", t)[0])
    entries = raw_entries(metro, streets, titles, common_adjectives(streets, body))
    groups, _, conflicts = merge(entries)
    locs, loc_of_entry = build_locations(entries, groups)
    aliases = build_aliases(entries, loc_of_entry, titles)

    n_kind = defaultdict(int)
    for e in entries:
        n_kind[e["kind"]] += 1
    print(f"[gaz] записей: {dict(n_kind)} → локаций {len(locs)}, названий {len(aliases)}")
    multi = [a for a in aliases if len(a["locs"]) > 1]
    print(f"[gaz] одноимённых далёких мест (выбор по предлогу): {len(multi)}")
    for text, a, b, d in sorted(set(conflicts))[:25]:
        print(f"    «{text}»: {a} ↔ {b} — {d} км, не сливаю")
    check_metro_vs_corpus(metro, meta_full)
    check_landmarks(locs, meta_full)

    out = {"version": 1,
           "sources": {"metro": "api.hh.ru/metro/1 → data/raw/external/metro_hh.json (без МЦД)",
                       "streets": "address мест корпуса (places_metadata.csv) + data/reference/geo_map.csv",
                       "manual": "pipelines/data/enrichment/build_gazetteer.py: MANUAL"},
           "params": {"merge_km": MERGE_KM, "street_anchors_max": STREET_ANCHORS_MAX,
                      "street_max_from_center_km": STREET_MAX_FROM_CENTER_KM},
           "locations": locs, "aliases": aliases}
    out_path = Path(args.out)
    out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[gaz] → {out_path} ({out_path.stat().st_size / 1024:.0f} КБ)")


if __name__ == "__main__":
    main()
