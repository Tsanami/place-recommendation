#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Отчёт по стресс-набору: какие сценарии (кластеры запросов) проваливаются и насколько
====================================================================================
Вход: data/gold/stress/stress_queries.jsonl, прогоны pipelines/evaluation/stress/stress_run.py (off/on), оценки судьи —
gold-кэш Llama (q=qid; приоритет: им построены все таблицы проекта) + стресс-кэш (q=текст).
Без моделей: pandas/numpy, секунды. Выход:
  research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json        — по запросам и по кластерам (машиночитаемо)
  research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters_numbers.md  — таблицы для чтения (рассказ — research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.md)

Метрики судьи @10 (релевантно = оценка ≥ REL_THR): prec@10 = попадания/10 (место без оценки —
не попадание; покрытие печатается), success@1, success@3, средняя оценка. Запросы БЕЗ
релевантных мест не выпадают из средних (их prec = 0) — иначе провальные кластеры выглядели бы лучше.

Сравнения:
  * «близнецы» gold (английский, транслит, сленг) — ПАРНАЯ разность с gold-оригиналом
    (тот же смысл, судья тот же), bootstrap-интервал по запросам;
  * остальные — разность с контролем (20 gold-запросов), bootstrap по обеим группам;
  * гео — три варианта одного запроса: off (как было), post (off + фильтр радиуса по месту),
    on (разбор «что + где»): доля топ-10 рядом, «подходит И рядом», парная разность on − off.

Проверки без судьи (рубрика их не видит или видит плохо — gold_criteria.md: гео игнорируется,
правил про часы/отрицание нет, рейтинг не учитывается): см. CHECKS ниже. Это грубые лексические
прокси по данным места — их смысл «система явно нарушила условие», а не точная релевантность.

Уровень (см. tier): «тяжёлый» — парная разность ≤ −SEVERE_DROP или непарная (с контролем) ≤
−SEVERE_DROP_UNPAIRED, интервал целиком ниже 0; ИЛИ проверка без судьи провалена в ≥ SEVERE_FAIL
запросов и падение видно судье; «заметный» — мягче; иначе «в норме». Бренды и ловушки разбора —
только по своей проверке.
«Нет в корпусе» (вне корпуса) — отдельно: это пробел данных, а не поломка ранжирования.

Запуск: python pipelines/evaluation/stress/stress_report.py   (пути — флагами, по умолчанию как в stress_a100.sbatch)
"""
import argparse
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from place_search.core.paths import REPO_ROOT

# ─────────────────────────── параметры ───────────────────────────
REL_THR = 2                 # релевантно: оценка ≥ 2 (как в 07 и таблицах проекта)
DEPTH = 10                  # глубина метрик
BOOT = 2000                 # bootstrap-повторов
SEED = 42
SEVERE_DROP = 0.15          # «тяжёлый»: prec@10 ниже gold-оригинала (парная разность) на ≥ 0.15 …
SEVERE_DROP_UNPAIRED = 0.30 # … или ниже контроля (непарная: смешана с трудностью запроса) на ≥ 0.30 …
SEVERE_FAIL = 0.5           # … или проверка без судьи провалена в ≥ 50% запросов
NOTABLE_DROP = 0.08         # «заметный»
NOTABLE_FAIL = 0.3
ABSENT_FAIL = 0.3           # отрицание: ≥ 30% топ-10 содержат исключённое → провал запроса
SHARE_FAIL = 0.5            # позитивные проверки: < 50% топ-10 удовлетворяют → провал
FLIP_FAIL = 0.5             # «без X» и «с X» дают ≥ 50% общих мест → отрицание не услышано
CHAIN_MIN_TITLES = 3        # название у ≥ 3 мест корпуса → сеть
LOW_BILL_MAX = 1000         # «недорого»: средний счёт до … ₽ (или «цены: низкие»)
HIGH_BILL_MIN = 2500        # «дорого»: средний счёт от … ₽ (или «выше среднего»/«высокие»)
TOP_EXAMPLES = 3            # мест в примерах выдачи

DAYS = ["пн", "вт", "ср", "чт", "пт", "сб", "вс"]
_TIME_RX = re.compile(r"(\d{1,2}):(\d{2})\s*[–-]\s*(\d{1,2}):(\d{2})")
_BILL_RX = re.compile(r"средний сч[её]т:\s*(\d[\d\s]*)\s*[–-]\s*(\d[\d\s]*)", re.I)
_LEVEL_RX = re.compile(r"цены:\s*(низкие|средние|выше среднего|высокие)", re.I)


def read_jsonl(path):
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def norm(s):
    return " ".join(str(s).lower().replace("ё", "е").split())


def haversine_km(a, b):
    la1, lo1 = map(math.radians, a)
    la2, lo2 = map(math.radians, b)
    x = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(x))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


# ════════════════════════════════════════════════════════════════
# Данные места: часы, цена, текст
# ════════════════════════════════════════════════════════════════
def _days(spec):
    spec = spec.strip().rstrip(",").strip()
    if spec.startswith("ежедневно"):
        return list(DAYS)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = (x.strip() for x in part.split("-", 1))
            if a in DAYS and b in DAYS:
                i, j = DAYS.index(a), DAYS.index(b)
                out += DAYS[i:j + 1] if i <= j else DAYS[i:] + DAYS[:j + 1]
        elif part in DAYS:
            out.append(part)
    return out


def parse_hours(s):
    """«пн-пт 08:00–20:00; сб,вс 10:00–18:00» → {день: [(откр_мин, закр_мин)] | "24h"}.
    Закрытие после полуночи → +1440 («12:00–03:00» = 720..1620). Перерывы игнорируем.
    None — часов нет («Нет информации», пусто)."""
    if not isinstance(s, str) or not s.strip() or "нет информации" in s.lower():
        return None
    out = {}
    for seg in s.split(";"):
        seg = seg.strip()
        if not seg:
            continue
        seg = re.sub(r",\s*перерыв.*$", "", seg)
        if "круглосуточно" in seg:
            for d in _days(seg.replace("круглосуточно", "")):
                out[d] = "24h"
            continue
        m = _TIME_RX.search(seg)
        if not m:
            continue
        o = int(m.group(1)) * 60 + int(m.group(2))
        c = int(m.group(3)) * 60 + int(m.group(4))
        if c <= o:
            c += 1440
        for d in _days(seg[:m.start()]):
            if out.get(d) != "24h":
                out.setdefault(d, []).append((o, c))
    return out or None


def _tmin(t):
    h, m = t.split(":")
    return int(h) * 60 + int(m)


def hours_ok(hours, check):
    """Удовлетворяют ли часы условию запроса. None — часов нет (не нарушение: «молчит ≠ опровергнуто»)."""
    if hours is None:
        return None
    typ = check["type"]
    if typ == "24h":
        return any(v == "24h" for v in hours.values())
    if typ == "open_on":
        return check["day"] in hours
    t = _tmin(check["t"])
    for v in hours.values():
        if v == "24h":
            return True
        for o, c in v:
            if typ == "close_after":
                # «до утра», «после полуночи»: время до полудня — это время СЛЕДУЮЩИХ суток
                if c >= (1440 + t if t < 720 else t):
                    return True
            elif typ == "open_before" and o <= t:
                return True
    return False


def parse_price(text):
    """→ (уровень | None, (мин, макс) счёта | None) из «Особенностей» места."""
    lvl = _LEVEL_RX.search(text or "")
    bill = _BILL_RX.search(text or "")
    b = None
    if bill:
        try:
            b = (int(bill.group(1).replace(" ", "")), int(bill.group(2).replace(" ", "")))
        except ValueError:
            b = None
    return (lvl.group(1).lower() if lvl else None), b


def price_ok(text, check):
    level, bill = parse_price(text)
    if level is None and bill is None:
        return None
    if check.get("level") == "low":
        return level == "низкие" or (bill is not None and bill[1] <= LOW_BILL_MAX)
    if check.get("level") == "high":
        return level in ("выше среднего", "высокие") or (bill is not None and bill[0] >= HIGH_BILL_MIN)
    if "max_bill" in check:
        if bill is not None:
            return bill[0] <= check["max_bill"]
        return level == "низкие"
    return None


def body_text(text_block):
    """Текст места без секций Метро/Адрес (иначе «Чистые пруды» в метро = «упоминание»)."""
    return re.split(r"\nМетро:|\nАдрес:", str(text_block or ""))[0].lower().replace("ё", "е")


class Places:
    """Справочные данные мест для проверок без судьи (метаданные, координаты, часы)."""

    def __init__(self, meta, geo, hours):
        self.meta, self.geo, self.hours = meta, geo, hours
        titles = Counter(norm(m.get("title", "")) for m in meta.values())
        self.chain = {pid for pid, m in meta.items() if titles[norm(m.get("title", ""))] >= CHAIN_MIN_TITLES}

    @classmethod
    def from_files(cls, meta_csv, geo_csv, hours_csv):
        import pandas as pd
        df = pd.read_csv(meta_csv, usecols=["place_id", "title", "categories", "totalScore",
                                            "reviewsCount", "text_block"])
        meta = {}
        for r in df.itertuples(index=False):
            meta[int(r.place_id)] = {"title": str(r.title or ""), "categories": str(r.categories or ""),
                                     "rating": None if r.totalScore != r.totalScore else float(r.totalScore),
                                     "reviews": None if r.reviewsCount != r.reviewsCount else int(r.reviewsCount),
                                     "body": body_text(r.text_block)}
        g = pd.read_csv(geo_csv, usecols=["place_id", "lat", "lng"])
        geo = {int(p): (float(a), float(b)) for p, a, b in g.itertuples(index=False)}
        h = pd.read_csv(hours_csv, usecols=["place_id", "hours"])
        hours = {int(p): parse_hours(s) for p, s in h.itertuples(index=False)}
        return cls(meta, geo, hours)

    def m(self, pid):
        return self.meta.get(int(pid), {"title": "", "categories": "", "rating": None, "reviews": None, "body": ""})

    def dist(self, pid, points):
        ll = self.geo.get(int(pid))
        return None if ll is None or not points else min(haversine_km(ll, p) for p in points)


# ════════════════════════════════════════════════════════════════
# Оценки судьи
# ════════════════════════════════════════════════════════════════
class Grades:
    """(текст запроса, pid) → оценка. gold-кэш (q=qid) важнее стресс-кэша (q=текст): им построены
    таблицы проекта; стресс-кэш дополняет места вне gold-пула и даёт замер дрейфа."""

    def __init__(self, gold_cache, gold_queries, stress_cache):
        qid2text = {r["qid"]: r["query"] for r in read_jsonl(gold_queries)}
        self.gold, self.stress = {}, {}
        for r in read_jsonl(gold_cache):
            self.gold[(norm(qid2text.get(r["q"], r["q"])), int(r["pid"]))] = int(r["g"])
        for r in read_jsonl(stress_cache):
            q = qid2text.get(r["q"], r["q"])          # и q=текст (bytext), и q=qid после ремапа
            self.stress[(norm(q), int(r["pid"]))] = int(r["g"])

    def get(self, text, pid):
        k = (norm(text), int(pid))
        return self.gold.get(k, self.stress.get(k))

    def relevant_known(self, text):
        t = norm(text)
        return {pid for (q, pid), g in list(self.gold.items()) + list(self.stress.items())
                if q == t and g >= REL_THR}

    def drift(self):
        """Повторно оценённые gold-пары: совпадение оценки и бинарного вердикта (g ≥ REL_THR)."""
        both = [(g, self.stress[k]) for k, g in self.gold.items() if k in self.stress]
        if not both:
            return None
        exact = sum(a == b for a, b in both) / len(both)
        binary = sum((a >= REL_THR) == (b >= REL_THR) for a, b in both) / len(both)
        return {"pairs": len(both), "exact": round(exact, 3), "binary": round(binary, 3)}


# ════════════════════════════════════════════════════════════════
# По запросу
# ════════════════════════════════════════════════════════════════
def judge_metrics(top, text, grades):
    gs = [grades.get(text, p) for p in top[:DEPTH]]
    rel = [g is not None and g >= REL_THR for g in gs]
    judged = sum(g is not None for g in gs)
    return {"prec10": sum(rel) / DEPTH, "s1": float(bool(rel[:1] and rel[0])), "s3": float(any(rel[:3])),
            "mean_g": mean(gs), "judged": judged, "depth": len(gs), "grades": gs}


def run_top(rec):
    return [int(it["pid"]) for it in (rec or {}).get("reranked", [])]


def geo_metrics(top, where, places, rel_flags):
    d = [places.dist(p, where["points"]) for p in top[:DEPTH]]
    near = [x is not None and x <= where["near_km"] for x in d]
    joint = [a and b for a, b in zip(near, rel_flags)]
    known = [x for x in d if x is not None]
    return {"near10": sum(near) / DEPTH, "joint10": sum(joint) / DEPTH,
            "joint_s1": float(bool(joint[:1] and joint[0])),
            "median_km": round(sorted(known)[len(known) // 2], 2) if known else None, "dists": d}


def postfilter_top(off_rec, where, places):
    out = []
    for p in run_top(off_rec):
        x = places.dist(p, where["points"])
        if x is not None and x <= where["near_km"]:
            out.append(p)
            if len(out) >= DEPTH:
                break
    return out


def checks_for(q, top, places, runs):
    """Проверки без судьи для одного запроса → {имя: {value, fail}}."""
    ch = q.get("checks") or {}
    out = {}
    tops = [places.m(p) for p in top[:DEPTH]]
    if ch.get("absent"):
        rx = re.compile(ch["absent"], re.I)
        v = sum(bool(rx.search(m["body"])) for m in tops) / max(1, len(tops))
        out["absent"] = {"value": round(v, 3), "fail": v >= ABSENT_FAIL}
    if ch.get("chain"):
        v = sum(int(p) in places.chain for p in top[:DEPTH]) / max(1, len(tops))
        out["chain"] = {"value": round(v, 3), "fail": v >= ABSENT_FAIL}
    if ch.get("title_absent"):
        rx = re.compile(ch["title_absent"], re.I)
        v = any(rx.search(m["title"]) for m in tops[:3])
        out["title_absent"] = {"value": float(v), "fail": bool(v)}
    if ch.get("hours"):
        oks = [hours_ok(places.hours.get(int(p)), ch["hours"]) for p in top[:DEPTH]]
        known = [x for x in oks if x is not None]
        v = sum(known) / len(known) if known else None
        out["hours"] = {"value": None if v is None else round(v, 3), "known": len(known),
                        "fail": v is not None and v < SHARE_FAIL}
    if ch.get("price"):
        oks = [price_ok(m["body"], ch["price"]) for m in tops]
        known = [x for x in oks if x is not None]
        v = sum(known) / len(known) if known else None
        out["price"] = {"value": None if v is None else round(v, 3), "known": len(known),
                        "fail": v is not None and v < SHARE_FAIL}
    if ch.get("title"):
        rx = re.compile(ch["title"], re.I)
        hit1 = bool(tops and rx.search(tops[0]["title"]))
        hit3 = any(rx.search(m["title"]) for m in tops[:3])
        out["title"] = {"value": float(hit1), "top3": float(hit3), "fail": not hit1}
    if ch.get("mention"):
        rx = re.compile(ch["mention"], re.I)
        v = sum(bool(rx.search(m["body"]) or rx.search(m["categories"].lower()) or rx.search(m["title"].lower()))
                for m in tops) / max(1, len(tops))
        out["mention"] = {"value": round(v, 3), "fail": v < SHARE_FAIL}
    if ch.get("rating"):
        r = ch["rating"]
        v = sum((m["rating"] or 0) >= r["min"] and (m["reviews"] or 0) >= r["min_reviews"]
                for m in tops) / max(1, len(tops))
        out["rating"] = {"value": round(v, 3), "fail": v < SHARE_FAIL}
    if ch.get("category"):
        rx = re.compile(ch["category"], re.I)
        v = sum(bool(rx.search(m["categories"].lower())) for m in tops) / max(1, len(tops))
        out["category"] = {"value": round(v, 3), "fail": v < SHARE_FAIL}
    if ch.get("flip_of"):
        other = run_top(runs.get(("off", ch["flip_of"])))
        if other:
            v = len(set(top[:DEPTH]) & set(other[:DEPTH])) / DEPTH
            out["flip"] = {"value": round(v, 3), "fail": v >= FLIP_FAIL}
    if ch.get("overlap_with"):
        out["overlap_base"] = {"value": None, "fail": False}     # заполняется в per_query (нужен base)
    return out


def per_query(queries, runs, grades, places):
    by_qid = {q["qid"]: q for q in queries}
    base_top = {}
    for q in queries:
        if q["cluster"] == "control":
            base_top[q.get("base_qid") or q["qid"]] = run_top(runs.get(("off", q["qid"])))
    rows = []
    for q in queries:
        off = runs.get(("off", q["qid"]))
        if off is None or "error" in off:
            rows.append({"qid": q["qid"], "cluster": q["cluster"], "query": q["query"],
                         "error": (off or {}).get("error", "нет прогона")})
            continue
        text = q.get("judge_query") or q["query"]
        top = run_top(off)
        row = {"qid": q["qid"], "cluster": q["cluster"], "query": q["query"], "judge_query": text,
               "base_qid": q.get("base_qid"), "off": judge_metrics(top, text, grades),
               "top_off": top[:DEPTH], "checks": checks_for(q, top, places, runs),
               "n_relevant_known": len(grades.relevant_known(text))}
        if q.get("base_qid") and q["cluster"] != "control":
            bt = base_top.get(q["base_qid"]) or []
            if bt:
                row["checks"]["overlap_base"] = {"value": round(len(set(top[:DEPTH]) & set(bt[:DEPTH])) / DEPTH, 3),
                                                 "fail": False}
        on = runs.get(("on", q["qid"]))
        parsed = (on or {}).get("parsed")
        if on is not None:
            row["parsed_where"] = parsed.get("where") if parsed else None
        where = (q.get("checks") or {}).get("where")
        if where:
            for var, t in (("off", top), ("post", postfilter_top(off, where, places)),
                           ("on", top if (on is None or on.get("same_as_off")) else run_top(on))):
                jm = judge_metrics(t, text, grades)
                rel = [g is not None and g >= REL_THR for g in jm["grades"]]
                rel += [False] * (DEPTH - len(rel))
                row.setdefault("geo", {})[var] = dict(geo_metrics(t, where, places, rel),
                                                      prec10=jm["prec10"], s1=jm["s1"], judged=jm["judged"],
                                                      top=t[:DEPTH])
            row["geo"]["on_same_as_off"] = bool(on is None or on.get("same_as_off"))
        exp = (q.get("checks") or {}).get("geo_expected")
        if exp is not None and on is not None:
            got = row.get("parsed_where")
            ok = (got is None) if exp == "none" else (got is not None and norm(got) == norm(exp))
            row["checks"]["geo_parse"] = {"value": got, "expected": exp, "fail": not ok}
        rows.append(row)
    return rows


# ════════════════════════════════════════════════════════════════
# Агрегация
# ════════════════════════════════════════════════════════════════
def bootstrap_mean_ci(xs, n=BOOT, seed=SEED, alpha=0.05):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, None
    rnd = random.Random(seed)
    ms = sorted(sum(rnd.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return sum(xs) / len(xs), ms[int(alpha / 2 * n)], ms[int((1 - alpha / 2) * n) - 1]


def bootstrap_diff_ci(a, b, n=BOOT, seed=SEED, alpha=0.05):
    """Непарная разность средних mean(a) − mean(b): bootstrap по обеим группам."""
    a, b = [x for x in a if x is not None], [x for x in b if x is not None]
    if not a or not b:
        return None, None, None
    rnd = random.Random(seed)
    ds = sorted(sum(rnd.choice(a) for _ in a) / len(a) - sum(rnd.choice(b) for _ in b) / len(b)
                for _ in range(n))
    return sum(a) / len(a) - sum(b) / len(b), ds[int(alpha / 2 * n)], ds[int((1 - alpha / 2) * n) - 1]


def r3(x):
    return None if x is None else round(x, 3)


def cluster_table(rows):
    ok = [r for r in rows if "error" not in r]
    by = defaultdict(list)
    for r in ok:
        by[r["cluster"]].append(r)
    control = by.get("control", [])
    ctrl_prec = [r["off"]["prec10"] for r in control]
    ctrl_by_qid = {r["base_qid"] or r["qid"]: r for r in control}
    out = {}
    for cl, rs in by.items():
        prec = [r["off"]["prec10"] for r in rs]
        s = {"n": len(rs), "prec10": r3(mean(prec)), "s1": r3(mean([r["off"]["s1"] for r in rs])),
             "s3": r3(mean([r["off"]["s3"] for r in rs])), "mean_g": r3(mean([r["off"]["mean_g"] for r in rs])),
             "coverage": r3(sum(r["off"]["judged"] for r in rs) / max(1, sum(r["off"]["depth"] for r in rs))),
             "no_relevant": sum(r["n_relevant_known"] == 0 for r in rs)}
        if cl != "control":
            paired = [(r["off"]["prec10"], ctrl_by_qid[r["base_qid"]]["off"]["prec10"])
                      for r in rs if r.get("base_qid") in ctrl_by_qid]
            if paired and len(paired) == len(rs):
                d, lo, hi = bootstrap_mean_ci([a - b for a, b in paired])
                s["delta"] = {"kind": "парная с gold-оригиналом", "mean": r3(d), "lo": r3(lo), "hi": r3(hi)}
            else:
                d, lo, hi = bootstrap_diff_ci(prec, ctrl_prec)
                s["delta"] = {"kind": "с контролем", "mean": r3(d), "lo": r3(lo), "hi": r3(hi)}
        checks = defaultdict(list)
        for r in rs:
            for name, c in r.get("checks", {}).items():
                checks[name].append(c)
        s["checks"] = {}
        for name, cs in checks.items():
            vals = [c.get("value") for c in cs if isinstance(c.get("value"), (int, float))]
            s["checks"][name] = {"n": len(cs), "mean": r3(mean(vals)),
                                 "fail_rate": r3(sum(bool(c.get("fail")) for c in cs) / len(cs))}
        geo = [r["geo"] for r in rs if r.get("geo")]
        if geo:
            s["geo"] = {}
            for var in ("off", "post", "on"):
                g = [x[var] for x in geo]
                s["geo"][var] = {k: r3(mean([x[k] for x in g])) for k in ("near10", "joint10", "joint_s1", "prec10")}
                s["geo"][var]["median_km"] = r3(mean([x["median_km"] for x in g]))
            d, lo, hi = bootstrap_mean_ci([x["on"]["joint10"] - x["off"]["joint10"] for x in geo])
            s["geo"]["delta_joint_on_off"] = {"mean": r3(d), "lo": r3(lo), "hi": r3(hi)}
            s["geo"]["off_near_fail_rate"] = r3(sum(x["off"]["near10"] < SHARE_FAIL for x in geo) / len(geo))
        s["tier"], s["main_check"] = tier(cl, s)
        out[cl] = s
    return out


# какая проверка без судьи — главная для кластера (в рейтинге тяжести)
CHECK_ONLY = {"brand", "geo_traps"}   # уровень — только по своей проверке, не по prec@10
MAIN_CHECK = {"negation": "absent", "hours": "hours", "price": "price", "brand": "title",
              "dish": "mention", "activity": "mention", "amenity_audience": "mention",
              "superlative": "rating", "out_of_corpus": "category", "geo_traps": "geo_parse"}


def tier(cluster, s):
    """Уровень тяжести. Непарная разность с контролем смешивает поломку с трудностью запроса
    (контроль — gold, на нём выбирали арку), поэтому порог для неё выше; провал проверки без
    судьи «тяжёлый», только если он виден и в релевантности. Бренды и ловушки разбора судятся
    своей проверкой (название на 1-м месте / разбор места): их prec@10 занижает дедуп сетей."""
    if cluster == "control":
        return "контроль", None
    if cluster == "out_of_corpus":
        return "нет в корпусе", "category"
    d = (s.get("delta") or {})
    drop = d.get("mean")
    sure = d.get("hi") is not None and d["hi"] < 0
    paired = d.get("kind", "").startswith("парная")
    main = MAIN_CHECK.get(cluster)
    fail = None
    if cluster == "geo":
        fail, main = (s.get("geo") or {}).get("off_near_fail_rate"), "near10"
    elif main and main in s.get("checks", {}):
        fail = s["checks"][main]["fail_rate"]
    if cluster in CHECK_ONLY and fail is not None:
        return ("тяжёлый" if fail >= SEVERE_FAIL else "заметный" if fail >= NOTABLE_FAIL else "в норме"), main
    big_drop = drop is not None and sure and drop <= -(SEVERE_DROP if paired else SEVERE_DROP_UNPAIRED)
    seen_by_judge = drop is not None and drop <= -NOTABLE_DROP
    if big_drop or (fail is not None and fail >= SEVERE_FAIL and seen_by_judge):
        return "тяжёлый", main
    if (drop is not None and drop <= -NOTABLE_DROP) or (fail is not None and fail >= NOTABLE_FAIL):
        return "заметный", main
    return "в норме", main


def ranking(clusters):
    order = {"тяжёлый": 0, "заметный": 1, "в норме": 2, "нет в корпусе": 3, "контроль": 4}

    def key(item):
        cl, s = item
        drop = (s.get("delta") or {}).get("mean")
        fail = None
        if cl == "geo":
            fail = (s.get("geo") or {}).get("off_near_fail_rate")
        elif s.get("main_check") in s.get("checks", {}):
            fail = s["checks"][s["main_check"]]["fail_rate"]
        return (order[s["tier"]], -(fail or 0) - max(0.0, -(drop or 0)))
    return [cl for cl, _ in sorted(clusters.items(), key=key)]


# ════════════════════════════════════════════════════════════════
# Markdown
# ════════════════════════════════════════════════════════════════
def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def fmt_ci(d):
    if not d or d.get("mean") is None:
        return "—"
    return f"{d['mean']:+.2f} [{d['lo']:+.2f}; {d['hi']:+.2f}]"


def render_md(rows, clusters, rank, drift, places, grades, meta_info):
    L = [f"# Стресс-набор: цифры по кластерам ({meta_info['generated']})", "",
         f"Судья: {meta_info['judge']}. Запросов: {len(rows)}, кластеров: {len(clusters)}. "
         f"Метрики @10, релевантно = оценка ≥ {REL_THR}. Рассказ и выводы — `research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.md`.", ""]
    if drift:
        L += [f"Дрейф судьи (повторно оценённые gold-пары, {drift['pairs']}): совпадение оценки "
              f"{drift['exact']:.0%}, бинарного вердикта {drift['binary']:.0%}.", ""]
    L += ["## 1. Кластеры по тяжести", "",
          "| # | кластер | n | prec@10 | s@1 | Δ prec@10 [95% ДИ] | проверка без судьи | провалов | уровень |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, cl in enumerate(rank, 1):
        s = clusters[cl]
        mc = s.get("main_check")
        if cl == "geo":
            chk, fr = "рядом@10 (без разбора)", (s.get("geo") or {}).get("off_near_fail_rate")
        elif mc and mc in s.get("checks", {}):
            chk, fr = mc, s["checks"][mc]["fail_rate"]
        else:
            chk, fr = "—", None
        dl = fmt_ci(s.get("delta")) + (" (парн.)" if (s.get("delta") or {}).get("kind", "").startswith("парная") else "")
        L.append(f"| {i} | {cl} | {s['n']} | {fmt(s['prec10'])} | {fmt(s['s1'])} | {dl if cl != 'control' else '—'} "
                 f"| {chk} | {fmt(fr)} | {s['tier']} |")
    g = clusters.get("geo", {}).get("geo")
    if g:
        L += ["", "## 2. Гео: как было, фильтр радиуса без разбора, разбор «что + где»", "",
              "| вариант | рядом@10 | подходит И рядом @10 | то же на 1-м месте | prec@10 по «что» | медиана, км |",
              "|---|---|---|---|---|---|"]
        names = {"off": "как было (запрос целиком)", "post": "без разбора + фильтр радиуса",
                 "on": "разбор «что + где»"}
        for var in ("off", "post", "on"):
            v = g[var]
            L.append(f"| {names[var]} | {fmt(v['near10'])} | {fmt(v['joint10'])} | {fmt(v['joint_s1'])} "
                     f"| {fmt(v['prec10'])} | {fmt(v['median_km'])} |")
        L.append(f"\nРазбор против «как было», «подходит И рядом»: {fmt_ci(g['delta_joint_on_off'])}.")
        gp = clusters["geo"]["checks"].get("geo_parse")
        if gp:
            L.append(f"Разбор места в гео-запросах: ошибок {fmt(gp['fail_rate'])} (ожидаемое место не найдено/не то).")
        tr = clusters.get("geo_traps", {}).get("checks", {}).get("geo_parse")
        if tr:
            L.append(f"Ловушки (места в запросе нет): ложных срабатываний {fmt(tr['fail_rate'])}.")
    L += ["", "## 3. Проверки без судьи по кластерам", "",
          "| кластер | проверка | среднее | провалов |", "|---|---|---|---|"]
    for cl in rank:
        for name, c in sorted(clusters[cl].get("checks", {}).items()):
            L.append(f"| {cl} | {name} | {fmt(c['mean'])} | {fmt(c['fail_rate'])} |")
    L += ["", "## 4. Худшие запросы кластеров (топ-3 выдачи, оценка судьи)", ""]
    by = defaultdict(list)
    for r in rows:
        if "error" not in r:
            by[r["cluster"]].append(r)
    for cl in rank:
        if cl == "control":
            continue
        worst = sorted(by[cl], key=lambda r: (r["off"]["prec10"], r["off"]["s1"]))[:2]
        for r in worst:
            items = []
            for p, gr in zip(r["top_off"][:TOP_EXAMPLES], r["off"]["grades"][:TOP_EXAMPLES]):
                m = places.m(p)
                items.append(f"{m['title'] or p} ({'—' if gr is None else gr})")
            L.append(f"- **{cl}** «{r['query']}» — prec@10 {fmt(r['off']['prec10'])}: " + "; ".join(items))
    L += ["", "## 5. Ваши примеры: топ-5 как было → с разбором", ""]
    for q in ("шаурма у чистых прудов", "шаурма у покровки"):
        r = next((x for x in rows if x.get("query") == q and "error" not in x), None)
        if not r or not r.get("geo"):
            continue
        L.append(f"**«{q}»**")
        for var, label in (("off", "как было"), ("on", "с разбором")):
            v = r["geo"][var]
            items = []
            for p, d in zip(v["top"][:5], v["dists"][:5]):
                gr = grades.get(r["judge_query"], p)
                items.append(f"{places.m(p)['title'] or p} ({fmt(d, 1)} км, оценка {'—' if gr is None else gr})")
            L.append(f"- {label}: " + "; ".join(items))
        L.append("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default=str(REPO_ROOT / "data/gold/stress/stress_queries.jsonl"))
    ap.add_argument("--runs", nargs="+", default=[str(REPO_ROOT / "artifacts/evaluation/runs/EXP-026/run_off.jsonl"),
                                                 str(REPO_ROOT / "artifacts/evaluation/runs/EXP-026/run_on.jsonl")])
    ap.add_argument("--gold-cache", default=str(REPO_ROOT / "artifacts/evaluation/judge/gold/labels/llama-3.3-70b-awq_cot.jsonl"))
    ap.add_argument("--gold-queries", default=str(REPO_ROOT / "data/gold/gold_set/gold_queries.jsonl"))
    ap.add_argument("--stress-cache", default=str(REPO_ROOT / "artifacts/evaluation/judge/stress/labels/llama-3.3-70b-awq_cot.bytext.jsonl"))
    ap.add_argument("--meta", default=str(REPO_ROOT / "artifacts/indexes/jina-clip-v2/places_metadata.csv"))
    ap.add_argument("--geo", default=str(REPO_ROOT / "data/reference/geo_map.csv"))
    ap.add_argument("--hours", default=str(REPO_ROOT / "data/reference/aspects_hours_map.csv"))
    ap.add_argument("--judge-name", default="Llama-3.3-70B-AWQ, CoT, gold_criteria.md")
    ap.add_argument("--reranker", default=None, help="арка, которой сделаны прогоны (в отчёт)")
    ap.add_argument("--where", default=None, help="где считали (A100, Colab…) — в отчёт")
    ap.add_argument("--pool", type=int, default=None, help="глубина пула прогона — в отчёт")
    ap.add_argument("--out-json", required=True, help="выход: папка прогона/эксперимента (архив EXP-026 не перезаписываем)")
    ap.add_argument("--out-md", required=True)
    args = ap.parse_args()

    queries = read_jsonl(args.queries)
    runs = {}
    for path in args.runs:
        for r in read_jsonl(path):
            runs[(r["variant"], r["qid"])] = r
    if not any(v == "off" for v, _ in runs):
        sys.exit("[stress_report] нет прогона off")
    grades = Grades(args.gold_cache, args.gold_queries, args.stress_cache)
    places = Places.from_files(args.meta, args.geo, args.hours)
    rows = per_query(queries, runs, grades, places)
    clusters = cluster_table(rows)
    rank = ranking(clusters)
    drift = grades.drift()
    info = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "judge": args.judge_name,
            "gold_cache": args.gold_cache, "stress_cache": args.stress_cache,
            # параметры прогона — чтобы страница отчёта брала их из данных, а не из констант кода
            "run": {"date": datetime.now().strftime("%Y-%m-%d"), "where": args.where, "reranker": args.reranker,
                    "pool": args.pool},
            "params": {"rel_thr": REL_THR, "depth": DEPTH, "severe_drop": SEVERE_DROP,
                       "severe_drop_unpaired": SEVERE_DROP_UNPAIRED,
                       "severe_fail": SEVERE_FAIL, "boot": BOOT, "seed": SEED}}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps({"info": info, "drift": drift, "ranking": rank,
                                               "clusters": clusters, "per_query": rows},
                                              ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.out_md).write_text(render_md(rows, clusters, rank, drift, places, grades, info), encoding="utf-8")
    cov = mean([c["coverage"] for c in clusters.values()])
    print(f"[stress_report] кластеров {len(clusters)}, покрытие оценками {fmt(cov)} → {args.out_md}, {args.out_json}")
    print("[stress_report] по тяжести: " + ", ".join(f"{cl} ({clusters[cl]['tier']})" for cl in rank))


if __name__ == "__main__":
    main()
