# -*- coding: utf-8 -*-
"""
Отчёт стресс-набора для dev-страницы демки «Трудные сценарии».

research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.json (pipelines/evaluation/stress/stress_report.py) → apps/web/stress_report.json:
по каждому сценарию — уровень, метрики судьи @10, разность prec@10 с контролем, своя проверка
без судьи и два примера запроса. Страница — apps/web/report.html (кнопка в левом верхнем
углу главного экрана, видна в Dev Mode).

Без моделей, секунды. После нового стресс-прогона:
    python pipelines/evaluation/stress/stress_report.py && python pipelines/evaluation/stress/export_stress_report.py
"""
import argparse
import json
from pathlib import Path

from place_search.core.paths import REPO_ROOT as ROOT
SRC = ROOT / "research" / "experiments" / "evaluation" / "EXP-026-stress-set" / "results" / "problem_clusters.json"
OUT = ROOT / "apps" / "web" / "stress_report.json"
N_EXAMPLES = 2

# Параметры прогона берутся из problem_clusters.json (info.run — пишет stress_report.py). Запасной вариант —
# только для архива EXP-026: он собран до info.run, параметры — из шапки его problem_clusters.md.
RUN_EXP026 = {"date": "2026-10-13", "where": "A100", "reranker": "v3-glm", "pool": 100}

# id сценария → (название, что видит пользователь). Формулировки — research/experiments/evaluation/EXP-026-stress-set/results/problem_clusters.md.
# Сценарий без названия — ошибка выгрузки: на странице не должно появиться голое «amenity_audience».
SCENARIOS = {
    "negation": ("Отрицание", "наверху ровно то, что исключили: «бар без кальяна» → кальянные"),
    "geo": ("Место в запросе", "места у локации без нужного или нужное за 10–40 км"),
    "hours": ("Время работы", "закрыто в нужное время, а судья этого не видит"),
    "superlative": ("«Лучший», «с высоким рейтингом»", "слово «лучший» на порядок не влияет"),
    "activity": ("Редкое занятие", "после 1–3 верных мест выдача добивается чем попало"),
    "dish": ("Редкое блюдо", "после 1–3 верных мест выдача добивается чем попало"),
    "price": ("Цена", "мало мест с подходящей ценой; цена известна у 27% мест"),
    "multi_constraint": ("Несколько условий сразу", "одно из условий теряется"),
    "amenity_audience": ("Удобства и аудитория", "нужное удобство есть не у всех мест в топе"),
    "occasion": ("Повод", "на расплывчатый повод выдача неровная"),
    "slang_typos": ("Опечатки и сленг", "в среднем держится, провалы на сленге"),
    "translit": ("Транслит и смесь языков", "в среднем держится, провалы на смеси языков"),
    "brand": ("Бренды", "бренд на 1-м месте всегда; prec@10 занижает схлопывание сети"),
    "geo_traps": ("Ловушки разбора места", "похоже на место, но места нет — ни одна не принята за место"),
    "long": ("Длинные запросы", "длинное описание словами держится"),
    "english": ("Английский", "держится: многоязычный поиск находит нужное"),
    "out_of_corpus": ("Нет в базе", "«аптека», «заправка»: случайные места, сигнала «ничего нет» нет"),
    "control": ("Контроль (gold)", "обычные запросы из gold — опорный уровень"),
}

# Своя проверка сценария (без судьи) → (подпись, хуже ли, когда значение выше).
# Смысл каждой — pipelines/evaluation/stress/stress_report.py::checks_for; пороги «рейтинга» — data/gold/stress/stress_queries.jsonl.
CHECKS = {
    "absent": ("есть исключённое", True),
    "chain": ("сетевые места", True),
    "title_absent": ("исключённый бренд в топ-3", True),
    "flip": ("совпадает с выдачей «с X»", True),
    "hours": ("открыто в нужное время", False),
    "price": ("подходящая цена", False),
    "title": ("бренд на 1-м месте", False),
    "mention": ("упоминают нужное", False),
    "rating": ("рейтинг 4.7+ и 100+ отзывов", False),
    "category": ("нужная категория", False),
    # главная только у «Ловушек разбора места»: места в запросе нет — провал, если разбор его «нашёл»
    "geo_parse": ("ложно найдено место", True),
}
GEO_CHECK = "near10"   # у гео главная проверка — расстояние: показываем «подходит и рядом» до/после разбора


def _r(x, nd=3):
    return None if x is None else round(float(x), nd)


def _check_value(q, check):
    """Значение главной проверки сценария для одного запроса (None — проверки у запроса нет)."""
    if check == GEO_CHECK:
        return ((q.get("geo") or {}).get("off") or {}).get("joint10")
    return ((q.get("checks") or {}).get(check) or {}).get("value")


def pick_examples(rows, check, worse_high, mean_prec10, n=N_EXAMPLES):
    """Два примера: самый показательный провал и типичный запрос.

    Провал — худший по своей проверке сценария (судья её не видит: «бар открытый до утра» он
    оценил на 1.0, хотя до 5 утра открыт один бар из десяти); если проверки нет или она у всех
    одинаковая — худший по prec@10. Типичный — ближайший к среднему prec@10 сценария.
    Зеркальные запросы «с X» (проверка flip) — контроль внутри «Отрицания», а не отрицание: не берём.
    Порядок равных — как в наборе (стабильно)."""
    cand = [q for q in rows if "flip" not in (q.get("checks") or {})]
    if not cand:
        return []
    vals = [_check_value(q, check) for q in cand] if check else []
    known = [v for v in vals if v is not None]
    if known and len(set(known)) > 1:
        sign = -1 if worse_high else 1
        idx = min((i for i, v in enumerate(vals) if v is not None), key=lambda i: sign * vals[i])
    else:
        idx = min(range(len(cand)), key=lambda i: cand[i]["off"]["prec10"])
    out = [cand[idx]]
    rest = [q for i, q in enumerate(cand) if i != idx]
    rest.sort(key=lambda q: abs(q["off"]["prec10"] - mean_prec10))
    out += rest[:n - 1]
    return out


def _example(q, check):
    ex = {"query": q["query"], "prec10": _r(q["off"]["prec10"])}
    if check == GEO_CHECK:
        g = q.get("geo") or {}
        ex["joint10_before"] = _r((g.get("off") or {}).get("joint10"))
        ex["joint10_after"] = _r((g.get("on") or {}).get("joint10"))
    elif check and _check_value(q, check) is not None:
        ex["check"] = _r(_check_value(q, check))
    return ex


def _check_summary(cl_id, s):
    """Своя проверка на уровне сценария: подпись, среднее, сколько запросов провалили."""
    check = s.get("main_check")
    if check == GEO_CHECK:
        g = s.get("geo") or {}
        return {"key": check, "label": "подходит и рядом (до ~1 км)",
                "before": _r((g.get("off") or {}).get("joint10")),
                "after": _r((g.get("on") or {}).get("joint10")),
                "note": "с разбором «что + где»"}
    if not check:
        return None
    if check not in CHECKS:
        raise ValueError(f"сценарий {cl_id}: нет подписи для проверки {check!r} — добавь её в CHECKS")
    label, worse_high = CHECKS[check]
    c = (s.get("checks") or {}).get(check) or {}
    n = int(c.get("n") or 0)
    return {"key": check, "label": label, "worse_high": worse_high,
            "value": _r(c.get("mean")), "fails": round((c.get("fail_rate") or 0) * n), "of": n}


def build(src):
    """problem_clusters.json (dict) → данные страницы. Порядок сценариев — по тяжести (ranking)."""
    clusters, per_query = src["clusters"], src["per_query"]
    missing = [c for c in clusters if c not in SCENARIOS]
    if missing:
        raise ValueError(f"нет названия для сценариев {missing} — добавь их в SCENARIOS")
    order = list(src.get("ranking") or clusters)
    order += [c for c in clusters if c not in order]
    rows_by = {}
    for q in per_query:
        rows_by.setdefault(q["cluster"], []).append(q)

    scenarios = []
    for cl in order:
        s = clusters[cl]
        name, what = SCENARIOS[cl]
        check = s.get("main_check")
        worse_high = CHECKS.get(check, (None, None))[1]
        d = s.get("delta")
        scenarios.append({
            "id": cl, "name": name, "what": what, "tier": s["tier"], "n": s["n"],
            "prec10": _r(s["prec10"]), "s1": _r(s["s1"]),
            "delta": None if not d else {"mean": _r(d["mean"]), "lo": _r(d["lo"]), "hi": _r(d["hi"]),
                                         "paired": d.get("kind", "").startswith("парная")},
            "check": _check_summary(cl, s),
            "examples": [_example(q, check) for q in
                         pick_examples(rows_by.get(cl, []), check, worse_high, s["prec10"])],
        })
    info, ctrl = src.get("info") or {}, clusters.get("control") or {}
    params = info.get("params") or {}
    return {
        "generated": info.get("generated"),
        "run": dict(info.get("run") or RUN_EXP026, judge=info.get("judge"), n_queries=len(per_query), n_scenarios=len(clusters),
                    depth=params.get("depth"), rel_thr=params.get("rel_thr"),
                    judge_agreement_binary=(src.get("drift") or {}).get("binary")),
        "control": {"n": ctrl.get("n"), "prec10": _r(ctrl.get("prec10")), "s1": _r(ctrl.get("s1"))},
        "scenarios": scenarios,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(SRC))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    data = build(json.loads(Path(args.src).read_text(encoding="utf-8")))
    Path(args.out).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"✅ {args.out}: {len(data['scenarios'])} сценариев, "
          f"{sum(len(s['examples']) for s in data['scenarios'])} примеров")


if __name__ == "__main__":
    main()
