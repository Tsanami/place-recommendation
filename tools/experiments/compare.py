# -*- coding: utf-8 -*-
"""Сравнение экспериментов по метрикам относительно бейзлайна (compare).

Ссылка на результат: «EXP-024» (все варианты эксперимента) или «EXP-024:frozen» (один вариант).
Если у обоих вариантов есть оценки по запросам (per_query), добавляется парная статистика:
точный тест Мак-Немара для долевых метрик (success@k, recall@k…: 0/1 по запросу) и бутстрап-ДИ
разности средних. Без per_query — только дельты, с пометкой. Отдельный блок — что различается
в постановке (документ, судья, пул, версия данных): несопоставимые сравнения видны сразу."""
import json
import math
import random
from pathlib import Path

import yaml

from tools.experiments import registry

N_BOOT = 2000
SEED = 42
SETUP_KEYS = ("doc", "judge", "pool", "rel_threshold", "reranker", "pool_size")


def _ref(ref):
    exp, _, var = ref.partition(":")
    return exp, (var or None)


def _load(root, exp_id):
    rows = registry.load(root)
    row = registry.get(rows, exp_id)
    d = registry.exp_dir(root, row)
    m = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8")) if (d / "config.yaml").exists() else {}
    man = json.loads((d / "manifest.json").read_text(encoding="utf-8")) if (d / "manifest.json").exists() else {}
    return d, m, cfg or {}, man


def variants(root, ref):
    """→ [(подпись, {метрика: значение}, per_query|None, setup)]"""
    exp, var = _ref(ref)
    d, m, cfg, man = _load(root, exp)
    setup = {k: v for k, v in ((cfg.get("params") or {}).items()) if k in SETUP_KEYS}
    setup["dataset_version"] = man.get("dataset_version")
    out = []
    if m.get("variants"):
        names = [var] if var else list(m["variants"])
        for n in names:
            if n not in m["variants"]:
                raise KeyError(f"{exp}: нет варианта {n} (есть: {', '.join(m['variants'])})")
            out.append((f"{exp}:{n}", m["variants"][n], _per_query(d, m, n), setup))
    else:
        out.append((exp, m.get("metrics") or {}, _per_query(d, m, None), setup))
    return out


def _per_query(d, m, var):
    pq = m.get("per_query")
    if isinstance(pq, dict):
        pq = pq.get(var) if var else None
    if not pq or not (d / pq).exists():
        return None
    data = json.loads((d / pq).read_text(encoding="utf-8"))
    return data.get("per_query", data)


def mcnemar_exact(a, b):
    """Точный двусторонний тест Мак-Немара по несовпадающим парам (0/1 по запросу)."""
    n10 = sum(1 for x, y in zip(a, b) if x and not y)
    n01 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p), n10, n01


def bootstrap_ci(diffs, n=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired(base_pq, other_pq, metric):
    qs = [q for q in base_pq if q in other_pq and metric in base_pq[q] and metric in other_pq[q]
          and base_pq[q][metric] is not None and other_pq[q][metric] is not None]
    if not qs:
        return None
    a, b = [base_pq[q][metric] for q in qs], [other_pq[q][metric] for q in qs]
    res = {"n": len(qs)}
    if all(v in (0, 1, 0.0, 1.0, True, False) for v in a + b):
        p, n10, n01 = mcnemar_exact([bool(x) for x in a], [bool(x) for x in b])
        res.update(test="Мак-Немар (точный)", p=p, detail=f"лучше у бейзлайна {n10}, лучше у сравниваемого {n01}")
    else:
        lo, hi = bootstrap_ci([y - x for x, y in zip(a, b)])
        res.update(test="бутстрап 95% ДИ разности", ci=(lo, hi))
    return res


def compare(root, refs, baseline, metrics=None, fmt="md"):
    base = variants(root, baseline)
    if len(base) != 1:
        raise ValueError("бейзлайн — один вариант: EXP-XXX:вариант")
    blabel, bvals, bpq, bsetup = base[0]
    rows = [base[0]] + [v for r in refs for v in variants(root, r) if v[0] != blabel]
    names = metrics or sorted({k for _, vals, _, _ in rows for k, v in vals.items() if isinstance(v, (int, float))})
    lines, notes = [], []
    if fmt == "csv":
        lines.append(",".join(["вариант"] + [f"{m},Δ{m}" for m in names]))
    else:
        lines.append("| вариант | " + " | ".join(names) + " |")
        lines.append("|---|" + "---|" * len(names))
    for label, vals, pq, setup in rows:
        cells = []
        for m in names:
            v, b = vals.get(m), bvals.get(m)
            if not isinstance(v, (int, float)):
                cells.append(("—", ""))
                continue
            delta = "" if label == blabel or not isinstance(b, (int, float)) else f"{v - b:+.4f}"
            cells.append((f"{v:.4f}", delta))
            if label != blabel and pq and bpq:
                st = paired(bpq, pq, m)
                if st:
                    stat = f"p={st['p']:.3g} ({st['detail']})" if "p" in st else \
                        f"ДИ [{st['ci'][0]:+.4f}; {st['ci'][1]:+.4f}]"
                    notes.append(f"- {label} vs {blabel}, {m}: {st['test']}, n={st['n']}: {stat}")
        if fmt == "csv":
            lines.append(",".join([label] + [x for c in cells for x in c]))
        else:
            lines.append(f"| {label}{' (бейзлайн)' if label == blabel else ''} | " +
                         " | ".join(f"{v}{f' ({d})' if d else ''}" for v, d in cells) + " |")
        diff = {k: (bsetup.get(k), setup.get(k)) for k in set(bsetup) | set(setup) if bsetup.get(k) != setup.get(k)}
        if label != blabel and diff:
            notes.append(f"- ⚠ {label} отличается от бейзлайна постановкой: " +
                         "; ".join(f"{k}: {a} → {b}" for k, (a, b) in sorted(diff.items())))
        if label != blabel and not (pq and bpq):
            notes.append(f"- {label}: нет оценок по запросам — только дельты, без проверки значимости")
    if fmt == "md" and notes:
        lines += ["", *notes]
    return "\n".join(lines)
