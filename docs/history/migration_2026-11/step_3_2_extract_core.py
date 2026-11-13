# -*- coding: utf-8 -*-
"""Этап 3.2: общая логика скриптов → импортируемые модули (без загрузчика по путям).

  08_llm_judge.py        → pipelines/evaluation/judge/judge_core.py   (+ 08 остаётся CLI-обёрткой)
  01_build_train_data.py → pipelines/training/triplets/triplets_core.py (+ 01 остаётся CLI-обёрткой)

Верхнеуровневые операторы режутся по границам AST вместе со «своими» комментариями (комментарий
с отступом продолжает строку выше, без отступа — относится к следующему оператору). Тела перенесённых
функций сверяются с оригиналом по ast.dump (единственная намеренная правка — путь к .env в load_env)."""
import ast
import re
import sys
from pathlib import Path

ROOT = Path.cwd()
assert ROOT.name == "place-recommendation"
J08 = ROOT / "pipelines/evaluation/judge/08_llm_judge.py"
T01 = ROOT / "pipelines/training/triplets/01_build_train_data.py"


def segments(src):
    """[(names, start0, end0)] — верхнеуровневые операторы с привязанными комментариями (индексы строк, 0-based, end искл.)."""
    lines = src.splitlines(keepends=True)
    tree = ast.parse(src)
    body = tree.body
    segs, prev_end = [], 0
    for i, node in enumerate(body):
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])]) - 1
        # строки между предыдущим оператором и этим: продолжения комментария с отступом → к предыдущему
        k = prev_end
        while k < first and lines[k].startswith((" ", "\t")) and lines[k].strip().startswith("#"):
            k += 1
        if segs and k > prev_end:
            names, s, _ = segs[-1]
            segs[-1] = (names, s, k)
        start = k
        names = set()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    names.add(t.id)
        segs.append((names, start, node.end_lineno))
        prev_end = node.end_lineno
    return lines, tree, segs


def split(path, move_names):
    src = path.read_text(encoding="utf-8")
    lines, tree, segs = segments(src)
    moved_txt, kept, first_moved_at = [], [], None
    for names, s, e in segs:
        txt = "".join(lines[s:e])
        if names and names <= move_names:
            moved_txt.append(txt)
            if first_moved_at is None:
                first_moved_at = len(kept)
        else:
            kept.append(txt)
    tail = "".join(lines[segs[-1][2]:]) if segs else ""
    found = set().union(*[n for n, _, _ in segs if n and n <= move_names])
    missing = move_names - found
    assert not missing, f"{path.name}: не найдено {missing}"
    return tree, moved_txt, kept, first_moved_at, tail


def defs(tree):
    return {n.name: n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def check_same(orig_tree, new_path, names, normalize=None):
    new = defs(ast.parse(new_path.read_text(encoding="utf-8")))
    old = defs(orig_tree)
    for nm in names:
        if nm not in old:
            continue
        a, b = ast.dump(old[nm]), ast.dump(new[nm])
        if normalize:
            a, b = normalize(nm, a), normalize(nm, b)
        assert a == b, f"{new_path.name}: тело {nm} отличается от оригинала"
    return [nm for nm in names if nm in old]


# ───────────────────────── 08 → judge_core ─────────────────────────
JUDGE_MOVE = {"load_env", "GROQ_URL", "JUDGE_MODEL", "TEMPERATURE", "MAX_RETRIES", "_DEFAULT_SCALE",
              "build_judge_prompt", "parse_grades", "_client", "_get_client", "_no_json_mode",
              "RequestTooLargeError", "groq_call", "load_cache", "append_cache", "cohen_kappa"}

tree08, moved, kept, at, tail = split(J08, JUDGE_MOVE)
core = '''# -*- coding: utf-8 -*-
"""Ядро LLM-судьи (Groq): промпт, разбор ответа, вызов с ретраями, кэш оценок, квадратичная κ.

Вынесено из 08_llm_judge.py, чтобы им пользовались другие конвейеры обычным импортом:
01_build_train_data (судейство train-кандидатов) и calibrate_judge (κ между судьями).
Сам 08_llm_judge.py — CLI-обёртка над этим модулем. groq импортируется лениво (в _get_client),
поэтому модуль грузится и там, где groq не установлен (--dry-run, калибровка)."""
import os, json, time, logging
from pathlib import Path

import numpy as np

from place_search.core.paths import REPO_ROOT

log = logging.getLogger(__name__)


''' + "".join(moved)
# единственная намеренная правка: .env ищется в корне репо (раньше — parents[1] от scripts/)
core = core.replace('Path(__file__).resolve().parents[1] / ".env"', 'REPO_ROOT / ".env"')
core = core.replace("# groq и rerank_stage3 импортируются лениво (в _get_client / main), чтобы\n"
                    "# gold --dry-run и --calibrate-only работали там, где groq/torch не установлены.\n", "")
(J08.parent / "judge_core.py").write_text(core.rstrip() + "\n", encoding="utf-8")

imp = ("from pipelines.evaluation.judge.judge_core import (   # общая логика судьи (импортируемый модуль)\n"
       "    load_env, build_judge_prompt, parse_grades, groq_call, load_cache, append_cache, cohen_kappa,\n"
       "    RequestTooLargeError, JUDGE_MODEL, TEMPERATURE)\n\n"
       "# ─────────────────────────────────────────────────────────────────────\n"
       "# Параметры CLI по умолчанию\n"
       "# ─────────────────────────────────────────────────────────────────────\n")
kept.insert(at, imp)
J08.write_text("".join(kept) + tail, encoding="utf-8")
ok = check_same(tree08, J08.parent / "judge_core.py", JUDGE_MOVE,
                normalize=lambda nm, d: d.replace(
                    "BinOp(left=Subscript(value=Attribute(value=Call(func=Attribute(value=Call(func=Name(id='Path', ctx=Load()), args=[Name(id='__file__', ctx=Load())], keywords=[]), attr='resolve', ctx=Load()), args=[], keywords=[]), attr='parents', ctx=Load()), slice=Constant(value=1), ctx=Load()), op=Div(), right=Constant(value='.env'))",
                    "ENV") .replace(
                    "BinOp(left=Name(id='REPO_ROOT', ctx=Load()), op=Div(), right=Constant(value='.env'))", "ENV"))
print("judge_core: функции/классы совпали с оригиналом:", ", ".join(sorted(ok)))

# ───────────────────────── 01 → triplets_core ─────────────────────────
TRIP_MOVE = {"RETRIEVE_MODE", "N_NEG", "MAX_POS", "POS_GRADE", "NEG_GRADE_MAX", "DEEP_NEG_K",
             "TRIPLET_DOC", "SEED", "norm", "read_gold_queries", "assemble"}
tree01, moved, kept, at, tail = split(T01, TRIP_MOVE)
core = '''# -*- coding: utf-8 -*-
"""Сборка обучающих триплетов реранкера: параметры отбора pos/neg, антиутечка запросов, assemble().

Вынесено из 01_build_train_data.py, чтобы 01b_neg_bm25_gold и build_triplets брали ту же логику
обычным импортом (раньше — загрузкой 01 по пути файла). 01_build_train_data.py — CLI-обёртка.
Документы места — place_search.documents.place_cards (термины — CONTEXT.md)."""
import logging
from pathlib import Path

from pipelines.training.triplets.sanitize_train_data import get_title   # дедуп негативов по названию

log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ отбора pos/neg (train = eval = прод)
# ─────────────────────────────────────────────────────────────────────
''' + "".join(moved)
(T01.parent / "triplets_core.py").write_text(core.rstrip() + "\n", encoding="utf-8")
imp = ("from pipelines.training.triplets.triplets_core import (   # отбор pos/neg и антиутечка (общий модуль)\n"
       "    RETRIEVE_MODE, N_NEG, MAX_POS, POS_GRADE, NEG_GRADE_MAX, DEEP_NEG_K, TRIPLET_DOC, SEED,\n"
       "    norm, read_gold_queries, assemble)\n")
kept.insert(at, imp)
T01.write_text("".join(kept) + tail, encoding="utf-8")
ok = check_same(tree01, T01.parent / "triplets_core.py", TRIP_MOVE)
print("triplets_core: функции совпали с оригиналом:", ", ".join(sorted(ok)))
