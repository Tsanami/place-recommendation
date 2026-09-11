#!/usr/bin/env python3
"""
Шаг 8 — LLM-as-judge через Groq (graded nDCG). GPU НЕ нужен.
==========================================================================
Зачем: текущий eval меряет по единственному relevant_pid и бинарно (0/1) —
занижает метрики (на «уютная кофейня» релевантны десятки мест, засчитан один)
и упирается в разрешение «один запрос». Судья оценивает КАЖДОЕ место из топ-K
по шкале 0-3 → graded nDCG перестаёт наказывать за «правильно, но не тот pid».

Дизайн:
  • Кэш оценок по (query, pid), НЕ по системе → одно место на один запрос
    получает одну оценку; при сравнении frozen-vs-ft оба реранкера скорятся
    из общего кэша (честно + экономно + resume после обрыва/рейт-лимита).
  • Одна LLM-оценка на запрос батчем по всем местам (не K вызовов).
  • temperature=0 — воспроизводимость.
  • Хук калибровки по gold (--gold): согласованность judge↔человек.
    БЕЗ калибровки числам судьи НЕ доверять (порог в методологии).

ВАЖНО: судья — прокси. Доверять относительному порядку систем, абсолют — после
калибровки по gold. Gold после сборки заморозить, на нём не тюнить.

Запуск (нужен GROQ_API_KEY в окружении / Kaggle Secrets):
    python scripts/08_llm_judge.py --config configs/pipeline.yaml \
        --systems frozen=BAAI/bge-reranker-v2-m3 ft=Tsanami/bge-reranker-msk-ft \
        --out judge_results.json
Калибровка (когда будет gold):
    python scripts/08_llm_judge.py --config configs/pipeline.yaml \
        --gold gold_grades.json --calibrate-only

Gold-режим (pre-labels для 10_gold_annotate.py) — судит пары пула 06_build_gold_pool.py,
кэш пишется с qid = g0NN (а НЕ '<pid>#<i>' из eval_llm), карточки берутся из пула:
    python scripts/08_llm_judge.py --queries gold_queries.jsonl --pool gold_pool.jsonl
    # + --limit N для 2-3 запросов, --dry-run чтобы собрать промпты без вызова Groq
"""
import os, sys, json, time, math, argparse, logging, urllib.request, urllib.error
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.artifacts import load_context
from src import retrieval as R


def load_env(path=None):
    """Мини-загрузчик .env без зависимостей: KEY=VALUE → os.environ.
    Реальные переменные окружения приоритетнее (не перезатираем export)."""
    p = Path(path) if path else Path(__file__).resolve().parents[1] / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v
# groq и rerank_stage3 импортируются лениво (в _get_client / main), чтобы
# gold --dry-run и --calibrate-only работали там, где groq/torch не установлены.

# ─────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ (в начале файла)
# ─────────────────────────────────────────────────────────────────────
GROQ_URL     = "https://api.groq.com/openai/v1/chat/completions"
JUDGE_MODEL  = "llama-3.3-70b-versatile"
TOP_K        = 5           # сколько верхних мест реранкера судить
POOL_SIZE    = 100          # глубина пула-кандидатов (вход реранкера)
RETRIEVE_MODE = "all"
TEMPERATURE  = 0.0
BRIEF_CHARS  = 200          # длина описания места, отдаваемого судье (экономим токены)
MAX_RETRIES  = 6            # ретраи на 429/5xx с бэкоффом
CACHE_PATH   = "judge_cache.jsonl"   # (query, pid, grade) — resume
REQ_PAUSE    = 2.2          # пауза между вызовами (щадим рейт-лимит)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════
# Graded nDCG
# ═════════════════════════════════════════════════════════════════════
def dcg(grades):
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(grades))

def ndcg_at_k(ranked_pids, grade_map, k):
    gains = [grade_map.get(p, 0) for p in ranked_pids[:k]]
    ideal = sorted(grade_map.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else 0.0


# ═════════════════════════════════════════════════════════════════════
# Промпт судьи и парсинг
# ═════════════════════════════════════════════════════════════════════
def place_brief(ctx, pid):
    if pid not in ctx.meta_by_pid.index:
        return ""
    r = ctx.meta_by_pid.loc[pid]
    tb = str(r.get("text_block", ""))[:BRIEF_CHARS]
    return f"{r.get('title','')} | {r.get('categories','')} | {tb}".strip()


GOLD_NEURO_CHARS = 400      # длина описания в gold-бриф (человек видит те же поля)
GOLD_REVIEW_CHARS = 200
GOLD_MAX_REVIEWS = 2

def card_brief(card):
    """Бриф места из карточки пула (title/categories/neurosummary/reviews) —
    ТЕ ЖЕ поля, что видит разметчик в 10_gold_annotate.py, чтобы судья и человек
    оценивали идентичный материал."""
    parts = [str(card.get("title", "")).strip()]
    cats = card.get("categories") or []
    if isinstance(cats, list):
        cats = "; ".join(str(c) for c in cats)
    if cats:
        parts.append(str(cats))
    ns = " ".join(str(card.get("neurosummary", "")).split())[:GOLD_NEURO_CHARS]
    if ns:
        parts.append(ns)
    for r in (card.get("reviews") or [])[:GOLD_MAX_REVIEWS]:
        r = " ".join(str(r).split())[:GOLD_REVIEW_CHARS]
        if r:
            parts.append("отзыв: " + r)
    return " | ".join(p for p in parts if p)

# Дефолтная шкала (если не передан внешний критерий). Держать текст неизменным —
# от него зависит воспроизводимость закэшированных оценок eval.
_DEFAULT_SCALE = """Шкала релевантности:
3 — идеально отвечает запросу (то, что человек и искал)
2 — релевантно, подходит с небольшими оговорками
1 — слабо связано, отдалённо подходит
0 — не подходит / нерелевантно

Оценивай по сути запроса, а не по красоте описания. Отсутствие данных ≠ нерелевантность."""

def build_judge_prompt(query, briefs, criteria=None, cot=False):
    """criteria — внешняя инструкция релевантности (напр. gold_criteria.md) для
    единой шкалы train==eval. Если None — дефолтная шкала.
    cot=True → CoT-режим: батч per-place объектов {idx:{parsing,reasoning,score}} по
    «Формату ответа» из gold_criteria.md (разбор ДО балла); синхронно с judge_local_kaggle.py.
    cot=False — промпт байт-в-байт как раньше (плоский {idx:score})."""
    lines = [f"[{i}] {b}" for i, b in enumerate(briefs)]
    places = "\n".join(lines)
    scale = criteria.strip() if criteria else _DEFAULT_SCALE
    head = f"""Ты — асессор релевантности для поиска мест. Оцени, насколько каждое место \
подходит под запрос пользователя.

Запрос: «{query}»

Места:
{places}

{scale}
"""
    if cot:
        n = len(briefs)
        return head + (
            f"Оцени ВСЕ {n} мест. Верни ОДИН JSON-объект: ключ верхнего уровня — индекс места "
            f"(строка '0'..'{n-1}'), значение — объект разбора ЭТОГО места "
            f'{{"parsing":..., "reasoning":..., "score":N}} по «Формату ответа» выше. '
            f"Никакого текста вне JSON.\n"
            f'Пример: {{"0": {{"parsing":"тип: кофейня; подтип: нет; удобства:[тихо]",'
            f'"reasoning":"тип подтв; тихо молчит","score":2}}, '
            f'"1": {{"parsing":"...","reasoning":"...","score":0}}}}')
    return head + (
        "Верни ТОЛЬКО JSON-объект {индекс: оценка} для всех мест, без пояснений и markdown.\n"
        'Пример: {"0": 3, "1": 0, "2": 2}')

def parse_grades(text, n):
    import re
    if not text:
        return {}
    t = re.sub(r"^```(?:json)?\s*", "", text.strip())
    t = re.sub(r"\s*```$", "", t).strip()
    # вырезаем первый {...} на случай лишнего текста
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except Exception:
        return {}
    out = {}
    for k, v in d.items():
        try:
            idx = int(k)
        except (ValueError, TypeError):
            continue
        if not (0 <= idx < n):
            continue
        g = v.get("score") if isinstance(v, dict) else v   # CoT: {..,"score":N}; плоский: N
        try:
            g = int(g)
        except (ValueError, TypeError):
            continue
        if 0 <= g <= 3:
            out[idx] = g
    return out


# ═════════════════════════════════════════════════════════════════════
# Groq вызов с ретраями/бэкоффом
# ═════════════════════════════════════════════════════════════════════
_client = None
def _get_client():
    global _client
    if _client is None:
        from groq import Groq
        _client = Groq()          # ключ из GROQ_API_KEY автоматически
    return _client

# модели, у которых json_object-режим не сработал → шлём без него (парсер вытащит JSON из текста)
_no_json_mode = set()


class RequestTooLargeError(Exception):
    """Запрос > TPM-лимита Groq (413): ждать бесполезно, надо дробить чанк (см. judge_candidates)."""


def groq_call(prompt, api_key, model=JUDGE_MODEL, temperature=TEMPERATURE,
              reasoning_effort=None, max_tokens=None):
    """reasoning_effort — для reasoning-моделей (qwen: 'none' → без CoT, чистый JSON,
    иначе длинная цепочка упирается в лимит токенов и JSON обрезается → парсер вернёт 0).
    max_tokens → max_completion_tokens (страховка от обрыва вывода)."""
    import groq as _groq
    client = _get_client()
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = {"model": model,
                      "messages": [{"role": "user", "content": prompt}],
                      "temperature": temperature}
            if model not in _no_json_mode:
                kwargs["response_format"] = {"type": "json_object"}   # judge просит JSON
            if reasoning_effort is not None:
                kwargs["reasoning_effort"] = reasoning_effort
            if max_tokens is not None:
                kwargs["max_completion_tokens"] = max_tokens
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content
        except _groq.BadRequestError as e:
            msg = str(e).lower()
            # модель не приняла параметр — по очереди отключаем «капризные» опции и повторяем
            if reasoning_effort is not None and "reasoning_effort" in msg:
                reasoning_effort = None
                log.warning("%s не принял reasoning_effort — повтор без него", model)
                continue
            if model not in _no_json_mode:
                _no_json_mode.add(model)
                log.warning("%s не принял json_object — повтор без response_format", model)
                continue
            log.warning("Groq BadRequest: %s", e)
            return ""
        except _groq.RateLimitError as e:
            ra = None
            try:
                ra = float(e.response.headers.get("retry-after", ""))
            except (ValueError, AttributeError):
                pass
            wait = ra if ra else min(2 ** attempt + 5, 60)   # уважать retry-after, иначе бэкофф от базы 5с
            log.warning("Groq rate limit → жду %.0fs (попытка %d)", wait, attempt + 1)
            time.sleep(wait)
        except (_groq.APIConnectionError, _groq.InternalServerError) as e:  # сеть/5xx
            wait = min(2 ** attempt, 30)
            log.warning("Groq %s → бэкофф %ds", type(e).__name__, wait)
            time.sleep(wait)
        except _groq.APIStatusError as e:
            # база всех статус-ошибок — держим ПОСЛЕДНЕЙ (после 400/429/5xx-подклассов).
            # 413: запрос > TPM-лимита → дробить чанк (сигнал наверх), иначе — пробрасываем.
            if getattr(e, "status_code", None) == 413 or "request too large" in str(e).lower():
                raise RequestTooLargeError(str(e)) from e
            raise
    raise RuntimeError("Groq недоступен после ретраев")


# ═════════════════════════════════════════════════════════════════════
# Кэш оценок (resume)
# ═════════════════════════════════════════════════════════════════════
def load_cache(path):
    cache = {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                r = json.loads(line)
                cache[(r["q"], int(r["pid"]))] = int(r["g"])
            except Exception:
                continue
        log.info("Кэш: загружено %d оценок из %s", len(cache), path)
    return cache

def append_cache(path, qid, grades):
    with open(path, "a", encoding="utf-8") as f:
        for pid, g in grades.items():
            f.write(json.dumps({"q": qid, "pid": int(pid), "g": int(g)}) + "\n")


def grade_query(ctx, qid, query, pids, api_key, cache, cache_path):
    """Гарантирует оценку всех pids для запроса. Возвращает {pid: grade}. Кэширует новые."""
    need = [p for p in pids if (qid, p) not in cache]
    if need:
        briefs = [place_brief(ctx, p) for p in need]
        text = groq_call(build_judge_prompt(query, briefs), api_key)
        idx_g = parse_grades(text, len(need))
        new = {}
        for i, p in enumerate(need):
            g = idx_g.get(i, 0)          # не оценил судья → 0 (консервативно)
            cache[(qid, p)] = g
            new[p] = g
        append_cache(cache_path, qid, new)
        time.sleep(REQ_PAUSE)
    return {p: cache[(qid, p)] for p in pids}


# ═════════════════════════════════════════════════════════════════════
# Калибровка по gold (согласованность judge↔человек)
# ═════════════════════════════════════════════════════════════════════
def cohen_kappa(a, b):
    """Взвешенная (quadratic) каппа для порядковой шкалы 0-3."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return float("nan")
    cats = [0, 1, 2, 3]
    O = np.zeros((4, 4))
    for x, y in zip(a, b):
        O[x, y] += 1
    W = np.array([[(i - j) ** 2 / 9 for j in cats] for i in cats])
    ra, cb = O.sum(1), O.sum(0)
    E = np.outer(ra, cb) / n
    num = (W * O).sum(); den = (W * E).sum()
    return 1 - num / den if den > 0 else float("nan")

def calibrate(judge_map, gold):
    """gold: [{query, pid, grade}]. Сверяем с judge_map[(query,pid)]."""
    pj, ph = [], []
    for r in gold:
        try:
            pid = int(r["pid"])
        except (ValueError, TypeError):
            pid = r["pid"]
        key = (r["query"], pid)
        if key in judge_map:
            pj.append(int(judge_map[key])); ph.append(int(r["grade"]))
    if not pj:
        log.warning("Нет пересечений judge↔gold — сначала прогони judge на gold-запросах")
        return {}
    pj, ph = np.array(pj), np.array(ph)
    exact = float((pj == ph).mean())
    within1 = float((np.abs(pj - ph) <= 1).mean())
    kappa = cohen_kappa(ph, pj)
    spearman = float(np.corrcoef(np.argsort(np.argsort(ph)),
                                 np.argsort(np.argsort(pj)))[0, 1]) if len(pj) > 1 else float("nan")
    res = {"pairs": len(pj), "exact_agreement": round(exact, 3),
           "within_1": round(within1, 3), "quadratic_kappa": round(kappa, 3),
           "spearman": round(spearman, 3)}
    log.info("Калибровка: %s", res)
    if kappa < 0.4:
        log.warning("κ<0.4 — судья слабо согласован с человеком. Чинить промпт, числам не доверять.")
    return res


# ═════════════════════════════════════════════════════════════════════
# Gold-режим: судить пары пула (06_build_gold_pool.py), кэш с qid = g0NN
# ═════════════════════════════════════════════════════════════════════
def _read_jsonl(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out

def run_gold_mode(args, api_key):
    """Судит пары из gold_pool.jsonl по qid из gold_queries.jsonl.
    Кэш пишется в формате {"q": qid, "pid", "g"} — qid здесь g0NN (а НЕ '3278#0'
    из eval_llm), чтобы 10_gold_annotate.py подхватил pre-labels по своим qid.
    Карточки берутся прямо из пула → судья видит тот же материал, что человек."""
    queries = {r["qid"]: r["query"] for r in _read_jsonl(args.queries)}
    pool, seen = {}, set()
    for r in _read_jsonl(args.pool):
        qid, pid = r["qid"], int(r["pid"])
        if qid not in queries or (qid, pid) in seen:
            continue
        seen.add((qid, pid))
        pool.setdefault(qid, []).append((pid, r.get("card", {})))

    # единый рубрик train==eval: gold_criteria.md в промпт (если файл есть)
    criteria = None
    if args.criteria and os.path.exists(args.criteria):
        criteria = open(args.criteria, encoding="utf-8").read()
        log.info("Шкала: %s (единый рубрик)", args.criteria)
    else:
        log.warning("Нет %s — дефолтная шкала. ВНИМАНИЕ: если кэш уже размечен другой шкалой — "
                    "смесь рубрик! Для чистоты запусти с новым --cache.", args.criteria)

    cache = load_cache(args.cache)
    qids = [q for q in queries if q in pool]
    if args.limit:
        qids = qids[:args.limit]
    total_pairs = sum(len(pool[q]) for q in qids)
    # сколько запросов УЖЕ полностью в кэше (resume) — чтобы прогресс был по общему числу
    done_cached = sum(1 for q in qids if all((q, pid) in cache for pid, _ in pool[q]))
    log.info("Gold-режим: %d запросов, %d пар; кэш=%s%s | уже готово из кэша: %d/%d",
             len(qids), total_pairs, args.cache, " [DRY-RUN]" if args.dry_run else "",
             done_cached, len(qids))

    judged = 0
    for qid in qids:
        query = queries[qid]
        need = [(pid, card) for pid, card in pool[qid] if (qid, pid) not in cache]
        if not need:
            continue
        # Чанкуем: при 30+ кандидатах один промпт вылезает за TPM-лимит (у 70b 12K/мин) → 413.
        # work — стек; при 413 чанк дробится пополам и возвращается в стек.
        work = [need[i:i + args.chunk] for i in range(0, len(need), args.chunk)]
        if args.dry_run:
            p0 = build_judge_prompt(query, [card_brief(c) for _, c in work[0]], criteria=criteria, cot=args.cot)
            log.info("[dry-run] %s «%s» — новых пар: %d → %d промптов, первый: %d симв",
                     qid, query, len(need), len(work), len(p0))
            if judged == 0:
                print("\n----- ПРИМЕР ПРОМПТА СУДЬИ (dry-run, не отправлен) -----")
                print(p0[:1400])
                print("----- конец примера -----\n")
            judged += 1
            continue

        while work:
            chunk = work.pop(0)
            briefs = [card_brief(card) for _, card in chunk]
            prompt = build_judge_prompt(query, briefs, criteria=criteria, cot=args.cot)
            try:
                text = groq_call(prompt, api_key,
                                 max_tokens=(args.max_tokens or 3000) if args.cot else args.max_tokens)
            except RequestTooLargeError:
                if len(chunk) == 1:                    # одна карточка > лимита — маловероятно
                    log.warning("Карточка pid=%s > TPM-лимита → 0", chunk[0][0])
                    new = {chunk[0][0]: 0}
                else:
                    mid = len(chunk) // 2              # дробим и повторяем меньшими
                    work[:0] = [chunk[:mid], chunk[mid:]]
                    log.warning("413 (TPM): дроблю чанк %d → %d+%d", len(chunk), mid, len(chunk) - mid)
                    continue
            else:
                idx_g = parse_grades(text, len(chunk))
                new = {pid: idx_g.get(i, 0) for i, (pid, _) in enumerate(chunk)}  # не оценил → 0
                time.sleep(REQ_PAUSE)
            for pid, g in new.items():
                cache[(qid, pid)] = g
            append_cache(args.cache, qid, new)
        judged += 1
        if judged % 5 == 0:
            log.info("  gold: %d/%d запросов (новых за прогон: %d, из кэша: %d)",
                     done_cached + judged, len(qids), judged, done_cached)

    log.info("✅ Gold-режим: всего готово %d/%d запросов (новых за прогон: %d)%s, кэш → %s",
             done_cached + judged, len(qids), judged,
             " (dry-run, кэш не тронут)" if args.dry_run else "", args.cache)


# ═════════════════════════════════════════════════════════════════════
def parse_systems(items):
    out = []
    for it in items:
        name, _, model = it.partition("=")
        out.append((name, model))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--systems", nargs="+", default=["frozen=BAAI/bge-reranker-v2-m3"],
                    help="имя=путь_реранкера, можно несколько")
    ap.add_argument("--out", default="judge_results.json")
    ap.add_argument("--cache", default=CACHE_PATH)
    ap.add_argument("--gold", default=None, help="gold_grades.json для калибровки")
    ap.add_argument("--calibrate-only", action="store_true")
    # ── gold-режим: судить пары пула 06_build_gold_pool.py ──
    ap.add_argument("--queries", default=None, help="gold_queries.jsonl (qid g0NN) — включает gold-режим")
    ap.add_argument("--pool", default=None, help="gold_pool.jsonl (пары qid+pid+card)")
    ap.add_argument("--criteria", default="gold_criteria.md",
                    help="файл шкалы 0-3 (единый рубрик train==eval); нет файла → дефолтная шкала")
    ap.add_argument("--chunk", type=int, default=15,
                    help="мест в одном промпте судьи (30+ не влезает в TPM-лимит Groq → 413)")
    ap.add_argument("--limit", type=int, default=None, help="ограничить число запросов (для смоук-теста)")
    ap.add_argument("--dry-run", action="store_true", help="gold: собрать промпты, НЕ звать Groq")
    ap.add_argument("--cot", action="store_true",
                    help="CoT-режим: судья возвращает {idx:{parsing,reasoning,score}} (разбор ДО балла), "
                         "парсер берёт score. Синхронно с judge_local_kaggle.py --cot. Для CoT снизь --chunk (~6-8).")
    ap.add_argument("--max-tokens", type=int, default=None,
                    help="лимит выходных токенов (max_completion_tokens). Для --cot ставь 2000-3000, иначе JSON обрежется.")
    args = ap.parse_args()

    load_env()                                   # подхватить .env (GROQ_API_KEY и пр.)
    api_key = os.environ.get("GROQ_API_KEY")

    # ── gold-режим (пары из пула); ctx/eval_llm не нужны ──
    if args.queries and args.pool:
        if not api_key and not args.dry_run:
            sys.exit("GROQ_API_KEY не задан (нужен для gold-режима; или добавь --dry-run)")
        run_gold_mode(args, api_key)
        return

    if not api_key and not args.calibrate_only:
        sys.exit("GROQ_API_KEY не задан (Kaggle Secrets / env)")

    ctx = load_context(args.config)
    eval_set = json.load(open(ctx.cfg["eval_path"], encoding="utf-8"))
    cache = load_cache(args.cache)

    # ── режим только-калибровка ──
    if args.calibrate_only:
        if not args.gold:
            sys.exit("--calibrate-only требует --gold")
        gold = json.load(open(args.gold, encoding="utf-8"))
        judge_map = {(q, p): g for (q, p), g in cache.items()}
        calibrate(judge_map, gold)
        return

    systems = parse_systems(args.systems)
    log.info("Системы: %s", [s[0] for s in systems])

    import rerank_stage3 as RR
    # загрузка реранкеров + скореры
    scorers = {}
    for name, model in systems:
        tok, mdl = RR.load_reranker(model)
        scorers[name] = RR.make_rerank_scorer(tok, mdl)
    doc_fn = RR.make_doc_fn(ctx.meta_by_pid)

    per_system = {name: [] for name, _ in systems}
    for qi, e in enumerate(eval_set):
        query, qid = e["query"], str(e.get("relevant_pid", qi)) + f"#{qi}"
        pool = R.generate_candidates(ctx, query, n_candidates=POOL_SIZE, mode=RETRIEVE_MODE)
        pool_pids = [c["place_id"] for c in pool]
        if not pool_pids:
            continue
        # топ-K каждой системы на ОДНОМ пуле
        tops = {name: RR.rerank_pool(query, pool_pids, doc_fn, sc)[:TOP_K]
                for name, sc in scorers.items()}
        union = list(dict.fromkeys(p for t in tops.values() for p in t))  # уникальные, для оценки
        grade_map = grade_query(ctx, qid, query, union, api_key, cache, args.cache)
        for name in per_system:
            per_system[name].append(ndcg_at_k(tops[name], grade_map, TOP_K))
        if (qi + 1) % 20 == 0:
            log.info("обработано %d/%d запросов", qi + 1, len(eval_set))

    # агрегат
    print(f"\n{'система':<12} graded_nDCG@{TOP_K}")
    print("─" * 30)
    summary = {}
    for name in per_system:
        v = round(float(np.mean(per_system[name])), 4) if per_system[name] else 0.0
        summary[name] = v
        print(f"{name:<12} {v:.4f}")
    if len(summary) == 2:
        (a, va), (b, vb) = list(summary.items())
        print(f"\nΔ ({b} − {a}) = {vb - va:+.4f}")

    calib = {}
    if args.gold:
        gold = json.load(open(args.gold, encoding="utf-8"))
        calib = calibrate({(q, p): g for (q, p), g in cache.items()}, gold)

    json.dump({"model": JUDGE_MODEL, "top_k": TOP_K, "pool_size": POOL_SIZE,
               "n_queries": len(eval_set), "graded_ndcg": summary,
               "per_query": per_system, "calibration": calib},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Сохранено: %s", args.out)


if __name__ == "__main__":
    main()