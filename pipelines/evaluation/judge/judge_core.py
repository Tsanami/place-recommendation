# -*- coding: utf-8 -*-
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




def load_env(path=None):
    """Мини-загрузчик .env без зависимостей: KEY=VALUE → os.environ.
    Реальные переменные окружения приоритетнее (не перезатираем export)."""
    p = Path(path) if path else REPO_ROOT / ".env"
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

# ─────────────────────────────────────────────────────────────────────
# ПАРАМЕТРЫ (в начале файла)
# ─────────────────────────────────────────────────────────────────────
GROQ_URL     = "https://api.groq.com/openai/v1/chat/completions"
JUDGE_MODEL  = "llama-3.3-70b-versatile"
TEMPERATURE  = 0.0
MAX_RETRIES  = 6            # ретраи на 429/5xx с бэкоффом


# ═════════════════════════════════════════════════════════════════════
# Промпт судьи и парсинг
# ═════════════════════════════════════════════════════════════════════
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


# ═════════════════════════════════════════════════════════════════════
# Калибровка по gold (согласованность judge↔человек)
# ═════════════════════════════════════════════════════════════════════
def cohen_kappa(a, b, weights="quadratic"):
    """Каппа Коэна для порядковой шкалы 0-3. weights: "quadratic" (по умолчанию — основная κ проекта),
    "linear" или None — невзвешенная (любое расхождение = полное несогласие; заметно ниже quadratic)."""
    a, b = np.asarray(a), np.asarray(b)
    n = len(a)
    if n == 0:
        return float("nan")
    cats = [0, 1, 2, 3]
    O = np.zeros((4, 4))
    for x, y in zip(a, b):
        O[x, y] += 1
    if weights == "quadratic":
        W = np.array([[(i - j) ** 2 / 9 for j in cats] for i in cats])
    elif weights == "linear":
        W = np.array([[abs(i - j) / 3 for j in cats] for i in cats])
    elif weights is None:
        W = np.array([[float(i != j) for j in cats] for i in cats])
    else:
        raise ValueError(f"weights: 'quadratic', 'linear' или None, а не {weights!r}")
    ra, cb = O.sum(1), O.sum(0)
    E = np.outer(ra, cb) / n
    num = (W * O).sum(); den = (W * E).sum()
    return 1 - num / den if den > 0 else float("nan")


# ─────────────────────────────────────────────────────────────────────
# Сайдкар <out>.meta.json: настройки судьи и история запусков. Кэш оценок копится между прогонами
# (resume) — дописывать его можно ТОЛЬКО при тех же настройках, от которых зависит смысл оценки
# (иначе в одном файле смешаются, например, CoT и не-CoT или две рубрики).
# ─────────────────────────────────────────────────────────────────────
JUDGE_META_STRICT = ("model", "criteria_md5", "cot", "temperature", "doc")
JUDGE_META_SOFT = ("chunk", "max_tokens")


def _md5_bytes(b):
    import hashlib
    return hashlib.md5(b).hexdigest()


def judge_settings(model, criteria_text, cot, temperature, chunk, max_tokens, tasks_path):
    tmeta = Path(str(tasks_path) + ".meta.json")
    doc = json.loads(tmeta.read_text(encoding="utf-8")).get("doc") if tmeta.exists() else None
    return {"model": model, "criteria_md5": _md5_bytes(criteria_text.encode()) if criteria_text else None,
            "cot": bool(cot), "temperature": temperature, "doc": doc, "chunk": chunk, "max_tokens": max_tokens}


def judge_meta_start(out_path, settings, tasks_path, n_pairs, allow_mixed=False):
    """Проверить совместимость с уже накопленным кэшем и дописать запуск в <out>.meta.json."""
    import datetime, platform, importlib.metadata
    mp = Path(str(out_path) + ".meta.json")
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {"settings": settings, "runs": []}
    prev = meta.get("settings") or {}
    strict = {k: (prev.get(k), settings.get(k)) for k in JUDGE_META_STRICT if k in prev and prev.get(k) != settings.get(k)}
    soft = {k: (prev.get(k), settings.get(k)) for k in JUDGE_META_SOFT if k in prev and prev.get(k) != settings.get(k)}
    if strict and Path(out_path).exists() and not allow_mixed:
        raise SystemExit(f"[{out_path}] накоплен при других настройках судьи {strict} — дописывать нельзя "
                         f"(смешаются несравнимые оценки). Новый --out или --allow-mixed-settings, если осознанно.")
    if soft:
        log.warning("Кэш %s дописывается при других %s — оценки сравнимы, но шум судьи может отличаться", out_path, soft)
    try:
        engine = {"vllm": importlib.metadata.version("vllm")}
    except importlib.metadata.PackageNotFoundError:
        engine = {}
    tp = Path(tasks_path)
    meta["runs"].append({"started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                         "settings": settings, "tasks": {"path": str(tasks_path), "pairs": n_pairs,
                                                         "md5": _md5_bytes(tp.read_bytes()) if tp.exists() else None},
                         "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), **engine})
    if not prev:
        meta["settings"] = settings
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return mp


def judge_meta_finish(meta_path, written):
    import datetime
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    meta["runs"][-1].update(finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
                            written=written)
    Path(meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
