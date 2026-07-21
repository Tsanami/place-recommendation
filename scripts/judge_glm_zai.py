#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
judge_glm_zai.py — LLM-судья 0-3 через GLM-4.5-Flash (Z.ai, OpenAI-совместимый API).
====================================================================================
Бесплатная облачная альтернатива Groq (лимиты) и локальному Qwen на Kaggle (медленно).
Судит пары из judge_tasks.jsonl (query, pid, brief — выгрузка 01 --export-tasks) →
кэш {q, pid, g}, который затем собирает build_triplets.py в train_llm03.jsonl.

Самодостаточный (промпт/парсер инлайн): нужен только openai-пакет, judge_tasks.jsonl
и (опц.) gold_criteria.md. Работает локально/в Colab, без jina/GPU.

Ключ: env Z_AI_TOKEN или --api-key. В Colab:
    import os; from google.colab import userdata
    os.environ["Z_AI_TOKEN"] = userdata.get("Z_AI_TOKEN")

Запуск:
    python scripts/judge_glm_zai.py --tasks judge_tasks.jsonl --out judge_cache_glm.jsonl \
        --criteria gold_criteria.md --workers 4
    # --limit N — смоук на N запросах; --dry-run — собрать промпты без вызова API
Дальше:
    python scripts/build_triplets.py --grades judge_cache_glm.jsonl --out train_llm03.jsonl
"""
import os, re, sys, json, time, argparse, logging, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ─────────────────────────── ПАРАМЕТРЫ ───────────────────────────
MODEL       = "glm-4.5-flash"
BASE_URL    = "https://api.z.ai/api/paas/v4/"
CHUNK       = 10          # мест в одном промпте (JSON с 10 оценками — надёжно)
MAX_TOKENS  = 1024
TEMPERATURE = 0.0
WORKERS     = 4           # параллельных запросов к API (облако → конкурентность = скорость)
MAX_RETRIES = 5

# Дефолтная шкала — синхронна с scripts/08_llm_judge.py (_DEFAULT_SCALE)
_DEFAULT_SCALE = """Шкала релевантности:
3 — идеально отвечает запросу (то, что человек и искал)
2 — релевантно, подходит с небольшими оговорками
1 — слабо связано, отдалённо подходит
0 — не подходит / нерелевантно

Оценивай по сути запроса, а не по красоте описания. Отсутствие данных ≠ нерелевантность."""


def build_judge_prompt(query, briefs, criteria=None):
    places = "\n".join(f"[{i}] {b}" for i, b in enumerate(briefs))
    scale = criteria.strip() if criteria else _DEFAULT_SCALE
    return (f"Ты — асессор релевантности для поиска мест. Оцени, насколько каждое место "
            f"подходит под запрос пользователя.\n\n"
            f"Запрос: «{query}»\n\nМеста:\n{places}\n\n{scale}\n"
            f"Верни ТОЛЬКО JSON-объект {{индекс: оценка}} для всех мест, без пояснений и markdown.\n"
            f'Пример: {{"0": 3, "1": 0, "2": 2}}')


def parse_grades(text, n):
    if not text:
        return {}
    t = re.sub(r"^```(?:json)?\s*", "", text.strip())
    t = re.sub(r"\s*```$", "", t).strip()
    m = re.search(r"\{.*\}", t, re.DOTALL)   # вырезаем JSON даже из «размышлений»
    if m:
        t = m.group(0)
    try:
        d = json.loads(t)
    except Exception:
        return {}
    out = {}
    for k, v in d.items():
        try:
            idx, g = int(k), int(v)
        except (ValueError, TypeError):
            continue
        if 0 <= idx < n and 0 <= g <= 3:
            out[idx] = g
    return out


def read_jsonl(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def gather_keys(cli_keys):
    """Собирает ключи Z.ai из --api-key (можно несколько раз и/или через запятую)
    и из env Z_AI_TOKEN (тоже можно через запятую). Дедуп с сохранением порядка.
    Несколько токенов = несколько аккаунтов → суммарный лимит выше, идём быстрее."""
    raw = []
    for item in (cli_keys or []):
        raw += str(item).split(",")
    raw += os.environ.get("Z_AI_TOKEN", "").split(",")
    seen, out = set(), []
    for k in (x.strip() for x in raw):
        if k and k not in seen:
            seen.add(k)
            out.append(k)
    return out


# ───────────────────── вызов GLM (с ретраями/фолбэком) ─────────────────────
_use_thinking = True     # glm-4.5 умеет «думать» → выключаем ради чистого JSON и скорости

def call_glm(client, prompt, model):
    import openai
    global _use_thinking
    for attempt in range(MAX_RETRIES):
        try:
            kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}],
                          temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
            if _use_thinking:
                kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except openai.BadRequestError as e:
            if _use_thinking:                       # параметр thinking не принят — выключаем глобально
                _use_thinking = False
                log.warning("API не принял thinking-параметр — повторяю без него")
                continue
            log.warning("BadRequest: %s", str(e)[:200])
            return ""
        except (openai.RateLimitError, openai.APITimeoutError,
                openai.APIConnectionError, openai.InternalServerError) as e:
            wait = min(2 ** attempt + 1, 30)
            log.warning("%s → бэкофф %ds (попытка %d)", type(e).__name__, wait, attempt + 1)
            time.sleep(wait)
        except Exception as e:                      # прочее — короткий бэкофф
            log.warning("Ошибка API: %s", str(e)[:200])
            time.sleep(min(2 ** attempt, 20))
    return ""


def main():
    ap = argparse.ArgumentParser(description="LLM-судья 0-3 через GLM-4.5-Flash (Z.ai)")
    ap.add_argument("--tasks", default="judge_tasks.jsonl", help="из 01 --export-tasks (query,pid,brief)")
    ap.add_argument("--out", default="judge_cache_glm.jsonl")
    ap.add_argument("--criteria", default=None, help="gold_criteria.md (единая шкала train==eval)")
    ap.add_argument("--api-key", action="append", default=None,
                    help="ключ Z.ai; можно несколько раз (--api-key A --api-key B) или через запятую; "
                         "плюс env Z_AI_TOKEN (тоже через запятую). Запросы делятся по токенам round-robin.")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--limit", type=int, default=None, help="ограничить число запросов (смоук)")
    ap.add_argument("--dry-run", action="store_true", help="собрать промпты, НЕ звать API")
    args = ap.parse_args()

    model = args.model
    keys = gather_keys(args.api_key)
    if not keys and not args.dry_run:
        sys.exit("Не задан ключ Z.ai (env Z_AI_TOKEN или --api-key; либо --dry-run)")

    criteria = None
    if args.criteria and os.path.exists(args.criteria):
        criteria = open(args.criteria, encoding="utf-8").read()
    log.info("Судья: %s | критерий: %s", model, "gold_criteria.md" if criteria else "дефолтная шкала")

    # задачи → по запросу [(pid, brief)]
    by_q = defaultdict(list)
    for t in read_jsonl(args.tasks):
        by_q[t["query"]].append((int(t["pid"]), t["brief"]))
    queries = list(by_q)
    if args.limit:
        queries = queries[:args.limit]
    log.info("Запросов: %d | пар: %d", len(queries), sum(len(by_q[q]) for q in queries))

    # resume: уже оценённые (q, pid)
    done = set()
    if os.path.exists(args.out):
        for r in read_jsonl(args.out):
            done.add((r["q"], int(r["pid"])))
        log.info("Resume: уже оценено %d пар", len(done))

    # формируем задания по чанкам (только неоценённые пары)
    jobs = []   # (query, [pid...], prompt)
    for q in queries:
        need = [(pid, b) for pid, b in by_q[q] if (q, pid) not in done]
        for i in range(0, len(need), args.chunk):
            ch = need[i:i + args.chunk]
            jobs.append((q, [pid for pid, _ in ch],
                         build_judge_prompt(q, [b for _, b in ch], criteria)))
    if not jobs:
        log.info("Все пары уже оценены — нечего судить.")
        return
    log.info("К оценке: %d промптов (чанк=%d, workers=%d)", len(jobs), args.chunk, args.workers)

    if args.dry_run:
        print("\n----- ПРИМЕР ПРОМПТА (dry-run) -----\n" + jobs[0][2][:1400] + "\n-----\n")
        log.info("[dry-run] промптов бы отправлено: %d", len(jobs))
        return

    from openai import OpenAI
    clients = [OpenAI(api_key=k, base_url=BASE_URL) for k in keys]
    log.info("Токенов Z.ai: %d | workers: %d (запросы раскидываются по токенам round-robin)",
             len(clients), args.workers)
    if len(clients) > 1 and args.workers < 2 * len(clients):
        log.info("Подсказка: с %d токенами имеет смысл --workers %d+ (по ~2 на токен)",
                 len(clients), 2 * len(clients))
    lock = threading.Lock()
    fout = open(args.out, "a", encoding="utf-8")
    written = graded_pairs = failed = 0
    t0 = time.time()

    def work(job, client):
        q, pids, prompt = job
        text = call_glm(client, prompt, model)
        idx_g = parse_grades(text, len(pids))
        # пишем только реально оценённые пары; неоценённые останутся на retry (не пишем 0!)
        rows = [{"q": q, "pid": int(pid), "g": int(idx_g[j])}
                for j, pid in enumerate(pids) if j in idx_g]
        with lock:
            for r in rows:
                fout.write(json.dumps(r) + "\n")
            fout.flush()
        return len(rows), len(pids)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        # каждому заданию — свой токен по кругу (равномерная нагрузка на аккаунты)
        futures = [ex.submit(work, j, clients[i % len(clients)]) for i, j in enumerate(jobs)]
        for n, fut in enumerate(as_completed(futures), 1):
            got, total = fut.result()
            graded_pairs += got
            written += 1
            if got == 0:
                failed += 1
            if written % 50 == 0 or written == len(jobs):
                log.info("Прогресс: %d/%d промптов | оценок %d | пустых %d | %.0f сек",
                         written, len(jobs), graded_pairs, failed, time.time() - t0)
    fout.close()

    log.info("─" * 60)
    log.info("✅ Оценок записано: %d → %s", graded_pairs, args.out)
    if failed:
        log.warning("Промптов без ответа: %d — перезапусти (resume дооценит).", failed)
    log.info("Дальше: build_triplets.py --grades %s --out train_llm03.jsonl", args.out)


if __name__ == "__main__":
    main()
