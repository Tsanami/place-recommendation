"""
Сбор реалистичного eval-набора через LLM-запросы
==================================================
Проблема прошлых подходов:
  - review-as-query: запрос (отзыв) лежит дословно в корпусе → протекание,
    BM25 даёт фейковый recall@1≈0.97; плюс смещение в пользу текста.
Решение:
  LLM читает описание места и придумывает КОРОТКИЕ естественные запросы
  («уютная кофейня поработать»), какими его искал бы реальный человек.
  Место становится правильным ответом. Запрос не копирует корпус → нет
  протекания, формат реалистичен.

Запуск (в Colab/локально, нужен HF_TOKEN):
    pip install huggingface_hub
    python build_llm_evalset.py --input vectorized_output/merged.csv \
        --output eval_llm.json --n-places 80 --per-place 1

Результат: eval_llm.json — список {query, relevant_pid, title, category}.
Совместим с eval_vlm.evaluate / eval_modalities.compare_modalities.
"""
import os
import re
import json
import time
import random
import argparse
import logging

import pandas as pd
from tqdm.auto import tqdm

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# Сильная мультиязычная модель с хорошим русским; доступна на HF Serverless
DEFAULT_MODEL = "Qwen/Qwen2.5-72B-Instruct"


# ════════════════════════════════════════════════════════════════
# Промпт
# ════════════════════════════════════════════════════════════════
def build_prompt(row, k=2):
    parts = [f"Название: {row.get('title','')}",
             f"Категории: {row.get('categories','')}"]
    if pd.notna(row.get("neurosummary")) and str(row.get("neurosummary")).strip():
        parts.append(f"Описание: {str(row['neurosummary'])[:600]}")
    if pd.notna(row.get("features")) and str(row.get("features")).strip():
        parts.append(f"Особенности: {row['features']}")
    info = "\n".join(parts)
    return f"""Ты помогаешь собрать тестовый набор для системы поиска мест.

Информация о месте:
{info}

Придумай {k} коротких поисковых запроса (3-8 слов каждый), которые реальный \
человек ввёл бы, чтобы найти ИМЕННО такое место. Требования:
- естественный русский, как люди реально ищут (не канцелярит)
- опирайся на отличительные черты: атмосфера, назначение, особенности
- НЕ упоминай название места
- запросы должны различаться по формулировке
- НЕ копируй фразы из описания дословно, перефразируй

Верни ТОЛЬКО JSON-массив строк, без пояснений и markdown.
Пример: ["уютная кофейня поработать с ноутбуком", "где выпить спешелти кофе"]"""


# ════════════════════════════════════════════════════════════════
# Парсинг ответа модели
# ════════════════════════════════════════════════════════════════
def parse_queries(text):
    """Достаёт JSON-массив строк из ответа (срезает markdown-ограждения)."""
    if not text:
        return []
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t).strip()
    try:
        arr = json.loads(t)
        if isinstance(arr, list):
            return [str(q).strip() for q in arr if str(q).strip()]
    except Exception:
        # запасной разбор: вытащить строки в кавычках
        found = re.findall(r'"([^"]{6,120})"', t)
        return [f.strip() for f in found]
    return []


# ════════════════════════════════════════════════════════════════
# Валидация против протекания и мусора
# ════════════════════════════════════════════════════════════════
class QuotaError(Exception):
    """API-квота исчерпана — останавливаем генерацию, сохраняем накопленное."""


def validate_query(q, row, max_words=12):
    """True, если запрос годен: не содержит названия, не лежит дословно
    в корпусе, разумной длины."""
    if not q or len(q) < 8:
        return False
    words = q.split()
    if len(words) > max_words:
        return False
    ql = q.lower()
    title = str(row.get("title", "")).strip().lower()
    if title and len(title) > 2 and title in ql:
        return False
    # text_block может отсутствовать в CSV — пропускаем проверку
    tb = str(row.get("text_block") or "").lower()
    if tb and ql in tb:
        return False
    return True


# ════════════════════════════════════════════════════════════════
# Стратифицированный отбор мест по категориям
# ════════════════════════════════════════════════════════════════
def sample_places(df, n_places, seed=42):
    """Отбирает места с разнообразием по категориям (round-robin по топ-категориям)."""
    rng = random.Random(seed)
    df = df.copy()
    df["_cat"] = df["categories"].fillna("").str.split("; ").str[0]
    # места с осмысленным описанием — приоритет
    df["_has_desc"] = df["neurosummary"].notna() if "neurosummary" in df.columns else False

    by_cat = {}
    for cat, grp in df.groupby("_cat"):
        idx = grp.sort_values("_has_desc", ascending=False).index.tolist()
        rng.shuffle(idx)
        by_cat[cat] = idx

    # round-robin: по одному из каждой категории, пока не наберём n
    picked = []
    cats = list(by_cat.keys())
    rng.shuffle(cats)
    pos = {c: 0 for c in cats}
    while len(picked) < n_places and any(pos[c] < len(by_cat[c]) for c in cats):
        for c in cats:
            if pos[c] < len(by_cat[c]):
                picked.append(by_cat[c][pos[c]])
                pos[c] += 1
                if len(picked) >= n_places:
                    break
    return df.loc[picked]


# ════════════════════════════════════════════════════════════════
# Генераторы запросов
# ════════════════════════════════════════════════════════════════
def make_hf_generator(token=None, model=DEFAULT_MODEL):
    """Возвращает generate_fn(prompt)->text через HuggingFace InferenceClient."""
    from huggingface_hub import InferenceClient
    client = InferenceClient(model=model, token=token or os.environ.get("HF_TOKEN"))

    def generate(prompt, retries=3):
        for attempt in range(retries):
            try:
                resp = client.chat_completion(
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=300,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                msg = str(e).lower()
                # квота / rate-limit — дальше генерировать бессмысленно
                if any(k in msg for k in ("429", "quota", "rate limit", "too many")):
                    raise QuotaError(str(e)) from e
                if attempt == retries - 1:
                    log.warning("API error: %s", e)
                    return ""
                time.sleep(2 ** attempt)
        return ""
    return generate


# ════════════════════════════════════════════════════════════════
# Основная сборка
# ════════════════════════════════════════════════════════════════
def _save(path, data):
    """Атомарная запись JSON (tmp → rename, чтобы не потерять при краше)."""
    tmp = path + ".tmp"
    json.dump(data, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def build_evalset(df, generate_fn, n_places=80, per_place=1,
                  target=None, seed=42, sleep=0.0, checkpoint=None):
    """
    df: merged.csv с place_id, title, categories, neurosummary, features.
    generate_fn: callable(prompt)->text.
    checkpoint: путь для промежуточного сохранения; если файл есть — продолжаем с места обрыва.
    Возвращает список {query, relevant_pid, title, category}.
    """
    # Загружаем ранее накопленное (если есть)
    evalset: list = []
    done_pids: set = set()
    if checkpoint and os.path.exists(checkpoint):
        evalset = json.load(open(checkpoint, encoding="utf-8"))
        done_pids = {e["relevant_pid"] for e in evalset}
        log.info("Чекпоинт: загружено %d запросов, пропускаем %d мест", len(evalset), len(done_pids))

    sample = sample_places(df, n_places, seed)
    seen_queries = {e["query"].lower() for e in evalset}

    try:
        for _, row in tqdm(sample.iterrows(), total=len(sample), desc="Генерация"):
            pid = int(row["place_id"])
            if pid in done_pids:
                continue

            prompt = build_prompt(row, k=max(per_place + 1, 2))
            raw = generate_fn(prompt)  # может бросить QuotaError
            queries = parse_queries(raw)

            added = 0
            for q in queries:
                if added >= per_place:
                    break
                if q.lower() in seen_queries:
                    continue
                if not validate_query(q, row):
                    continue
                seen_queries.add(q.lower())
                evalset.append({
                    "query": q,
                    "relevant_pid": pid,
                    "title": row.get("title", ""),
                    "category": str(row.get("categories", "")).split("; ")[0],
                })
                added += 1

            # Сохраняем после каждого места
            if checkpoint:
                _save(checkpoint, evalset)

            if sleep:
                time.sleep(sleep)

    except QuotaError as exc:
        log.warning("Квота исчерпана (%s). Сохраняем %d запросов и выходим.", exc, len(evalset))
        if checkpoint:
            _save(checkpoint, evalset)

    rng = random.Random(seed)
    rng.shuffle(evalset)
    if target:
        evalset = evalset[:target]

    # Контроль протекания (только если text_block есть в датасете)
    if "text_block" in df.columns:
        df_idx = df.set_index("place_id")
        leak = sum(1 for e in evalset
                   if e["query"].lower() in str(
                       df_idx.loc[e["relevant_pid"], "text_block"]).lower())
    else:
        leak = "н/д (text_block отсутствует)"
    log.info("Собрано %d запросов | протеканий в корпус: %s | категорий: %d",
             len(evalset), leak, len({e["category"] for e in evalset}))
    return evalset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="vectorized_output/merged.csv")
    ap.add_argument("--output", default="eval_llm.json")
    ap.add_argument("--n-places", type=int, default=80)
    ap.add_argument("--per-place", type=int, default=1)
    ap.add_argument("--target", type=int, default=None, help="ограничить итоговый размер")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--token", default=None, help="HF_TOKEN (или из переменной окружения)")
    ap.add_argument("--checkpoint", default=None,
                    help="файл промежуточного сохранения (по умолчанию: <output>.ckpt.json)")
    args = ap.parse_args()

    ckpt = args.checkpoint or args.output.replace(".json", "") + ".ckpt.json"

    df = pd.read_csv(args.input, low_memory=False)
    if "place_id" not in df.columns:
        df = df.reset_index(drop=True)
        df["place_id"] = df.index

    gen = make_hf_generator(token=args.token, model=args.model)
    evalset = build_evalset(df, gen, n_places=args.n_places,
                            per_place=args.per_place, target=args.target,
                            sleep=0.1, checkpoint=ckpt)

    json.dump(evalset, open(args.output, "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    log.info("✅ Сохранено: %s (%d запросов)", args.output, len(evalset))

    print("\nПримеры:")
    for e in evalset[:8]:
        print(f"  «{e['query']}»  →  {e['title']} ({e['category']})")


if __name__ == "__main__":
    main()