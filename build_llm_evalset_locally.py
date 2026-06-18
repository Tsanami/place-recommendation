"""
Сбор eval-набора локально через vLLM (сервер с H100 80GB)
==========================================================
Отличие от build_llm_evalset.py (API-версия):
  - Модель запускается локально через vLLM (офлайн-батчинг).
  - Все промпты уходят одним батчем → максимальное использование GPU.
  - Нет квотных ограничений; скорость ~100-300 токен/с на H100.

Установка:
    pip install vllm pandas tqdm

Запуск:
    python build_llm_evalset_locally.py \
        --input vectorized_output/merged.csv \
        --output eval_llm.json \
        --n-places 80 --per-place 2

Результат: eval_llm.json — список {query, relevant_pid, title, category}.
Совместим с eval_vlm.evaluate / eval_modalities.compare_modalities.

Модель по умолчанию: Qwen/Qwen2.5-72B-Instruct-AWQ
  AWQ int4 занимает ~36 GB VRAM → с запасом влезает в H100 80GB.
  Альтернатива без квантизации: Qwen/Qwen2.5-32B-Instruct (~64 GB bf16).
"""
import os
import json
import random
import argparse
import logging

import pandas as pd
from tqdm.auto import tqdm

# Общие утилиты из API-версии (промпт, парсинг, валидация, выборка, сохранение)
from build_llm_evalset import build_prompt, parse_queries, validate_query, sample_places, _save

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# Qwen2.5-72B-AWQ: ~36 GB в int4, на H100 80GB остаётся место под KV-кэш
DEFAULT_MODEL = "Qwen/Qwen2.5-72B-Instruct-AWQ"
DEFAULT_BATCH = 32   # мест за один vLLM-вызов; увеличивай если памяти хватает


# ════════════════════════════════════════════════════════════════
# Инициализация vLLM
# ════════════════════════════════════════════════════════════════
def load_vllm(model: str, gpu_util: float = 0.90):
    """Загружает модель через vLLM LLM-класс (офлайн-инференс)."""
    from vllm import LLM, SamplingParams  # noqa: импорт тут, чтобы не падало на машинах без GPU

    log.info("Загружаем модель %s (gpu_memory_utilization=%.2f) ...", model, gpu_util)
    llm = LLM(
        model=model,
        dtype="bfloat16",          # AWQ-модели игнорируют этот параметр — vLLM сам ставит int4
        gpu_memory_utilization=gpu_util,
        max_model_len=4096,        # достаточно для наших промптов (~500 токен)
        trust_remote_code=True,    # нужно для Qwen
    )
    sampling_params = SamplingParams(
        max_tokens=300,
        temperature=0.7,
        top_p=0.9,
        repetition_penalty=1.05,
    )
    log.info("Модель загружена.")
    return llm, sampling_params


# ════════════════════════════════════════════════════════════════
# Батчевая генерация
# ════════════════════════════════════════════════════════════════
def generate_batch(llm, sampling_params, rows, per_place: int):
    """
    Принимает список строк датафрейма, возвращает dict[place_id -> list[str]] с запросами.
    Все промпты уходят в LLM одним вызовом — максимальный throughput.
    """
    messages_list = [
        [{"role": "user", "content": build_prompt(row, k=max(per_place + 1, 2))}]
        for row in rows
    ]

    outputs = llm.chat(messages_list, sampling_params, use_tqdm=False)

    result = {}
    for row, out in zip(rows, outputs):
        text = out.outputs[0].text if out.outputs else ""
        result[int(row["place_id"])] = parse_queries(text)

    return result


# ════════════════════════════════════════════════════════════════
# Основная сборка
# ════════════════════════════════════════════════════════════════
def build_evalset_local(df, llm, sampling_params,
                        n_places=80, per_place=1,
                        target=None, seed=42,
                        checkpoint=None, batch_size=DEFAULT_BATCH):
    """
    df: merged.csv с place_id, title, categories, neurosummary, features.
    checkpoint: файл для промежуточного сохранения; при наличии — продолжает с места обрыва.
    Возвращает список {query, relevant_pid, title, category}.
    """
    evalset: list = []
    done_pids: set = set()
    if checkpoint and os.path.exists(checkpoint):
        evalset = json.load(open(checkpoint, encoding="utf-8"))
        done_pids = {e["relevant_pid"] for e in evalset}
        log.info("Чекпоинт: загружено %d запросов, пропускаем %d мест", len(evalset), len(done_pids))

    sample = sample_places(df, n_places, seed)
    todo = [row for _, row in sample.iterrows() if int(row["place_id"]) not in done_pids]
    log.info("Осталось обработать: %d мест (батч по %d)", len(todo), batch_size)

    seen_queries = {e["query"].lower() for e in evalset}

    for batch_start in tqdm(range(0, len(todo), batch_size), desc="Батчи"):
        batch_rows = todo[batch_start: batch_start + batch_size]
        pid_to_queries = generate_batch(llm, sampling_params, batch_rows, per_place)

        for row in batch_rows:
            pid = int(row["place_id"])
            added = 0
            for q in pid_to_queries.get(pid, []):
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

        if checkpoint:
            _save(checkpoint, evalset)
            log.info("Чекпоинт сохранён: %d запросов", len(evalset))

    rng = random.Random(seed)
    rng.shuffle(evalset)
    if target:
        evalset = evalset[:target]

    if "text_block" in df.columns:
        df_idx = df.set_index("place_id")
        leak = sum(1 for e in evalset
                   if e["query"].lower() in
                   str(df_idx.loc[e["relevant_pid"], "text_block"]).lower())
    else:
        leak = "н/д (text_block отсутствует)"

    log.info("Собрано %d запросов | протеканий: %s | категорий: %d",
             len(evalset), leak, len({e["category"] for e in evalset}))
    return evalset


# ════════════════════════════════════════════════════════════════
# CLI
# ════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Генерация eval-набора через локальный vLLM")
    ap.add_argument("--input", default="vectorized_output/merged.csv")
    ap.add_argument("--output", default="eval_llm.json")
    ap.add_argument("--n-places", type=int, default=80)
    ap.add_argument("--per-place", type=int, default=2)
    ap.add_argument("--target", type=int, default=None, help="ограничить итоговый размер")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--gpu-util", type=float, default=0.90,
                    help="доля VRAM для vLLM (0.0–1.0, default=0.90)")
    ap.add_argument("--batch-size", type=int, default=DEFAULT_BATCH,
                    help="мест за один батч (default=32)")
    ap.add_argument("--checkpoint", default=None,
                    help="файл чекпоинта (default: <output>.ckpt.json)")
    args = ap.parse_args()

    ckpt = args.checkpoint or args.output.replace(".json", "") + ".ckpt.json"

    df = pd.read_csv(args.input, low_memory=False)
    if "place_id" not in df.columns:
        df = df.reset_index(drop=True)
        df["place_id"] = df.index

    llm, sampling_params = load_vllm(args.model, args.gpu_util)

    evalset = build_evalset_local(
        df, llm, sampling_params,
        n_places=args.n_places, per_place=args.per_place,
        target=args.target, checkpoint=ckpt, batch_size=args.batch_size,
    )

    _save(args.output, evalset)
    log.info("Сохранено: %s (%d запросов)", args.output, len(evalset))

    print("\nПримеры:")
    for e in evalset[:8]:
        print(f"  «{e['query']}»  →  {e['title']} ({e['category']})")


if __name__ == "__main__":
    main()
